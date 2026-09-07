"""Selective reading, case organisation, and source-grounded article writing."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from claim2wiki.claims.editorial_runtime import (
    EditorialReader,
    prompt_size,
)
from claim2wiki.claims.models import (
    ArticlePlan,
    ArticleSection,
    CaseArticleDraft,
    CitedStatement,
    ClaimSynthesis,
    ClaimSynthesisDraft,
    DocumentBrief,
    LocalClaimError,
    ManifestDocument,
    PreprocessedDocument,
    PromotedEventDraft,
    PromotedPartyDraft,
    SourceBlock,
)

_BUDGET = 48_000
_PLANNING_BUDGET = 4_000

_SELECTION = (
    "Write for a reader trying to understand this case. Select information by consequence, not "
    "mention frequency. Preserve consequential one-off deadlines, amounts, exclusions, uncertain "
    "accounts and contradictions. Use coherent cited prose; do not enumerate sentences, atomic "
    "assertions or triples. Keep routine details in the searchable source. "
)


class CaseOutline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parties: list[PromotedPartyDraft] = Field(default_factory=list)
    timeline: list[PromotedEventDraft] = Field(default_factory=list)
    articles: list[ArticlePlan] = Field(default_factory=list)
    case_notes: list[CitedStatement] = Field(default_factory=list)


class ArticleBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sections: list[ArticleSection] = Field(min_length=1)


class CaseOverview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    overview: list[CitedStatement] = Field(min_length=1)
    current_position: list[CitedStatement] = Field(default_factory=list)
    issues: list[CitedStatement] = Field(default_factory=list)
    recovery_considerations: list[CitedStatement] = Field(default_factory=list)
    open_questions: list[CitedStatement] = Field(default_factory=list)
    next_actions: list[CitedStatement] = Field(default_factory=list)


def _normalise_brief(brief: DocumentBrief) -> None:
    """Treat length as presentation, preserving complete paragraphs and their evidence."""
    paragraphs = [
        item.model_copy(update={"text": text.strip()})
        for item in brief.summary
        for text in re.split(r"\n\s*\n", item.text)
        if text.strip()
    ]
    summary, overflow = [], []
    size = 0
    for item in paragraphs:
        # Never truncate a paragraph: qualifications may occur at its end.
        if not summary or (not overflow and len(summary) < 3 and size + len(item.text) <= 1800):
            summary.append(item)
            size += len(item.text)
        else:
            overflow.append(item)
    if not summary:
        raise LocalClaimError("Document summary must contain readable text")
    seen = {note.model_dump_json() for note in brief.notes}
    for item in overflow:
        key = item.model_dump_json()
        if key not in seen:
            brief.notes.append(item)
            seen.add(key)
    brief.summary = summary


def _outline_quality(outline: CaseOutline) -> None:
    keys = [article.key for article in outline.articles]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    missing = {
        article.key: sorted(set(article.related_keys) - set(keys))
        for article in outline.articles
        if set(article.related_keys) - set(keys)
    }
    if duplicates or missing:
        raise LocalClaimError(
            f"Article keys must be unique and related_keys must resolve. "
            f"Duplicate keys: {duplicates}; unresolved related_keys: {missing}"
        )


def _editorial_batches(
    items: list[dict], references: dict[str, str], budget: int = _BUDGET - 8000
) -> list[list[dict]]:
    groups, group = [], []
    for item in items:
        if prompt_size({"readings": [item]}, references) > budget:
            raise LocalClaimError("An individual reading needs further condensation")
        if group and prompt_size({"readings": [*group, item]}, references) > budget:
            groups.append(group)
            group = []
        group.append(item)
    if group:
        groups.append(group)
    return groups


def _reading_units(value: BaseModel) -> list[dict]:
    data = value.model_dump(mode="json")
    scalars = {key: item for key, item in data.items() if not isinstance(item, list)}
    return [
        {**scalars, key: [item]}
        for key, items in data.items()
        if isinstance(items, list)
        for item in items
    ] or [data]


def _condense(
    reader: EditorialReader,
    output_type,
    values: list[BaseModel],
    references,
    label: str,
    budget: int,
    instruction: str,
):
    """Reduce all readings hierarchically; keep detailed originals in their checkpoints."""
    instruction += (
        f" Keep the complete compact JSON below {budget} characters, including citation labels. "
        "Use short prose and avoid repeating the same citation across redundant items."
    )

    def validate(value):
        size = prompt_size({"reading": value.model_dump(mode="json")}, references)
        # The target is editorial guidance. Only enforce the reduction limit needed
        # for two complete readings to fit together in the next 40k input batch.
        if size > 16_000:
            raise LocalClaimError(
                f"Compact reading is {size} characters; use at most 16000 (target {budget}). "
                "Merge repetition "
                "into connected prose, cite only directly supporting passages, and preserve "
                "consequential qualifications. The full notes and sources remain available."
            )

    pending = []
    for value in values:
        data = value.model_dump(mode="json")
        if prompt_size({"reading": data}, references) <= budget:
            pending.append(value)
            continue
        units = _reading_units(value)
        for group in _editorial_batches(units, references):
            pending.append(
                reader.call(
                    output_type,
                    _SELECTION + instruction,
                    {"readings": group},
                    references,
                    label,
                    validate=validate,
                )
            )
    # A bounded output guarantees that at least two inputs fit the next reduction group.
    while len(pending) > 1:
        groups = _editorial_batches([v.model_dump(mode="json") for v in pending], references)
        pending = [
            reader.call(
                output_type,
                _SELECTION + instruction,
                {"readings": group},
                references,
                label,
                validate=validate,
            )
            for group in groups
        ]
    if not pending:
        raise LocalClaimError(f"No readings available for {label}")
    return pending[0]


def document_blocks(document: PreprocessedDocument) -> list[SourceBlock]:
    if document.record.source_blocks:
        return document.record.source_blocks
    if document.record.evidence is not None:
        return [SourceBlock(block.id, block.text) for block in document.record.evidence.blocks]
    raise LocalClaimError(f"Source blocks are missing for {document.record.relative_path}")


def _batches(items: list[dict], budget: int = _BUDGET) -> list[list[dict]]:
    batches: list[list[dict]] = []
    batch: list[dict] = []
    size = 0
    for item in items:
        length = len(json.dumps(item, ensure_ascii=False))
        if length > budget:
            raise LocalClaimError("A reading unit exceeds the editorial context budget")
        if batch and size + length > budget:
            batches.append(batch)
            batch, size = [], 0
        batch.append(item)
        size += length
    if batch:
        batches.append(batch)
    return batches


class SelectiveDocumentReader(EditorialReader):
    """Read every passage and return a corrected brief with supplementary notes."""

    def _review(self, payload, brief, refs, label):
        return self.call(
            DocumentBrief,
            _SELECTION + "Review and return the COMPLETE CORRECTED document brief against the "
            "original passages. Correct factual errors, including dates, day counts, amounts, "
            "units and attribution. Remove unsupported claims and invented actions. Restore "
            "material omissions and conflicting accounts. An existing citation does not prove "
            "support. Keep summary to 1-3 short connected paragraphs, at most 1800 characters "
            "of summary text in total; put useful supporting "
            "detail in notes. Do not repeat the same information across fields. Only documented "
            "actions belong in next_actions; suggested investigations are questions. Preserve "
            "the reviewed title when provided. Return all fields, not additions or a patch.",
            {**payload, "brief": brief.model_dump(mode="json")},
            {**refs, **{value: value for value in refs.values()}},
            label,
            validate=_normalise_brief,
        )

    def review_existing(self, *, claim_id, document, blocks, brief):
        passages = [{"ref": block.block_id, "text": block.text} for block in blocks]
        mapping = {block.block_id: block.block_id for block in blocks}
        if len(json.dumps(passages, ensure_ascii=False)) <= 32_000:
            return self._review(
                {
                    "claim": claim_id,
                    "title": document.title,
                    "path": document.relative_path,
                    "source_passages": passages,
                },
                brief,
                mapping,
                f"Correcting saved reading of {document.relative_path}",
            )
        # A large old brief cannot be checked against only a subset of its evidence.
        # Re-read all source batches; this still reuses conversion and PDF coordinates.
        return self(claim_id=claim_id, document=document, blocks=blocks)

    def __call__(
        self,
        *,
        claim_id: str,
        document: ManifestDocument,
        blocks: list[SourceBlock] | tuple[SourceBlock, ...],
    ) -> DocumentBrief:
        # Long individual source blocks are read in pieces with the original source identity.
        passages = [
            {"ref": block.block_id, "text": block.text[start : start + 24_000]}
            for block in blocks
            for start in range(0, len(block.text), 24_000)
        ]
        mapping = {block.block_id: block.block_id for block in blocks}
        briefs = []
        for batch in _batches(passages, 32_000):
            refs = {item["ref"]: item["ref"] for item in batch}
            payload = {
                "claim": claim_id,
                "title": document.title,
                "path": document.relative_path,
                "category_hint": document.split_category,
                "source_passages": batch,
            }
            brief = self.call(
                DocumentBrief,
                _SELECTION + "Produce a short document brief (1-3 summary paragraphs) and "
                "selective supplementary notes. Suggest topic candidates only when they explain "
                "the case. Include only material parties and events. Do not repeat summary "
                "facts in other fields or use headings as summary paragraphs. Use notes for "
                "supporting detail. next_actions are documented actions only, not invented "
                "recommendations. Use the reviewed title exactly when supplied.",
                payload,
                refs,
                f"Reading {document.relative_path}",
                validate=_normalise_brief,
            )
            briefs.append(
                self._review(payload, brief, refs, f"Reviewing document {document.relative_path}")
            )
        if not briefs:
            raise LocalClaimError("Cannot summarise an empty document")
        if len(briefs) > 1:
            brief = _condense(
                self,
                DocumentBrief,
                briefs,
                mapping,
                f"Combining readings of {document.relative_path}",
                12_000,
                "Combine partial readings of ONE document. Preserve material notes and "
                "uncertainty, remove repeated facts, and keep the summary to 1-3 short paragraphs.",
            )
        else:
            brief = briefs[0]
        if document.title:
            brief.title = document.title
        _normalise_brief(brief)
        return brief


def retrieve_passages(
    plan: ArticlePlan, documents: tuple[PreprocessedDocument, ...], budget: int = _BUDGET
) -> list[dict]:
    """Select seeds, nearby context, and diverse matching passages from the full source corpus."""
    queries = [plan.title, *plan.aliases, *plan.search_queries]
    token_groups = [set(re.findall(r"\w{3,}", query.casefold())) for query in queries]
    rows = []
    by_ref = {}
    seeds = set(plan.citations)
    for document in documents:
        blocks = document_blocks(document)
        for index, block in enumerate(blocks):
            tokens = set(re.findall(r"\w{3,}", block.text.casefold()))
            score = max(
                (len(tokens & group) / max(len(group), 1) for group in token_groups), default=0
            )
            row = {
                "ref": block.block_id,
                "text": block.text,
                "document": document.record.document_id,
                "title": document.record.brief.title,
            }
            rows.append((score, row, blocks, index))
            by_ref[block.block_id] = row
    if seeds - by_ref.keys():
        raise LocalClaimError("Article seeds reference unknown source blocks")
    chosen = dict.fromkeys(sorted(seeds))
    size = sum(len(json.dumps(by_ref[ref], ensure_ascii=False)) for ref in chosen)
    if size > budget:
        raise LocalClaimError("Article seed passages exceed the reading budget")

    def include(ref: str) -> None:
        nonlocal size
        if ref in chosen:
            return
        length = len(json.dumps(by_ref[ref], ensure_ascii=False))
        if size + length <= budget:
            chosen[ref] = None
            size += length

    # Context around every seed is considered before filling the budget with search hits.
    for _, row, blocks, index in rows:
        if row["ref"] in seeds:
            for neighbor in blocks[max(0, index - 1) : index + 2]:
                include(neighbor.block_id)
    ranked = sorted(rows, key=lambda item: (-item[0], item[1]["ref"]))
    # First take one matching passage per document so one verbose account cannot dominate.
    seen_documents = set()
    for score, row, blocks, index in ranked:
        if score and row["document"] not in seen_documents:
            include(row["ref"])
            seen_documents.add(row["document"])
    for score, row, blocks, index in ranked:
        if score:
            include(row["ref"])
            for neighbor in blocks[max(0, index - 1) : index + 2]:
                include(neighbor.block_id)
    return [by_ref[ref] for ref in chosen]


class CaseEditor(EditorialReader):
    """Plan reader destinations, reread their evidence, then write the overview."""

    def __call__(
        self,
        *,
        claim_id: str,
        documents: tuple[PreprocessedDocument, ...],
        previous: ClaimSynthesis | None = None,
        progress: Callable[[str, int, int, str], None] | None = None,
    ) -> ClaimSynthesisDraft:
        references = {
            block.block_id: block.block_id
            for document in documents
            for block in document_blocks(document)
        }
        readings = []
        for index, document in enumerate(documents):
            if progress:
                progress(
                    "planning",
                    index,
                    len(documents),
                    f"Preparing compact reading: {document.record.brief.title}",
                )
            compact = _condense(
                self,
                DocumentBrief,
                [document.record.brief],
                references,
                f"Condensing planning brief: {document.record.brief.title}",
                _PLANNING_BUDGET,
                "Prepare a compact planning view of this document. Preserve consequential "
                "dates, amounts, qualifications, conflicting accounts and useful topic ideas. "
                "Merge repeated details across fields; cite only the passages necessary to "
                "support each item. The full corrected notes remain available on the document "
                "page and original sources will be read again when writing articles.",
            )
            readings.append(
                {"document": document.record.document_id, "brief": compact.model_dump(mode="json")}
            )
        existing = (
            [
                {
                    "key": article.key,
                    "kind": article.kind,
                    "title": article.title,
                    "aliases": article.aliases,
                }
                for article in previous.articles
            ]
            if previous
            else []
        )
        previous_names = {
            "existing_parties": [
                {"label": party.canonical_label, "aliases": party.aliases}
                for party in previous.parties
            ]
            if previous
            else [],
            "existing_events": [
                {"label": event.canonical_label, "date": event.date, "aliases": event.aliases}
                for event in previous.timeline
            ]
            if previous
            else [],
        }
        instruction = (
            _SELECTION
            + "Organise a case wiki. Select key parties and a material chronology. Keep compact "
            "case_notes covering current position, significant amounts, deadlines and open issues "
            "for the eventual overview, even if they do not need articles. Propose "
            "articles only when they answer a useful question, connect material information, "
            "or explain one consequential item needing its own treatment. Most events remain "
            "timeline entries. A topic may be an issue, background explanation or comparison. "
            "Party, asset, location and complex-event articles are optional. Explain each page's "
            "reader value in rationale; merge overlapping topics and avoid summary duplicates. "
            "Choose clear titles and targeted search queries, including alternative accounts. "
            "Reuse existing article keys when continuing the same topic, even if renaming it. "
            "Retain previous party and event names as aliases when renaming the same item. "
            "Names alone do not establish identity; keep ambiguous parties and events separate. "
            "Use distinct keys for different occurrences. Related keys refer to proposed pages."
        )
        if progress:
            progress("organisation", 0, 1, "Choosing useful case articles")
        outlines = [
            self.call(
                CaseOutline,
                instruction,
                {"readings": group, "existing_pages": existing, **previous_names},
                references,
                "Organising case articles",
                validate=_outline_quality,
            )
            for group in _editorial_batches(readings, references)
        ]
        outline = _condense(
            self,
            CaseOutline,
            outlines,
            references,
            "Consolidating case articles",
            14_000,
            instruction + " Consolidate the partial outlines, merging overlapping "
            "pages and fixing related keys. Keep rationale to a short explanation.",
        )
        if outline.articles:
            outline = self.call(
                CaseOutline,
                instruction + " Review the proposed reading paths. Merge pages that answer the "
                "same question. Remove generic case overviews, document-summary duplicates, "
                "and generic next-actions pages; those already have dedicated views. Preserve "
                "material case notes, parties and chronology. Keep genuinely distinct topics "
                "and consequential singletons. Return the complete corrected outline and "
                "update related_keys after any merge or removal.",
                {"outline": outline.model_dump(mode="json"), "existing_pages": existing},
                references,
                "Reviewing case reading paths",
                validate=_outline_quality,
            )
        else:
            _outline_quality(outline)
        articles = []
        if progress:
            progress("organisation", 1, 1, "Case reading paths organised")
        for index, plan in enumerate(outline.articles):
            if progress:
                progress(
                    "articles",
                    index,
                    len(outline.articles),
                    f"Reading sources and writing: {plan.title}",
                )
            passages = retrieve_passages(plan, documents)
            supplied = {passage["ref"]: passage["ref"] for passage in passages}
            payload = {"plan": plan.model_dump(mode="json"), "source_passages": passages}
            body = self.call(
                ArticleBody,
                _SELECTION
                + "Write a readable wiki article using these ORIGINAL passages. Choose useful "
                "section headings, short paragraphs, occasional highlights or cited comparison "
                "tables. Explain why the topic matters, what each relevant account says and what "
                "remains unresolved. Avoid repeating the same facts in multiple sections.",
                payload,
                supplied,
                f"Writing {plan.title}",
            )
            body = self.call(
                ArticleBody,
                _SELECTION
                + "Review and return the corrected article. Check every statement against its "
                "cited original passage. Remove unsupported claims; restore omitted qualifications "
                "and conflicting accounts. Label synthesis and questions explicitly. Citation "
                "existence alone does not establish support. Keep the article concise.",
                {**payload, "article": body.model_dump(mode="json")},
                supplied,
                f"Reviewing {plan.title}",
            )
            articles.append(CaseArticleDraft(**plan.model_dump(), sections=body.sections))
            if progress:
                progress(
                    "articles", index + 1, len(outline.articles), f"Reviewed article: {plan.title}"
                )
        # The homepage is composed from compact readings, never complete article sections.
        overview_readings = [
            CaseOverview(
                overview=[CitedStatement(**item) for item in reading["brief"]["summary"]],
                issues=[
                    CitedStatement(**item) for item in reading["brief"].get("important_facts", [])
                ],
                open_questions=[
                    CitedStatement(**item) for item in reading["brief"].get("open_questions", [])
                ],
                next_actions=[
                    CitedStatement(**item) for item in reading["brief"].get("next_actions", [])
                ],
            )
            for reading in readings
        ]
        if outline.case_notes:
            overview_readings.append(CaseOverview(overview=outline.case_notes))
        for article in articles:
            section = article.sections[0]
            statements = (
                section.paragraphs
                or section.highlights
                or [
                    CitedStatement(
                        text="; ".join(
                            f"{column}: {cell}" for column, cell in zip(section.columns, row.cells)
                        ),
                        citations=row.citations,
                    )
                    for row in section.rows
                ]
            )
            overview_readings.append(CaseOverview(overview=statements))
        overview = _condense(
            self,
            CaseOverview,
            overview_readings,
            references,
            "Condensing case overview",
            8000,
            "Combine these case readings for a short homepage. Preserve the current position, "
            "significant amounts, deadlines, disputes, uncertainty and documented actions. "
            "Supporting detail belongs in the existing articles and documents, not the homepage.",
        )
        summary = self.call(
            CaseOverview,
            _SELECTION + "Write a short case overview in connected paragraphs, current position, "
            "key issues, open questions and documented next actions from these consolidated "
            "readings. Do not turn proposed investigations into documented actions. Keep "
            "supporting detail in the articles and document pages.",
            {"reading": overview.model_dump(mode="json")},
            references,
            "Writing case overview",
        )
        return ClaimSynthesisDraft(
            **summary.model_dump(),
            parties=outline.parties,
            timeline=outline.timeline,
            articles=articles,
        )
