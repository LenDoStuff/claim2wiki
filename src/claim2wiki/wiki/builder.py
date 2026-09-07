"""Build a compact claims-handler wiki from document-first preprocessing."""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from claim2wiki.ai.settings import LlmSettings
from claim2wiki.claims.manifests import load_local_manifest
from claim2wiki.claims.models import (
    CitedStatement,
    ClaimDocumentType,
    LocalClaimError,
    PreprocessedClaim,
    PreprocessedDocument,
)
from claim2wiki.claims.preprocess import new_local_preprocessor
from claim2wiki.storage import atomic_write_text
from claim2wiki.wiki.articles import (
    cited,
    document_backlinks,
    render_articles,
    write_editorial_state,
)
from claim2wiki.wiki.catalog import parse_markdown
from claim2wiki.wiki.notes import publication_lock
from claim2wiki.wiki.render import clean_inline as _clean_inline
from claim2wiki.wiki.render import frontmatter as _frontmatter
from claim2wiki.wiki.validation import find_broken_wikilinks

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class WikiBuildResult:
    """Paths proving that the compact local claim wiki was rendered and validated."""

    kb_dir: Path
    source_paths: tuple[Path, ...]
    summary_paths: tuple[Path, ...]
    overview_path: Path
    parties_path: Path
    timeline_path: Path
    issues_path: Path
    documents_path: Path
    evidence_path: Path | None
    graph_path: Path | None
    article_paths: tuple[Path, ...] = ()


class WikiBuilder:
    """Build a readable case wiki with selected articles and exact source links."""

    def __init__(
        self,
        project_root: Path,
        settings: LlmSettings,
        *,
        wikis_root: Path | None = None,
        kb_prefix: str = "claim-v2",
    ) -> None:
        self.wikis_root = (
            wikis_root.resolve() if wikis_root is not None else project_root.resolve() / "wikis"
        )
        self.settings = settings
        self.kb_prefix = kb_prefix

    def local_kb_dir(self, claim_slug: str) -> Path:
        return self.wikis_root / f"{self.kb_prefix}-{claim_slug}"

    @staticmethod
    def _reserve_claim_identity(kb_dir: Path, claim_id: str) -> None:
        runtime = kb_dir / ".claim2wiki"
        identity_path = runtime / "claim-identity.json"
        index = kb_dir / "wiki" / "index.md"
        try:
            if index.is_file():
                existing_id = parse_markdown(
                    index, target="index", section="overview"
                ).metadata.get("claim_id")
                if existing_id != claim_id:
                    raise LocalClaimError(
                        f"Wiki {kb_dir.name!r} belongs to a different or unknown claim; "
                        "use another claim ID"
                    )
            # Check legacy checkpoints too, including interrupted first builds.
            records = []
            if not identity_path.exists() and not index.exists():
                records = [
                    runtime / "claim-synthesis.json",
                    *sorted((runtime / "documents").glob("*.json")),
                ]
            for record in records:
                if record.is_file() and json.loads(record.read_text(encoding="utf-8")).get(
                    "claim_id"
                ) != claim_id:
                    raise LocalClaimError("Existing checkpoints belong to a different claim")
            runtime.mkdir(parents=True, exist_ok=True)
            try:
                with identity_path.open("x", encoding="utf-8") as stream:
                    json.dump({"claim_id": claim_id}, stream)
                    stream.write("\n")
            except FileExistsError:
                identity = json.loads(identity_path.read_text(encoding="utf-8"))
                if identity != {"claim_id": claim_id}:
                    raise LocalClaimError(
                        f"Wiki {kb_dir.name!r} is reserved for a different claim; "
                        "use another claim ID"
                    )
        except (OSError, ValueError, AttributeError) as exc:
            raise LocalClaimError(f"Cannot verify the claim identity for {kb_dir.name!r}") from exc

    @staticmethod
    def _publish_vault(staged: Path, target: Path, backup: Path) -> None:
        root = target.parent.resolve()
        for path in (staged, target, backup):
            if path.resolve() == root or not path.resolve().is_relative_to(root):
                raise LocalClaimError("Wiki publication path escapes the vault collection")
        target.replace(backup)
        try:
            staged.replace(target)
        except BaseException:
            # Keep the backup on disk if restoration itself fails.
            try:
                backup.replace(target)
            except OSError as exc:
                raise LocalClaimError(
                    f"Wiki publication failed; the previous vault is preserved at {backup}"
                ) from exc
            raise

    @staticmethod
    def _stage_documents(kb_dir: Path, claim: PreprocessedClaim) -> None:
        document_dir = kb_dir / "raw" / "documents"
        document_dir.mkdir(parents=True, exist_ok=True)
        expected = {
            document.manifest_document.staged_filename.casefold()
            for document in claim.documents
        }
        for existing in document_dir.glob("*.md"):
            if existing.name.casefold() not in expected:
                existing.unlink()
        for document in claim.documents:
            target = document_dir / document.manifest_document.staged_filename
            shutil.copyfile(document.source_markdown, target)

    @staticmethod
    def _stage_pdf_sources(kb_dir: Path, claim: PreprocessedClaim) -> None:
        originals_dir = kb_dir / "raw" / "originals"
        maps_dir = kb_dir / "raw" / "pdf-maps"
        originals_dir.mkdir(parents=True, exist_ok=True)
        maps_dir.mkdir(parents=True, exist_ok=True)
        pdf_documents = tuple(
            document
            for document in claim.documents
            if document.manifest_document.path.suffix.casefold() == ".pdf"
        )
        expected_stems = {
            document.manifest_document.wiki_stem.casefold() for document in pdf_documents
        }
        for existing in originals_dir.glob("*.pdf"):
            if existing.stem.casefold() not in expected_stems:
                existing.unlink()
        for existing in maps_dir.glob("*.json"):
            if existing.stem.casefold() not in expected_stems:
                existing.unlink()

        for document in pdf_documents:
            pdf_map = document.record.pdf_map
            if pdf_map is None:
                raise LocalClaimError(
                    f"PDF checkpoint has no coordinate map: "
                    f"{document.manifest_document.relative_path}"
                )
            stem = document.manifest_document.wiki_stem
            shutil.copyfile(document.manifest_document.path, originals_dir / f"{stem}.pdf")
            target = maps_dir / f"{stem}.json"
            atomic_write_text(
                target,
                json.dumps(pdf_map.model_dump(mode="json"), indent=2) + "\n",
            )

    @staticmethod
    def _citation_targets(claim: PreprocessedClaim) -> dict[str, str]:
        targets: dict[str, str] = {}
        for document in claim.documents:
            stem = document.manifest_document.wiki_stem
            for block_id in document.record.source_block_ids:
                if block_id in targets:
                    raise LocalClaimError(f"Duplicate source block ID: {block_id}")
                title = _clean_inline(document.record.brief.title).replace("|", " ")
                pages = sorted({rect.page for rect in (
                    document.record.pdf_map.blocks.get(block_id, [])
                    if document.record.pdf_map else []
                )})
                page_label = ", p. " + ", ".join(map(str, pages)) if pages else ""
                targets[block_id] = f"[[sources/{stem}#^{block_id}|{title}{page_label}]]"
        return targets

    @staticmethod
    def _citation_text(citations: Sequence[str], targets: Mapping[str, str]) -> str:
        try:
            return " ".join(targets[citation] for citation in dict.fromkeys(citations))
        except KeyError as exc:
            raise LocalClaimError(f"Unknown citation while rendering: {exc.args[0]}") from exc

    @classmethod
    def _render_statements(
        cls,
        items: Sequence[CitedStatement],
        targets: Mapping[str, str],
        *,
        empty: str = "_Nothing material identified._",
    ) -> list[str]:
        if not items:
            return [empty]
        return [
            "- " + cited(item, targets)
            for item in items
        ]

    @classmethod
    def _render_document_summary(
        cls,
        document: PreprocessedDocument,
        targets: Mapping[str, str],
        party_links: Mapping[tuple[str, str], str],
        event_links: Mapping[tuple[str, str], str],
    ) -> str:
        source = document.manifest_document
        brief = document.record.brief
        metadata = {
            "type": "Summary",
            "description": _clean_inline(brief.summary[0].text)[:180],
            "claim_id": document.record.claim_id,
            "document_id": source.document_id,
            "claim_document_type": brief.document_type.value,
            "sources": [f"sources/{source.wiki_stem}.md"],
        }
        lines = [
            f"# {brief.title}",
            "",
            f"**Document:** `{source.relative_path}`  ",
            f"**Type:** {brief.document_type.value.title()}  ",
            f"**Source:** [[sources/{source.wiki_stem}|Open full source]]",
            "",
            "## Summary",
            "",
            *[cited(item, targets) + "\n" for item in brief.summary],
            "",
            "## Important facts",
            "",
            *cls._render_statements(brief.important_facts, targets),
            "",
            "## Material parties mentioned",
            "",
        ]
        if brief.parties:
            for party in brief.parties:
                label = _clean_inline(party.label)
                key = (party.kind.value, label.casefold())
                display = f"[[{party_links[key]}|{label}]]" if key in party_links else label
                lines.append(
                    f"- **{display}** — {_clean_inline(party.role)} "
                    f"{cls._citation_text(party.citations, targets)}"
                )
        else:
            lines.append("_No party was important enough to retain in this brief._")
        lines.extend(["", "## Material events", ""])
        if brief.events:
            for event in brief.events:
                label = _clean_inline(event.label)
                target = event_links.get((label.casefold(), (event.date or "").strip().casefold()))
                display = f"[[{target}|{label}]]" if target else label
                date = f" ({_clean_inline(event.date)})" if event.date else ""
                lines.append(
                    f"- **{display}**{date} — {_clean_inline(event.significance)} "
                    f"{cls._citation_text(event.citations, targets)}"
                )
        else:
            lines.append("_No event was important enough to retain in this brief._")
        lines.extend(
            [
                "",
                "## Questions raised by this document",
                "",
                *cls._render_statements(brief.open_questions, targets),
                "",
                "## Actions suggested by this document",
                "",
                *cls._render_statements(brief.next_actions, targets),
                "",
            ]
        )
        if brief.notes:
            lines.extend(["## Supporting notes", "",
                          "<details><summary>Read selected notes</summary>",
                          "", *cls._render_statements(brief.notes, targets), "", "</details>", ""])
        body = re.sub(r"(?m)^## [^\n]+\n\n_[^\n]+_\n*", "", "\n".join(lines))
        return _frontmatter(metadata) + body

    @classmethod
    def _write_document_pages(
        cls,
        kb_dir: Path,
        claim: PreprocessedClaim,
        targets: Mapping[str, str],
    ) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        sources_dir = kb_dir / "wiki" / "sources"
        summaries_dir = kb_dir / "wiki" / "summaries"
        sources_dir.mkdir(parents=True, exist_ok=True)
        summaries_dir.mkdir(parents=True, exist_ok=True)
        expected = {
            document.manifest_document.wiki_stem.casefold() for document in claim.documents
        }
        for directory in (sources_dir, summaries_dir):
            for existing in directory.glob("*.md"):
                if existing.stem.casefold() not in expected:
                    existing.unlink()
        party_candidates: dict[tuple[str, str], set[str]] = {}
        for party in claim.synthesis.parties:
            for alias in [party.canonical_label, *party.aliases]:
                party_candidates.setdefault((party.kind.value, alias.casefold()), set()).add(
                    f"concepts/claim-parties#^{party.party_id}"
                )
        party_links = {key: next(iter(values)) for key, values in party_candidates.items()
                       if len(values) == 1}
        event_candidates: dict[tuple[str, str], list[str]] = {}
        for event in claim.synthesis.timeline:
            for label in {name.casefold() for name in [event.canonical_label, *event.aliases]}:
                key = (label, (event.date or "").strip().casefold())
                event_candidates.setdefault(key, []).append(
                    f"concepts/claim-timeline#^{event.event_id}"
                )
        event_links = {
            key: values[0] for key, values in event_candidates.items() if len(values) == 1
        }

        source_paths: list[Path] = []
        summary_paths: list[Path] = []
        for document in claim.documents:
            stem = document.manifest_document.wiki_stem
            source_path = sources_dir / f"{stem}.md"
            summary_path = summaries_dir / f"{stem}.md"
            backlinks = document_backlinks(claim, document.record.source_block_ids)
            source_path.write_text(document.source_markdown.read_text(encoding="utf-8")
                                   + backlinks, encoding="utf-8")
            summary_path.write_text(
                cls._render_document_summary(
                    document, targets, party_links, event_links
                ) + backlinks,
                encoding="utf-8",
            )
            source_paths.append(source_path)
            summary_paths.append(summary_path)
        return tuple(source_paths), tuple(summary_paths)

    @classmethod
    def _render_parties(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
    ) -> Path:
        path = kb_dir / "wiki" / "concepts" / "claim-parties.md"
        lines = ["# Material Parties", ""]
        if not claim.synthesis.parties:
            lines.append("_No party has yet been promoted to the handler overview._")
        for party in claim.synthesis.parties:
            aliases = (
                f" Aliases: {', '.join(_clean_inline(alias) for alias in party.aliases)}."
                if party.aliases
                else ""
            )
            lines.append(
                f"- **{_clean_inline(party.canonical_label)}** ({party.kind.value}) — "
                f"{_clean_inline(party.role)}.{aliases} "
                f"{cls._citation_text(party.citations, targets)} ^{party.party_id}"
            )
            for article in claim.synthesis.articles:
                if article.kind == "party" and party.canonical_label.casefold() in {
                    name.casefold() for name in [article.title, *article.aliases]
                }:
                    lines.append(f"  [[articles/{article.article_id}|Read profile]]")
        path.write_text(
            _frontmatter(
                {
                    "type": "Concept",
                    "description": "Parties material to handling this claim.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines)
            + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def _render_timeline(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
    ) -> Path:
        path = kb_dir / "wiki" / "concepts" / "claim-timeline.md"
        lines = ["# Material Timeline", ""]
        if not claim.synthesis.timeline:
            lines.append("_No event has yet been promoted to the handler timeline._")
        for event in claim.synthesis.timeline:
            date = _clean_inline(event.date) if event.date else "Date not established"
            lines.append(
                f"- **{date} — {_clean_inline(event.canonical_label)}:** "
                f"{_clean_inline(event.significance)} "
                f"{cls._citation_text(event.citations, targets)} ^{event.event_id}"
            )
            for article in claim.synthesis.articles:
                if article.kind == "event" and set(article.citations).intersection(event.citations):
                    lines.append(f"  [[articles/{article.article_id}|Read event details]]")
        path.write_text(
            _frontmatter(
                {
                    "type": "Concept",
                    "description": "Material events affecting the claim.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines)
            + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def _render_issues(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
    ) -> Path:
        path = kb_dir / "wiki" / "concepts" / "claim-issues.md"
        sections = [
            ("Key issues", claim.synthesis.issues),
            ("Recovery considerations", claim.synthesis.recovery_considerations),
            ("Open questions", claim.synthesis.open_questions),
            ("Next actions", claim.synthesis.next_actions),
        ]
        lines = ["# Issues and Actions", ""]
        for title, items in sections:
            if not items:
                continue
            lines.extend(
                [
                    f"## {title}",
                    "",
                    *cls._render_statements(items, targets),
                    "",
                ]
            )
        path.write_text(
            _frontmatter(
                {
                    "type": "Concept",
                    "description": "Material issues, questions, recovery signals, and actions.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def _render_documents(kb_dir: Path, claim: PreprocessedClaim) -> Path:
        path = kb_dir / "wiki" / "concepts" / "claim-documents.md"
        lines = ["# Claim Documents", ""]
        for document_type in ClaimDocumentType:
            matching = [
                document
                for document in claim.documents
                if document.record.document_type is document_type
            ]
            if not matching:
                continue
            lines.extend([f"## {document_type.value.title()}", ""])
            for document in matching:
                source = document.manifest_document
                lines.append(
                    f"- [[summaries/{source.wiki_stem}|{document.record.brief.title}]] — "
                    f"{_clean_inline(document.record.brief.summary[0].text)}"
                )
            lines.append("")
        path.write_text(
            _frontmatter(
                {
                    "type": "Concept",
                    "description": "All claim documents grouped by broad type.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines),
            encoding="utf-8",
        )
        return path

    @classmethod
    def _render_evidence(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str],
    ) -> tuple[Path | None, Path | None]:
        if not any(document.record.evidence is not None for document in claim.documents):
            (kb_dir / "raw" / "evidence" / "graph.json").unlink(missing_ok=True)
            (kb_dir / "wiki" / "concepts" / "claim-evidence.md").unlink(missing_ok=True)
            return None, None
        graph = claim.evidence_graph
        graph_path = kb_dir / "raw" / "evidence" / "graph.json"
        atomic_write_text(graph_path, graph.model_dump_json(indent=2) + "\n")
        path = kb_dir / "wiki" / "concepts" / "claim-evidence.md"
        labels = {entity.id: entity.label for entity in graph.entities}
        lines = [
            "# Evidence Register", "",
            "Extracted statements retain their source attribution and uncertainty. "
            "They are recorded accounts, not independent findings of fact.", "",
        ]
        for document in claim.documents:
            evidence = document.record.evidence
            if evidence is None:
                continue
            stem = document.manifest_document.wiki_stem
            lines.extend([
                f"## {_clean_inline(evidence.document.title)}", "",
                f"[[sources/{stem}|Open full source]]", "",
            ])
            for assertion in evidence.assertions:
                details = [
                    f"Source basis: {assertion.basis.value}",
                    f"Source certainty: {assertion.certainty.value}",
                ]
                if assertion.polarity == "denied":
                    details.append("Denied in source")
                if assertion.attributed_to:
                    details.append(
                        f"Attributed to: {_clean_inline(labels[assertion.attributed_to])}"
                    )
                if assertion.event_date:
                    details.append(f"Event date: {_clean_inline(assertion.event_date)}")
                if assertion.recorded_date:
                    details.append(f"Recorded date: {_clean_inline(assertion.recorded_date)}")
                lines.extend([
                    f"- {_clean_inline(assertion.text)} "
                    f"{cls._citation_text(assertion.citations, targets)} ^{assertion.id}",
                    "", " · ".join(details), "",
                ])
        atomic_write_text(path, _frontmatter({
            "type": "Concept", "claim_id": claim.manifest.claim_id,
            "description": "Source-backed assertions, including statements omitted from briefs.",
        }) + "\n".join(lines))
        return path, graph_path

    @classmethod
    def _render_overview(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
    ) -> Path:
        path = kb_dir / "wiki" / "index.md"
        lines = [f"# Claim {claim.manifest.claim_id}", "", "## Handler overview", ""]
        for item in claim.synthesis.overview:
            lines.extend([cited(item, targets), ""])
        if claim.synthesis.current_position:
            lines.extend(["## Current position", ""])
            for item in claim.synthesis.current_position:
                lines.extend([cited(item, targets), ""])
        if claim.synthesis.issues:
            lines.extend(["## Main open issues", "",
                          *cls._render_statements(claim.synthesis.issues[:3], targets), ""])
        lines.extend([
            "## Explore the case", "",
            "- [[concepts/claim-timeline|Timeline]]",
            "- [[concepts/claim-parties|Parties]]",
            "- [[concepts/claim-topics|Case articles]]",
            "- [[concepts/claim-issues|Issues and actions]]",
            "- [[concepts/claim-documents|All documents]]",
            "- [[concepts/claim-changes|Recent changes]]", "",
        ])
        for article in claim.synthesis.articles:
            lines.append(f"- [[articles/{article.article_id}|{_clean_inline(article.title)}]]")
        refs = {ref for item in [*claim.synthesis.overview, *claim.synthesis.current_position]
                for ref in item.citations}
        documents = [document for document in claim.documents
                     if refs.intersection(document.record.source_block_ids)]
        if documents:
            lines.extend(["", "## Key documents", ""])
            lines.extend(f"- [[summaries/{document.record.wiki_stem}|"
                         f"{_clean_inline(document.record.brief.title)}]]"
                         for document in documents[:5])
        if any(document.record.evidence is not None for document in claim.documents):
            lines.extend(["", "<details><summary>Legacy evidence records</summary>", "",
                          "[[concepts/claim-evidence|Evidence register]]", "", "</details>"])
        atomic_write_text(path, _frontmatter({
            "type": "Index", "description": "Case overview, current position and reading paths.",
            "claim_id": claim.manifest.claim_id,
        }) + "\n".join(lines) + "\n")
        return path

    def build_local(
        self,
        manifest_path: Path | str,
        claim_id: str,
        progress: Callable[[str, int, int, str], None] | None = None,
    ) -> WikiBuildResult:
        """Validate a staged replacement, then publish with rollback on failure."""

        manifest = load_local_manifest(manifest_path, claim_id)
        kb_dir = self.local_kb_dir(manifest.claim_slug)
        if kb_dir.resolve().parent != self.wikis_root.resolve():
            raise LocalClaimError("Wiki directory escapes its vault collection")
        self._reserve_claim_identity(kb_dir, manifest.claim_id)
        runtime_dir = kb_dir / ".claim2wiki"
        preprocessor = new_local_preprocessor(runtime_dir, self.settings)

        # No wiki mutation occurs before every changed document and the whole-claim pass succeed.
        claim = preprocessor.preprocess(manifest, progress=progress)
        (runtime_dir / "build-state.json").unlink(missing_ok=True)

        staging_root = Path(tempfile.mkdtemp(prefix=".claim2wiki-build-", dir=self.wikis_root))
        staged = staging_root / "replacement"
        backup = staging_root / "previous"
        published = False
        try:
            shutil.copytree(kb_dir, staged)
            result = self._render_claim(staged, claim)
            with publication_lock(kb_dir):
                notes_dir = kb_dir / "wiki" / "notes"
                if notes_dir.is_dir():
                    shutil.copytree(notes_dir, staged / "wiki" / "notes", dirs_exist_ok=True)
                self._publish_vault(staged, kb_dir, backup)
            published = True
            return WikiBuildResult(
                kb_dir=kb_dir,
                source_paths=tuple(
                    kb_dir / path.relative_to(staged) for path in result.source_paths
                ),
                summary_paths=tuple(
                    kb_dir / path.relative_to(staged) for path in result.summary_paths
                ),
                overview_path=kb_dir / result.overview_path.relative_to(staged),
                parties_path=kb_dir / result.parties_path.relative_to(staged),
                timeline_path=kb_dir / result.timeline_path.relative_to(staged),
                issues_path=kb_dir / result.issues_path.relative_to(staged),
                documents_path=kb_dir / result.documents_path.relative_to(staged),
                evidence_path=(kb_dir / result.evidence_path.relative_to(staged)
                               if result.evidence_path else None),
                graph_path=(kb_dir / result.graph_path.relative_to(staged)
                            if result.graph_path else None),
                article_paths=tuple(kb_dir / path.relative_to(staged)
                                    for path in result.article_paths),
            )
        finally:
            if published or not backup.exists():
                resolved_staging = staging_root.resolve()
                if resolved_staging.parent == self.wikis_root.resolve():
                    try:
                        shutil.rmtree(resolved_staging)
                    except OSError:
                        _LOGGER.warning("Could not remove wiki staging directory %s", staging_root)

    def _render_claim(self, kb_dir: Path, claim: PreprocessedClaim) -> WikiBuildResult:
        (kb_dir / "wiki" / "concepts").mkdir(parents=True, exist_ok=True)
        self._stage_documents(kb_dir, claim)
        self._stage_pdf_sources(kb_dir, claim)

        targets = self._citation_targets(claim)
        source_paths, summary_paths = self._write_document_pages(kb_dir, claim, targets)
        parties_path = self._render_parties(kb_dir, claim, targets)
        timeline_path = self._render_timeline(kb_dir, claim, targets)
        issues_path = self._render_issues(kb_dir, claim, targets)
        documents_path = self._render_documents(kb_dir, claim)
        evidence_path, graph_path = self._render_evidence(kb_dir, claim, targets)
        article_paths = render_articles(kb_dir, claim, targets)
        overview_path = self._render_overview(kb_dir, claim, targets)
        write_editorial_state(kb_dir, claim)
        broken_links = find_broken_wikilinks(kb_dir / "wiki")
        if broken_links:
            raise LocalClaimError(
                "Generated wiki contains broken link(s): " + "; ".join(broken_links[:10])
            )
        return WikiBuildResult(
            kb_dir=kb_dir,
            source_paths=source_paths,
            summary_paths=summary_paths,
            overview_path=overview_path,
            parties_path=parties_path,
            timeline_path=timeline_path,
            issues_path=issues_path,
            documents_path=documents_path,
            evidence_path=evidence_path,
            graph_path=graph_path,
            article_paths=article_paths,
        )
