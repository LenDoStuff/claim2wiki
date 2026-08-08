"""Create coherent document briefs and a compact claim synthesis before OpenKB."""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Callable, Iterable, Protocol, Sequence

import pymupdf
import yaml
from pydantic import BaseModel, ConfigDict, Field

from claim2wiki.nim import NimSettings, _is_transient_nim_error, open_nim_client

PREPROCESS_SCHEMA_VERSION = 3
DEFAULT_EXTRACTION_RETRY_DELAYS = (20.0, 60.0, 120.0)
MAX_SOURCE_BLOCK_CHARS = 12_000

SUPPORTED_LOCAL_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".md",
        ".markdown",
        ".docx",
        ".pptx",
        ".xlsx",
        ".xls",
        ".html",
        ".htm",
        ".txt",
        ".csv",
    }
)

_SAFE_SLUG_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(]*[A-Z0-9])")
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)
_INHERITED_BLOCK_ID_RE = re.compile(r"[ \t]+\^[A-Za-z0-9-]+[ \t]*$", re.MULTILINE)
_CHECKPOINT_MODEL_ALIASES = (
    frozenset(
        {
            "deepseek-ai/deepseek-v4-flash",
            "deepseek-ai/deepseek-v4-flash-0731",
        }
    ),
)


class LocalClaimError(RuntimeError):
    """Raised when a local claim cannot be safely preprocessed or compiled."""


class ClaimDocumentType(StrEnum):
    EVIDENCE = "evidence"
    FINANCIAL = "financial"
    CORRESPONDENCE = "correspondence"
    ADMINISTRATIVE = "administrative"


class PartyKind(StrEnum):
    PERSON = "person"
    ORGANIZATION = "organization"


@dataclass(frozen=True)
class ManifestDocument:
    """One validated source file named by a local-claim manifest."""

    path: Path
    relative_path: str
    document_id: str
    wiki_stem: str

    @property
    def staged_filename(self) -> str:
        return f"{self.wiki_stem}.md"


@dataclass(frozen=True)
class LocalClaimManifest:
    """A stable ordered set of documents belonging to one claim."""

    path: Path
    claim_id: str
    claim_slug: str
    documents: tuple[ManifestDocument, ...]


@dataclass(frozen=True)
class SourceBlock:
    """A source paragraph with a deterministic evidence anchor."""

    block_id: str
    text: str


class CitedStatement(BaseModel):
    """A concise statement grounded in one or more source blocks."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class BriefParty(BaseModel):
    """A role-bearing party candidate retained in a document brief."""

    model_config = ConfigDict(extra="forbid")

    kind: PartyKind
    label: str = Field(min_length=1)
    role: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class BriefEvent(BaseModel):
    """A material event candidate retained in a document brief."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    date: str | None = None
    significance: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class DocumentBrief(BaseModel):
    """One coherent, selective brief produced from an entire logical document."""

    model_config = ConfigDict(extra="forbid")

    document_type: ClaimDocumentType
    title: str = Field(min_length=1)
    summary: list[CitedStatement] = Field(min_length=1)
    important_facts: list[CitedStatement] = Field(default_factory=list)
    parties: list[BriefParty] = Field(default_factory=list)
    events: list[BriefEvent] = Field(default_factory=list)
    open_questions: list[CitedStatement] = Field(default_factory=list)
    next_actions: list[CitedStatement] = Field(default_factory=list)


class PromotedPartyDraft(BaseModel):
    """A party selected as material at whole-claim level."""

    model_config = ConfigDict(extra="forbid")

    kind: PartyKind
    canonical_label: str = Field(min_length=1)
    role: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    citations: list[str] = Field(min_length=1)


class PromotedEventDraft(BaseModel):
    """An event selected as material at whole-claim level."""

    model_config = ConfigDict(extra="forbid")

    canonical_label: str = Field(min_length=1)
    date: str | None = None
    significance: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class ClaimSynthesisDraft(BaseModel):
    """Model output for the compact handler view before deterministic IDs."""

    model_config = ConfigDict(extra="forbid")

    overview: list[CitedStatement] = Field(min_length=1)
    current_position: list[CitedStatement] = Field(default_factory=list)
    parties: list[PromotedPartyDraft] = Field(default_factory=list)
    timeline: list[PromotedEventDraft] = Field(default_factory=list)
    issues: list[CitedStatement] = Field(default_factory=list)
    recovery_considerations: list[CitedStatement] = Field(default_factory=list)
    open_questions: list[CitedStatement] = Field(default_factory=list)
    next_actions: list[CitedStatement] = Field(default_factory=list)


class PromotedParty(PromotedPartyDraft):
    """A promoted party with a stable consolidated-page anchor."""

    party_id: str


class PromotedEvent(PromotedEventDraft):
    """A promoted event with a stable consolidated-page anchor."""

    event_id: str


class ClaimSynthesis(BaseModel):
    """Resolved claim-level synthesis used to render handler pages."""

    model_config = ConfigDict(extra="forbid")

    overview: list[CitedStatement]
    current_position: list[CitedStatement]
    parties: list[PromotedParty]
    timeline: list[PromotedEvent]
    issues: list[CitedStatement]
    recovery_considerations: list[CitedStatement]
    open_questions: list[CitedStatement]
    next_actions: list[CitedStatement]


class PreprocessedDocumentRecord(BaseModel):
    """Checkpointed full-document brief and source metadata."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    model: str
    claim_id: str
    document_id: str
    relative_path: str
    source_sha256: str
    wiki_stem: str
    source_block_ids: list[str]
    brief: DocumentBrief
    source_markdown_path: str

    @property
    def document_type(self) -> ClaimDocumentType:
        return self.brief.document_type


class ClaimSynthesisRecord(BaseModel):
    """Checkpoint for the inexpensive whole-claim pass over document briefs."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    model: str
    claim_id: str
    input_sha256: str
    synthesis: ClaimSynthesis


@dataclass(frozen=True)
class PreprocessedDocument:
    """A validated document checkpoint and its derived source Markdown."""

    manifest_document: ManifestDocument
    record: PreprocessedDocumentRecord
    source_markdown: Path

    @property
    def annotated_markdown(self) -> Path:
        """Compatibility alias for the previous local pipeline."""

        return self.source_markdown


@dataclass(frozen=True)
class PreprocessedClaim:
    """All coherent document briefs plus one compact whole-claim synthesis."""

    manifest: LocalClaimManifest
    documents: tuple[PreprocessedDocument, ...]
    synthesis: ClaimSynthesis


class DocumentBriefExtractor(Protocol):
    """Injectable interface for one semantic extraction per logical document."""

    model: str

    def __call__(
        self,
        *,
        claim_id: str,
        document: ManifestDocument,
        blocks: Sequence[SourceBlock],
    ) -> DocumentBrief: ...


class ClaimSynthesizer(Protocol):
    """Injectable interface for compression across all document briefs."""

    model: str

    def __call__(
        self,
        *,
        claim_id: str,
        documents: Sequence[PreprocessedDocument],
    ) -> ClaimSynthesisDraft: ...


def _slug(value: str, *, fallback: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return _SAFE_SLUG_RE.sub("-", normalized).strip("-") or fallback


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _document_identity(claim_id: str, relative_path: str) -> str:
    material = f"{claim_id}\0{relative_path.casefold()}".encode()
    return "doc-" + hashlib.sha256(material).hexdigest()[:10]


def load_local_manifest(path: Path | str, claim_id: str) -> LocalClaimManifest:
    """Load a versioned manifest and resolve only safe listed documents."""

    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise LocalClaimError(f"Claim manifest does not exist: {manifest_path}")
    clean_claim_id = claim_id.strip()
    if not clean_claim_id:
        raise LocalClaimError("--claim-id must not be empty")

    try:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise LocalClaimError(f"Cannot read claim manifest {manifest_path}") from exc
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise LocalClaimError("Claim manifest must be an object with version: 1")
    raw_documents = payload.get("documents")
    if not isinstance(raw_documents, list) or not raw_documents:
        raise LocalClaimError("Claim manifest must list at least one document")

    root = manifest_path.parent.resolve()
    documents: list[ManifestDocument] = []
    seen_paths: set[str] = set()
    seen_names: set[str] = set()
    for index, item in enumerate(raw_documents, start=1):
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise LocalClaimError(f"Manifest document {index} must contain a string path")
        raw_path = item["path"].strip()
        if not raw_path:
            raise LocalClaimError(f"Manifest document {index} has an empty path")
        candidate = (root / raw_path).resolve()
        if not candidate.is_relative_to(root):
            raise LocalClaimError(f"Manifest document escapes its directory: {raw_path!r}")
        if not candidate.is_file():
            raise LocalClaimError(f"Manifest document does not exist: {raw_path!r}")
        if candidate.suffix.casefold() not in SUPPORTED_LOCAL_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_LOCAL_EXTENSIONS))
            raise LocalClaimError(
                f"Unsupported manifest document {raw_path!r}; supported: {supported}"
            )
        relative_path = candidate.relative_to(root).as_posix()
        path_key = relative_path.casefold()
        if path_key in seen_paths:
            raise LocalClaimError(f"Manifest lists the same document twice: {relative_path!r}")
        seen_paths.add(path_key)

        document_id = _document_identity(clean_claim_id, relative_path)
        wiki_stem = f"{_slug(candidate.stem, fallback='document')}--{document_id}"
        if wiki_stem.casefold() in seen_names:
            raise LocalClaimError(f"Manifest produces a duplicate wiki name: {wiki_stem}")
        seen_names.add(wiki_stem.casefold())
        documents.append(
            ManifestDocument(candidate, relative_path, document_id, wiki_stem)
        )

    return LocalClaimManifest(
        manifest_path,
        clean_claim_id,
        _slug(clean_claim_id, fallback="claim"),
        tuple(documents),
    )


def _pdf_to_markdown(path: Path) -> str:
    pages: list[str] = []
    page_character_counts: list[int] = []
    try:
        with pymupdf.open(str(path)) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                pages.append(
                    f"## Page {page_number}\n\n{text}" if text else f"## Page {page_number}"
                )
                page_character_counts.append(len(re.sub(r"\s+", "", text)))
    except Exception as exc:
        raise LocalClaimError(f"Cannot extract PDF text from {path.name}") from exc

    total = sum(page_character_counts)
    sparse_pages = sum(count < 40 for count in page_character_counts)
    sparse_ratio = sparse_pages / len(page_character_counts) if page_character_counts else 1.0
    if total < 100 or sparse_ratio > 0.8:
        raise LocalClaimError(
            f"PDF {path.name!r} has insufficient extractable text and requires OCR "
            f"({total} non-whitespace characters; {sparse_ratio:.0%} sparse pages)"
        )
    return "\n\n".join(pages)


def convert_local_document(path: Path) -> str:
    """Convert a document and remove technical Markdown frontmatter from analysis."""

    suffix = path.suffix.casefold()
    try:
        if suffix == ".pdf":
            markdown = _pdf_to_markdown(path)
        elif suffix in {".md", ".markdown", ".txt", ".csv"}:
            markdown = path.read_text(encoding="utf-8")
        else:
            from markitdown import MarkItDown

            markdown = MarkItDown().convert(str(path), keep_data_uris=False).text_content
    except LocalClaimError:
        raise
    except Exception as exc:
        raise LocalClaimError(f"Cannot convert local document {path.name!r}") from exc
    markdown = markdown.replace("\r\n", "\n").replace("\r", "\n").strip()
    markdown = _FRONTMATTER_RE.sub("", markdown, count=1).strip()
    source_heading = re.search(r"(?m)^## Source text\s*$", markdown)
    if source_heading is not None:
        markdown = markdown[source_heading.end() :].strip()
    markdown = _INHERITED_BLOCK_ID_RE.sub("", markdown).strip()
    if not re.search(r"\S", markdown):
        raise LocalClaimError(f"Document {path.name!r} contains no extractable text")
    return markdown


def _split_long_text(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = [part.strip() for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]
    if len(sentences) <= 1:
        return [text[start : start + limit] for start in range(0, len(text), limit)]
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in sentences:
        addition = len(sentence) + (1 if current else 0)
        if current and size + addition > limit:
            parts.append(" ".join(current))
            current, size = [], 0
        if len(sentence) > limit:
            if current:
                parts.append(" ".join(current))
                current, size = [], 0
            parts.extend(
                sentence[start : start + limit] for start in range(0, len(sentence), limit)
            )
            continue
        current.append(sentence)
        size += addition
    if current:
        parts.append(" ".join(current))
    return parts


def create_source_blocks(markdown: str, wiki_stem: str) -> tuple[SourceBlock, ...]:
    """Create citation blocks without making them independent semantic extractions."""

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", markdown) if part.strip()]
    bounded = [
        piece
        for paragraph in paragraphs
        for piece in _split_long_text(paragraph, MAX_SOURCE_BLOCK_CHARS)
    ]
    if not bounded:
        raise LocalClaimError("Converted document did not contain any source blocks")
    return tuple(
        SourceBlock(f"src-{wiki_stem}-s{index:03d}", text)
        for index, text in enumerate(bounded, start=1)
    )


def _all_citation_lists(value: BaseModel) -> Iterable[list[str]]:
    if isinstance(value, (CitedStatement, BriefParty, BriefEvent)):
        yield value.citations
    elif isinstance(value, (PromotedPartyDraft, PromotedEventDraft)):
        yield value.citations
    for field_value in value.__dict__.values():
        if isinstance(field_value, BaseModel):
            yield from _all_citation_lists(field_value)
        elif isinstance(field_value, list):
            for item in field_value:
                if isinstance(item, BaseModel):
                    yield from _all_citation_lists(item)


def _remap_citations(value: BaseModel, mapping: dict[str, str], context: str) -> None:
    for citations in _all_citation_lists(value):
        remapped: list[str] = []
        for citation in citations:
            reference = citation.strip().strip("`").strip()
            if reference.startswith("[") and reference.endswith("]"):
                reference = reference[1:-1].strip()
            target = mapping.get(reference)
            if target is None:
                raise LocalClaimError(
                    f"{context} returned unknown evidence reference {citation!r}"
                )
            if target not in remapped:
                remapped.append(target)
        citations[:] = remapped


def _checkpoint_models_compatible(recorded: str, current: str) -> bool:
    if recorded == current:
        return True
    return any(
        {recorded, current}.issubset(alias_group)
        for alias_group in _CHECKPOINT_MODEL_ALIASES
    )


class _NimStructuredCall:
    def __init__(
        self,
        settings: NimSettings,
        *,
        retry_delays: Sequence[float] = DEFAULT_EXTRACTION_RETRY_DELAYS,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.model = settings.model
        self.retry_delays = tuple(retry_delays)
        if any(delay < 0 for delay in self.retry_delays):
            raise ValueError("retry delays must be non-negative")
        self.sleeper = sleeper
        self._responses_supported: bool | None = None

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        return getattr(exc, "status_code", None) == 404 or type(exc).__name__ == "NotFoundError"

    def _request(self, *, system: str, user: str, output_type: type[BaseModel]):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        with open_nim_client(self.settings) as client:
            if self._responses_supported is not False:
                try:
                    response = client.responses.parse(
                        model=self.model,
                        input=messages,
                        text_format=output_type,
                        extra_body={"chat_template_kwargs": {"thinking": False}},
                    )
                    self._responses_supported = True
                    if response.output_parsed is None:
                        raise LocalClaimError("NIM returned no structured output")
                    return response.output_parsed
                except Exception as exc:
                    if not self._is_not_found(exc):
                        raise
                    self._responses_supported = False

            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": output_type.__name__,
                        "strict": True,
                        "schema": output_type.model_json_schema(),
                    },
                },
                extra_body={"chat_template_kwargs": {"thinking": False}},
            )
        content = response.choices[0].message.content
        if not content:
            raise LocalClaimError("NIM returned empty Chat Completions JSON")
        return output_type.model_validate_json(content)

    def _parse(self, *, system: str, user: str, output_type: type[BaseModel], label: str):
        attempts = len(self.retry_delays) + 1
        for attempt in range(attempts):
            try:
                return self._request(system=system, user=user, output_type=output_type)
            except LocalClaimError:
                raise
            except Exception as exc:
                if not _is_transient_nim_error(exc) or attempt == len(self.retry_delays):
                    raise LocalClaimError(
                        f"NIM preprocessing failed for {label}: {type(exc).__name__}"
                    ) from exc
                self.sleeper(self.retry_delays[attempt])
        raise AssertionError("unreachable NIM retry state")


class NimDocumentBriefExtractor(_NimStructuredCall):
    """Read the full logical document in one model request."""

    def __call__(
        self,
        *,
        claim_id: str,
        document: ManifestDocument,
        blocks: Sequence[SourceBlock],
    ) -> DocumentBrief:
        reference_map = {
            f"B{index:04d}": block.block_id for index, block in enumerate(blocks, start=1)
        }
        document_text = "\n\n".join(
            f"[{reference}]\n{block.text}"
            for reference, block in zip(reference_map, blocks)
        )
        system = (
            "Create one coherent claims-handler brief from the ENTIRE logical document. "
            "This is selective summarization, not named-entity extraction. Retain only facts "
            "that may affect claim understanding, liability, coverage, exposure, recovery, "
            "deadlines, contradictions, or next actions. Include a party only when its role "
            "matters. Include an event only when it changes the claim state or chronology. "
            "Do not enumerate every provider, treatment, place, mention, or repeated detail. "
            "Do not use a document-type-specific template. Preserve attribution, uncertainty, "
            "and conflicting accounts. Do not infer legal, medical, coverage, causation, or "
            "subrogation conclusions. Use exactly one broad document_type: evidence, financial, "
            "correspondence, or administrative. Every output item must cite one or more exact "
            "short block references printed in square brackets. A compact brief is preferred; "
            "there is no fixed item quota when additional facts are genuinely material."
        )
        user = (
            f"Claim: {claim_id}\nDocument: {document.relative_path}\n\n"
            "Read the complete document and return its structured brief:\n\n"
            + document_text
        )
        brief = self._parse(
            system=system,
            user=user,
            output_type=DocumentBrief,
            label=document.relative_path,
        )
        assert isinstance(brief, DocumentBrief)
        _remap_citations(brief, reference_map, f"Document brief for {document.relative_path}")
        return brief


def _claim_evidence_map(
    documents: Sequence[PreprocessedDocument],
) -> tuple[dict[str, str], dict[str, str]]:
    short_to_block: dict[str, str] = {}
    block_to_short: dict[str, str] = {}
    for doc_index, document in enumerate(documents, start=1):
        for block_index, block_id in enumerate(document.record.source_block_ids, start=1):
            short = f"D{doc_index:03d}-B{block_index:04d}"
            short_to_block[short] = block_id
            block_to_short[block_id] = short
    return short_to_block, block_to_short


class NimClaimSynthesizer(_NimStructuredCall):
    """Compress all document briefs into a small handler-facing claim view."""

    def __call__(
        self,
        *,
        claim_id: str,
        documents: Sequence[PreprocessedDocument],
    ) -> ClaimSynthesisDraft:
        short_to_block, block_to_short = _claim_evidence_map(documents)
        payload: list[dict[str, object]] = []
        for index, document in enumerate(documents, start=1):
            brief = document.record.brief.model_dump(mode="json")
            for citations in _citation_lists_in_data(brief):
                citations[:] = [block_to_short[citation] for citation in citations]
            payload.append(
                {
                    "document_ref": f"D{index:03d}",
                    "document_id": document.manifest_document.document_id,
                    "path": document.manifest_document.relative_path,
                    "brief": brief,
                }
            )
        system = (
            "Create a compact whole-claim view for a claims handler from document briefs. "
            "Promote only parties and events that materially help a handler understand or act "
            "on the claim. Consolidate items that the briefs clearly describe as the same, but "
            "do not guess at uncertain identity. Importance is based on consequence, not mention "
            "frequency. Preserve disagreements and attribution. Recovery considerations must be "
            "documented indicators or questions, never an unsupported subrogation conclusion. "
            "Do not create a comprehensive entity inventory. Every item must reuse the exact "
            "D###-B#### evidence references present in the briefs. Keep the result concise even "
            "when the claim contains many documents."
        )
        draft = self._parse(
            system=system,
            user=(
                f"Claim: {claim_id}\n\nSynthesize these ordered document briefs:\n"
                + json.dumps(payload, ensure_ascii=False)
            ),
            output_type=ClaimSynthesisDraft,
            label=f"claim synthesis {claim_id}",
        )
        assert isinstance(draft, ClaimSynthesisDraft)
        _remap_citations(draft, short_to_block, f"Claim synthesis for {claim_id}")
        return draft


def _citation_lists_in_data(value: object) -> Iterable[list[str]]:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "citations" and isinstance(child, list):
                yield child
            else:
                yield from _citation_lists_in_data(child)
    elif isinstance(value, list):
        for child in value:
            yield from _citation_lists_in_data(child)


def _normalize_label(label: str) -> str:
    normalized = unicodedata.normalize("NFKC", label).casefold().strip()
    return _WHITESPACE_RE.sub(" ", normalized).strip(" \t\r\n.,;:!?")


def _promoted_id(claim_id: str, prefix: str, label: str) -> str:
    key = _normalize_label(label)
    if not key:
        raise LocalClaimError("Claim synthesis returned an empty promoted label")
    material = f"{claim_id}\0{prefix}\0{key}".encode()
    return f"{prefix}-{hashlib.sha256(material).hexdigest()[:10]}"


def resolve_claim_synthesis(
    claim_id: str,
    draft: ClaimSynthesisDraft,
    valid_block_ids: set[str],
) -> ClaimSynthesis:
    """Validate citations, merge exact labels, and ID only promoted objects."""

    for citations in _all_citation_lists(draft):
        unknown = sorted(set(citations) - valid_block_ids)
        if unknown:
            raise LocalClaimError(
                "Claim synthesis references unknown source blocks: " + ", ".join(unknown)
            )

    parties: dict[tuple[PartyKind, str], PromotedParty] = {}
    id_keys: dict[str, tuple[str, str]] = {}
    for candidate in draft.parties:
        key = _normalize_label(candidate.canonical_label)
        prefix = "per" if candidate.kind is PartyKind.PERSON else "org"
        party_id = _promoted_id(claim_id, prefix, key)
        collision_key = (candidate.kind.value, key)
        if id_keys.setdefault(party_id, collision_key) != collision_key:
            raise LocalClaimError(f"Promoted party ID collision: {party_id}")
        map_key = (candidate.kind, key)
        existing = parties.get(map_key)
        if existing is None:
            data = candidate.model_dump()
            data.update(
                {
                    "canonical_label": candidate.canonical_label.strip(),
                    "aliases": sorted(set(candidate.aliases), key=str.casefold),
                    "citations": list(dict.fromkeys(candidate.citations)),
                    "party_id": party_id,
                }
            )
            parties[map_key] = PromotedParty.model_validate(data)
        else:
            parties[map_key] = existing.model_copy(
                update={
                    "aliases": sorted(
                        set(existing.aliases) | set(candidate.aliases), key=str.casefold
                    ),
                    "citations": list(dict.fromkeys([*existing.citations, *candidate.citations])),
                }
            )

    events: dict[str, PromotedEvent] = {}
    for candidate in draft.timeline:
        key = _normalize_label(candidate.canonical_label)
        event_id = _promoted_id(claim_id, "evt", key)
        collision_key = ("event", key)
        if id_keys.setdefault(event_id, collision_key) != collision_key:
            raise LocalClaimError(f"Promoted event ID collision: {event_id}")
        existing = events.get(key)
        if existing is None:
            data = candidate.model_dump()
            data.update(
                {
                    "canonical_label": candidate.canonical_label.strip(),
                    "citations": list(dict.fromkeys(candidate.citations)),
                    "event_id": event_id,
                }
            )
            events[key] = PromotedEvent.model_validate(data)
        else:
            events[key] = existing.model_copy(
                update={
                    "citations": list(dict.fromkeys([*existing.citations, *candidate.citations]))
                }
            )

    return ClaimSynthesis(
        overview=draft.overview,
        current_position=draft.current_position,
        parties=list(parties.values()),
        timeline=list(events.values()),
        issues=draft.issues,
        recovery_considerations=draft.recovery_considerations,
        open_questions=draft.open_questions,
        next_actions=draft.next_actions,
    )


def render_source_markdown(
    *,
    manifest: LocalClaimManifest,
    document: ManifestDocument,
    source_hash: str,
    document_type: ClaimDocumentType,
    blocks: Sequence[SourceBlock],
) -> str:
    """Render an immutable-evidence derivative without entity annotations."""

    metadata = {
        "type": "Source",
        "claim_id": manifest.claim_id,
        "document_id": document.document_id,
        "source_relative_path": document.relative_path,
        "source_sha256": source_hash,
        "claim_document_type": document_type.value,
        "preprocess_schema_version": PREPROCESS_SCHEMA_VERSION,
    }
    frontmatter = yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False).strip()
    body = "\n\n".join(f"{block.text}\n^{block.block_id}" for block in blocks)
    return (
        f"---\n{frontmatter}\n---\n\n"
        f"# Claim Document `{document.relative_path}`\n\n"
        "Derived text with stable evidence anchors; the original file remains unchanged.\n\n"
        f"## Source text\n\n{body}\n"
    )


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


class LocalClaimPreprocessor:
    """Checkpoint full-document briefs, then synthesize the complete claim."""

    def __init__(
        self,
        runtime_dir: Path,
        document_extractor: DocumentBriefExtractor,
        claim_synthesizer: ClaimSynthesizer,
    ) -> None:
        self.runtime_dir = runtime_dir
        self.document_extractor = document_extractor
        self.claim_synthesizer = claim_synthesizer

    def _checkpoint_paths(self, document: ManifestDocument) -> tuple[Path, Path]:
        root = self.runtime_dir / "documents"
        return root / f"{document.document_id}.json", root / f"{document.document_id}.md"

    def _load_document_checkpoint(
        self,
        manifest: LocalClaimManifest,
        document: ManifestDocument,
        source_hash: str,
    ) -> PreprocessedDocument | None:
        record_path, source_path = self._checkpoint_paths(document)
        if not record_path.is_file() or not source_path.is_file():
            return None
        try:
            record = PreprocessedDocumentRecord.model_validate_json(
                record_path.read_text(encoding="utf-8")
            )
        except Exception:
            return None
        if (
            record.schema_version != PREPROCESS_SCHEMA_VERSION
            or not _checkpoint_models_compatible(
                record.model, self.document_extractor.model
            )
            or record.claim_id != manifest.claim_id
            or record.document_id != document.document_id
            or record.relative_path != document.relative_path
            or record.source_sha256 != source_hash
            or record.wiki_stem != document.wiki_stem
        ):
            return None
        return PreprocessedDocument(document, record, source_path)

    def _preprocess_document(
        self, manifest: LocalClaimManifest, document: ManifestDocument
    ) -> PreprocessedDocument:
        source_hash = _sha256_file(document.path)
        checkpoint = self._load_document_checkpoint(manifest, document, source_hash)
        if checkpoint is not None:
            return checkpoint

        converted = convert_local_document(document.path)
        blocks = create_source_blocks(converted, document.wiki_stem)
        brief = self.document_extractor(
            claim_id=manifest.claim_id,
            document=document,
            blocks=blocks,
        )
        valid_blocks = {block.block_id for block in blocks}
        for citations in _all_citation_lists(brief):
            unknown = sorted(set(citations) - valid_blocks)
            if unknown:
                raise LocalClaimError(
                    f"Document brief for {document.relative_path} references unknown blocks: "
                    + ", ".join(unknown)
                )

        record_path, source_path = self._checkpoint_paths(document)
        source_markdown = render_source_markdown(
            manifest=manifest,
            document=document,
            source_hash=source_hash,
            document_type=brief.document_type,
            blocks=blocks,
        )
        _atomic_write_text(source_path, source_markdown)
        record = PreprocessedDocumentRecord(
            schema_version=PREPROCESS_SCHEMA_VERSION,
            model=self.document_extractor.model,
            claim_id=manifest.claim_id,
            document_id=document.document_id,
            relative_path=document.relative_path,
            source_sha256=source_hash,
            wiki_stem=document.wiki_stem,
            source_block_ids=[block.block_id for block in blocks],
            brief=brief,
            source_markdown_path=source_path.name,
        )
        _atomic_write_text(record_path, record.model_dump_json(indent=2) + "\n")
        return PreprocessedDocument(document, record, source_path)

    @staticmethod
    def _synthesis_input_hash(documents: Sequence[PreprocessedDocument]) -> str:
        payload = [
            {
                "document_id": document.record.document_id,
                "source_sha256": document.record.source_sha256,
                "brief": document.record.brief.model_dump(mode="json"),
            }
            for document in documents
        ]
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _synthesize(
        self,
        manifest: LocalClaimManifest,
        documents: Sequence[PreprocessedDocument],
    ) -> ClaimSynthesis:
        path = self.runtime_dir / "claim-synthesis.json"
        input_hash = self._synthesis_input_hash(documents)
        if path.is_file():
            try:
                checkpoint = ClaimSynthesisRecord.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
            except Exception:
                checkpoint = None
            if (
                checkpoint is not None
                and checkpoint.schema_version == PREPROCESS_SCHEMA_VERSION
                and checkpoint.model == self.claim_synthesizer.model
                and checkpoint.claim_id == manifest.claim_id
                and checkpoint.input_sha256 == input_hash
            ):
                return checkpoint.synthesis

        draft = self.claim_synthesizer(
            claim_id=manifest.claim_id,
            documents=documents,
        )
        valid_blocks = {
            block_id for document in documents for block_id in document.record.source_block_ids
        }
        synthesis = resolve_claim_synthesis(manifest.claim_id, draft, valid_blocks)
        checkpoint = ClaimSynthesisRecord(
            schema_version=PREPROCESS_SCHEMA_VERSION,
            model=self.claim_synthesizer.model,
            claim_id=manifest.claim_id,
            input_sha256=input_hash,
            synthesis=synthesis,
        )
        _atomic_write_text(path, checkpoint.model_dump_json(indent=2) + "\n")
        return synthesis

    def preprocess(self, manifest: LocalClaimManifest) -> PreprocessedClaim:
        """Finish all document briefs and claim synthesis before mutating the wiki."""

        documents = tuple(
            self._preprocess_document(manifest, document) for document in manifest.documents
        )
        return PreprocessedClaim(manifest, documents, self._synthesize(manifest, documents))


def new_local_preprocessor(
    runtime_dir: Path,
    settings: NimSettings,
) -> LocalClaimPreprocessor:
    """Construct the document-first production preprocessor."""

    return LocalClaimPreprocessor(
        runtime_dir,
        NimDocumentBriefExtractor(settings),
        NimClaimSynthesizer(settings),
    )
