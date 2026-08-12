"""Typed claim, evidence, and preprocessing models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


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
    title: str | None = None
    split_category: str | None = None
    source_page_start: int | None = None
    source_page_end: int | None = None
    combined_source_sha256: str | None = None
    ocr_applied: bool = False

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


class PdfRectangle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1)
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)


class PdfSourceMap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(ge=1)
    blocks: dict[str, list[PdfRectangle]]


@dataclass(frozen=True)
class SourceBlock:
    block_id: str
    text: str
    pdf_rects: tuple[PdfRectangle, ...] = ()


class CitedStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class BriefParty(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: PartyKind
    label: str = Field(min_length=1)
    role: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class BriefEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    date: str | None = None
    significance: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class DocumentBrief(BaseModel):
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
    model_config = ConfigDict(extra="forbid")

    kind: PartyKind
    canonical_label: str = Field(min_length=1)
    role: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    citations: list[str] = Field(min_length=1)


class PromotedEventDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_label: str = Field(min_length=1)
    date: str | None = None
    significance: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class ClaimSynthesisDraft(BaseModel):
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
    party_id: str


class PromotedEvent(PromotedEventDraft):
    event_id: str


class ClaimSynthesis(BaseModel):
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
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    model: str
    claim_id: str
    document_id: str
    relative_path: str
    source_sha256: str
    manifest_metadata_sha256: str = ""
    wiki_stem: str
    source_block_ids: list[str]
    pdf_map: PdfSourceMap | None = None
    brief: DocumentBrief

    @property
    def document_type(self) -> ClaimDocumentType:
        return self.brief.document_type


class ClaimSynthesisRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    model: str
    claim_id: str
    input_sha256: str
    synthesis: ClaimSynthesis


@dataclass(frozen=True)
class PreprocessedDocument:
    manifest_document: ManifestDocument
    record: PreprocessedDocumentRecord
    source_markdown: Path


@dataclass(frozen=True)
class PreprocessedClaim:
    manifest: LocalClaimManifest
    documents: tuple[PreprocessedDocument, ...]
    synthesis: ClaimSynthesis
