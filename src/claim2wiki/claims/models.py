"""Typed claim, evidence, and preprocessing models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from claim2wiki.claims.evidence_models import DocumentEvidence, EvidenceGraph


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
    origin: Literal["documented", "synthesis", "question"] = "documented"
    attribution: str | None = None


class TopicCandidate(CitedStatement):
    title: str = Field(min_length=1)


class ArticleTableRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cells: list[str] = Field(min_length=1)
    citations: list[str] = Field(min_length=1)


class ArticleSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1)
    paragraphs: list[CitedStatement] = Field(default_factory=list)
    highlights: list[CitedStatement] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    rows: list[ArticleTableRow] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_table(self) -> Self:
        if bool(self.columns) != bool(self.rows) or any(
            len(row.cells) != len(self.columns) for row in self.rows
        ):
            raise ValueError("A comparison table needs headings and equally sized cited rows")
        if not (self.paragraphs or self.highlights or self.rows):
            raise ValueError("Omit empty article sections")
        return self


class ArticlePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")
    kind: Literal["topic", "party", "event", "asset", "location"] = "topic"
    title: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)
    citations: list[str] = Field(min_length=1)
    search_queries: list[str] = Field(default_factory=list, max_length=6)
    related_keys: list[str] = Field(default_factory=list)


class CaseArticleDraft(ArticlePlan):
    sections: list[ArticleSection] = Field(min_length=1)


class CaseArticle(CaseArticleDraft):
    article_id: str = Field(pattern=r"^article-[0-9a-f]{10}$")
    related_article_ids: list[str] = Field(default_factory=list)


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
    notes: list[CitedStatement] = Field(default_factory=list)
    topic_candidates: list[TopicCandidate] = Field(default_factory=list)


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
    aliases: list[str] = Field(default_factory=list)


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
    articles: list[CaseArticleDraft] = Field(default_factory=list)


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
    articles: list[CaseArticle] = Field(default_factory=list)


class PreprocessedDocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    model: str
    editorial_fingerprint: str = ""
    claim_id: str
    document_id: str
    relative_path: str
    source_sha256: str
    manifest_metadata_sha256: str = ""
    wiki_stem: str
    source_block_ids: list[str]
    pdf_map: PdfSourceMap | None = None
    evidence: DocumentEvidence | None = None
    source_blocks: list[SourceBlock] = Field(default_factory=list)
    brief: DocumentBrief

    @property
    def document_type(self) -> ClaimDocumentType:
        return self.brief.document_type


class ClaimSynthesisRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int
    model: str
    editorial_fingerprint: str = ""
    claim_id: str
    input_sha256: str
    synthesis: ClaimSynthesis


class EditorialState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    claim_id: str
    synthesis: ClaimSynthesis
    documents: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_links(self) -> Self:
        articles = self.synthesis.articles
        ids = {article.article_id for article in articles}
        if len(ids) != len(articles) or any(
            set(article.related_article_ids) - ids for article in articles
        ):
            raise ValueError("Saved articles have duplicate or unresolved identities")
        return self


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

    @property
    def evidence_graph(self) -> EvidenceGraph:
        evidence = [document.record.evidence for document in self.documents
                    if document.record.evidence is not None]
        return EvidenceGraph(
            claim_id=self.manifest.claim_id,
            documents=[item.document for item in evidence],
            blocks=[block for item in evidence for block in item.blocks],
            entities=[entity for item in evidence for entity in item.entities],
            assertions=[assertion for item in evidence for assertion in item.assertions],
        )
