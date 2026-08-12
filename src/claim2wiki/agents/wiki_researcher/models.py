"""Typed contracts for source-grounded wiki research."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChatMessage(_StrictModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ResearchLimits(_StrictModel):
    initial_queries: int = Field(default=4, ge=1, le=8)
    follow_up_queries: int = Field(default=2, ge=0, le=4)
    results_per_query: int = Field(default=8, ge=1, le=20)
    evidence_limit: int = Field(default=24, ge=1, le=60)
    history_messages: int = Field(default=6, ge=0, le=20)


class ResearchQuery(_StrictModel):
    objective: str = Field(min_length=1)
    query: str = Field(min_length=1)


class ResearchPlan(_StrictModel):
    objectives: list[str] = Field(min_length=1)
    queries: list[ResearchQuery] = Field(min_length=1)


class EvidenceItem(_StrictModel):
    source_ref: str = Field(min_length=1)
    page_target: str = Field(min_length=1)
    block_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_title: str = Field(min_length=1)
    document_id: str | None = None
    document_type: str | None = None
    pdf_pages: list[int] = Field(default_factory=list)
    browse_url: str = Field(min_length=1)
    reached_from: list[str] = Field(default_factory=list)
    score: float = Field(ge=0)


class ResearchFinding(_StrictModel):
    insight: str = Field(min_length=1)
    source_refs: list[str] = Field(min_length=1)
    uncertainty: str | None = None


class GapReview(_StrictModel):
    complete: bool
    gaps: list[str] = Field(default_factory=list)
    follow_up_queries: list[ResearchQuery] = Field(default_factory=list)


class ResearchStep(_StrictModel):
    stage: Literal[
        "plan",
        "search",
        "navigation",
        "source",
        "extract",
        "gap_review",
        "write",
    ]
    message: str = Field(min_length=1)
    query: str | None = None
    page_target: str | None = None
    source_ref: str | None = None


class CitedParagraph(_StrictModel):
    text: str = Field(min_length=1)
    source_refs: list[str] = Field(min_length=1)


class AnswerDraft(_StrictModel):
    paragraphs: list[CitedParagraph] = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


class ReportSection(_StrictModel):
    heading: str = Field(min_length=1)
    paragraphs: list[CitedParagraph] = Field(min_length=1)


class ReportDraft(_StrictModel):
    title: str = Field(min_length=1)
    executive_summary: list[CitedParagraph] = Field(min_length=1)
    sections: list[ReportSection] = Field(min_length=1)
    conflicts_and_uncertainties: list[CitedParagraph] = Field(default_factory=list)
    gaps_and_limitations: list[str] = Field(default_factory=list)


class ResearchAnswer(_StrictModel):
    question: str
    answer: str
    source_refs: list[str]
    findings: list[ResearchFinding]
    evidence: list[EvidenceItem]
    steps: list[ResearchStep]


class ResearchReport(_StrictModel):
    question: str
    title: str
    markdown: str
    source_refs: list[str]
    findings: list[ResearchFinding]
    evidence: list[EvidenceItem]
    steps: list[ResearchStep]
