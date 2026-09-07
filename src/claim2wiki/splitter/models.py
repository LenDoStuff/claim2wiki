"""Typed configuration and results for combined claim-file splitting."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from claim2wiki.storage import atomic_write_text

SPLITTER_SCHEMA_VERSION = 1
ProgressCallback = Callable[[str, int, int, str], None]
DEFAULT_CATEGORIES = (
    ("repair_invoices", "Repair invoices, body shop bills, parts, labor, and amount due pages."),
    ("appraisals", "Appraisals, valuation reports, and damage estimates."),
    ("communications", "Emails, letters, claim notes, and general communications."),
    ("police_reports", "Police, incident, crash, and officer reports."),
    ("photos", "Photos, photo logs, and image-only damage sections."),
    ("payments", "Payment notices, checks, remittances, and settlement payments."),
    ("medical", "Medical records, treatment notes, and provider documents."),
    ("legal_correspondence", "Attorney letters, legal demands, and litigation correspondence."),
    ("other", "Fallback category for pages that do not match configured categories."),
)


class SplitterError(RuntimeError):
    """Raised when an uploaded claim file cannot be safely split."""


class CategoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = ""

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
            raise ValueError(
                "category names must use lowercase letters, numbers, and underscores"
            )
        return value


class SplitConfig(BaseModel):
    """Small, typed set of splitter knobs retained from the standalone implementation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    categories: tuple[CategoryConfig, ...] = Field(
        default_factory=lambda: tuple(
            CategoryConfig(name=name, description=description)
            for name, description in DEFAULT_CATEGORIES
        )
    )
    default_category: str = "other"
    batch_size: int = Field(default=5, ge=1)
    recent_page_decision_limit: int = Field(default=5, ge=0)
    completed_document_limit: int = Field(default=3, ge=0)
    high_confidence_batch_boundary: float = Field(default=0.75, ge=0, le=1)
    other_type_boundary_confidence: float = Field(default=0.75, ge=0, le=1)
    type_change_boundary_confidence: float = Field(default=0.5, ge=0, le=1)
    render_dpi: int = Field(default=160, ge=72)
    jpeg_quality: int = Field(default=85, ge=1, le=100)
    image_detail: str = "high"
    temperature: float = 0.0

    @model_validator(mode="after")
    def validate_categories(self) -> "SplitConfig":
        names = [category.name for category in self.categories]
        if not names or len(names) != len(set(names)):
            raise ValueError("split categories must be non-empty and unique")
        if self.default_category not in names:
            raise ValueError("default_category must match a configured category")
        return self

    @property
    def category_names(self) -> tuple[str, ...]:
        return tuple(category.name for category in self.categories)

    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


class PageDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    category: str
    starts_new_document: bool
    title: str = ""
    confidence: float = Field(default=0, ge=0, le=1)
    reason: str = ""


class SplitDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: int = Field(ge=1)
    title: str = Field(min_length=1)
    category: str
    start_page: int = Field(ge=1)
    end_page: int = Field(ge=1)
    page_count: int = Field(ge=1)
    confidence: float = Field(ge=0, le=1)


class SplitResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SPLITTER_SCHEMA_VERSION
    source_pdf: Path
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(ge=1)
    model: str
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_path: Path
    documents: list[SplitDocument] = Field(min_length=1)


class ReviewedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_page: int = Field(ge=1)
    title: str = Field(min_length=1)
    category: str

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("reviewed document titles must not be empty")
        return cleaned


class MaterializedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: int
    title: str
    category: str
    start_page: int
    end_page: int
    page_count: int
    path: Path
    original_path: Path
    ocr_applied: bool = False


class ReviewedSplitResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_pdf: Path
    source_sha256: str
    output_dir: Path
    manifest_path: Path
    documents: list[MaterializedDocument]


class _PageDecisionOutputBase(BaseModel):
    page: int = Field(description="The one-based source PDF page number.")
    starts_new_document: bool
    title: str
    confidence: float = Field(ge=0, le=1)
    reason: str


def make_batch_output_model(config: SplitConfig) -> type[BaseModel]:
    document_type = Enum(
        "DocumentType",
        {category.name: category.name for category in config.categories},
        type=str,
    )
    page_output = create_model(
        "PageDecisionOutput",
        __base__=_PageDecisionOutputBase,
        document_type=(document_type, ...),
    )
    return create_model(
        "BatchClassificationOutput",
        pages=(list[page_output], Field(default_factory=list)),
    )


def normalize_category(value: str | None, config: SplitConfig) -> str:
    if not value:
        return config.default_category
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    return normalized if normalized in config.category_names else config.default_category


def model_dump_json_file(value: BaseModel, path: Path) -> None:
    atomic_write_text(path, value.model_dump_json(indent=2) + "\n")
