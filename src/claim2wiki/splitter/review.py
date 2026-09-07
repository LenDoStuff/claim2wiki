"""Human review validation and materialization of detected claim documents."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from claim2wiki.ai.documents import create_searchable_pdf
from claim2wiki.ai.settings import AIServiceError
from claim2wiki.claims.manifests import slug
from claim2wiki.splitter.models import (
    MaterializedDocument,
    ProgressCallback,
    ReviewedDocument,
    ReviewedSplitResult,
    SplitConfig,
    SplitResult,
    SplitterError,
    model_dump_json_file,
)
from claim2wiki.splitter.pdf import (
    copy_pdf,
    requires_ocr,
    split_pdf_pages,
    validate_ocr_output,
)
from claim2wiki.storage import atomic_write_text


def _progress(
    callback: ProgressCallback | None,
    stage: str,
    current: int,
    total: int,
    message: str,
) -> None:
    if callback is not None:
        callback(stage, current, total, message)


def default_review(result: SplitResult) -> list[ReviewedDocument]:
    return [
        ReviewedDocument(
            start_page=document.start_page,
            title=document.title,
            category=document.category,
        )
        for document in result.documents
    ]


def validate_review(
    review: Sequence[ReviewedDocument | dict[str, object]],
    *,
    page_count: int,
    categories: Sequence[str],
) -> list[ReviewedDocument]:
    if not review:
        raise SplitterError("Review must contain at least one document")
    try:
        items = [
            item if isinstance(item, ReviewedDocument) else ReviewedDocument.model_validate(item)
            for item in review
        ]
    except Exception as exc:
        raise SplitterError(f"Invalid document review: {exc}") from exc
    starts = [item.start_page for item in items]
    if starts[0] != 1:
        raise SplitterError("The first reviewed document must start on page 1")
    if starts != sorted(starts) or len(starts) != len(set(starts)):
        raise SplitterError("Reviewed start pages must be unique and ascending")
    if starts[-1] > page_count:
        raise SplitterError(f"Reviewed start pages must not exceed page {page_count}")
    unknown = sorted({item.category for item in items} - set(categories))
    if unknown:
        raise SplitterError("Unknown split category: " + ", ".join(unknown))
    return items


def _review_fingerprint(source_hash: str, review: Sequence[ReviewedDocument]) -> str:
    payload = {
        "source_sha256": source_hash,
        "review": [item.model_dump(mode="json") for item in review],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def materialize_reviewed_split(
    result: SplitResult,
    review: Sequence[ReviewedDocument | dict[str, object]],
    output_dir: Path | str,
    *,
    config: SplitConfig | None = None,
    ocr_client: Any | None = None,
    progress: ProgressCallback | None = None,
) -> ReviewedSplitResult:
    """Apply reviewed boundaries, OCR sparse documents, and write claim.yaml."""

    active = config or SplitConfig()
    items = validate_review(
        review,
        page_count=result.page_count,
        categories=active.category_names,
    )
    root = (
        Path(output_dir).resolve()
        / "reviews"
        / _review_fingerprint(
            result.source_sha256,
            items,
        )
    )
    reviewed_path = root / "reviewed.json"
    if reviewed_path.is_file():
        try:
            cached = ReviewedSplitResult.model_validate_json(
                reviewed_path.read_text(encoding="utf-8")
            )
        except Exception:
            cached = None
        if (
            cached is not None
            and cached.source_sha256 == result.source_sha256
            and all(document.path.is_file() for document in cached.documents)
            and cached.manifest_path.is_file()
        ):
            try:
                for document in cached.documents:
                    validate_ocr_output(document.original_path, document.path)
            except SplitterError:
                pass
            else:
                _progress(
                    progress, "materialize", len(items), len(items), "Using reviewed checkpoint"
                )
                return cached

    materialized: list[MaterializedDocument] = []
    failures: list[str] = []
    for index, item in enumerate(items, start=1):
        end_page = items[index].start_page - 1 if index < len(items) else result.page_count
        basename = f"{index:03d}-{slug(item.title, fallback='document')}.pdf"
        original_path = root / "original_splits" / basename
        target_path = root / "documents" / basename
        split_pdf_pages(result.source_pdf, item.start_page, end_page, original_path)
        ocr_applied = requires_ocr(original_path)
        try:
            if ocr_applied:
                if ocr_client is None:
                    raise SplitterError(f"Document {item.title!r} requires Azure OCR")
                create_searchable_pdf(
                    ocr_client,
                    original_path,
                    target_path,
                    label=item.title,
                )
                validate_ocr_output(original_path, target_path)
            else:
                copy_pdf(original_path, target_path)
        except (AIServiceError, SplitterError) as exc:
            failures.append(f"{item.title}: {exc}")
        materialized.append(
            MaterializedDocument(
                document_id=index,
                title=item.title,
                category=item.category,
                start_page=item.start_page,
                end_page=end_page,
                page_count=end_page - item.start_page + 1,
                path=target_path,
                original_path=original_path,
                ocr_applied=ocr_applied,
            )
        )
        _progress(progress, "materialize", index, len(items), f"Prepared {item.title}")
    if failures:
        raise SplitterError("Cannot prepare all reviewed documents:\n- " + "\n- ".join(failures))

    manifest_path = root / "claim.yaml"
    manifest = {
        "version": 1,
        "documents": [
            {
                "path": document.path.relative_to(root).as_posix(),
                "title": document.title,
                "split_category": document.category,
                "source_pages": {
                    "start": document.start_page,
                    "end": document.end_page,
                },
                "combined_source_sha256": result.source_sha256,
                "ocr_applied": document.ocr_applied,
            }
            for document in materialized
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        manifest_path,
        yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False),
    )
    reviewed = ReviewedSplitResult(
        source_pdf=result.source_pdf,
        source_sha256=result.source_sha256,
        output_dir=root,
        manifest_path=manifest_path,
        documents=materialized,
    )
    model_dump_json_file(reviewed, reviewed_path)
    return reviewed
