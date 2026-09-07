"""Checkpointed page classification and document-boundary detection."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from claim2wiki.ai.clients import StructuredClient, open_azure_openai_client
from claim2wiki.ai.settings import AIServiceError, NimSettings, SplitterSettings
from claim2wiki.splitter.classifier import classify_pages, classify_text_pages
from claim2wiki.splitter.models import (
    SPLITTER_SCHEMA_VERSION,
    PageDecision,
    ProgressCallback,
    SplitConfig,
    SplitDocument,
    SplitResult,
    SplitterError,
    model_dump_json_file,
)
from claim2wiki.splitter.pdf import inspect_pdf, render_pdf_pages
from claim2wiki.storage import sha256_file


def _progress(
    callback: ProgressCallback | None,
    stage: str,
    current: int,
    total: int,
    message: str,
) -> None:
    if callback is not None:
        callback(stage, current, total, message)


def split_claim_pdf(
    input_pdf: Path | str,
    output_dir: Path | str,
    settings: SplitterSettings,
    *,
    config: SplitConfig | None = None,
    client: Any | None = None,
    progress: ProgressCallback | None = None,
) -> SplitResult:
    """Detect logical documents and checkpoint the document-level result."""

    source = Path(input_pdf).resolve()
    output = Path(output_dir).resolve()
    active = config or SplitConfig()
    info = inspect_pdf(source, enforce_upload_limits=True)
    source_hash = sha256_file(source)
    is_nim = isinstance(settings, NimSettings)
    model = f"nim-text/{settings.model}" if is_nim else settings.vision_deployment
    manifest_path = output / "detected.json"
    if manifest_path.is_file():
        try:
            checkpoint = SplitResult.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            checkpoint = None
        if (
            checkpoint is not None
            and checkpoint.schema_version == SPLITTER_SCHEMA_VERSION
            and checkpoint.source_sha256 == source_hash
            and checkpoint.page_count == info.page_count
            and checkpoint.model == model
            and checkpoint.config_sha256 == active.fingerprint()
            and _documents_cover_pdf(checkpoint.documents, info.page_count)
        ):
            _progress(progress, "split", info.page_count, info.page_count, "Using split checkpoint")
            return checkpoint

    pages = [
        {
            "page_number": page.page_number,
            "text": page.text,
            "word_count": page.word_count,
            "image_count": page.image_count,
        }
        for page in info.pages
    ]
    if is_nim:
        sparse_pages = [page.page_number for page in info.pages if page.is_sparse]
        if sparse_pages:
            listed = ", ".join(str(page) for page in sparse_pages[:20])
            suffix = "\\u2026" if len(sparse_pages) > 20 else ""
            raise SplitterError(
                "NIM splitting requires extractable text on every page. "
                f"Sparse or image-only page(s): {listed}{suffix}. "
                "Use provider = 'azure' for vision-based splitting."
            )
    decisions: list[PageDecision] = []
    if client is not None:
        context = nullcontext(client)
    elif is_nim:
        context = nullcontext(StructuredClient(settings))
    else:
        context = open_azure_openai_client(settings)
    try:
        with context as classifier_client:
            for start in range(0, len(pages), active.batch_size):
                batch = pages[start : start + active.batch_size]
                rolling_context = build_rolling_context(decisions, active)
                if is_nim:
                    batch_decisions = classify_text_pages(
                        classifier_client,
                        batch,
                        config=active,
                        rolling_context=rolling_context,
                    )
                else:
                    images = render_pdf_pages(
                        source,
                        [int(page["page_number"]) for page in batch],
                        dpi=active.render_dpi,
                        jpeg_quality=active.jpeg_quality,
                    )
                    rendered = [
                        {**page, "image": images[int(page["page_number"])]} for page in batch
                    ]
                    batch_decisions = classify_pages(
                        classifier_client,
                        settings,
                        rendered,
                        config=active,
                        rolling_context=rolling_context,
                    )
                decisions.extend(reconcile_batch_boundary(batch_decisions, decisions, active))
                completed = min(start + len(batch), info.page_count)
                _progress(
                    progress,
                    "split",
                    completed,
                    info.page_count,
                    f"Classified pages {start + 1}-{completed}",
                )
    except AIServiceError as exc:
        raise SplitterError(str(exc)) from exc

    documents = build_segments(decisions, active)
    if not _documents_cover_pdf(documents, info.page_count):
        raise SplitterError("Classifier result does not cover every source PDF page")
    result = SplitResult(
        source_pdf=source,
        source_sha256=source_hash,
        page_count=info.page_count,
        model=model,
        config_sha256=active.fingerprint(),
        manifest_path=manifest_path,
        documents=documents,
    )
    model_dump_json_file(result, manifest_path)
    return result


def build_rolling_context(
    decisions: Sequence[PageDecision],
    config: SplitConfig,
) -> dict[str, Any]:
    if not decisions:
        return {
            "open_document": None,
            "recent_page_decisions": [],
            "completed_documents": [],
            "document_type_counts": {},
        }
    segments = build_segments(list(decisions), config)
    recent = list(decisions[-config.recent_page_decision_limit :])
    if config.recent_page_decision_limit == 0:
        recent = []
    completed = segments[:-1][-config.completed_document_limit :]
    if config.completed_document_limit == 0:
        completed = []
    return {
        "open_document": segments[-1].model_dump(mode="json"),
        "recent_page_decisions": [item.model_dump(mode="json") for item in recent],
        "completed_documents": [item.model_dump(mode="json") for item in completed],
        "document_type_counts": dict(Counter(item.category for item in segments)),
    }


def reconcile_batch_boundary(
    batch: Sequence[PageDecision],
    accumulated: Sequence[PageDecision],
    config: SplitConfig,
) -> list[PageDecision]:
    if not batch or not accumulated:
        return list(batch)
    first, previous = batch[0], accumulated[-1]
    if not first.starts_new_document and first.category != previous.category:
        first = first.model_copy(update={"category": previous.category})
    elif first.starts_new_document and first.confidence < config.high_confidence_batch_boundary:
        first = first.model_copy(
            update={"starts_new_document": False, "category": previous.category}
        )
    return [first, *batch[1:]]


def _force_boundary(
    previous: PageDecision,
    current: PageDecision,
    config: SplitConfig,
) -> bool:
    if current.category == previous.category:
        return False
    threshold = (
        config.other_type_boundary_confidence
        if config.default_category in {current.category, previous.category}
        else config.type_change_boundary_confidence
    )
    return current.confidence >= threshold


def build_segments(
    decisions: Sequence[PageDecision],
    config: SplitConfig,
) -> list[SplitDocument]:
    segments: list[list[PageDecision]] = []
    current: list[PageDecision] = []
    for decision in sorted(decisions, key=lambda item: item.page_number):
        starts = decision.starts_new_document
        if current and _force_boundary(current[-1], decision, config):
            starts = True
        if current and starts:
            segments.append(current)
            current = [decision]
        else:
            current.append(decision)
    if current:
        segments.append(current)

    results = []
    for index, items in enumerate(segments, start=1):
        category = Counter(item.category for item in items).most_common(1)[0][0]
        title = next((item.title for item in items if item.title.strip()), "")
        results.append(
            SplitDocument(
                document_id=index,
                title=title or category.replace("_", " ").title(),
                category=category,
                start_page=items[0].page_number,
                end_page=items[-1].page_number,
                page_count=items[-1].page_number - items[0].page_number + 1,
                confidence=sum(item.confidence for item in items) / len(items),
            )
        )
    return results


def _documents_cover_pdf(documents: Sequence[SplitDocument], page_count: int) -> bool:
    if not documents or documents[0].start_page != 1 or documents[-1].end_page != page_count:
        return False
    return all(
        document.end_page >= document.start_page
        and document.page_count == document.end_page - document.start_page + 1
        and (index == 0 or documents[index - 1].end_page + 1 == document.start_page)
        for index, document in enumerate(documents)
    )
