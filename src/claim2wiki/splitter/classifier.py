"""Text and vision page-boundary classification."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from claim2wiki.ai.clients import StructuredClient
from claim2wiki.ai.documents import parse_azure_vision
from claim2wiki.ai.settings import AzureVisionSettings
from claim2wiki.splitter.models import (
    PageDecision,
    SplitConfig,
    make_batch_output_model,
    normalize_category,
)

SYSTEM_PROMPT = (
    "You are a claim-file document boundary detector and classifier. "
    "Return only structured data."
)
USER_PROMPT = (
    "Classify the attached target page images from one insurance claim file. "
    "Use rolling context only to decide whether the first page continues an already open "
    "document. Classify only the target pages listed in the metadata and attached as images. "
    "Do not classify pages that appear only inside rolling_context."
)
TEXT_USER_PROMPT = (
    "Classify the extracted text from target pages in one insurance claim file. "
    "Use rolling context only to decide whether the first page continues an already open "
    "document. Classify only the target pages listed in target_pages. "
    "Repeated headers and footers do not by themselves start a new document."
)


def classify_pages(
    client: Any,
    settings: AzureVisionSettings,
    pages: Sequence[dict[str, Any]],
    *,
    config: SplitConfig,
    rolling_context: dict[str, Any] | None = None,
) -> list[PageDecision]:
    missing = [page["page_number"] for page in pages if page.get("image") is None]
    if missing:
        raise ValueError(f"Rendered images are missing for page(s): {missing}")
    prompt = json.dumps(
        {
            "allowed_document_types": [
                {"name": category.name, "description": category.description}
                for category in config.categories
            ],
            "instructions": USER_PROMPT,
            "rolling_context": rolling_context or {},
            "target_pages": [
                {
                    "page": page["page_number"],
                    "rendered_image": {
                        key: page["image"][key]
                        for key in (
                            "page_number",
                            "mime_type",
                            "width_px",
                            "height_px",
                            "byte_size",
                        )
                    },
                }
                for page in pages
            ],
        },
        ensure_ascii=True,
    )
    output_type = make_batch_output_model(config)
    parsed = parse_azure_vision(
        client,
        settings,
        input_messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    *[
                        {
                            "type": "input_image",
                            "image_url": page["image"]["data_uri"],
                            "detail": config.image_detail,
                        }
                        for page in pages
                    ],
                ],
            },
        ],
        output_type=output_type,
        label=f"claim pages {pages[0]['page_number']}-{pages[-1]['page_number']}",
        temperature=config.temperature,
    )
    return _to_decisions(parsed, pages, config)


def classify_text_pages(
    client: StructuredClient,
    pages: Sequence[dict[str, Any]],
    *,
    config: SplitConfig,
    rolling_context: dict[str, Any] | None = None,
) -> list[PageDecision]:
    """Classify page boundaries from locally extracted text with a text-only LLM."""

    prompt = json.dumps(
        {
            "allowed_document_types": [
                {"name": category.name, "description": category.description}
                for category in config.categories
            ],
            "instructions": TEXT_USER_PROMPT,
            "rolling_context": rolling_context or {},
            "target_pages": [
                {
                    "page": page["page_number"],
                    "text": page["text"],
                    "word_count": page["word_count"],
                    "image_count": page["image_count"],
                }
                for page in pages
            ],
        },
        ensure_ascii=True,
    )
    parsed = client.parse(
        system=SYSTEM_PROMPT,
        user=prompt,
        output_type=make_batch_output_model(config),
        label=f"claim pages {pages[0]['page_number']}-{pages[-1]['page_number']}",
    )
    return _to_decisions(parsed, pages, config)


def _to_decisions(
    parsed: Any,
    pages: Sequence[dict[str, Any]],
    config: SplitConfig,
) -> list[PageDecision]:
    decisions = []
    for item in parsed.pages:  # type: ignore[attr-defined]
        category = item.document_type
        if hasattr(category, "value"):
            category = category.value
        decisions.append(
            PageDecision(
                page_number=item.page,
                category=normalize_category(str(category), config),
                starts_new_document=item.starts_new_document,
                title=item.title.strip(),
                confidence=item.confidence,
                reason=item.reason.strip(),
            )
        )
    return repair_decisions(decisions, pages, config)


def repair_decisions(
    decisions: Sequence[PageDecision],
    pages: Sequence[dict[str, Any]],
    config: SplitConfig,
) -> list[PageDecision]:
    by_page = {decision.page_number: decision for decision in decisions}
    repaired = []
    for page in pages:
        page_number = int(page["page_number"])
        decision = by_page.get(page_number)
        if decision is None:
            decision = PageDecision(
                page_number=page_number,
                category=(
                    "photos"
                    if page.get("image_count", 0)
                    and not page.get("word_count", 0)
                    and "photos" in config.category_names
                    else config.default_category
                ),
                starts_new_document=False,
                title="",
                confidence=0.2,
                reason="Classifier omitted this page; fallback decision inserted.",
            )
        if page_number == 1 and not decision.starts_new_document:
            decision = decision.model_copy(update={"starts_new_document": True})
        repaired.append(decision)
    return repaired
