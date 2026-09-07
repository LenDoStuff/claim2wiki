from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
import yaml

from claim2wiki.ai import AzureVisionSettings, NimSettings
from claim2wiki.claims.models import LocalClaimError
from claim2wiki.claims.sources import _extract_pdf
from claim2wiki.splitter import (
    ReviewedDocument,
    SplitConfig,
    SplitterError,
    default_review,
    materialize_reviewed_split,
    split_claim_pdf,
    validate_review,
)
from claim2wiki.splitter.detection import reconcile_batch_boundary
from claim2wiki.splitter.models import PageDecision
from claim2wiki.splitter.pdf import requires_ocr, validate_ocr_output


def _mixed_pdf(tmp_path: Path) -> Path:
    text, scan, combined = (tmp_path / name for name in ("text.pdf", "scan.pdf", "mixed.pdf"))
    _write_pdf(text, pages=1)
    _write_image_pdf(scan)
    with pymupdf.open(text) as pdf, pymupdf.open(scan) as image_pdf:
        pdf.insert_pdf(image_pdf)
        pdf.save(combined)
    return combined


def test_partial_ocr_cannot_omit_a_scanned_evidence_page(tmp_path: Path):
    source = _mixed_pdf(tmp_path)
    assert requires_ocr(source)
    with pytest.raises(SplitterError, match=r"page\(s\): 2"):
        validate_ocr_output(source, source)
    with pytest.raises(LocalClaimError, match="requires OCR"):
        _extract_pdf(source, "mixed")


def test_ocr_cannot_remove_previously_readable_text(tmp_path: Path):
    original, damaged = tmp_path / "original.pdf", tmp_path / "damaged.pdf"
    _write_pdf(original, pages=2)
    with pymupdf.open(original) as pdf:
        pdf.delete_page(1)
        pdf.new_page()
        pdf.save(damaged)
    with pytest.raises(SplitterError, match=r"page\(s\): 2"):
        validate_ocr_output(original, damaged)


def test_ocr_allows_an_original_blank_separator_page(tmp_path: Path):
    source, blank = tmp_path / "source.pdf", tmp_path / "blank.pdf"
    _write_pdf(source, pages=2)
    with pymupdf.open(source) as pdf:
        pdf.new_page()
        pdf.save(blank)
    validate_ocr_output(blank, blank)


def test_legacy_review_checkpoint_with_missing_ocr_text_is_reprocessed(monkeypatch, tmp_path):
    source = _mixed_pdf(tmp_path)
    runtime = tmp_path / "runtime"
    result = split_claim_pdf(
        source, runtime, _settings(), client=SimpleNamespace(responses=_FakeResponses())
    )

    def incomplete(_client, original, target, **kwargs):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)

    with monkeypatch.context() as legacy:
        legacy.setattr("claim2wiki.splitter.review.validate_ocr_output", lambda *args: None)
        legacy.setattr("claim2wiki.splitter.review.create_searchable_pdf", incomplete)
        materialize_reviewed_split(result, default_review(result), runtime, ocr_client=object())

    calls = []

    def complete(_client, original, target, **kwargs):
        calls.append(original)
        _write_pdf(target, pages=2)

    monkeypatch.setattr("claim2wiki.splitter.review.create_searchable_pdf", complete)
    repaired = materialize_reviewed_split(
        result, default_review(result), runtime, ocr_client=object()
    )
    assert len(calls) == 1
    assert not requires_ocr(repaired.documents[0].path)
    extraction = _extract_pdf(repaired.documents[0].path, "repaired")
    assert {rect.page for block in extraction.blocks for rect in block.pdf_rects} == {1, 2}


def _write_pdf(path: Path, pages: int = 4) -> None:
    pdf = pymupdf.open()
    for index in range(1, pages + 1):
        page = pdf.new_page()
        page.insert_textbox(
            pymupdf.Rect(72, 72, 500, 300),
            (
                f"Claim document page {index}. This page contains enough readable text "
                "for deterministic extraction and does not require OCR processing. "
                "The handler recorded dates, parties, correspondence, and material claim "
                "details so that the complete page remains available for later review."
            ),
            fontsize=11,
        )
    pdf.save(path)
    pdf.close()


def _write_image_pdf(path: Path) -> None:
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    pixmap.clear_with(255)
    image = pixmap.tobytes("png")
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_image(pymupdf.Rect(72, 72, 400, 400), stream=image)
    pdf.save(path)
    pdf.close()


def _write_sparse_pdf(path: Path, pages: int = 1) -> None:
    pdf = pymupdf.open()
    for _ in range(pages):
        page = pdf.new_page()
        page.insert_text((72, 72), "x")
    pdf.save(path)
    pdf.close()


class _FakeResponses:
    def __init__(self) -> None:
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        content = kwargs["input"][1]["content"]
        prompt = json.loads(content[0]["text"])
        pages = []
        for item in prompt["target_pages"]:
            page = item["page"]
            pages.append(
                {
                    "page": page,
                    "document_type": "communications",
                    "starts_new_document": page in {1, 3},
                    "title": "First Letter" if page < 3 else "Second Letter",
                    "confidence": 0.95,
                    "reason": "Visible letter boundary.",
                }
            )
        output = kwargs["text_format"].model_validate({"pages": pages})
        return SimpleNamespace(output_parsed=output)


class _FakeStructuredClient:
    def __init__(self) -> None:
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        prompt = json.loads(kwargs["user"])
        pages = []
        for item in prompt["target_pages"]:
            page = item["page"]
            pages.append(
                {
                    "page": page,
                    "document_type": "communications",
                    "starts_new_document": page in {1, 3},
                    "title": "First Letter" if page < 3 else "Second Letter",
                    "confidence": 0.95,
                    "reason": "Text indicates a letter boundary.",
                }
            )
        return kwargs["output_type"].model_validate({"pages": pages})


def _settings() -> AzureVisionSettings:
    return AzureVisionSettings(
        project_endpoint="https://example.services.ai.azure.com/api/projects/demo",
        vision_deployment="claims-vision",
    )


def _nim_settings() -> NimSettings:
    return NimSettings(
        base_url="https://nim.example/v1",
        api_key="secret",
        model="claims-text",
    )


def test_split_claim_pdf_uses_extracted_text_with_nim(tmp_path: Path):
    source = tmp_path / "claim.pdf"
    _write_pdf(source, pages=6)
    client = _FakeStructuredClient()

    result = split_claim_pdf(
        source,
        tmp_path / "runtime",
        _nim_settings(),
        client=client,
    )

    assert [(item.start_page, item.end_page) for item in result.documents] == [
        (1, 2),
        (3, 6),
    ]
    assert result.model == "nim-text/claims-text"
    assert len(client.calls) == 2
    first_prompt = json.loads(client.calls[0]["user"])
    second_prompt = json.loads(client.calls[1]["user"])
    assert first_prompt["target_pages"][0]["text"].startswith("Claim document page 1")
    assert "rendered_image" not in first_prompt["target_pages"][0]
    assert second_prompt["rolling_context"]["open_document"]["end_page"] == 5


def test_nim_split_rejects_pages_without_extractable_text(tmp_path: Path):
    source = tmp_path / "claim.pdf"
    _write_image_pdf(source)

    with pytest.raises(SplitterError, match="provider = 'azure'"):
        split_claim_pdf(
            source,
            tmp_path / "runtime",
            _nim_settings(),
            client=_FakeStructuredClient(),
        )


def test_split_claim_pdf_classifies_images_and_reuses_checkpoint(tmp_path: Path):
    source = tmp_path / "claim.pdf"
    _write_pdf(source)
    responses = _FakeResponses()
    client = SimpleNamespace(responses=responses)

    result = split_claim_pdf(source, tmp_path / "runtime", _settings(), client=client)

    assert [(item.start_page, item.end_page) for item in result.documents] == [(1, 2), (3, 4)]
    assert len(responses.calls) == 1
    user_content = responses.calls[0]["input"][1]["content"]
    assert all(item["type"] == "input_image" for item in user_content[1:])
    assert all(item["image_url"].startswith("data:image/jpeg;base64,") for item in user_content[1:])

    cached = split_claim_pdf(
        source,
        tmp_path / "runtime",
        _settings(),
        client=SimpleNamespace(responses=SimpleNamespace(parse=lambda **_: pytest.fail())),
    )
    assert cached == result


def test_reviewed_boundaries_write_original_pages_and_manifest_metadata(tmp_path: Path):
    source = tmp_path / "claim.pdf"
    _write_pdf(source)
    result = split_claim_pdf(
        source,
        tmp_path / "runtime",
        _settings(),
        client=SimpleNamespace(responses=_FakeResponses()),
    )
    review = [
        ReviewedDocument(start_page=1, title="Opening Notice", category="communications"),
        ReviewedDocument(start_page=2, title="Medical Pack", category="medical"),
    ]

    approved = materialize_reviewed_split(result, review, tmp_path / "runtime")

    assert [item.page_count for item in approved.documents] == [1, 3]
    assert [len(pymupdf.open(item.original_path)) for item in approved.documents] == [1, 3]
    assert all(
        item.path.read_bytes() == item.original_path.read_bytes()
        for item in approved.documents
    )
    manifest = yaml.safe_load(approved.manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert manifest["documents"][0]["title"] == "Opening Notice"
    assert manifest["documents"][1]["split_category"] == "medical"
    assert manifest["documents"][1]["source_pages"] == {"start": 2, "end": 4}
    assert manifest["documents"][0]["combined_source_sha256"] == result.source_sha256


def test_review_validation_rejects_gaps_and_unknown_categories(tmp_path: Path):
    config = SplitConfig()
    with pytest.raises(SplitterError, match="page 1"):
        validate_review(
            [ReviewedDocument(start_page=2, title="Late", category="other")],
            page_count=3,
            categories=config.category_names,
        )
    with pytest.raises(SplitterError, match="ascending"):
        validate_review(
            [
                ReviewedDocument(start_page=1, title="One", category="other"),
                ReviewedDocument(start_page=1, title="Two", category="other"),
            ],
            page_count=3,
            categories=config.category_names,
        )
    with pytest.raises(SplitterError, match="Unknown"):
        validate_review(
            [ReviewedDocument(start_page=1, title="One", category="unknown")],
            page_count=3,
            categories=config.category_names,
        )


def test_default_review_preserves_detected_metadata(tmp_path: Path):
    source = tmp_path / "claim.pdf"
    _write_pdf(source)
    result = split_claim_pdf(
        source,
        tmp_path / "runtime",
        _settings(),
        client=SimpleNamespace(responses=_FakeResponses()),
    )

    review = default_review(result)

    assert [item.start_page for item in review] == [1, 3]
    assert [item.title for item in review] == ["First Letter", "Second Letter"]


def test_batches_receive_only_recent_rolling_context(tmp_path: Path):
    source = tmp_path / "claim.pdf"
    _write_pdf(source, pages=6)
    responses = _FakeResponses()

    split_claim_pdf(
        source,
        tmp_path / "runtime",
        _settings(),
        client=SimpleNamespace(responses=responses),
    )

    assert len(responses.calls) == 2
    second_prompt = json.loads(responses.calls[1]["input"][1]["content"][0]["text"])
    assert second_prompt["target_pages"] == [
        {
            "page": 6,
            "rendered_image": second_prompt["target_pages"][0]["rendered_image"],
        }
    ]
    assert second_prompt["rolling_context"]["open_document"]["end_page"] == 5
    assert len(second_prompt["rolling_context"]["recent_page_decisions"]) == 5


def test_batch_boundary_requires_configured_confidence():
    config = SplitConfig()
    previous = PageDecision(
        page_number=5,
        category="communications",
        starts_new_document=False,
        confidence=0.9,
    )
    uncertain = PageDecision(
        page_number=6,
        category="medical",
        starts_new_document=True,
        confidence=0.7,
    )
    confident = uncertain.model_copy(update={"confidence": 0.8})

    repaired = reconcile_batch_boundary([uncertain], [previous], config)[0]
    kept = reconcile_batch_boundary([confident], [previous], config)[0]

    assert repaired.starts_new_document is False
    assert repaired.category == "communications"
    assert kept.starts_new_document is True
    assert kept.category == "medical"


def test_detection_checkpoint_invalidates_on_schema_or_configuration(tmp_path: Path):
    source = tmp_path / "claim.pdf"
    runtime = tmp_path / "runtime"
    _write_pdf(source)
    split_claim_pdf(
        source,
        runtime,
        _settings(),
        client=SimpleNamespace(responses=_FakeResponses()),
    )
    checkpoint_path = runtime / "detected.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["schema_version"] = 0
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
    schema_calls = _FakeResponses()

    split_claim_pdf(
        source,
        runtime,
        _settings(),
        client=SimpleNamespace(responses=schema_calls),
    )
    config_calls = _FakeResponses()
    changed = split_claim_pdf(
        source,
        runtime,
        _settings(),
        config=SplitConfig(batch_size=2),
        client=SimpleNamespace(responses=config_calls),
    )

    assert len(schema_calls.calls) == 1
    assert len(config_calls.calls) == 2
    assert changed.config_sha256 == SplitConfig(batch_size=2).fingerprint()


def test_image_only_split_is_replaced_by_valid_searchable_pdf(monkeypatch, tmp_path: Path):
    source = tmp_path / "claim.pdf"
    runtime = tmp_path / "runtime"
    _write_image_pdf(source)
    result = split_claim_pdf(
        source,
        runtime,
        _settings(),
        client=SimpleNamespace(responses=_FakeResponses()),
    )

    def searchable(_client, _source, target, **_kwargs):
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_pdf(target, pages=1)

    monkeypatch.setattr("claim2wiki.splitter.review.create_searchable_pdf", searchable)
    approved = materialize_reviewed_split(
        result,
        default_review(result),
        runtime,
        ocr_client=object(),
    )

    document = approved.documents[0]
    assert document.ocr_applied is True
    assert len(pymupdf.open(document.original_path)) == len(pymupdf.open(document.path)) == 1
    assert document.original_path.read_bytes() != document.path.read_bytes()


@pytest.mark.parametrize(("pages", "message"), [(2, "page count"), (1, "insufficient")])
def test_invalid_ocr_output_blocks_build(monkeypatch, tmp_path: Path, pages: int, message: str):
    source = tmp_path / "claim.pdf"
    runtime = tmp_path / "runtime"
    _write_image_pdf(source)
    result = split_claim_pdf(
        source,
        runtime,
        _settings(),
        client=SimpleNamespace(responses=_FakeResponses()),
    )

    def invalid_ocr(_client, _source, target, **_kwargs):
        target.parent.mkdir(parents=True, exist_ok=True)
        if pages == 1:
            _write_sparse_pdf(target)
        else:
            _write_pdf(target, pages=pages)

    monkeypatch.setattr("claim2wiki.splitter.review.create_searchable_pdf", invalid_ocr)

    with pytest.raises(SplitterError, match=message):
        materialize_reviewed_split(
            result,
            default_review(result),
            runtime,
            ocr_client=object(),
        )
