from __future__ import annotations

import os
from pathlib import Path

import pymupdf
import pytest

from claim2wiki.ai.clients import open_document_intelligence_client
from claim2wiki.ai.settings import AzureOcrSettings, AzureVisionSettings
from claim2wiki.splitter import default_review, materialize_reviewed_split, split_claim_pdf
from claim2wiki.splitter.pdf import inspect_pdf

pytestmark = [
    pytest.mark.live_azure,
    pytest.mark.skipif(
        os.getenv("RUN_LIVE_AZURE") != "1",
        reason="set RUN_LIVE_AZURE=1 to call configured Azure services",
    ),
]


def test_live_azure_detects_and_ocrs_one_scanned_document(tmp_path: Path):
    text_pdf = pymupdf.open()
    page = text_pdf.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 520, 500),
        "Claim correspondence documenting the claimant, loss date, reported damage, "
        "policy reference, handler review, requested records, payment position, and "
        "the next actions required to continue evaluating this insurance claim.",
        fontsize=12,
    )
    image = page.get_pixmap(dpi=160, alpha=False).tobytes("png")
    text_pdf.close()

    source = tmp_path / "combined.pdf"
    scan = pymupdf.open()
    page = scan.new_page()
    page.insert_image(page.rect, stream=image)
    scan.save(source)
    scan.close()

    vision = AzureVisionSettings.load(Path(".env"))
    ocr = AzureOcrSettings.load(Path(".env"))
    detected = split_claim_pdf(source, tmp_path / "runtime", vision)
    with open_document_intelligence_client(ocr) as ocr_client:
        reviewed = materialize_reviewed_split(
            detected,
            default_review(detected),
            tmp_path / "runtime",
            ocr_client=ocr_client,
        )

    assert len(reviewed.documents) == 1
    assert reviewed.documents[0].ocr_applied is True
    assert sum(page.character_count for page in inspect_pdf(reviewed.documents[0].path).pages) > 100
