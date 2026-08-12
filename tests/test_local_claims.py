from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf
import pytest

from claim2wiki.claims.manifests import load_local_manifest
from claim2wiki.claims.models import (
    BriefEvent,
    BriefParty,
    CitedStatement,
    ClaimDocumentType,
    ClaimSynthesisDraft,
    DocumentBrief,
    LocalClaimError,
    PartyKind,
    PromotedEventDraft,
    PromotedPartyDraft,
)
from claim2wiki.claims.preprocess import LocalClaimPreprocessor
from claim2wiki.claims.sources import (
    PDF_SOURCE_MAP_VERSION,
    _extract_pdf,
    convert_local_document,
    create_source_blocks,
)
from claim2wiki.claims.synthesis import _remap_citations, resolve_claim_synthesis


def _write_text_pdf(path: Path) -> None:
    pdf = pymupdf.open()
    texts = (
        "The claimant described a workplace accident in extensive detail and explained "
        "that the slippery entrance caused an immediate fall and a painful shoulder injury. "
        "The attending physician documented persistent pain and recommended continued "
        "treatment and restricted duties.",
        "The employer confirmed that the incident was reported promptly and that several "
        "coworkers witnessed the fall near the main entrance. The subsequent review recorded "
        "further medical appointments and an ongoing assessment of work capacity and recovery "
        "progress.",
    )
    for text in texts:
        page = pdf.new_page(width=400, height=600)
        remaining = page.insert_textbox(
            pymupdf.Rect(72, 72, 300, 500), text, fontsize=11
        )
        assert remaining > 0
    pdf.save(path)
    pdf.close()


def _manifest(tmp_path: Path, paths: list[str]) -> Path:
    manifest = tmp_path / "claim.yaml"
    entries = "\n".join(f"  - path: {item}" for item in paths)
    manifest.write_text(f"version: 1\ndocuments:\n{entries}\n", encoding="utf-8")
    return manifest


def test_manifest_preserves_order_and_assigns_stable_document_ids(tmp_path: Path):
    (tmp_path / "b.txt").write_text("Second document", encoding="utf-8")
    (tmp_path / "a.txt").write_text("First document", encoding="utf-8")
    path = _manifest(tmp_path, ["b.txt", "a.txt"])

    first = load_local_manifest(path, "CLM-42")
    second = load_local_manifest(path, "CLM-42")

    assert first.claim_slug == "clm-42"
    assert [item.relative_path for item in first.documents] == ["b.txt", "a.txt"]
    assert [item.document_id for item in first.documents] == [
        item.document_id for item in second.documents
    ]
    assert all(item.document_id.startswith("doc-") for item in first.documents)


def test_manifest_loads_optional_split_metadata_and_keeps_legacy_entries(tmp_path: Path):
    (tmp_path / "first.txt").write_text("First document", encoding="utf-8")
    (tmp_path / "second.txt").write_text("Second document", encoding="utf-8")
    source_hash = "a" * 64
    manifest_path = tmp_path / "claim.yaml"
    manifest_path.write_text(
        "version: 1\n"
        "documents:\n"
        "  - path: first.txt\n"
        "    title: Reviewed First\n"
        "    split_category: communications\n"
        "    source_pages: {start: 1, end: 2}\n"
        f"    combined_source_sha256: {source_hash}\n"
        "    ocr_applied: true\n"
        "  - path: second.txt\n",
        encoding="utf-8",
    )

    manifest = load_local_manifest(manifest_path, "CLM-META")

    first, second = manifest.documents
    assert first.title == "Reviewed First"
    assert first.split_category == "communications"
    assert (first.source_page_start, first.source_page_end) == (1, 2)
    assert first.combined_source_sha256 == source_hash
    assert first.ocr_applied is True
    assert second.title is None
    assert second.split_category is None


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("version: 2\ndocuments: []\n", "version: 1"),
        ("version: 1\ndocuments: []\n", "at least one"),
        ("version: 1\ndocuments:\n  - nope: x\n", "string path"),
    ],
)
def test_manifest_rejects_invalid_contracts(tmp_path: Path, payload: str, match: str):
    path = tmp_path / "claim.yaml"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(LocalClaimError, match=match):
        load_local_manifest(path, "claim")


def test_manifest_rejects_traversal_duplicates_and_unsupported_files(tmp_path: Path):
    (tmp_path.parent / "outside.txt").write_text("outside", encoding="utf-8")
    with pytest.raises(LocalClaimError, match="escapes"):
        load_local_manifest(_manifest(tmp_path, ["../outside.txt"]), "claim")

    (tmp_path / "report.txt").write_text("report", encoding="utf-8")
    with pytest.raises(LocalClaimError, match="twice"):
        load_local_manifest(_manifest(tmp_path, ["report.txt", "report.txt"]), "claim")

    (tmp_path / "binary.exe").write_bytes(b"test")
    with pytest.raises(LocalClaimError, match="Unsupported"):
        load_local_manifest(_manifest(tmp_path, ["binary.exe"]), "claim")


def test_source_blocks_are_citation_units_not_extraction_chunks():
    blocks = create_source_blocks("First paragraph.\n\n" + "x" * 13_000, "report")

    assert len(blocks) == 3
    assert blocks[0].block_id == "src-report-s001"
    assert blocks[-1].block_id == "src-report-s003"
    assert "".join(block.text for block in blocks[1:]) == "x" * 13_000


def test_conversion_removes_inherited_wiki_wrapper_and_block_ids(tmp_path: Path):
    path = tmp_path / "wrapped.md"
    path.write_text(
        "---\ntype: source\n---\n\n"
        "# Generated wrapper\n\n"
        "Direct citation: `[[sources/001#^src-001-s001]]`.\n\n"
        "## Source text\n\n"
        "Actual evidence sentence. ^src-001-s001\n",
        encoding="utf-8",
    )

    converted = convert_local_document(path)

    assert converted == "Actual evidence sentence."


def test_pdf_with_insufficient_extractable_text_requires_ocr(tmp_path: Path):
    path = tmp_path / "scan.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(path)
    pdf.close()
    manifest = load_local_manifest(_manifest(tmp_path, ["scan.pdf"]), "claim")
    extractor = FakeDocumentExtractor()
    preprocessor = LocalClaimPreprocessor(tmp_path / "runtime", extractor, FakeSynthesizer())

    with pytest.raises(LocalClaimError, match="requires OCR"):
        preprocessor.preprocess(manifest)
    assert extractor.calls == []


def test_pdf_extraction_maps_sentences_to_stable_line_rectangles(tmp_path: Path):
    path = tmp_path / "report.pdf"
    _write_text_pdf(path)

    first = _extract_pdf(path, "report--doc-test")
    second = _extract_pdf(path, "report--doc-test")

    assert first == second
    assert first.page_count == 2
    assert [block.block_id for block in first.blocks] == [
        "src-report--doc-test-s001",
        "src-report--doc-test-s002",
        "src-report--doc-test-s003",
        "src-report--doc-test-s004",
    ]
    assert len(first.blocks[0].pdf_rects) > 1
    assert {
        rectangle.page for block in first.blocks[:2] for rectangle in block.pdf_rects
    } == {1}
    assert {
        rectangle.page for block in first.blocks[2:] for rectangle in block.pdf_rects
    } == {2}
    assert all(
        rectangle.width > 0 and rectangle.height > 0
        for block in first.blocks
        for rectangle in block.pdf_rects
    )


def test_legacy_pdf_checkpoint_rebuilds_without_invalidating_text_checkpoint(tmp_path: Path):
    pdf_path = tmp_path / "report.pdf"
    text_path = tmp_path / "letter.txt"
    _write_text_pdf(pdf_path)
    text_path.write_text("A sufficiently clear letter was sent to the claimant.", encoding="utf-8")
    manifest_path = _manifest(tmp_path, ["report.pdf", "letter.txt"])
    manifest = load_local_manifest(manifest_path, "CLM-PDF")
    extractor = FakeDocumentExtractor()
    preprocessor = LocalClaimPreprocessor(
        tmp_path / "runtime", extractor, FakeSynthesizer()
    )

    first = preprocessor.preprocess(manifest)
    pdf_document = first.documents[0]
    assert pdf_document.record.pdf_map is not None
    assert pdf_document.record.pdf_map.version == PDF_SOURCE_MAP_VERSION
    source_text = pdf_document.source_markdown.read_text(encoding="utf-8")
    assert "source_media_type: application/pdf" in source_text
    assert "source_media_path: raw/originals/" in source_text
    assert "source_map_path: raw/pdf-maps/" in source_text

    record_path = (
        tmp_path / "runtime" / "documents" / f"{pdf_document.record.document_id}.json"
    )
    legacy_record = json.loads(record_path.read_text(encoding="utf-8"))
    legacy_record.pop("pdf_map")
    record_path.write_text(json.dumps(legacy_record), encoding="utf-8")

    rebuilt = preprocessor.preprocess(load_local_manifest(manifest_path, "CLM-PDF"))

    assert extractor.calls == [
        ("report.pdf", tuple(first.documents[0].record.source_block_ids), 4),
        ("letter.txt", tuple(first.documents[1].record.source_block_ids), 1),
        ("report.pdf", tuple(rebuilt.documents[0].record.source_block_ids), 4),
    ]


class FakeDocumentExtractor:
    model = "fake/document-model"

    def __init__(self):
        self.calls: list[tuple[str, tuple[str, ...], int]] = []

    def __call__(self, *, claim_id, document, blocks):
        self.calls.append(
            (document.relative_path, tuple(block.block_id for block in blocks), len(blocks))
        )
        citation = blocks[0].block_id
        has_john = any("John Smith" in block.text for block in blocks)
        has_accident = any("accident" in block.text.casefold() for block in blocks)
        return DocumentBrief(
            document_type=(
                ClaimDocumentType.CORRESPONDENCE
                if "letter" in document.relative_path
                else ClaimDocumentType.EVIDENCE
            ),
            title=f"Brief for {document.path.stem}",
            summary=[CitedStatement(text="Material document summary.", citations=[citation])],
            important_facts=[
                CitedStatement(text="A material fact was recorded.", citations=[citation])
            ],
            parties=(
                [
                    BriefParty(
                        kind=PartyKind.PERSON,
                        label="John Smith",
                        role="Claimant",
                        citations=[citation],
                    )
                ]
                if has_john
                else []
            ),
            events=(
                [
                    BriefEvent(
                        label="Work accident",
                        date="2026-01-01",
                        significance="The reported loss event.",
                        citations=[citation],
                    )
                ]
                if has_accident
                else []
            ),
        )


class FakeSynthesizer:
    model = "fake/claim-model"

    def __init__(self):
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *, claim_id, documents):
        self.calls.append(tuple(doc.record.document_id for doc in documents))
        citation = documents[0].record.source_block_ids[0]
        parties = [
            PromotedPartyDraft(
                kind=PartyKind.PERSON,
                canonical_label="John Smith",
                role="Claimant",
                citations=[citation],
            )
        ]
        events = [
            PromotedEventDraft(
                canonical_label="Work accident",
                date="2026-01-01",
                significance="The material loss event.",
                citations=[citation],
            )
        ]
        return ClaimSynthesisDraft(
            overview=[CitedStatement(text="The claim concerns an accident.", citations=[citation])],
            current_position=[
                CitedStatement(text="The claim remains under review.", citations=[citation])
            ],
            parties=parties,
            timeline=events,
            issues=[CitedStatement(text="Liability remains open.", citations=[citation])],
            next_actions=[CitedStatement(text="Review the evidence.", citations=[citation])],
        )


def test_preprocessor_reads_each_whole_document_once_and_reuses_checkpoints(tmp_path: Path):
    report = tmp_path / "report.txt"
    letter = tmp_path / "letter.txt"
    # This exceeds the old 24,000-character chunk threshold.
    report.write_text("John Smith reported an accident.\n\n" + "detail " * 5_000, encoding="utf-8")
    letter.write_text("A letter was sent to John Smith.", encoding="utf-8")
    originals = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (report, letter)}
    manifest = load_local_manifest(_manifest(tmp_path, ["report.txt", "letter.txt"]), "CLM-7")
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    preprocessor = LocalClaimPreprocessor(tmp_path / "runtime", extractor, synthesizer)

    first = preprocessor.preprocess(manifest)
    second = preprocessor.preprocess(manifest)

    assert [call[0] for call in extractor.calls] == ["report.txt", "letter.txt"]
    assert extractor.calls[0][2] > 1
    assert len(synthesizer.calls) == 1
    assert first.synthesis == second.synthesis
    assert len(first.synthesis.parties) == 1
    assert first.synthesis.parties[0].party_id.startswith("per-")
    assert first.synthesis.timeline[0].event_id.startswith("evt-")
    assert "[[entities/" not in first.documents[0].source_markdown.read_text(encoding="utf-8")
    after = {
        path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (report, letter)
    }
    assert after == originals


def test_reviewed_title_is_authoritative_and_invalidates_document_checkpoint(tmp_path: Path):
    document_path = tmp_path / "letter.txt"
    document_path.write_text(
        "The insurer sent a sufficiently detailed letter about the open claim.",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "claim.yaml"
    manifest_path.write_text(
        "version: 1\ndocuments:\n"
        "  - path: letter.txt\n"
        "    title: Reviewed Letter\n"
        "    split_category: communications\n",
        encoding="utf-8",
    )
    extractor = FakeDocumentExtractor()
    preprocessor = LocalClaimPreprocessor(
        tmp_path / "runtime",
        extractor,
        FakeSynthesizer(),
    )

    first = preprocessor.preprocess(load_local_manifest(manifest_path, "CLM-TITLE"))
    second = preprocessor.preprocess(load_local_manifest(manifest_path, "CLM-TITLE"))
    manifest_path.write_text(
        "version: 1\ndocuments:\n"
        "  - path: letter.txt\n"
        "    title: Renamed Letter\n"
        "    split_category: communications\n",
        encoding="utf-8",
    )
    renamed = preprocessor.preprocess(load_local_manifest(manifest_path, "CLM-TITLE"))

    assert first.documents[0].record.brief.title == "Reviewed Letter"
    assert second.documents[0].record.brief.title == "Reviewed Letter"
    assert renamed.documents[0].record.brief.title == "Renamed Letter"
    assert [call[0] for call in extractor.calls] == ["letter.txt", "letter.txt"]


def test_changed_document_rebuilds_one_brief_and_the_claim_synthesis(tmp_path: Path):
    report = tmp_path / "report.txt"
    letter = tmp_path / "letter.txt"
    report.write_text("John Smith reported an accident.", encoding="utf-8")
    letter.write_text("A letter was sent.", encoding="utf-8")
    manifest_path = _manifest(tmp_path, ["report.txt", "letter.txt"])
    manifest = load_local_manifest(manifest_path, "CLM-8")
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    preprocessor = LocalClaimPreprocessor(tmp_path / "runtime", extractor, synthesizer)
    preprocessor.preprocess(manifest)

    report.write_text("John Smith reported an accident and new evidence.", encoding="utf-8")
    preprocessor.preprocess(load_local_manifest(manifest_path, "CLM-8"))

    assert [call[0] for call in extractor.calls] == ["report.txt", "letter.txt", "report.txt"]
    assert len(synthesizer.calls) == 2


def test_claim_resolution_ids_only_promoted_items_and_merges_exact_labels():
    citation = "src-report-s001"
    draft = ClaimSynthesisDraft(
        overview=[CitedStatement(text="Overview", citations=[citation])],
        parties=[
            PromotedPartyDraft(
                kind=PartyKind.PERSON,
                canonical_label="John Smith",
                role="Claimant",
                citations=[citation],
            ),
            PromotedPartyDraft(
                kind=PartyKind.PERSON,
                canonical_label=" john smith ",
                role="Claimant",
                aliases=["Mr. Smith"],
                citations=[citation],
            ),
        ],
        timeline=[
            PromotedEventDraft(
                canonical_label="Work accident",
                significance="Loss event",
                citations=[citation],
            )
        ],
    )

    first = resolve_claim_synthesis("CLM-9", draft, {citation})
    second = resolve_claim_synthesis("CLM-9", draft, {citation})

    assert len(first.parties) == 1
    assert first.parties[0].aliases == ["Mr. Smith"]
    assert first.parties[0].party_id == second.parties[0].party_id
    assert first.timeline[0].event_id == second.timeline[0].event_id


def test_invalid_document_citation_stops_before_claim_synthesis(tmp_path: Path):
    (tmp_path / "report.txt").write_text("Evidence.", encoding="utf-8")
    manifest = load_local_manifest(_manifest(tmp_path, ["report.txt"]), "CLM-10")

    class InvalidExtractor(FakeDocumentExtractor):
        def __call__(self, **kwargs):
            brief = super().__call__(**kwargs)
            brief.summary[0].citations = ["invented"]
            return brief

    synthesizer = FakeSynthesizer()
    preprocessor = LocalClaimPreprocessor(tmp_path / "runtime", InvalidExtractor(), synthesizer)

    with pytest.raises(LocalClaimError, match="unknown blocks"):
        preprocessor.preprocess(manifest)
    assert synthesizer.calls == []


def test_model_citation_refs_allow_harmless_brackets_and_backticks():
    brief = DocumentBrief(
        document_type=ClaimDocumentType.EVIDENCE,
        title="Report",
        summary=[CitedStatement(text="Summary", citations=["[B0001]", "`B0002`"])],
    )

    _remap_citations(
        brief,
        {"B0001": "src-report-s001", "B0002": "src-report-s002"},
        "test brief",
    )

    assert brief.summary[0].citations == ["src-report-s001", "src-report-s002"]


def test_model_citation_ranges_expand_to_exact_source_blocks():
    brief = DocumentBrief(
        document_type=ClaimDocumentType.EVIDENCE,
        title="Report",
        summary=[CitedStatement(text="Summary", citations=["[B0002]-[B0004]"])],
    )

    _remap_citations(
        brief,
        {f"B{index:04d}": f"src-report-s{index:03d}" for index in range(1, 6)},
        "test brief",
    )

    assert brief.summary[0].citations == [
        "src-report-s002",
        "src-report-s003",
        "src-report-s004",
    ]
