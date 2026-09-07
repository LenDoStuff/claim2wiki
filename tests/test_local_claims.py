from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf
import pytest

from claim2wiki.claims.evidence import resolve_document_evidence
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
    SourceBlock,
)
from claim2wiki.claims.sources import (
    PDF_SOURCE_MAP_VERSION,
    _extract_pdf,
    convert_local_document,
    create_source_blocks,
)
from claim2wiki.claims.synthesis import (
    NimClaimSynthesizer,
    NimDocumentBriefExtractor,
    _remap_citations,
    resolve_claim_synthesis,
)
from tests.fakes import FakeEvidenceExtractor, make_preprocessor


@pytest.mark.parametrize("reference", ["D001-B0001", "D001-B0002", "D001-B0003"])
def test_synthesis_receives_evidence_omitted_from_briefs(tmp_path: Path, reference):
    (tmp_path / "report.txt").write_text("Included evidence.\n\nOmitted detail.", encoding="utf-8")
    manifest = load_local_manifest(_manifest(tmp_path, ["report.txt"]), "CLM-CITATIONS")
    processed = make_preprocessor(
        tmp_path / "runtime", FakeDocumentExtractor(), FakeSynthesizer()
    ).preprocess(manifest)

    class Client:
        model = "fake/model"

        def parse(self, **kwargs):
            assert "D001-B0001" in kwargs["user"]
            assert "D001-B0002" in kwargs["user"]
            assert "Omitted detail." in kwargs["user"]
            assert "Omitted detail." not in processed.documents[0].record.brief.model_dump_json()
            return ClaimSynthesisDraft(
                overview=[CitedStatement(text="Claim.", citations=[reference])]
            )

    synthesizer = NimClaimSynthesizer(Client())
    if reference == "D001-B0003":
        with pytest.raises(LocalClaimError, match="unknown evidence reference"):
            synthesizer(claim_id=manifest.claim_id, documents=processed.documents)
    else:
        draft = synthesizer(claim_id=manifest.claim_id, documents=processed.documents)
        assert draft.overview[0].citations == [
            processed.documents[0].record.source_block_ids[int(reference[-1]) - 1]
        ]


def test_preprocessor_allows_synthesis_to_revisit_unselected_source_blocks(tmp_path: Path):
    (tmp_path / "report.txt").write_text("Included evidence.\n\nOmitted detail.", encoding="utf-8")
    manifest = load_local_manifest(_manifest(tmp_path, ["report.txt"]), "CLM-CITATIONS")

    class InvalidSynthesizer(FakeSynthesizer):
        def __call__(self, **kwargs):
            draft = super().__call__(**kwargs)
            draft.overview[0].citations = [kwargs["documents"][0].record.source_block_ids[1]]
            return draft

    preprocessor = make_preprocessor(
        tmp_path / "runtime", FakeDocumentExtractor(), InvalidSynthesizer(),
        evidence_extractor=FakeEvidenceExtractor(first_only=True),
    )
    result = preprocessor.preprocess(manifest)
    assert result.synthesis.overview[0].citations == [
        result.documents[0].record.source_block_ids[1]
    ]
    assert (tmp_path / "runtime" / "claim-synthesis.json").exists()


def test_legacy_synthesis_checkpoint_is_rebuilt(tmp_path: Path):
    (tmp_path / "report.txt").write_text("Claim evidence.", encoding="utf-8")
    manifest = load_local_manifest(_manifest(tmp_path, ["report.txt"]), "CLM-LEGACY")
    extractor, synthesizer = FakeDocumentExtractor(), FakeSynthesizer()
    preprocessor = make_preprocessor(tmp_path / "runtime", extractor, synthesizer)
    preprocessor.preprocess(manifest)
    path = tmp_path / "runtime" / "claim-synthesis.json"
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    checkpoint["schema_version"] = 5
    checkpoint["synthesis"]["overview"][0]["text"] = "Old synthesis with collapsed events."
    path.write_text(json.dumps(checkpoint), encoding="utf-8")

    updated = preprocessor.preprocess(manifest)
    assert len(extractor.calls) == 1
    assert len(synthesizer.calls) == 2
    assert updated.synthesis.overview[0].text != "Old synthesis with collapsed events."


def test_event_consolidation_preserves_dates_and_different_accounts():
    events = [
        PromotedEventDraft(
            canonical_label="Site inspection", date="2026-01-01",
            significance="Initial inspection.", citations=["b1"],
        ),
        PromotedEventDraft(
            canonical_label="Site inspection", date="2026-02-01",
            significance="New damage found.", citations=["b2"],
        ),
        PromotedEventDraft(
            canonical_label="Site inspection", date="2026-02-01",
            significance="Inspector disputes the new damage.", citations=["b3"],
        ),
    ]
    draft = ClaimSynthesisDraft(
        overview=[CitedStatement(text="Claim.", citations=["b1"])],
        timeline=[*events, events[0].model_copy(update={"citations": ["b4"]})],
    )
    resolved = resolve_claim_synthesis("CLM-EVENTS", draft, {"b1", "b2", "b3", "b4"})
    assert len(resolved.timeline) == 3
    assert [(event.date, event.significance) for event in resolved.timeline] == [
        (event.date, event.significance) for event in events
    ]
    assert resolved.timeline[0].citations == ["b1", "b4"]
    assert len({event.event_id for event in resolved.timeline}) == 3
    reversed_draft = draft.model_copy(update={"timeline": list(reversed(draft.timeline))})
    reversed_result = resolve_claim_synthesis(
        "CLM-EVENTS", reversed_draft, {"b1", "b2", "b3", "b4"}
    )
    assert {event.event_id for event in resolved.timeline} == {
        event.event_id for event in reversed_result.timeline
    }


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
    preprocessor = make_preprocessor(tmp_path / "runtime", extractor, FakeSynthesizer())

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
    preprocessor = make_preprocessor(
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

    def __call__(self, *, claim_id, document, evidence):
        blocks = [SourceBlock(block.id, block.text) for block in evidence.blocks]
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
    preprocessor = make_preprocessor(tmp_path / "runtime", extractor, synthesizer)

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
    preprocessor = make_preprocessor(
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
    preprocessor = make_preprocessor(tmp_path / "runtime", extractor, synthesizer)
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
    preprocessor = make_preprocessor(tmp_path / "runtime", InvalidExtractor(), synthesizer)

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


def test_document_brief_retries_invalid_model_citations(tmp_path: Path):
    (tmp_path / "report.txt").write_text("Evidence.", encoding="utf-8")
    manifest = load_local_manifest(
        _manifest(tmp_path, ["report.txt"]), "CLM-RETRY"
    )

    class Client:
        model = "test-model"

        def __init__(self):
            self.calls = 0

        def parse(self, **_kwargs):
            self.calls += 1
            citation = "invalid" if self.calls == 1 else "B0001"
            return DocumentBrief(
                document_type=ClaimDocumentType.EVIDENCE,
                title="Report",
                summary=[CitedStatement(text="Evidence", citations=[citation])],
            )

    client = Client()
    blocks = [SourceBlock(block_id="src-report-s001", text="Evidence.")]
    extractor = FakeEvidenceExtractor()
    evidence = resolve_document_evidence(
        extractor(claim_id=manifest.claim_id, document=manifest.documents[0], blocks=blocks),
        claim_id=manifest.claim_id, document=manifest.documents[0], source_hash="a" * 64,
        model=extractor.model, blocks=blocks,
    )
    brief = NimDocumentBriefExtractor(client)(
        claim_id=manifest.claim_id,
        document=manifest.documents[0],
        evidence=evidence,
    )

    assert client.calls == 2
    assert brief.summary[0].citations == ["src-report-s001"]
