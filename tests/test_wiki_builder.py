from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf

from claim2wiki.ai import NimSettings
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
from claim2wiki.wiki.builder import WikiBuilder
from claim2wiki.wiki.validation import find_broken_wikilinks


class FakeDocumentExtractor:
    model = "fake/document-model"

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, *, claim_id, document, blocks):
        self.calls.append(document.relative_path)
        citation = blocks[0].block_id
        text = " ".join(block.text for block in blocks)
        return DocumentBrief(
            document_type=(
                ClaimDocumentType.CORRESPONDENCE
                if "letter" in document.relative_path
                else ClaimDocumentType.EVIDENCE
            ),
            title=f"Brief for {document.path.stem}",
            summary=[CitedStatement(text="Coherent document summary.", citations=[citation])],
            important_facts=[
                CitedStatement(text="A material fact was documented.", citations=[citation])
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
                if "John Smith" in text
                else []
            ),
            events=(
                [
                    BriefEvent(
                        label="Forklift accident",
                        date="2026-01-01",
                        significance="Reported loss event.",
                        citations=[citation],
                    )
                ]
                if "Forklift" in text
                else []
            ),
        )


class FakeSynthesizer:
    model = "fake/claim-model"

    def __init__(self):
        self.calls = 0

    def __call__(self, *, claim_id, documents):
        self.calls += 1
        citation = documents[0].record.source_block_ids[0]
        return ClaimSynthesisDraft(
            overview=[
                CitedStatement(text="The claim concerns a forklift accident.", citations=[citation])
            ],
            current_position=[
                CitedStatement(text="Evidence review is ongoing.", citations=[citation])
            ],
            parties=[
                PromotedPartyDraft(
                    kind=PartyKind.PERSON,
                    canonical_label="John Smith",
                    role="Claimant",
                    citations=[citation],
                )
            ],
            timeline=[
                PromotedEventDraft(
                    canonical_label="Forklift accident",
                    date="2026-01-01",
                    significance="The reported loss event.",
                    citations=[citation],
                )
            ],
            issues=[CitedStatement(text="Liability is unresolved.", citations=[citation])],
            recovery_considerations=[
                CitedStatement(
                    text="Determine whether another party controlled the forklift.",
                    citations=[citation],
                )
            ],
            next_actions=[CitedStatement(text="Review the report.", citations=[citation])],
        )


def _manifest(tmp_path: Path, paths: list[str]) -> Path:
    path = tmp_path / "claim.yaml"
    entries = "\n".join(f"  - path: {item}" for item in paths)
    path.write_text(f"version: 1\ndocuments:\n{entries}\n", encoding="utf-8")
    return path


def _write_text_pdf(path: Path, extra: str = "") -> None:
    if path.exists():
        path.unlink()
    pdf = pymupdf.open()
    page = pdf.new_page(width=400, height=600)
    text = (
        "The claimant described a Forklift accident in detail and explained that the unsafe "
        "entrance caused an immediate fall and a painful shoulder injury. The attending "
        "physician documented persistent symptoms and recommended continued treatment and "
        f"restricted duties. {extra}"
    )
    assert page.insert_textbox(pymupdf.Rect(72, 72, 300, 500), text, fontsize=11) > 0
    pdf.save(path)
    pdf.close()


def _builder(
    monkeypatch,
    tmp_path: Path,
    extractor: FakeDocumentExtractor,
    synthesizer: FakeSynthesizer,
):
    def preprocessor_factory(runtime_dir, _settings):
        return LocalClaimPreprocessor(runtime_dir, extractor, synthesizer)

    monkeypatch.setattr(
        "claim2wiki.wiki.builder.new_local_preprocessor",
        preprocessor_factory,
    )
    return WikiBuilder(
        tmp_path,
        NimSettings(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="secret-test-key",
        ),
    )


def test_local_build_generates_fixed_handler_wiki(monkeypatch, tmp_path: Path):
    (tmp_path / "report.txt").write_text(
        "John Smith reported a Forklift accident.", encoding="utf-8"
    )
    (tmp_path / "letter.txt").write_text(
        "A letter was sent to John Smith.", encoding="utf-8"
    )
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    builder = _builder(monkeypatch, tmp_path, extractor, synthesizer)

    progress = []
    validation = builder.build_local(
        _manifest(tmp_path, ["report.txt", "letter.txt"]),
        "CLM-LOCAL-1",
        progress=lambda *event: progress.append(event),
    )

    assert validation.kb_dir.name == "claim-v2-clm-local-1"
    assert len(validation.source_paths) == 2
    assert len(validation.summary_paths) == 2
    assert extractor.calls == ["report.txt", "letter.txt"]
    assert synthesizer.calls == 1
    assert [event[1:3] for event in progress if event[0] == "preprocess"] == [
        (1, 2),
        (2, 2),
    ]
    index = validation.overview_path.read_text(encoding="utf-8")
    assert "## Handler overview" in index
    assert "[[concepts/claim-timeline|Timeline]]" in index
    assert "No automatic entity pages" in index
    assert "[[sources/" in index
    parties = validation.parties_path.read_text(encoding="utf-8")
    assert "John Smith" in parties
    assert "^per-" in parties
    timeline = validation.timeline_path.read_text(encoding="utf-8")
    assert "Forklift accident" in timeline
    assert "^evt-" in timeline
    issues = validation.issues_path.read_text(encoding="utf-8")
    assert "## Recovery considerations" in issues
    assert "another party" in issues
    documents = validation.documents_path.read_text(encoding="utf-8")
    assert "## Evidence" in documents
    assert "## Correspondence" in documents

    source_text = validation.source_paths[0].read_text(encoding="utf-8")
    assert "[[entities/" not in source_text
    summary_text = validation.summary_paths[0].read_text(encoding="utf-8")
    assert "## Important facts" in summary_text
    assert "[[concepts/claim-parties#^per-" in summary_text

    assert find_broken_wikilinks(validation.kb_dir / "wiki") == []


def test_repeated_build_reuses_both_model_checkpoints(monkeypatch, tmp_path: Path):
    (tmp_path / "report.txt").write_text(
        "John Smith reported a Forklift accident.", encoding="utf-8"
    )
    manifest = _manifest(tmp_path, ["report.txt"])
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    builder = _builder(monkeypatch, tmp_path, extractor, synthesizer)

    builder.build_local(manifest, "CLM-LOCAL-2")
    builder.build_local(manifest, "CLM-LOCAL-2")

    assert extractor.calls == ["report.txt"]
    assert synthesizer.calls == 1


def test_changed_and_removed_documents_refresh_managed_pages(monkeypatch, tmp_path: Path):
    report = tmp_path / "report.txt"
    letter = tmp_path / "letter.txt"
    report.write_text("John Smith reported a Forklift accident.", encoding="utf-8")
    letter.write_text("A letter was sent.", encoding="utf-8")
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    builder = _builder(monkeypatch, tmp_path, extractor, synthesizer)
    first = builder.build_local(
        _manifest(tmp_path, ["report.txt", "letter.txt"]), "CLM-LOCAL-3"
    )
    old_letter_source = first.source_paths[1]
    legacy_state = first.kb_dir / ".claim2wiki" / "build-state.json"
    legacy_state.write_text("{}", encoding="utf-8")

    report.write_text("John Smith reported a changed Forklift accident.", encoding="utf-8")
    validation = builder.build_local(_manifest(tmp_path, ["report.txt"]), "CLM-LOCAL-3")

    assert extractor.calls == ["report.txt", "letter.txt", "report.txt"]
    assert synthesizer.calls == 2
    assert not old_letter_source.exists()
    assert len(validation.source_paths) == 1
    assert not legacy_state.exists()


def test_pdf_build_copies_original_writes_map_and_cleans_removed_assets(
    monkeypatch, tmp_path: Path
):
    pdf_path = tmp_path / "report.pdf"
    letter_path = tmp_path / "letter.txt"
    _write_text_pdf(pdf_path)
    letter_path.write_text("A letter was sent to John Smith.", encoding="utf-8")
    extractor = FakeDocumentExtractor()
    builder = _builder(monkeypatch, tmp_path, extractor, FakeSynthesizer())
    manifest = _manifest(tmp_path, ["report.pdf", "letter.txt"])

    first = builder.build_local(manifest, "CLM-PDF-1")
    stem = first.source_paths[0].stem
    copied_pdf = first.kb_dir / "raw" / "originals" / f"{stem}.pdf"
    map_path = first.kb_dir / "raw" / "pdf-maps" / f"{stem}.json"
    source_page = first.source_paths[0].read_text(encoding="utf-8")
    original_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    first_map_text = map_path.read_text(encoding="utf-8")
    first_map = json.loads(first_map_text)

    assert copied_pdf.read_bytes() == pdf_path.read_bytes()
    assert first_map["version"] == 1
    assert first_map["source_sha256"] == original_hash
    assert first_map["page_count"] == 1
    assert first_map["blocks"]
    assert "source_media_type: application/pdf" in source_page
    assert f"source_media_path: raw/originals/{stem}.pdf" in source_page
    assert f"source_map_path: raw/pdf-maps/{stem}.json" in source_page

    builder.build_local(manifest, "CLM-PDF-1")
    assert map_path.read_text(encoding="utf-8") == first_map_text

    _write_text_pdf(pdf_path, "A follow-up appointment was also recorded.")
    changed = builder.build_local(manifest, "CLM-PDF-1")
    changed_map = json.loads(map_path.read_text(encoding="utf-8"))
    assert copied_pdf.read_bytes() == pdf_path.read_bytes()
    assert changed_map["source_sha256"] != original_hash

    builder.build_local(_manifest(tmp_path, ["letter.txt"]), "CLM-PDF-1")
    assert not copied_pdf.exists()
    assert not map_path.exists()
    assert len(changed.source_paths) == 2


def test_local_build_never_persists_provider_secret(monkeypatch, tmp_path: Path):
    (tmp_path / "report.txt").write_text(
        "John Smith reported a Forklift accident.", encoding="utf-8"
    )
    builder = _builder(
        monkeypatch, tmp_path, FakeDocumentExtractor(), FakeSynthesizer()
    )

    validation = builder.build_local(_manifest(tmp_path, ["report.txt"]), "CLM-LOCAL-4")

    text_files = [*validation.kb_dir.rglob("*.md"), *validation.kb_dir.rglob("*.json")]
    assert all("secret-test-key" not in path.read_text(encoding="utf-8") for path in text_files)


def test_preprocess_failure_happens_before_wiki_rendering(monkeypatch, tmp_path: Path):
    (tmp_path / "report.txt").write_text("Some claim evidence.", encoding="utf-8")

    class FailingExtractor(FakeDocumentExtractor):
        def __call__(self, **_kwargs):
            raise LocalClaimError("document brief failed")

    builder = _builder(monkeypatch, tmp_path, FailingExtractor(), FakeSynthesizer())

    try:
        builder.build_local(_manifest(tmp_path, ["report.txt"]), "CLM-LOCAL-5")
    except LocalClaimError as exc:
        assert "document brief failed" in str(exc)
    else:
        raise AssertionError("preprocessing should fail")

    assert not (builder.local_kb_dir("clm-local-5") / "wiki").exists()
