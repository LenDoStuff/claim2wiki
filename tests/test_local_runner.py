from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

from claim2wiki.constants import OPENKB_MODEL
from claim2wiki.local_claims import (
    BriefEvent,
    BriefParty,
    CitedStatement,
    ClaimDocumentType,
    ClaimSynthesisDraft,
    DocumentBrief,
    LocalClaimError,
    LocalClaimPreprocessor,
    PartyKind,
    PromotedEventDraft,
    PromotedPartyDraft,
)
from claim2wiki.local_runner import OpenKBLocalBuilder
from claim2wiki.nim import NimSettings
from claim2wiki.openkb_runner import CommandResult
from claim2wiki.source_citations import install_openkb_source_citations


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


class FakeOpenKB:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.init_calls: list[tuple[Path, str]] = []

    def initialize(self, kb_dir: Path, model: str) -> None:
        self.init_calls.append((kb_dir, model))
        (kb_dir / ".openkb").mkdir(parents=True, exist_ok=True)
        (kb_dir / ".openkb" / "config.yaml").write_text(
            "model: placeholder\nlanguage: en\n", encoding="utf-8"
        )
        (kb_dir / ".openkb" / "hashes.json").write_text("{}\n", encoding="utf-8")
        for directory in (
            "raw",
            "wiki/sources",
            "wiki/summaries",
            "wiki/concepts",
            "wiki/entities",
        ):
            (kb_dir / directory).mkdir(parents=True, exist_ok=True)
        (kb_dir / "wiki" / "AGENTS.md").write_text(
            "# OpenKB instructions\n", encoding="utf-8"
        )
        (kb_dir / "wiki" / "index.md").write_text("# Index\n", encoding="utf-8")

    def __call__(
        self,
        args: Sequence[str],
        cwd: Path,
        env: Mapping[str, str],
        input_text: str | None,
        capture_output: bool,
    ) -> CommandResult:
        self.calls.append(list(args))
        if args[0] == "remove":
            name = Path(args[1]).name
            registry_path = cwd / ".openkb" / "hashes.json"
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            registry = {
                key: value for key, value in registry.items() if value.get("name") != name
            }
            registry_path.write_text(json.dumps(registry), encoding="utf-8")
            return CommandResult(0)
        if args[0] == "status":
            return CommandResult(0, stdout="Documents: managed by Claim2Wiki\n")
        if args[0] == "lint":
            return CommandResult(0, stdout="No issues found.\n")
        return CommandResult(0)


def _manifest(tmp_path: Path, paths: list[str]) -> Path:
    path = tmp_path / "claim.yaml"
    entries = "\n".join(f"  - path: {item}" for item in paths)
    path.write_text(f"version: 1\ndocuments:\n{entries}\n", encoding="utf-8")
    return path


def _builder(
    tmp_path: Path,
    fake_openkb: FakeOpenKB,
    extractor: FakeDocumentExtractor,
    synthesizer: FakeSynthesizer,
):
    def preprocessor_factory(runtime_dir, _settings):
        return LocalClaimPreprocessor(runtime_dir, extractor, synthesizer)

    return OpenKBLocalBuilder(
        tmp_path,
        NimSettings(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="secret-test-key",
        ),
        preprocessor_factory=preprocessor_factory,
        command_runner=fake_openkb,
        kb_initializer=fake_openkb.initialize,
        retry_delays=(),
    )


def test_local_build_generates_fixed_handler_wiki_without_openkb_expansion(tmp_path: Path):
    (tmp_path / "report.txt").write_text(
        "John Smith reported a Forklift accident.", encoding="utf-8"
    )
    (tmp_path / "letter.txt").write_text(
        "A letter was sent to John Smith.", encoding="utf-8"
    )
    fake_openkb = FakeOpenKB()
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    builder = _builder(tmp_path, fake_openkb, extractor, synthesizer)

    validation = builder.build_local(
        _manifest(tmp_path, ["report.txt", "letter.txt"]), "CLM-LOCAL-1"
    )

    assert validation.kb_dir.name == "claim-v2-clm-local-1"
    assert len(validation.source_paths) == 2
    assert len(validation.summary_paths) == 2
    assert validation.entity_paths == ()
    assert not [call for call in fake_openkb.calls if call[0] == "add"]
    assert extractor.calls == ["report.txt", "letter.txt"]
    assert synthesizer.calls == 1
    registry = json.loads(
        (validation.kb_dir / ".openkb" / "hashes.json").read_text(encoding="utf-8")
    )
    assert len(registry) == 2
    assert all(metadata["claim2wiki_managed"] for metadata in registry.values())
    assert {metadata["doc_name"] for metadata in registry.values()} == {
        path.stem for path in validation.summary_paths
    }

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

    agents = (validation.kb_dir / "wiki" / "AGENTS.md").read_text(encoding="utf-8")
    assert "Handler-first structure" in agents
    assert "Do not create a concept or entity page merely" in agents

    install_openkb_source_citations()
    from openkb.lint import find_broken_links

    assert find_broken_links(validation.kb_dir / "wiki") == []


def test_repeated_build_reuses_both_model_checkpoints(tmp_path: Path):
    (tmp_path / "report.txt").write_text(
        "John Smith reported a Forklift accident.", encoding="utf-8"
    )
    manifest = _manifest(tmp_path, ["report.txt"])
    fake_openkb = FakeOpenKB()
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    builder = _builder(tmp_path, fake_openkb, extractor, synthesizer)

    builder.build_local(manifest, "CLM-LOCAL-2")
    builder.build_local(manifest, "CLM-LOCAL-2")

    assert extractor.calls == ["report.txt"]
    assert synthesizer.calls == 1
    assert not [call for call in fake_openkb.calls if call[0] == "add"]


def test_changed_and_removed_documents_refresh_managed_pages(tmp_path: Path):
    report = tmp_path / "report.txt"
    letter = tmp_path / "letter.txt"
    report.write_text("John Smith reported a Forklift accident.", encoding="utf-8")
    letter.write_text("A letter was sent.", encoding="utf-8")
    fake_openkb = FakeOpenKB()
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    builder = _builder(tmp_path, fake_openkb, extractor, synthesizer)
    first = builder.build_local(
        _manifest(tmp_path, ["report.txt", "letter.txt"]), "CLM-LOCAL-3"
    )
    old_letter_source = first.source_paths[1]

    report.write_text("John Smith reported a changed Forklift accident.", encoding="utf-8")
    validation = builder.build_local(_manifest(tmp_path, ["report.txt"]), "CLM-LOCAL-3")

    assert extractor.calls == ["report.txt", "letter.txt", "report.txt"]
    assert synthesizer.calls == 2
    assert not old_letter_source.exists()
    assert len(validation.source_paths) == 1
    state = json.loads(
        (validation.kb_dir / ".claim2wiki" / "build-state.json").read_text(
            encoding="utf-8"
        )
    )
    assert state["pipeline"] == "document-brief-v2"
    assert list(state["documents"]) == ["report.txt"]
    registry = json.loads(
        (validation.kb_dir / ".openkb" / "hashes.json").read_text(encoding="utf-8")
    )
    assert len(registry) == 1


def test_v1_build_state_is_migrated_and_owned_entity_is_removed(tmp_path: Path):
    (tmp_path / "report.txt").write_text(
        "John Smith reported a Forklift accident.", encoding="utf-8"
    )
    fake_openkb = FakeOpenKB()
    extractor = FakeDocumentExtractor()
    synthesizer = FakeSynthesizer()
    builder = _builder(tmp_path, fake_openkb, extractor, synthesizer)
    kb_dir = builder.local_kb_dir("clm-local-legacy")
    fake_openkb.initialize(kb_dir, OPENKB_MODEL)
    entity = kb_dir / "wiki" / "entities" / "john--per-old.md"
    entity.write_text(
        "---\nclaim_object_id: per-old\n---\n\n# John\n", encoding="utf-8"
    )
    (kb_dir / ".openkb" / "hashes.json").write_text(
        json.dumps(
            {
                "hash": {
                    "name": "report--doc-old.md",
                    "doc_name": "report--doc-old",
                    "type": "md",
                    "source_path": "wiki/sources/report--doc-old.md",
                }
            }
        ),
        encoding="utf-8",
    )
    state_path = kb_dir / ".claim2wiki" / "build-state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps(
            {
                "version": 1,
                "claim_id": "CLM-LOCAL-LEGACY",
                "documents": {
                    "report.txt": {
                        "source_sha256": "old",
                        "staged_filename": "report--doc-old.md",
                        "document_id": "doc-old",
                    }
                },
                "entity_targets": ["entities/john--per-old"],
            }
        ),
        encoding="utf-8",
    )

    validation = builder.build_local(
        _manifest(tmp_path, ["report.txt"]), "CLM-LOCAL-LEGACY"
    )

    assert ["remove", "report--doc-old.md", "--yes"] in fake_openkb.calls
    assert not entity.exists()
    assert validation.duplicate_report_path.is_file()


def test_local_build_uses_openkb_model_and_never_exposes_secret(tmp_path: Path):
    (tmp_path / "report.txt").write_text(
        "John Smith reported a Forklift accident.", encoding="utf-8"
    )
    fake_openkb = FakeOpenKB()
    builder = _builder(
        tmp_path, fake_openkb, FakeDocumentExtractor(), FakeSynthesizer()
    )

    validation = builder.build_local(_manifest(tmp_path, ["report.txt"]), "CLM-LOCAL-4")

    assert fake_openkb.init_calls == [(validation.kb_dir, OPENKB_MODEL)]
    config = (validation.kb_dir / ".openkb" / "config.yaml").read_text(encoding="utf-8")
    assert OPENKB_MODEL in config
    assert "secret-test-key" not in config


def test_preprocess_failure_happens_before_openkb_initialization(tmp_path: Path):
    (tmp_path / "report.txt").write_text("Some claim evidence.", encoding="utf-8")
    fake_openkb = FakeOpenKB()

    class FailingExtractor(FakeDocumentExtractor):
        def __call__(self, **_kwargs):
            raise LocalClaimError("document brief failed")

    builder = _builder(tmp_path, fake_openkb, FailingExtractor(), FakeSynthesizer())

    try:
        builder.build_local(_manifest(tmp_path, ["report.txt"]), "CLM-LOCAL-5")
    except LocalClaimError as exc:
        assert "document brief failed" in str(exc)
    else:
        raise AssertionError("preprocessing should fail")

    assert fake_openkb.init_calls == []
    assert fake_openkb.calls == []
