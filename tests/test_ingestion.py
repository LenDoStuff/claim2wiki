from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from claim2wiki.ai import NimSettings
from claim2wiki.ingestion import (
    build_claim,
    claim_build_is_active,
    create_claim_workspace,
    load_claim_build_status,
    load_claim_workspace,
    runtime_root,
)
from claim2wiki.ingestion.service import _claim_build_lease
from claim2wiki.ingestion.workspace import complete_claim_workspace
from claim2wiki.splitter import SplitterError


def _pdf_bytes(text: str) -> bytes:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    content = pdf.tobytes()
    pdf.close()
    return content


def test_same_claim_and_pdf_resumes_from_fixed_private_location(tmp_path: Path):
    content = _pdf_bytes("Original combined claim")

    first = create_claim_workspace(tmp_path, " CLM 2026/17 ", content)
    second = create_claim_workspace(tmp_path, "CLM 2026/17", content)

    assert first == second
    assert first.root.is_relative_to(runtime_root(tmp_path) / "claims")
    assert first.source_pdf.name == "original.pdf"
    assert first.source_pdf.read_bytes() == content
    assert not (first.root / "source" / "original.pdf.tmp").exists()


def test_claim_id_rejects_a_different_pdf_and_preserves_original(tmp_path: Path):
    original = _pdf_bytes("First PDF")
    replacement = _pdf_bytes("Different PDF")
    workspace = create_claim_workspace(tmp_path, "CLM-9", original)

    with pytest.raises(SplitterError, match="different uploaded PDF"):
        create_claim_workspace(tmp_path, "CLM-9", replacement)

    assert workspace.source_pdf.read_bytes() == original


def test_workspace_v2_state_uses_relative_paths_and_atomic_updates(tmp_path: Path):
    workspace = create_claim_workspace(tmp_path, "CLM-STATE", _pdf_bytes("State PDF"))
    manifest = workspace.split_dir / "reviews" / "one" / "claim.yaml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("version: 1\ndocuments: []\n", encoding="utf-8")

    completed = complete_claim_workspace(
        workspace,
        review_manifest=manifest,
        wiki_name="uploaded-claim-clm-state",
        imported_bundle_sha256="b" * 64,
    )
    state = json.loads(workspace.state_path.read_text(encoding="utf-8"))

    assert state == {
        "version": 2,
        "claim_id": "CLM-STATE",
        "claim_slug": "clm-state",
        "source_sha256": workspace.source_sha256,
        "review_manifest": "split/reviews/one/claim.yaml",
        "wiki_name": "uploaded-claim-clm-state",
        "imported_bundle_sha256": "b" * 64,
    }
    assert completed.review_manifest_path == manifest.resolve()
    assert not workspace.state_path.with_suffix(".json.tmp").exists()


def test_workspace_v2_rejects_corrupt_and_unsafe_state(tmp_path: Path):
    workspace = create_claim_workspace(tmp_path, "CLM-CORRUPT", _pdf_bytes("State PDF"))
    state = json.loads(workspace.state_path.read_text(encoding="utf-8"))
    state["review_manifest"] = "../outside/claim.yaml"
    workspace.state_path.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(SplitterError, match="review manifest is unsafe"):
        load_claim_workspace(tmp_path, workspace.claim_slug)

    workspace.state_path.write_text("not json", encoding="utf-8")
    with pytest.raises(SplitterError, match="workspace is invalid"):
        create_claim_workspace(tmp_path, workspace.claim_id, workspace.source_pdf.read_bytes())

    with pytest.raises(SplitterError, match="slug is unsafe"):
        load_claim_workspace(tmp_path, "../outside")


def test_workspace_v1_is_ignored_as_unsupported_state(tmp_path: Path):
    workspace = create_claim_workspace(tmp_path, "CLM-V1", _pdf_bytes("State PDF"))
    state = json.loads(workspace.state_path.read_text(encoding="utf-8"))
    state["version"] = 1
    workspace.state_path.write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(SplitterError, match="schema version 2"):
        load_claim_workspace(tmp_path, workspace.claim_slug)


def test_workspace_v2_leaves_legacy_private_directories_untouched(tmp_path: Path):
    legacy_upload = runtime_root(tmp_path) / "uploads" / "legacy" / "state.json"
    legacy_wiki = runtime_root(tmp_path) / "wikis" / "legacy" / "wiki" / "index.md"
    legacy_upload.parent.mkdir(parents=True)
    legacy_wiki.parent.mkdir(parents=True)
    legacy_upload.write_text("legacy", encoding="utf-8")
    legacy_wiki.write_text("# Legacy", encoding="utf-8")

    workspace = create_claim_workspace(tmp_path, "CLM-NEW", _pdf_bytes("New workspace"))

    assert workspace.root.parent == runtime_root(tmp_path) / "claims"
    assert legacy_upload.read_text(encoding="utf-8") == "legacy"
    assert legacy_wiki.read_text(encoding="utf-8") == "# Legacy"


@pytest.mark.parametrize("content", [b"", b"not a pdf"])
def test_upload_rejects_empty_or_invalid_content_before_persisting(
    tmp_path: Path,
    content: bytes,
):
    with pytest.raises(SplitterError):
        create_claim_workspace(tmp_path, "CLM-10", content)

    assert not (runtime_root(tmp_path) / "claims" / "clm-10" / "claim.json").exists()


def test_build_without_ocr_records_complete_status(monkeypatch, tmp_path: Path):
    workspace = create_claim_workspace(tmp_path, "CLM-NIM", _pdf_bytes("Readable claim text"))
    reviewed = SimpleNamespace(manifest_path=workspace.split_dir / "claim.yaml", documents=[])
    validation = SimpleNamespace(
        kb_dir=workspace.private_vaults_root / "uploaded-claim-clm-nim"
    )
    seen_ocr_clients = []

    def materialize(*_args, **kwargs):
        seen_ocr_clients.append(kwargs["ocr_client"])
        return reviewed

    class Builder:
        @staticmethod
        def build_local(*_args, **_kwargs):
            return validation

    monkeypatch.setattr("claim2wiki.ingestion.service.materialize_reviewed_split", materialize)
    monkeypatch.setattr(
        "claim2wiki.ingestion.service.WikiBuilder",
        lambda *_args, **_kwargs: Builder(),
    )
    monkeypatch.setattr(
        "claim2wiki.ingestion.service.open_document_intelligence_client",
        lambda *_: pytest.fail("Azure OCR client must not be opened"),
    )

    build = build_claim(
        workspace,
        SimpleNamespace(source_sha256="a" * 64),
        [],
        None,
        NimSettings(base_url="https://nim.example/v1", api_key="secret"),
    )

    assert seen_ocr_clients == [None]
    assert build == validation
    status = load_claim_build_status(workspace)
    assert status is not None
    assert status.state == "complete"
    assert status.wiki_name == "uploaded-claim-clm-nim"
    assert workspace.build_lease_path.exists()
    assert not claim_build_is_active(workspace)


def test_second_build_of_same_claim_is_rejected_by_filesystem_lease(tmp_path: Path):
    workspace = create_claim_workspace(tmp_path, "CLM-LOCK", _pdf_bytes("Readable claim text"))

    with _claim_build_lease(workspace):
        assert claim_build_is_active(workspace)
        with pytest.raises(SplitterError, match="already building"):
            build_claim(
                workspace,
                SimpleNamespace(source_sha256="a" * 64),
                [],
                None,
                NimSettings(base_url="https://nim.example/v1", api_key="secret"),
            )


def test_unlocked_lease_file_is_inactive(tmp_path: Path):
    workspace = create_claim_workspace(tmp_path, "CLM-IDLE", _pdf_bytes("Readable text"))
    workspace.build_lease_path.touch()

    assert claim_build_is_active(workspace) is False
    assert workspace.build_lease_path.exists()


def test_active_claim_lease_does_not_block_another_claim(monkeypatch, tmp_path: Path):
    locked = create_claim_workspace(tmp_path, "CLM-A", _pdf_bytes("First claim"))
    workspace = create_claim_workspace(tmp_path, "CLM-B", _pdf_bytes("Second claim"))
    reviewed = SimpleNamespace(manifest_path=workspace.split_dir / "claim.yaml", documents=[])
    validation = SimpleNamespace(kb_dir=workspace.private_vaults_root / "uploaded-claim-clm-b")

    monkeypatch.setattr(
        "claim2wiki.ingestion.service.materialize_reviewed_split",
        lambda *_args, **_kwargs: reviewed,
    )
    monkeypatch.setattr(
        "claim2wiki.ingestion.service.WikiBuilder",
        lambda *_args, **_kwargs: SimpleNamespace(
            build_local=lambda *_inner_args, **_inner_kwargs: validation
        ),
    )

    with _claim_build_lease(locked):
        result = build_claim(
            workspace,
            SimpleNamespace(source_sha256="b" * 64),
            [],
            None,
            NimSettings(base_url="https://nim.example/v1", api_key="secret"),
        )
        assert claim_build_is_active(locked)

    assert result == validation
    assert locked.build_lease_path.exists()
    assert not claim_build_is_active(locked)
    assert not claim_build_is_active(workspace)


def test_failed_build_records_error_and_releases_lease(monkeypatch, tmp_path: Path):
    workspace = create_claim_workspace(tmp_path, "CLM-FAIL", _pdf_bytes("Readable claim text"))

    def fail_materialize(*_args, **_kwargs):
        raise SplitterError("OCR output is insufficient")

    monkeypatch.setattr(
        "claim2wiki.ingestion.service.materialize_reviewed_split",
        fail_materialize,
    )

    with pytest.raises(SplitterError, match="OCR output is insufficient"):
        build_claim(
            workspace,
            SimpleNamespace(source_sha256="a" * 64),
            [],
            None,
            NimSettings(base_url="https://nim.example/v1", api_key="secret"),
        )

    status = load_claim_build_status(workspace)
    assert status is not None
    assert status.state == "failed"
    assert status.error == "OCR output is insufficient"
    assert status.finished_at is not None
    assert workspace.build_lease_path.exists()
    assert not claim_build_is_active(workspace)
