from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pymupdf
import pytest
import yaml

from claim2wiki.bundles import ClaimBundleError, export_claim_bundle, import_claim_bundle
from claim2wiki.claims.manifests import load_local_manifest
from claim2wiki.ingestion import create_claim_workspace, private_vaults_root
from claim2wiki.ingestion.workspace import complete_claim_workspace
from claim2wiki.wiki.catalog import discover_vaults


def _pdf_bytes(text: str) -> bytes:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 520, 500),
        text + " Detailed claim material. " * 10,
        fontsize=11,
    )
    content = pdf.tobytes()
    pdf.close()
    return content


def _write(path: Path, content: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def _bundle_bytes(members: dict[str, bytes], descriptor: dict[str, object]) -> bytes:
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr("bundle.json", json.dumps(descriptor))
    return stream.getvalue()


def _vault_bundle(members: dict[str, bytes]) -> bytes:
    return _bundle_bytes(members, {
        "format": "claim2wiki-bundle",
        "version": 2,
        "kind": "vault",
        "wiki_name": "audit-vault",
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in members.items()},
    })


@pytest.mark.parametrize("alias", [
    "vault/wiki/./index.md",
    "vault/wiki//index.md",
    "vault/wiki/index.md.",
    "vault/wiki/index.md ",
    "vault/wiki/index.md:stream",
    "vault/wiki/CON.md",
])
def test_bundle_rejects_path_aliases_before_writing(tmp_path: Path, alias: str):
    bundle = _vault_bundle({"vault/wiki/index.md": b"# Expected\n", alias: b"# Alias\n"})
    with pytest.raises(ClaimBundleError, match="Unsafe bundle path"):
        import_claim_bundle(tmp_path, bundle)
    assert not (tmp_path / ".claim2wiki").exists()


@pytest.mark.parametrize("name", ["vault/wiki/index.md", "vault/wiki/sources/report.md"])
@pytest.mark.parametrize("invalid", [b"\xff\xfeInvalid", b"# Truncated \xc3"])
def test_bundle_rejects_invalid_markdown_before_writing(tmp_path: Path, name, invalid):
    members = {"vault/wiki/index.md": b"# Valid index\n", name: invalid}
    with pytest.raises(ClaimBundleError, match="UTF-8"):
        import_claim_bundle(tmp_path, _vault_bundle(members))
    assert not (tmp_path / ".claim2wiki").exists()


def test_bundle_accepts_utf8_character_crossing_read_boundary(tmp_path: Path):
    content = b"# " + b"a" * (1024 * 1024 - 3) + "ä\n".encode()
    imported = import_claim_bundle(tmp_path, _vault_bundle({"vault/wiki/index.md": content}))
    index = private_vaults_root(tmp_path) / imported.wiki_name / "wiki" / "index.md"
    assert index.read_bytes() == content


def test_invalid_evidence_graph_is_rejected_before_import(tmp_path: Path):
    bundle = _vault_bundle({
        "vault/wiki/index.md": b"# Claim\n",
        "vault/raw/evidence/graph.json": b'{"schema_version": 999}',
    })
    with pytest.raises(ClaimBundleError, match="evidence graph is invalid"):
        import_claim_bundle(tmp_path, bundle)
    assert not (tmp_path / ".claim2wiki").exists()


def test_invalid_editorial_state_is_rejected_before_import(tmp_path: Path):
    bundle = _vault_bundle({
        "vault/wiki/index.md": b"# Claim\n",
        "vault/raw/editorial/state.json": b'{"schema_version": 999}',
    })
    with pytest.raises(ClaimBundleError, match="editorial state is invalid"):
        import_claim_bundle(tmp_path, bundle)
    assert not (tmp_path / ".claim2wiki").exists()


def _make_exportable_claim(project_root: Path) -> tuple[str, bytes]:
    source = _pdf_bytes("Combined source")
    workspace = create_claim_workspace(project_root, "CLM-BUNDLE", source)
    split_pdf = _pdf_bytes("Reviewed searchable split")
    exact_pdf = _pdf_bytes("Exact pre-OCR split")
    review_root = workspace.split_dir / "reviews" / "fixture"
    document_name = "001-reviewed-letter.pdf"
    _write(review_root / "documents" / document_name, split_pdf)
    _write(review_root / "original_splits" / document_name, exact_pdf)
    _write(
        review_root / "claim.yaml",
        yaml.safe_dump(
            {
                "version": 1,
                "documents": [
                    {
                        "path": f"documents/{document_name}",
                        "title": "Reviewed Letter",
                        "split_category": "communications",
                        "source_pages": {"start": 1, "end": 1},
                        "combined_source_sha256": hashlib.sha256(source).hexdigest(),
                        "ocr_applied": True,
                    }
                ],
            },
            sort_keys=False,
        ),
    )
    wiki_name = "uploaded-claim-clm-bundle"
    vault = private_vaults_root(project_root) / wiki_name
    manifest = load_local_manifest(review_root / "claim.yaml", workspace.claim_id)
    wiki_stem = manifest.documents[0].wiki_stem
    _write(
        vault / "wiki" / "index.md",
        "---\nclaim_id: CLM-BUNDLE\n---\n# Portable Claim\n",
    )
    _write(vault / "wiki" / "summaries" / "001.md", "# Reviewed Letter\n")
    _write(vault / "raw" / "originals" / f"{wiki_stem}.pdf", split_pdf)
    _write(vault / "raw" / "pdf-maps" / f"{wiki_stem}.json", '{"version": 1}\n')
    complete_claim_workspace(
        workspace,
        review_manifest=review_root / "claim.yaml",
        wiki_name=wiki_name,
    )
    return wiki_name, source


def test_claim_bundle_round_trip_restores_splits_wiki_and_assets(tmp_path: Path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    wiki_name, source = _make_exportable_claim(source_root)

    bundle_path = export_claim_bundle(source_root, wiki_name)
    with zipfile.ZipFile(bundle_path) as archive:
        names = set(archive.namelist())
        descriptor = json.loads(archive.read("bundle.json"))

    assert descriptor["version"] == 2
    assert descriptor["source_sha256"] == hashlib.sha256(source).hexdigest()
    assert {
        "claim/source/original.pdf",
        "claim/review/claim.yaml",
        "claim/review/documents/001-reviewed-letter.pdf",
        "claim/review/original_splits/001-reviewed-letter.pdf",
        "vault/wiki/index.md",
    }.issubset(names)
    assert len([name for name in names if name.startswith("vault/raw/pdf-maps/")]) == 1
    assert not any(name.startswith("vault/raw/originals/") for name in names)

    bundle_bytes = bundle_path.read_bytes()
    imported = import_claim_bundle(target_root, bundle_bytes)
    repeated = import_claim_bundle(target_root, bundle_bytes)

    assert repeated == imported
    assert imported.workspace.imported_bundle_sha256 == hashlib.sha256(bundle_bytes).hexdigest()
    assert imported.workspace.source_pdf.read_bytes() == source
    assert (imported.manifest_path.parent / "documents" / "001-reviewed-letter.pdf").is_file()
    assert (
        imported.manifest_path.parent / "original_splits" / "001-reviewed-letter.pdf"
    ).is_file()
    imported_vault = private_vaults_root(target_root) / wiki_name
    assert (imported_vault / "wiki" / "index.md").is_file()
    imported_manifest = load_local_manifest(
        imported.manifest_path,
        imported.workspace.claim_id,
    )
    imported_stem = imported_manifest.documents[0].wiki_stem
    assert (imported_vault / "raw" / "originals" / f"{imported_stem}.pdf").is_file()
    assert [vault.name for vault in discover_vaults(target_root)] == [wiki_name]
    assert export_claim_bundle(target_root, wiki_name).is_file()


def test_standard_dropdown_vault_round_trip(tmp_path: Path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    wiki_name = "claim-v2-portable"
    vault = source_root / "wikis" / wiki_name
    pdf = _pdf_bytes("Portable source document")
    _write(
        vault / "wiki" / "index.md",
        "---\nclaim_id: PORTABLE-1\n---\n# Portable claim\n",
    )
    _write(vault / "wiki" / "summaries" / "001.md", "# Portable summary\n")
    _write(vault / "wiki" / "assets" / "diagram.png", b"image asset")
    _write(vault / "raw" / "originals" / "001.pdf", pdf)
    _write(vault / "raw" / "pdf-maps" / "001.json", '{"version": 1}\n')
    _write(vault / ".env", "SECRET=not-exported\n")
    _write(vault / "raw" / "documents" / "checkpoint.md", "not portable\n")

    bundle_path = export_claim_bundle(source_root, wiki_name)
    with zipfile.ZipFile(bundle_path) as archive:
        names = set(archive.namelist())
        descriptor = json.loads(archive.read("bundle.json"))

    assert descriptor["kind"] == "vault"
    assert {
        "vault/wiki/index.md",
        "vault/wiki/summaries/001.md",
        "vault/wiki/assets/diagram.png",
        "vault/raw/originals/001.pdf",
        "vault/raw/pdf-maps/001.json",
    }.issubset(names)
    assert all(".env" not in name and "raw/documents" not in name for name in names)

    imported = import_claim_bundle(target_root, bundle_path.read_bytes())
    repeated = import_claim_bundle(target_root, bundle_path.read_bytes())

    assert repeated == imported
    assert imported.workspace is None
    assert imported.manifest_path is None
    imported_vault = private_vaults_root(target_root) / wiki_name
    assert (imported_vault / "wiki" / "index.md").is_file()
    assert (imported_vault / "raw" / "originals" / "001.pdf").read_bytes() == pdf
    assert (imported_vault / "wiki" / "assets" / "diagram.png").read_bytes() == b"image asset"
    assert [vault.name for vault in discover_vaults(target_root)] == [wiki_name]
    assert export_claim_bundle(target_root, wiki_name).is_file()


def test_bundle_import_rejects_a_claim_id_collision(tmp_path: Path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    wiki_name, _ = _make_exportable_claim(source_root)
    bundle = export_claim_bundle(source_root, wiki_name).read_bytes()
    create_claim_workspace(target_root, "CLM-BUNDLE", _pdf_bytes("Different source"))

    with pytest.raises(ClaimBundleError, match="different uploaded PDF"):
        import_claim_bundle(target_root, bundle)


def test_vault_bundle_import_rejects_conflicting_private_vault(tmp_path: Path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    wiki_name = "conflicting-vault"
    _write(source_root / "wikis" / wiki_name / "wiki" / "index.md", "# Source vault\n")
    existing = private_vaults_root(target_root) / wiki_name / "wiki" / "index.md"
    _write(existing, "# Existing vault\n")
    bundle = export_claim_bundle(source_root, wiki_name).read_bytes()

    with pytest.raises(ClaimBundleError, match="replace a different file"):
        import_claim_bundle(target_root, bundle)

    assert existing.read_text(encoding="utf-8") == "# Existing vault\n"


def test_bundle_import_rejects_path_traversal_before_writing(tmp_path: Path):
    source = _pdf_bytes("Source")
    manifest = b"version: 1\ndocuments:\n  - path: documents/001.pdf\n"
    members = {
        "claim/source/original.pdf": source,
        "claim/review/claim.yaml": manifest,
        "claim/review/documents/001.pdf": source,
        "claim/review/original_splits/001.pdf": source,
        "vault/wiki/index.md": b"# Claim\n",
        "../outside.txt": b"unsafe",
    }
    descriptor = {
        "format": "claim2wiki-bundle",
        "version": 2,
        "kind": "claim",
        "claim_id": "CLM-TRAVERSAL",
        "claim_slug": "clm-traversal",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "wiki_name": "uploaded-claim-clm-traversal",
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in members.items()},
    }
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr("bundle.json", json.dumps(descriptor))

    with pytest.raises(ClaimBundleError, match="Unsafe bundle path"):
        import_claim_bundle(tmp_path, stream.getvalue())

    assert not (tmp_path / "outside.txt").exists()
    assert not (tmp_path / ".claim2wiki").exists()


def test_bundle_import_rejects_unsupported_content_before_writing(tmp_path: Path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    wiki_name, _ = _make_exportable_claim(source_root)
    bundle_path = export_claim_bundle(source_root, wiki_name)
    with zipfile.ZipFile(bundle_path) as source_archive:
        members = {
            name: source_archive.read(name) for name in source_archive.namelist()
        }
    descriptor = json.loads(members.pop("bundle.json"))
    members["vault/private-token.txt"] = b"must not be restored"
    descriptor["files"]["vault/private-token.txt"] = hashlib.sha256(
        members["vault/private-token.txt"]
    ).hexdigest()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr("bundle.json", json.dumps(descriptor))

    with pytest.raises(ClaimBundleError, match="Unsupported bundle path"):
        import_claim_bundle(target_root, stream.getvalue())

    assert not (target_root / ".claim2wiki").exists()


def test_bundle_import_rejects_v1_before_writing(tmp_path: Path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    wiki_name, _ = _make_exportable_claim(source_root)
    with zipfile.ZipFile(export_claim_bundle(source_root, wiki_name)) as archive:
        members = {
            name: archive.read(name)
            for name in archive.namelist()
            if name != "bundle.json"
        }
        descriptor = json.loads(archive.read("bundle.json"))
    descriptor["version"] = 1

    with pytest.raises(ClaimBundleError, match="Unsupported Claim2Wiki bundle version"):
        import_claim_bundle(target_root, _bundle_bytes(members, descriptor))

    assert not (target_root / ".claim2wiki").exists()


def test_bundle_import_rejects_corrupt_member_before_writing(tmp_path: Path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    wiki_name, _ = _make_exportable_claim(source_root)
    with zipfile.ZipFile(export_claim_bundle(source_root, wiki_name)) as archive:
        members = {
            name: archive.read(name)
            for name in archive.namelist()
            if name != "bundle.json"
        }
        descriptor = json.loads(archive.read("bundle.json"))
    members["vault/wiki/index.md"] = b"corrupted"

    with pytest.raises(ClaimBundleError, match="integrity validation"):
        import_claim_bundle(target_root, _bundle_bytes(members, descriptor))

    assert not (target_root / ".claim2wiki").exists()


def test_bundle_import_rejects_duplicate_member_names(tmp_path: Path):
    descriptor = {
        "format": "claim2wiki-bundle",
        "version": 2,
        "kind": "vault",
        "wiki_name": "duplicate-vault",
        "files": {"vault/wiki/index.md": hashlib.sha256(b"# Vault\n").hexdigest()},
    }
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("vault/wiki/index.md", b"# Vault\n")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("vault/wiki/index.md", b"# Vault\n")
        archive.writestr("bundle.json", json.dumps(descriptor))

    with pytest.raises(ClaimBundleError, match="duplicate paths"):
        import_claim_bundle(tmp_path, stream.getvalue())

    assert not (tmp_path / ".claim2wiki").exists()


def test_bundle_import_rejects_encrypted_members(tmp_path: Path):
    member = b"# Vault\n"
    descriptor = {
        "format": "claim2wiki-bundle",
        "version": 2,
        "kind": "vault",
        "wiki_name": "encrypted-vault",
        "files": {"vault/wiki/index.md": hashlib.sha256(member).hexdigest()},
    }
    archive_data = bytearray(
        _bundle_bytes({"vault/wiki/index.md": member}, descriptor)
    )
    local = archive_data.index(b"PK\x03\x04")
    central = archive_data.index(b"PK\x01\x02")
    archive_data[local + 6] |= 0x01
    archive_data[central + 8] |= 0x01

    with pytest.raises(ClaimBundleError, match="Encrypted ZIP members"):
        import_claim_bundle(tmp_path, bytes(archive_data))

    assert not (tmp_path / ".claim2wiki").exists()
