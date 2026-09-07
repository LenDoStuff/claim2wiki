"""Integrity-checked Claim2Wiki bundle export."""

from __future__ import annotations

from pathlib import Path

from claim2wiki.bundles.format import (
    BUNDLE_FORMAT,
    BUNDLE_VERSION,
    ClaimBundleError,
    _add_tree,
    _vault_for_wiki,
    _write_bundle,
)
from claim2wiki.claims.manifests import load_local_manifest
from claim2wiki.claims.models import LocalClaimError
from claim2wiki.ingestion.models import ClaimWorkspace
from claim2wiki.ingestion.workspace import runtime_root, workspace_for_vault
from claim2wiki.storage import sha256_file


def _export_workspace_bundle(
    wiki_name: str,
    workspace: ClaimWorkspace,
) -> Path:
    if not workspace.source_pdf.is_file():
        raise ClaimBundleError("The original combined PDF is missing")
    source_hash = sha256_file(workspace.source_pdf)
    if workspace.source_sha256 != source_hash:
        raise ClaimBundleError("Claim workspace does not match the original PDF")
    expected_wiki_name = f"uploaded-claim-{workspace.claim_slug}"
    if wiki_name != expected_wiki_name:
        raise ClaimBundleError("Uploaded wiki name does not match its claim ID")

    try:
        manifest_path = workspace.review_manifest_path
    except ValueError as exc:
        raise ClaimBundleError(str(exc)) from exc
    if manifest_path is None or not manifest_path.is_file():
        raise ClaimBundleError("Claim workspace has no reviewed manifest")
    try:
        manifest = load_local_manifest(manifest_path, workspace.claim_id)
    except LocalClaimError as exc:
        raise ClaimBundleError(str(exc)) from exc
    review_root = manifest_path.parent.resolve()
    vault_root = (workspace.private_vaults_root / wiki_name).resolve()
    if not (vault_root / "wiki" / "index.md").is_file():
        raise ClaimBundleError("The generated wiki is incomplete")

    files = {
        "claim/source/original.pdf": workspace.source_pdf.resolve(),
        "claim/review/claim.yaml": manifest_path,
    }
    for document in manifest.documents:
        relative = document.path.resolve().relative_to(review_root).as_posix()
        files[f"claim/review/{relative}"] = document.path.resolve()
        original = review_root / "original_splits" / document.path.name
        if not original.is_file():
            raise ClaimBundleError(f"Exact pre-OCR split is missing: {document.path.name}")
        files[f"claim/review/original_splits/{document.path.name}"] = original.resolve()
        viewer_pdf = vault_root / "raw" / "originals" / f"{document.wiki_stem}.pdf"
        if not viewer_pdf.is_file() or sha256_file(viewer_pdf) != sha256_file(document.path):
            raise ClaimBundleError(f"Wiki PDF viewer asset is missing: {document.path.name}")
        viewer_map = vault_root / "raw" / "pdf-maps" / f"{document.wiki_stem}.json"
        if not viewer_map.is_file():
            raise ClaimBundleError(f"Wiki PDF coordinate map is missing: {document.path.name}")
    _add_tree(files, vault_root / "wiki", "vault/wiki", suffix=".md")
    state_path = vault_root / "raw" / "editorial" / "state.json"
    if state_path.is_file():
        files["vault/raw/editorial/state.json"] = state_path
    graph_path = vault_root / "raw" / "evidence" / "graph.json"
    if graph_path.is_file():
        files["vault/raw/evidence/graph.json"] = graph_path
    _add_tree(
        files,
        vault_root / "raw" / "pdf-maps",
        "vault/raw/pdf-maps",
        suffix=".json",
    )

    descriptor = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "kind": "claim",
        "claim_id": workspace.claim_id,
        "claim_slug": workspace.claim_slug,
        "source_sha256": source_hash,
        "wiki_name": wiki_name,
    }
    export_path = workspace.exports_dir / f"{wiki_name}.claim2wiki.zip"
    return _write_bundle(files, descriptor, export_path)


def export_claim_bundle(project_root: Path, wiki_name: str) -> Path:
    """Create one portable ZIP for any claim offered by the frontend."""

    workspace = workspace_for_vault(project_root, wiki_name)
    if workspace is not None:
        return _export_workspace_bundle(wiki_name, workspace)

    vault_root = _vault_for_wiki(project_root, wiki_name)
    files: dict[str, Path] = {}
    _add_tree(files, vault_root / "wiki", "vault/wiki")
    state_path = vault_root / "raw" / "editorial" / "state.json"
    if state_path.is_file():
        files["vault/raw/editorial/state.json"] = state_path
    graph_path = vault_root / "raw" / "evidence" / "graph.json"
    if graph_path.is_file():
        files["vault/raw/evidence/graph.json"] = graph_path
    _add_tree(
        files,
        vault_root / "raw" / "originals",
        "vault/raw/originals",
        suffix=".pdf",
    )
    _add_tree(
        files,
        vault_root / "raw" / "pdf-maps",
        "vault/raw/pdf-maps",
        suffix=".json",
    )
    descriptor = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "kind": "vault",
        "wiki_name": wiki_name,
    }
    export_path = (
        runtime_root(project_root)
        / "exports"
        / f"{wiki_name}.claim2wiki.zip"
    )
    return _write_bundle(files, descriptor, export_path)
