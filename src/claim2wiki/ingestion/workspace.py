"""Creation and persistence of private claim workspaces."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import BinaryIO

from claim2wiki.claims.manifests import slug
from claim2wiki.ingestion.models import ClaimWorkspace
from claim2wiki.splitter.models import SplitterError
from claim2wiki.splitter.pdf import MAX_UPLOAD_BYTES, inspect_pdf, inspect_pdf_bytes
from claim2wiki.storage import atomic_write_text, sha256_file

WORKSPACE_VERSION = 2
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def runtime_root(project_root: Path) -> Path:
    return project_root.resolve() / ".claim2wiki"


def private_vaults_root(project_root: Path) -> Path:
    return runtime_root(project_root) / "vaults"


def _content_bytes(content: bytes | bytearray | BinaryIO) -> bytes:
    if isinstance(content, (bytes, bytearray)):
        return bytes(content)
    value = content.read()
    if not isinstance(value, bytes):
        raise SplitterError("Uploaded PDF stream did not return bytes")
    return value


def _relative_path(value: object, *, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SplitterError(f"Claim workspace {label} is invalid")
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise SplitterError(f"Claim workspace {label} is unsafe")
    return path.as_posix()


def _workspace_payload(workspace: ClaimWorkspace) -> dict[str, object]:
    return {
        "version": WORKSPACE_VERSION,
        "claim_id": workspace.claim_id,
        "claim_slug": workspace.claim_slug,
        "source_sha256": workspace.source_sha256,
        "review_manifest": workspace.review_manifest,
        "wiki_name": workspace.wiki_name,
        "imported_bundle_sha256": workspace.imported_bundle_sha256,
    }


def write_claim_workspace(workspace: ClaimWorkspace) -> None:
    atomic_write_text(
        workspace.state_path,
        json.dumps(_workspace_payload(workspace), indent=2) + "\n",
    )


def load_claim_workspace(project_root: Path, claim_slug: str) -> ClaimWorkspace:
    project_root = project_root.resolve()
    unsafe_slug = (
        not claim_slug
        or Path(claim_slug).name != claim_slug
        or slug(claim_slug, fallback="claim") != claim_slug
    )
    if unsafe_slug:
        raise SplitterError("Claim workspace slug is unsafe")
    root = runtime_root(project_root) / "claims" / claim_slug
    path = root / "claim.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitterError(f"Claim workspace is invalid: {path}") from exc
    expected = {
        "version",
        "claim_id",
        "claim_slug",
        "source_sha256",
        "review_manifest",
        "wiki_name",
        "imported_bundle_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected or value.get("version") != 2:
        raise SplitterError("Claim workspace must use schema version 2")
    claim_id = value.get("claim_id")
    stored_slug = value.get("claim_slug")
    source_hash = value.get("source_sha256")
    wiki_name = value.get("wiki_name")
    imported_hash = value.get("imported_bundle_sha256")
    if (
        not isinstance(claim_id, str)
        or not claim_id.strip()
        or stored_slug != claim_slug
        or slug(claim_id, fallback="claim") != claim_slug
        or not isinstance(source_hash, str)
        or _SHA256_RE.fullmatch(source_hash) is None
        or (
            wiki_name is not None
            and (not isinstance(wiki_name, str) or Path(wiki_name).name != wiki_name)
        )
        or (
            imported_hash is not None
            and (not isinstance(imported_hash, str) or _SHA256_RE.fullmatch(imported_hash) is None)
        )
    ):
        raise SplitterError("Claim workspace identity is invalid")
    return ClaimWorkspace(
        project_root=project_root,
        claim_id=claim_id,
        claim_slug=claim_slug,
        source_sha256=source_hash,
        review_manifest=_relative_path(value.get("review_manifest"), label="review manifest"),
        wiki_name=wiki_name,
        imported_bundle_sha256=imported_hash,
    )


def create_claim_workspace(
    project_root: Path,
    claim_id: str,
    content: bytes | bytearray | BinaryIO,
) -> ClaimWorkspace:
    """Validate and atomically persist one upload without trusting its filename."""

    project_root = project_root.resolve()
    clean_id = claim_id.strip()
    if not clean_id:
        raise SplitterError("Claim ID must not be empty")
    claim_slug = slug(clean_id, fallback="claim")
    data = _content_bytes(content)
    if not data:
        raise SplitterError("Uploaded PDF is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise SplitterError("Uploaded PDF exceeds the 500 MB limit")
    inspect_pdf_bytes(data, enforce_upload_limits=True)
    source_hash = hashlib.sha256(data).hexdigest()
    state_path = runtime_root(project_root) / "claims" / claim_slug / "claim.json"
    if state_path.is_file():
        workspace = load_claim_workspace(project_root, claim_slug)
        if workspace.claim_id != clean_id or workspace.source_sha256 != source_hash:
            raise SplitterError(
                "This claim ID already belongs to a different uploaded PDF; use another ID"
            )
        if not workspace.source_pdf.is_file():
            raise SplitterError(f"Stored PDF is missing for claim {clean_id!r}")
        if sha256_file(workspace.source_pdf) != source_hash:
            raise SplitterError(f"Stored PDF is corrupted for claim {clean_id!r}")
        inspect_pdf(workspace.source_pdf, enforce_upload_limits=True)
        return workspace

    workspace = ClaimWorkspace(project_root, clean_id, claim_slug, source_hash)
    workspace.source_pdf.parent.mkdir(parents=True, exist_ok=True)
    temporary = workspace.source_pdf.with_suffix(".pdf.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(workspace.source_pdf)
    finally:
        temporary.unlink(missing_ok=True)
    write_claim_workspace(workspace)
    return workspace


def complete_claim_workspace(
    workspace: ClaimWorkspace,
    *,
    review_manifest: Path,
    wiki_name: str,
    imported_bundle_sha256: str | None = None,
) -> ClaimWorkspace:
    try:
        relative = review_manifest.resolve().relative_to(workspace.root.resolve()).as_posix()
    except ValueError as exc:
        raise SplitterError("Review manifest escapes its claim workspace") from exc
    if Path(wiki_name).name != wiki_name:
        raise SplitterError("Generated wiki name is unsafe")
    if imported_bundle_sha256 is not None and _SHA256_RE.fullmatch(imported_bundle_sha256) is None:
        raise SplitterError("Imported bundle hash is invalid")
    updated = replace(
        workspace,
        review_manifest=relative,
        wiki_name=wiki_name,
        imported_bundle_sha256=imported_bundle_sha256,
    )
    write_claim_workspace(updated)
    return updated


def workspace_for_vault(project_root: Path, wiki_name: str) -> ClaimWorkspace | None:
    claims_root = runtime_root(project_root) / "claims"
    if not claims_root.is_dir():
        return None
    matches = []
    for path in sorted(claims_root.glob("*/claim.json")):
        workspace = load_claim_workspace(project_root, path.parent.name)
        if workspace.wiki_name == wiki_name:
            matches.append(workspace)
    if len(matches) > 1:
        raise SplitterError(f"More than one claim workspace uses wiki {wiki_name!r}")
    return matches[0] if matches else None


__all__ = [
    "WORKSPACE_VERSION",
    "complete_claim_workspace",
    "create_claim_workspace",
    "load_claim_workspace",
    "private_vaults_root",
    "runtime_root",
    "workspace_for_vault",
    "write_claim_workspace",
]
