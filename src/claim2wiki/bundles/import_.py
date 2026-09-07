"""Validate and atomically import Claim2Wiki bundle v2 archives."""

from __future__ import annotations

import codecs
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path
from typing import BinaryIO

import yaml

from claim2wiki.bundles.format import (
    _SHA256_RE,
    BUNDLE_FORMAT,
    BUNDLE_VERSION,
    MAX_BUNDLE_BYTES,
    MAX_BUNDLE_FILES,
    ClaimBundleError,
    ImportedClaimBundle,
    _safe_member,
    _safe_vault_name,
)
from claim2wiki.claims.evidence_models import EvidenceGraph
from claim2wiki.claims.manifests import load_local_manifest, slug
from claim2wiki.claims.models import EditorialState, LocalClaimError
from claim2wiki.ingestion.workspace import (
    complete_claim_workspace,
    create_claim_workspace,
    private_vaults_root,
    runtime_root,
)
from claim2wiki.splitter.models import SplitterError
from claim2wiki.storage import sha256_file


def _bundle_stream(content: bytes | bytearray | BinaryIO) -> BinaryIO:
    if isinstance(content, (bytes, bytearray)):
        return io.BytesIO(bytes(content))
    try:
        content.seek(0)
    except (AttributeError, OSError) as exc:
        raise ClaimBundleError("Imported claim bundle must be seekable") from exc
    return content


def _bundle_sha256(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    stream.seek(0)
    return digest.hexdigest()


def _validate_descriptor(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or value.get("format") != BUNDLE_FORMAT:
        raise ClaimBundleError("This ZIP is not a Claim2Wiki bundle")
    if value.get("version") != BUNDLE_VERSION:
        raise ClaimBundleError("Unsupported Claim2Wiki bundle version")
    kind = value.get("kind")
    wiki_name = value.get("wiki_name")
    files = value.get("files")
    if kind not in {"claim", "vault"}:
        raise ClaimBundleError("Unsupported Claim2Wiki bundle kind")
    if not isinstance(wiki_name, str):
        raise ClaimBundleError("Bundle wiki name is missing")
    _safe_vault_name(wiki_name)
    if not isinstance(files, dict) or not files:
        raise ClaimBundleError("Bundle file index is missing")
    if any(
        not isinstance(name, str)
        or not isinstance(digest, str)
        or not _SHA256_RE.fullmatch(digest)
        for name, digest in files.items()
    ):
        raise ClaimBundleError("Bundle file index contains invalid hashes")
    if kind == "claim":
        claim_id = value.get("claim_id")
        claim_slug = value.get("claim_slug")
        source_hash = value.get("source_sha256")
        if not isinstance(claim_id, str) or not claim_id.strip():
            raise ClaimBundleError("Bundle claim ID is missing")
        if claim_slug != slug(claim_id.strip(), fallback="claim"):
            raise ClaimBundleError("Bundle claim slug does not match its claim ID")
        if not isinstance(source_hash, str) or not _SHA256_RE.fullmatch(source_hash):
            raise ClaimBundleError("Bundle source hash is invalid")
        if wiki_name != f"uploaded-claim-{claim_slug}":
            raise ClaimBundleError("Bundle wiki name does not match its claim ID")
    return value


def _validate_manifest(data: bytes, members: set[str]) -> None:
    try:
        manifest = yaml.safe_load(data.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ClaimBundleError("Bundle claim.yaml is invalid") from exc
    documents = manifest.get("documents") if isinstance(manifest, dict) else None
    if (
        not isinstance(manifest, dict)
        or manifest.get("version") != 1
        or not isinstance(documents, list)
        or not documents
    ):
        raise ClaimBundleError("Bundle claim.yaml must be a non-empty version-1 manifest")
    seen = set()
    for item in documents:
        raw_path = item.get("path") if isinstance(item, dict) else None
        if not isinstance(raw_path, str):
            raise ClaimBundleError("Bundle claim.yaml contains an invalid document path")
        path = _safe_member(raw_path)
        if path.parts[0] != "documents" or path.suffix.casefold() != ".pdf":
            raise ClaimBundleError("Bundle manifest documents must be PDFs under documents/")
        if path.as_posix() in seen:
            raise ClaimBundleError("Bundle claim.yaml lists a document twice")
        seen.add(path.as_posix())
        if f"claim/review/{path.as_posix()}" not in members:
            raise ClaimBundleError(f"Bundle is missing reviewed split {path.name}")
        if f"claim/review/original_splits/{path.name}" not in members:
            raise ClaimBundleError(f"Bundle is missing exact pre-OCR split {path.name}")


def _member_target(
    name: str,
    *,
    import_root: Path,
    vault_root: Path,
) -> Path | None:
    path = _safe_member(name)
    if name == "claim/source/original.pdf":
        return None
    if path.parts[:2] == ("claim", "review"):
        allowed = name == "claim/review/claim.yaml" or (
            len(path.parts) == 4
            and path.parts[2] in {"documents", "original_splits"}
            and path.suffix.casefold() == ".pdf"
        )
        if not allowed:
            raise ClaimBundleError(f"Unsupported bundle path: {name!r}")
        target = (import_root / Path(*path.parts[2:])).resolve()
        root = import_root.resolve()
    elif path.parts[0] == "vault":
        allowed = (
            name == "vault/raw/evidence/graph.json"
            or name == "vault/raw/editorial/state.json"
            or
            len(path.parts) >= 3
            and path.parts[1] == "wiki"
            or (
                len(path.parts) == 4
                and path.parts[1:3] == ("raw", "originals")
                and path.suffix.casefold() == ".pdf"
            )
            or (
                len(path.parts) == 4
                and path.parts[1:3] == ("raw", "pdf-maps")
                and path.suffix.casefold() == ".json"
            )
        )
        if not allowed:
            raise ClaimBundleError(f"Unsupported bundle path: {name!r}")
        target = (vault_root / Path(*path.parts[1:])).resolve()
        root = vault_root.resolve()
    else:
        raise ClaimBundleError(f"Unsupported bundle path: {name!r}")
    if not target.is_relative_to(root):
        raise ClaimBundleError(f"Unsafe bundle path: {name!r}")
    return target


def import_claim_bundle(
    project_root: Path,
    content: bytes | bytearray | BinaryIO,
) -> ImportedClaimBundle:
    """Validate and restore one exported claim without unsafe overwrites."""

    stream = _bundle_stream(content)
    bundle_hash = _bundle_sha256(stream)
    try:
        archive = zipfile.ZipFile(stream)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ClaimBundleError("Imported file is not a valid ZIP bundle") from exc
    with archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        names = [info.filename for info in infos]
        if (
            len(infos) > MAX_BUNDLE_FILES
            or sum(info.file_size for info in infos) > MAX_BUNDLE_BYTES
        ):
            raise ClaimBundleError("Claim bundle exceeds the import safety limits")
        if len(names) != len(set(names)) or len(names) != len(
            {name.casefold() for name in names}
        ):
            raise ClaimBundleError("Claim bundle contains duplicate paths")
        for info in infos:
            _safe_member(info.filename)
            if info.flag_bits & 0x1:
                raise ClaimBundleError("Encrypted ZIP members are not supported")
        if "bundle.json" not in names:
            raise ClaimBundleError("Claim bundle is missing bundle.json")
        try:
            descriptor = _validate_descriptor(json.loads(archive.read("bundle.json")))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ClaimBundleError("Bundle descriptor is invalid JSON") from exc
        file_hashes = descriptor["files"]
        assert isinstance(file_hashes, dict)
        member_names = set(names) - {"bundle.json"}
        if member_names != set(file_hashes):
            raise ClaimBundleError("Bundle contents do not match its file index")
        kind = str(descriptor["kind"])
        wiki_name = str(descriptor["wiki_name"])
        required = {"vault/wiki/index.md"}
        if kind == "claim":
            required.update({"claim/source/original.pdf", "claim/review/claim.yaml"})
        elif any(not name.startswith("vault/") for name in member_names):
            raise ClaimBundleError("Vault bundles may only contain readable wiki files")
        if not required.issubset(member_names):
            raise ClaimBundleError("Bundle is missing required claim files")
        if kind == "claim":
            import_root = (
                runtime_root(project_root)
                / "claims"
                / str(descriptor["claim_slug"])
                / "split"
                / "imports"
                / bundle_hash
            ).resolve()
        else:
            import_root = (
                runtime_root(project_root) / "imports" / wiki_name
            ).resolve()
            normal_vault = (project_root.resolve() / "wikis" / wiki_name).resolve()
            if (normal_vault / "wiki" / "index.md").is_file():
                raise ClaimBundleError(
                    f"A normal wiki named {wiki_name!r} already exists in this session"
                )
        vault_root = (private_vaults_root(project_root) / wiki_name).resolve()
        targets = {
            name: target
            for name in sorted(member_names)
            if (
                target := _member_target(
                    name,
                    import_root=import_root,
                    vault_root=vault_root,
                )
            )
            is not None
        }
        if len({str(target).casefold() for target in targets.values()}) != len(targets):
            raise ClaimBundleError("Claim bundle contains duplicate destination paths")
        for name, expected_hash in file_hashes.items():
            digest = hashlib.sha256()
            decoder = (
                codecs.getincrementaldecoder("utf-8")()
                if name.startswith("vault/wiki/") and name.casefold().endswith(".md")
                else None
            )
            try:
                with archive.open(name) as member:
                    for chunk in iter(lambda: member.read(1024 * 1024), b""):
                        digest.update(chunk)
                        if decoder is not None:
                            decoder.decode(chunk)
                if decoder is not None:
                    decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                raise ClaimBundleError(f"Bundle Markdown is not valid UTF-8: {name}") from exc
            if digest.hexdigest() != expected_hash:
                raise ClaimBundleError(f"Bundle file failed integrity validation: {name}")
        source_data = None
        if "vault/raw/editorial/state.json" in member_names:
            try:
                state = EditorialState.model_validate_json(
                    archive.read("vault/raw/editorial/state.json")
                )
                if kind == "claim" and state.claim_id != descriptor["claim_id"]:
                    raise ValueError("Editorial state belongs to a different claim")
            except ValueError as exc:
                raise ClaimBundleError(f"Bundle editorial state is invalid: {exc}") from exc
        if "vault/raw/evidence/graph.json" in member_names:
            try:
                graph = EvidenceGraph.model_validate_json(
                    archive.read("vault/raw/evidence/graph.json")
                )
                if kind == "claim" and graph.claim_id != descriptor["claim_id"]:
                    raise ValueError("Evidence graph belongs to a different claim")
            except ValueError as exc:
                raise ClaimBundleError(f"Bundle evidence graph is invalid: {exc}") from exc
        if kind == "claim":
            source_data = archive.read("claim/source/original.pdf")
            if hashlib.sha256(source_data).hexdigest() != descriptor["source_sha256"]:
                raise ClaimBundleError("Bundle source PDF does not match its declared hash")
            _validate_manifest(archive.read("claim/review/claim.yaml"), member_names)

        for name, target in targets.items():
            if target.exists() and not target.is_file():
                raise ClaimBundleError(f"Import path is not a file: {target.name}")
            if target.is_file() and sha256_file(target) != file_hashes[name]:
                raise ClaimBundleError(f"Import would replace a different file: {target.name}")

        workspace = None
        if kind == "claim":
            assert source_data is not None
            try:
                workspace = create_claim_workspace(
                    project_root,
                    str(descriptor["claim_id"]),
                    source_data,
                )
            except SplitterError as exc:
                raise ClaimBundleError(str(exc)) from exc
        for name, target in targets.items():
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".tmp")
            try:
                with archive.open(name) as member, temporary.open("wb") as output:
                    for chunk in iter(lambda: member.read(1024 * 1024), b""):
                        output.write(chunk)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)

    if kind == "vault":
        return ImportedClaimBundle(workspace=None, manifest_path=None, wiki_name=wiki_name)

    assert workspace is not None
    manifest_path = import_root / "claim.yaml"
    try:
        manifest = load_local_manifest(manifest_path, workspace.claim_id)
    except LocalClaimError as exc:
        raise ClaimBundleError(str(exc)) from exc
    originals_root = vault_root / "raw" / "originals"
    for document in manifest.documents:
        target = originals_root / f"{document.wiki_stem}.pdf"
        if target.is_file():
            if sha256_file(target) != sha256_file(document.path):
                raise ClaimBundleError(
                    f"Import would replace a different PDF viewer asset: {target.name}"
                )
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".pdf.tmp")
        try:
            shutil.copyfile(document.path, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    workspace = complete_claim_workspace(
        workspace,
        review_manifest=manifest_path,
        wiki_name=wiki_name,
        imported_bundle_sha256=bundle_hash,
    )
    return ImportedClaimBundle(
        workspace=workspace,
        manifest_path=manifest_path,
        wiki_name=wiki_name,
    )
