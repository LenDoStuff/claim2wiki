"""Portable, integrity-checked claim bundle format."""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from claim2wiki.ingestion.models import ClaimWorkspace
from claim2wiki.ingestion.workspace import private_vaults_root
from claim2wiki.storage import sha256_file

BUNDLE_FORMAT = "claim2wiki-bundle"
BUNDLE_VERSION = 2
MAX_BUNDLE_FILES = 100_000
MAX_BUNDLE_BYTES = 2 * 1024 * 1024 * 1024
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RESERVED_FILENAME_RE = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", re.I)


class ClaimBundleError(RuntimeError):
    """Raised when a claim bundle cannot be safely exported or imported."""


@dataclass(frozen=True)
class ImportedClaimBundle:
    workspace: ClaimWorkspace | None
    manifest_path: Path | None
    wiki_name: str


def _safe_member(name: str) -> PurePosixPath:
    if "\\" in name or re.match(r"^[A-Za-z]:", name):
        raise ClaimBundleError(f"Unsafe bundle path: {name!r}")
    path = PurePosixPath(name)
    # PurePosixPath removes dot segments and repeated separators. Validate the
    # original spelling, including Windows aliases, before that normalization.
    if path.is_absolute() or any(
        part in {"", ".", ".."}
        or part.endswith((".", " "))
        or re.search(r'[<>:"|?*\x00-\x1f]', part)
        or _RESERVED_FILENAME_RE.fullmatch(part)
        for part in name.split("/")
    ):
        raise ClaimBundleError(f"Unsafe bundle path: {name!r}")
    return path


def _safe_vault_name(name: str) -> str:
    path = _safe_member(name)
    if len(path.parts) != 1 or name in {"bundle.json", ".claim2wiki"}:
        raise ClaimBundleError(f"Invalid wiki vault name: {name!r}")
    return name


def _vault_for_wiki(project_root: Path, wiki_name: str) -> Path:
    safe_name = _safe_vault_name(wiki_name)
    roots = (project_root.resolve() / "wikis", private_vaults_root(project_root))
    candidates = [
        (root / safe_name).resolve()
        for root in roots
        if (root / safe_name / "wiki" / "index.md").is_file()
        and (root / safe_name).resolve().is_relative_to(root.resolve())
    ]
    if not candidates:
        raise ClaimBundleError(f"No readable wiki vault was found for {wiki_name!r}")
    if len(candidates) > 1:
        raise ClaimBundleError(f"More than one wiki vault is named {wiki_name!r}")
    return candidates[0]


def _add_tree(
    files: dict[str, Path],
    root: Path,
    archive_root: str,
    *,
    suffix: str | None = None,
) -> None:
    if not root.is_dir():
        return
    for path in sorted(
        item
        for item in root.rglob("*")
        if item.is_file() and (suffix is None or item.suffix.casefold() == suffix)
    ):
        relative = path.resolve().relative_to(root.resolve()).as_posix()
        files[f"{archive_root}/{relative}"] = path.resolve()


def _write_bundle(
    files: dict[str, Path],
    descriptor: dict[str, object],
    export_path: Path,
) -> Path:
    if len(files) > MAX_BUNDLE_FILES or sum(path.stat().st_size for path in files.values()) > (
        MAX_BUNDLE_BYTES
    ):
        raise ClaimBundleError("Claim bundle exceeds the export safety limits")
    descriptor["files"] = {name: sha256_file(path) for name, path in sorted(files.items())}
    export_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = export_path.with_suffix(export_path.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, name)
            archive.writestr(
                "bundle.json",
                json.dumps(descriptor, indent=2, sort_keys=True) + "\n",
            )
        temporary.replace(export_path)
    finally:
        temporary.unlink(missing_ok=True)
    return export_path
