"""Validation and stable identities for version-1 claim manifests."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import yaml

from claim2wiki.claims.models import (
    LocalClaimError,
    LocalClaimManifest,
    ManifestDocument,
)

SUPPORTED_LOCAL_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".md",
        ".markdown",
        ".docx",
        ".pptx",
        ".xlsx",
        ".xls",
        ".html",
        ".htm",
        ".txt",
        ".csv",
    }
)
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9]+")
_SPLIT_CATEGORY_RE = re.compile(r"[a-z][a-z0-9_]*")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def slug(value: str, *, fallback: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return _SAFE_SLUG_RE.sub("-", normalized).strip("-") or fallback


def _document_identity(claim_id: str, relative_path: str) -> str:
    material = f"{claim_id}\0{relative_path.casefold()}".encode()
    return "doc-" + hashlib.sha256(material).hexdigest()[:10]


def manifest_metadata_sha256(document: ManifestDocument) -> str:
    payload = {
        "title": document.title,
        "split_category": document.split_category,
        "source_page_start": document.source_page_start,
        "source_page_end": document.source_page_end,
        "combined_source_sha256": document.combined_source_sha256,
        "ocr_applied": document.ocr_applied,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _optional_string(item: dict[str, object], key: str, index: int) -> str | None:
    value = item.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise LocalClaimError(f"Manifest document {index} has an invalid {key}")
    return value.strip()


def _source_pages(item: dict[str, object], index: int) -> tuple[int | None, int | None]:
    value = item.get("source_pages")
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise LocalClaimError(f"Manifest document {index} source_pages must be an object")
    start, end = value.get("start"), value.get("end")
    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(end, int)
        or isinstance(end, bool)
        or start < 1
        or end < start
    ):
        raise LocalClaimError(
            f"Manifest document {index} source_pages must contain valid start/end pages"
        )
    return start, end


def load_local_manifest(path: Path | str, claim_id: str) -> LocalClaimManifest:
    """Load a versioned manifest and resolve only safe listed documents."""

    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise LocalClaimError(f"Claim manifest does not exist: {manifest_path}")
    clean_claim_id = claim_id.strip()
    if not clean_claim_id:
        raise LocalClaimError("--claim-id must not be empty")
    try:
        payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise LocalClaimError(f"Cannot read claim manifest {manifest_path}") from exc
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise LocalClaimError("Claim manifest must be an object with version: 1")
    raw_documents = payload.get("documents")
    if not isinstance(raw_documents, list) or not raw_documents:
        raise LocalClaimError("Claim manifest must list at least one document")

    root = manifest_path.parent.resolve()
    documents: list[ManifestDocument] = []
    seen_paths: set[str] = set()
    seen_names: set[str] = set()
    for index, raw_item in enumerate(raw_documents, start=1):
        if not isinstance(raw_item, dict) or not isinstance(raw_item.get("path"), str):
            raise LocalClaimError(f"Manifest document {index} must contain a string path")
        item: dict[str, object] = raw_item
        raw_path = str(item["path"]).strip()
        if not raw_path:
            raise LocalClaimError(f"Manifest document {index} has an empty path")
        candidate = (root / raw_path).resolve()
        if not candidate.is_relative_to(root):
            raise LocalClaimError(f"Manifest document escapes its directory: {raw_path!r}")
        if not candidate.is_file():
            raise LocalClaimError(f"Manifest document does not exist: {raw_path!r}")
        if candidate.suffix.casefold() not in SUPPORTED_LOCAL_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_LOCAL_EXTENSIONS))
            raise LocalClaimError(
                f"Unsupported manifest document {raw_path!r}; supported: {supported}"
            )
        relative_path = candidate.relative_to(root).as_posix()
        path_key = relative_path.casefold()
        if path_key in seen_paths:
            raise LocalClaimError(f"Manifest lists the same document twice: {relative_path!r}")
        seen_paths.add(path_key)

        title = _optional_string(item, "title", index)
        split_category = _optional_string(item, "split_category", index)
        if split_category and not _SPLIT_CATEGORY_RE.fullmatch(split_category):
            raise LocalClaimError(f"Manifest document {index} has an invalid split_category")
        combined_hash = _optional_string(item, "combined_source_sha256", index)
        if combined_hash and not _SHA256_RE.fullmatch(combined_hash):
            raise LocalClaimError(
                f"Manifest document {index} has an invalid combined_source_sha256"
            )
        ocr_applied = item.get("ocr_applied", False)
        if not isinstance(ocr_applied, bool):
            raise LocalClaimError(f"Manifest document {index} ocr_applied must be a boolean")
        page_start, page_end = _source_pages(item, index)

        document_id = _document_identity(clean_claim_id, relative_path)
        wiki_stem = f"{slug(candidate.stem, fallback='document')}--{document_id}"
        if wiki_stem.casefold() in seen_names:
            raise LocalClaimError(f"Manifest produces a duplicate wiki name: {wiki_stem}")
        seen_names.add(wiki_stem.casefold())
        documents.append(
            ManifestDocument(
                candidate,
                relative_path,
                document_id,
                wiki_stem,
                title=title,
                split_category=split_category,
                source_page_start=page_start,
                source_page_end=page_end,
                combined_source_sha256=combined_hash,
                ocr_applied=ocr_applied,
            )
        )

    return LocalClaimManifest(
        manifest_path,
        clean_claim_id,
        slug(clean_claim_id, fallback="claim"),
        tuple(documents),
    )
