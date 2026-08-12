"""Validated original-PDF sources and citation annotations."""

from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping

from claim2wiki.claims.models import PdfRectangle
from claim2wiki.wiki.models import PdfSource, WikiPage

_BLOCK_ID_RE = re.compile(r"(?m)(?<!\S)\^([A-Za-z0-9][A-Za-z0-9._:-]*)(?=\s*$)")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BLOCK_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
PDF_SOURCE_MAP_VERSION = 1


def _resolve_asset_path(
    vault_root: Path,
    raw_path: object,
    *,
    directory: str,
    suffix: str,
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("path is missing")
    candidate_text = raw_path.strip().replace("\\", "/")
    if re.match(r"^[A-Za-z]:/", candidate_text):
        raise ValueError("absolute paths are not allowed")
    relative = PurePosixPath(candidate_text)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError("path traversal is not allowed")
    allowed_root = (vault_root / "raw" / directory).resolve()
    candidate = (vault_root / Path(*relative.parts)).resolve()
    if not candidate.is_relative_to(allowed_root):
        raise ValueError(f"path must be under raw/{directory}")
    if candidate.suffix.casefold() != suffix:
        raise ValueError(f"path must end in {suffix}")
    if not candidate.is_file():
        raise FileNotFoundError(candidate.name)
    return candidate


@lru_cache(maxsize=512)
def _sha256_file_state(path: str, size: int, modified_ns: int) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sha256_file(path: Path) -> str:
    state = path.stat()
    return _sha256_file_state(str(path), state.st_size, state.st_mtime_ns)


def _number(value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("coordinate must be numeric")
    number = float(value)
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise ValueError("coordinate is outside its valid range")
    return number


def _load_pdf_map(
    path: Path,
    *,
    expected_hash: str,
    known_blocks: set[str],
) -> tuple[int, Mapping[str, tuple[PdfRectangle, ...]]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("the coordinate map is not valid JSON") from exc
    if not isinstance(payload, dict) or set(payload) != {
        "version",
        "source_sha256",
        "page_count",
        "blocks",
    }:
        raise ValueError("the coordinate map version is unsupported")
    version = payload.get("version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != PDF_SOURCE_MAP_VERSION
    ):
        raise ValueError("the coordinate map version is unsupported")
    source_hash = payload.get("source_sha256")
    if source_hash != expected_hash:
        raise ValueError("the coordinate map does not match the source PDF")
    page_count = payload.get("page_count")
    if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 1:
        raise ValueError("the coordinate map has an invalid page count")
    raw_blocks = payload.get("blocks")
    if not isinstance(raw_blocks, dict):
        raise ValueError("the coordinate map has no block mappings")

    parsed_blocks: dict[str, tuple[PdfRectangle, ...]] = {}
    for block_id, raw_rectangles in raw_blocks.items():
        if (
            not isinstance(block_id, str)
            or _BLOCK_NAME_RE.fullmatch(block_id) is None
            or block_id not in known_blocks
            or not isinstance(raw_rectangles, list)
            or not raw_rectangles
        ):
            raise ValueError("the coordinate map contains an invalid block")
        rectangles: list[PdfRectangle] = []
        for raw_rectangle in raw_rectangles:
            if not isinstance(raw_rectangle, dict) or set(raw_rectangle) != {
                "page",
                "x",
                "y",
                "width",
                "height",
            }:
                raise ValueError("the coordinate map contains an invalid rectangle")
            page = raw_rectangle.get("page")
            if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= page_count:
                raise ValueError("the coordinate map contains an invalid page number")
            rectangles.append(
                PdfRectangle(
                    page=page,
                    x=_number(raw_rectangle.get("x")),
                    y=_number(raw_rectangle.get("y")),
                    width=_number(raw_rectangle.get("width"), positive=True),
                    height=_number(raw_rectangle.get("height"), positive=True),
                )
            )
        parsed_blocks[block_id] = tuple(rectangles)
    if set(parsed_blocks) != known_blocks:
        raise ValueError("the coordinate map is incomplete")
    return page_count, MappingProxyType(parsed_blocks)


def load_pdf_source(vault_root: Path, page: WikiPage) -> tuple[PdfSource | None, str | None]:
    media_type = page.metadata.get("source_media_type")
    if media_type is None:
        return None, None
    if page.section != "sources" or media_type != "application/pdf":
        return None, "PDF source metadata is invalid; showing extracted text only."
    source_hash = page.metadata.get("source_sha256")
    if not isinstance(source_hash, str) or _SHA256_RE.fullmatch(source_hash) is None:
        return None, "PDF source hash is invalid; showing extracted text only."
    try:
        pdf_path = _resolve_asset_path(
            vault_root,
            page.metadata.get("source_media_path"),
            directory="originals",
            suffix=".pdf",
        )
    except (ValueError, FileNotFoundError):
        return None, "Original PDF is unavailable; showing extracted text only."
    try:
        if _sha256_file(pdf_path) != source_hash:
            return None, "Original PDF hash does not match this source page."
    except OSError:
        return None, "Original PDF is unavailable; showing extracted text only."

    empty_blocks: Mapping[str, tuple[PdfRectangle, ...]] = MappingProxyType({})
    try:
        map_path = _resolve_asset_path(
            vault_root,
            page.metadata.get("source_map_path"),
            directory="pdf-maps",
            suffix=".json",
        )
        known_blocks = set(_BLOCK_ID_RE.findall(page.body))
        page_count, blocks = _load_pdf_map(
            map_path,
            expected_hash=source_hash,
            known_blocks=known_blocks,
        )
    except (ValueError, FileNotFoundError):
        warning = "PDF coordinate map is unavailable or invalid; exact highlighting is disabled."
        return PdfSource(pdf_path, source_hash, None, empty_blocks, warning), warning
    return PdfSource(pdf_path, source_hash, page_count, blocks), None


def pdf_annotations(source: PdfSource, block_id: str | None) -> list[dict[str, object]]:
    """Create viewer annotations for only the citation selected in the route."""

    if not block_id:
        return []
    return [
        {
            "page": rectangle.page,
            "x": rectangle.x,
            "y": round(rectangle.y + rectangle.height / 2, 3),
            "width": rectangle.width,
            "height": 0.01,
            "color": "rgba(255, 224, 51, 0.36)",
        }
        for rectangle in source.blocks.get(block_id, ())
    ]
