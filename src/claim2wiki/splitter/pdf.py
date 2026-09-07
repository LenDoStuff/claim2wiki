"""PyMuPDF-backed validation, rendering, analysis, and page-preserving splitting."""

from __future__ import annotations

import base64
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pymupdf

from claim2wiki.splitter.models import SplitterError

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_UPLOAD_PAGES = 2_000


@dataclass(frozen=True)
class PageAnalysis:
    page_number: int
    text: str
    character_count: int
    word_count: int
    image_count: int

    @property
    def is_sparse(self) -> bool:
        return self.character_count < 40


@dataclass(frozen=True)
class PdfInfo:
    page_count: int
    pages: tuple[PageAnalysis, ...]


def _analyze_pdf(pdf: pymupdf.Document, *, enforce_upload_limits: bool) -> PdfInfo:
    if not pdf.is_pdf:
        raise SplitterError("Uploaded file is not a valid PDF")
    if pdf.needs_pass:
        raise SplitterError("Password-protected PDFs are not supported")
    if len(pdf) == 0:
        raise SplitterError("Uploaded PDF contains no pages")
    if enforce_upload_limits and len(pdf) > MAX_UPLOAD_PAGES:
        raise SplitterError("Uploaded PDF exceeds the 2,000-page limit")
    pages = []
    for index, page in enumerate(pdf, start=1):
        text = _clean_text(page.get_text("text", sort=True))
        pages.append(
            PageAnalysis(
                page_number=index,
                text=text,
                character_count=len(re.sub(r"\s+", "", text)),
                word_count=len(re.findall(r"\w+", text)),
                image_count=len(page.get_images(full=True)),
            )
        )
    return PdfInfo(len(pages), tuple(pages))


def inspect_pdf(path: Path, *, enforce_upload_limits: bool = False) -> PdfInfo:
    if not path.is_file():
        raise SplitterError(f"PDF does not exist: {path}")
    if enforce_upload_limits and path.stat().st_size > MAX_UPLOAD_BYTES:
        raise SplitterError("Uploaded PDF exceeds the 500 MB limit")
    try:
        with pymupdf.open(path) as pdf:
            return _analyze_pdf(pdf, enforce_upload_limits=enforce_upload_limits)
    except SplitterError:
        raise
    except Exception as exc:
        raise SplitterError(f"Cannot read PDF {path.name!r}") from exc


def inspect_pdf_bytes(data: bytes, *, enforce_upload_limits: bool = False) -> PdfInfo:
    if not data:
        raise SplitterError("Uploaded PDF is empty")
    if enforce_upload_limits and len(data) > MAX_UPLOAD_BYTES:
        raise SplitterError("Uploaded PDF exceeds the 500 MB limit")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            return _analyze_pdf(pdf, enforce_upload_limits=enforce_upload_limits)
    except SplitterError:
        raise
    except Exception as exc:
        raise SplitterError("Uploaded file is not a valid PDF") from exc


def render_pdf_pages(
    input_pdf: Path,
    page_numbers: Iterable[int],
    *,
    dpi: int = 160,
    jpeg_quality: int = 85,
) -> dict[int, dict[str, object]]:
    rendered: dict[int, dict[str, object]] = {}
    try:
        with pymupdf.open(input_pdf) as pdf:
            for page_number in page_numbers:
                if page_number < 1 or page_number > len(pdf):
                    raise SplitterError(
                        f"Page {page_number} is outside PDF page range 1-{len(pdf)}"
                    )
                pixmap = pdf[page_number - 1].get_pixmap(dpi=dpi, alpha=False)
                data = pixmap.tobytes("jpeg", jpg_quality=jpeg_quality)
                rendered[page_number] = {
                    "page_number": page_number,
                    "mime_type": "image/jpeg",
                    "width_px": pixmap.width,
                    "height_px": pixmap.height,
                    "byte_size": len(data),
                    "data_uri": "data:image/jpeg;base64,"
                    + base64.b64encode(data).decode("ascii"),
                }
    except SplitterError:
        raise
    except Exception as exc:
        raise SplitterError(f"Cannot render PDF pages from {input_pdf.name!r}") from exc
    return rendered


def split_pdf_pages(source: Path, start_page: int, end_page: int, target: Path) -> None:
    if start_page < 1 or end_page < start_page:
        raise SplitterError(f"Invalid split page range {start_page}-{end_page}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with pymupdf.open(source) as input_pdf:
            if end_page > len(input_pdf):
                raise SplitterError(
                    f"Split page {end_page} exceeds source page count {len(input_pdf)}"
                )
            output_pdf = pymupdf.open()
            try:
                output_pdf.insert_pdf(
                    input_pdf,
                    from_page=start_page - 1,
                    to_page=end_page - 1,
                )
                output_pdf.save(temporary)
            finally:
                output_pdf.close()
        temporary.replace(target)
    except SplitterError:
        raise
    except Exception as exc:
        raise SplitterError(
            f"Cannot write split PDF pages {start_page}-{end_page}"
        ) from exc


def copy_pdf(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(target)


def requires_ocr(path: Path) -> bool:
    info = inspect_pdf(path)
    total = sum(page.character_count for page in info.pages)
    sparse = sum(page.is_sparse for page in info.pages)
    has_sparse_image_page = any(page.is_sparse and page.image_count for page in info.pages)
    return total < 100 or sparse / info.page_count > 0.8 or has_sparse_image_page


def validate_ocr_output(original: Path, searchable: Path) -> None:
    original_info = inspect_pdf(original)
    searchable_info = inspect_pdf(searchable)
    if searchable_info.page_count != original_info.page_count:
        raise SplitterError(
            "OCR output page count does not match the original split document"
        )
    total = sum(page.character_count for page in searchable_info.pages)
    sparse = sum(page.is_sparse for page in searchable_info.pages)
    missing_pages = [
        before.page_number
        for before, after in zip(original_info.pages, searchable_info.pages, strict=True)
        if after.is_sparse and (not before.is_sparse or before.image_count > 0)
    ]
    if missing_pages:
        raise SplitterError(
            f"OCR output for {original.name!r} still has insufficient extractable text "
            "on page(s): " + ", ".join(map(str, missing_pages))
        )
    if total < 100 or sparse / searchable_info.page_count > 0.8:
        raise SplitterError(
            f"OCR output for {original.name!r} still has insufficient extractable text"
        )


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
