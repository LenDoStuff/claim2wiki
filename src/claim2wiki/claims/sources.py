"""Source conversion, evidence blocks, and PDF coordinate maps."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pymupdf
import yaml

from claim2wiki.claims.models import (
    ClaimDocumentType,
    LocalClaimError,
    LocalClaimManifest,
    ManifestDocument,
    PdfRectangle,
    PdfSourceMap,
    SourceBlock,
)

PREPROCESS_SCHEMA_VERSION = 8
PDF_SOURCE_MAP_VERSION = 1
MAX_SOURCE_BLOCK_CHARS = 12_000
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(]*[A-Z0-9])")
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)
_INHERITED_BLOCK_ID_RE = re.compile(r"[ \t]+\^[A-Za-z0-9-]+[ \t]*$", re.MULTILINE)


@dataclass(frozen=True)
class _PdfExtraction:
    markdown: str
    blocks: tuple[SourceBlock, ...]
    page_count: int


@dataclass(frozen=True)
class _PdfWord:
    text: str
    start: int
    end: int
    line: int
    x0: float
    y0: float
    x1: float
    y1: float


def _bounded_text_ranges(text: str) -> list[tuple[int, int]]:
    sentences: list[tuple[int, int]] = []
    start = 0
    for boundary in _SENTENCE_BOUNDARY.finditer(text):
        sentences.append((start, boundary.start()))
        start = boundary.end()
    sentences.append((start, len(text)))

    bounded: list[tuple[int, int]] = []
    for sentence_start, sentence_end in sentences:
        while sentence_end - sentence_start > MAX_SOURCE_BLOCK_CHARS:
            preferred_end = sentence_start + MAX_SOURCE_BLOCK_CHARS
            split_at = text.rfind(" ", sentence_start, preferred_end + 1)
            if split_at <= sentence_start:
                split_at = preferred_end
            bounded.append((sentence_start, split_at))
            sentence_start = split_at
            while sentence_start < sentence_end and text[sentence_start].isspace():
                sentence_start += 1
        if sentence_start < sentence_end:
            bounded.append((sentence_start, sentence_end))
    return bounded


def _line_rectangles(words: Sequence[_PdfWord], page_number: int) -> tuple[PdfRectangle, ...]:
    rectangles: list[PdfRectangle] = []
    lines: dict[int, list[_PdfWord]] = {}
    for word in words:
        lines.setdefault(word.line, []).append(word)
    for line_words in lines.values():
        x0 = min(word.x0 for word in line_words)
        y0 = min(word.y0 for word in line_words)
        x1 = max(word.x1 for word in line_words)
        y1 = max(word.y1 for word in line_words)
        rectangles.append(
            PdfRectangle(
                page=page_number,
                x=round(x0, 3),
                y=round(y0, 3),
                width=round(x1 - x0, 3),
                height=round(y1 - y0, 3),
            )
        )
    return tuple(rectangles)


def _extract_pdf(path: Path, wiki_stem: str) -> _PdfExtraction:
    pages: list[str] = []
    page_character_counts: list[int] = []
    sparse_image_pages: list[int] = []
    extracted: list[tuple[str, tuple[PdfRectangle, ...]]] = []
    try:
        with pymupdf.open(str(path)) as pdf:
            page_count = len(pdf)
            for page_number, page in enumerate(pdf, start=1):
                page_text_parts: list[str] = []
                raw_words = page.get_text("words", sort=True)
                text_blocks: dict[int, list[tuple[object, ...]]] = {}
                for raw_word in raw_words:
                    text_blocks.setdefault(int(raw_word[5]), []).append(raw_word)

                for block_words in text_blocks.values():
                    text_parts: list[str] = []
                    words: list[_PdfWord] = []
                    text_length = 0
                    for raw_word in block_words:
                        word_text = str(raw_word[4]).strip()
                        if not word_text:
                            continue
                        if text_parts:
                            text_parts.append(" ")
                            text_length += 1
                        start = text_length
                        text_parts.append(word_text)
                        end = start + len(word_text)
                        text_length = end
                        words.append(
                            _PdfWord(
                                text=word_text,
                                start=start,
                                end=end,
                                line=int(raw_word[6]),
                                x0=float(raw_word[0]),
                                y0=float(raw_word[1]),
                                x1=float(raw_word[2]),
                                y1=float(raw_word[3]),
                            )
                        )
                    block_text = "".join(text_parts).strip()
                    if not block_text:
                        continue
                    page_text_parts.append(block_text)
                    for sentence_start, sentence_end in _bounded_text_ranges(block_text):
                        sentence = block_text[sentence_start:sentence_end].strip()
                        selected_words = [
                            word
                            for word in words
                            if word.start < sentence_end and word.end > sentence_start
                        ]
                        if sentence and selected_words:
                            extracted.append(
                                (sentence, _line_rectangles(selected_words, page_number))
                            )

                page_text = "\n\n".join(page_text_parts)
                pages.append(
                    f"## Page {page_number}\n\n{page_text}"
                    if page_text
                    else f"## Page {page_number}"
                )
                character_count = len(re.sub(r"\s+", "", page_text))
                page_character_counts.append(character_count)
                if character_count < 40 and page.get_images(full=True):
                    sparse_image_pages.append(page_number)
    except Exception as exc:
        raise LocalClaimError(f"Cannot extract PDF text from {path.name}") from exc

    total = sum(page_character_counts)
    sparse_pages = sum(count < 40 for count in page_character_counts)
    sparse_ratio = sparse_pages / len(page_character_counts) if page_character_counts else 1.0
    if total < 100 or sparse_ratio > 0.8 or sparse_image_pages:
        raise LocalClaimError(
            f"PDF {path.name!r} has insufficient extractable text and requires OCR "
            f"({total} non-whitespace characters; {sparse_ratio:.0%} sparse pages)"
        )
    blocks = tuple(
        SourceBlock(f"src-{wiki_stem}-s{index:03d}", text, rectangles)
        for index, (text, rectangles) in enumerate(extracted, start=1)
    )
    if not blocks:
        raise LocalClaimError(f"Document {path.name!r} contains no extractable text")
    return _PdfExtraction("\n\n".join(pages), blocks, page_count)


def convert_local_document(path: Path) -> str:
    """Convert a document and remove technical Markdown frontmatter from analysis."""

    suffix = path.suffix.casefold()
    try:
        if suffix == ".pdf":
            markdown = _extract_pdf(path, "document").markdown
        elif suffix in {".md", ".markdown", ".txt", ".csv"}:
            markdown = path.read_text(encoding="utf-8")
        else:
            from markitdown import MarkItDown

            markdown = MarkItDown().convert(str(path), keep_data_uris=False).text_content
    except LocalClaimError:
        raise
    except Exception as exc:
        raise LocalClaimError(f"Cannot convert local document {path.name!r}") from exc
    markdown = markdown.replace("\r\n", "\n").replace("\r", "\n").strip()
    markdown = _FRONTMATTER_RE.sub("", markdown, count=1).strip()
    source_heading = re.search(r"(?m)^## Source text\s*$", markdown)
    if source_heading is not None:
        markdown = markdown[source_heading.end() :].strip()
    markdown = _INHERITED_BLOCK_ID_RE.sub("", markdown).strip()
    if not re.search(r"\S", markdown):
        raise LocalClaimError(f"Document {path.name!r} contains no extractable text")
    return markdown


def _split_long_text(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = [part.strip() for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]
    if len(sentences) <= 1:
        return [text[start : start + limit] for start in range(0, len(text), limit)]
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in sentences:
        addition = len(sentence) + (1 if current else 0)
        if current and size + addition > limit:
            parts.append(" ".join(current))
            current = []
            size = 0
        if len(sentence) > limit:
            if current:
                parts.append(" ".join(current))
                current = []
                size = 0
            parts.extend(
                sentence[start : start + limit] for start in range(0, len(sentence), limit)
            )
            continue
        current.append(sentence)
        size += len(sentence) + (1 if len(current) > 1 else 0)
    if current:
        parts.append(" ".join(current))
    return parts


def create_source_blocks(markdown: str, wiki_stem: str) -> tuple[SourceBlock, ...]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", markdown) if part.strip()]
    bounded = [
        piece
        for paragraph in paragraphs
        for piece in _split_long_text(paragraph, MAX_SOURCE_BLOCK_CHARS)
    ]
    if not bounded:
        raise LocalClaimError("Converted document did not contain any source blocks")
    return tuple(
        SourceBlock(f"src-{wiki_stem}-s{index:03d}", text)
        for index, text in enumerate(bounded, start=1)
    )


def render_source_markdown(
    *,
    manifest: LocalClaimManifest,
    document: ManifestDocument,
    source_hash: str,
    document_type: ClaimDocumentType,
    blocks: Sequence[SourceBlock],
    pdf_map: PdfSourceMap | None = None,
) -> str:
    metadata: dict[str, object] = {
        "type": "Source",
        "claim_id": manifest.claim_id,
        "document_id": document.document_id,
        "source_relative_path": document.relative_path,
        "source_sha256": source_hash,
        "claim_document_type": document_type.value,
        "preprocess_schema_version": PREPROCESS_SCHEMA_VERSION,
    }
    optional = {
        "source_title": document.title,
        "split_category": document.split_category,
        "source_page_start": document.source_page_start,
        "source_page_end": document.source_page_end,
        "combined_source_sha256": document.combined_source_sha256,
    }
    metadata.update({key: value for key, value in optional.items() if value is not None})
    if document.ocr_applied:
        metadata["ocr_applied"] = True
    if pdf_map is not None:
        metadata.update(
            {
                "source_media_type": "application/pdf",
                "source_media_path": f"raw/originals/{document.wiki_stem}.pdf",
                "source_map_path": f"raw/pdf-maps/{document.wiki_stem}.json",
            }
        )
    frontmatter = yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False).strip()
    if pdf_map is None:
        body = "\n\n".join(f"{block.text}\n^{block.block_id}" for block in blocks)
    else:
        sections: list[str] = []
        current_page: int | None = None
        for block in blocks:
            page = block.pdf_rects[0].page
            if page != current_page:
                sections.append(f"## Page {page}")
                current_page = page
            sections.append(f"{block.text}\n^{block.block_id}")
        body = "\n\n".join(sections)
    display_title = document.title or document.relative_path
    return (
        f"---\n{frontmatter}\n---\n\n"
        f"# Claim Document `{display_title}`\n\n"
        "Derived text with stable evidence anchors; the original file remains unchanged.\n\n"
        f"## Source text\n\n{body}\n"
    )
