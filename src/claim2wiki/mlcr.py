"""Load and deterministically render the public MLCR case documents."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator

from claim2wiki.constants import (
    DATASET_CONFIG,
    DATASET_ID,
    DATASET_REVISION,
    DATASET_SPLIT,
    EXPECTED_CASE_COUNT,
    EXPECTED_SUMMARY_ROWS,
    PILOT_CASE_UUID,
    PILOT_DOCUMENT_COUNT,
)

DatasetLoader = Callable[..., Iterable[dict[str, Any]]]
_NATURAL_PART = re.compile(r"(\d+)")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(]*[A-Z0-9])")
_BLOCK_ID_PART = re.compile(r"[^a-z0-9-]+")


class MlcrDatasetError(RuntimeError):
    """Raised when the pinned dataset no longer satisfies its expected contract."""


@dataclass(frozen=True)
class CaseDocument:
    """One ordered summary document in an MLCR case."""

    filename: str
    text: str

    @property
    def markdown_filename(self) -> str:
        """Use the dataset filename as the stable OpenKB document identity."""

        return f"{self.filename.rsplit('.', 1)[0]}.md"


@dataclass(frozen=True)
class CaseRecord:
    """A complete MLCR case represented as ordered source documents."""

    case_uuid: str
    documents: tuple[CaseDocument, ...]

    @property
    def document_count(self) -> int:
        return len(self.documents)


def _natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.casefold() for part in _NATURAL_PART.split(value)
    )


def _default_loader(**kwargs: Any) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    return load_dataset(DATASET_ID, DATASET_CONFIG, **kwargs)


def load_cases(loader: DatasetLoader = _default_loader) -> tuple[CaseRecord, ...]:
    """Load only `cases_summaries` from the pinned dataset revision."""

    rows = list(
        loader(
            split=DATASET_SPLIT,
            revision=DATASET_REVISION,
        )
    )
    if len(rows) != EXPECTED_SUMMARY_ROWS:
        raise MlcrDatasetError(
            f"Expected {EXPECTED_SUMMARY_ROWS} cases_summaries rows, got {len(rows)}"
        )

    grouped: dict[str, list[CaseDocument]] = {}
    seen_document_ids: set[tuple[str, str]] = set()
    for position, row in enumerate(rows, start=1):
        missing = {key for key in ("case_uuid", "summary_file", "summary_text") if key not in row}
        if missing:
            raise MlcrDatasetError(
                f"Row {position} is missing required column(s): {', '.join(sorted(missing))}"
            )

        case_uuid = str(row["case_uuid"]).strip()
        filename = str(row["summary_file"]).strip()
        if not case_uuid or not filename:
            raise MlcrDatasetError(f"Row {position} has an empty case_uuid or summary_file")
        if "/" in filename or "\\" in filename or filename in {".", ".."}:
            raise MlcrDatasetError(f"Row {position} has an unsafe summary_file name: {filename!r}")
        document_id = (case_uuid, filename.casefold())
        if document_id in seen_document_ids:
            raise MlcrDatasetError(f"Duplicate summary file {filename!r} in case {case_uuid}")
        seen_document_ids.add(document_id)

        raw_text = row["summary_text"]
        text = "" if raw_text is None else str(raw_text).strip()
        grouped.setdefault(case_uuid, []).append(CaseDocument(filename=filename, text=text))

    if len(grouped) != EXPECTED_CASE_COUNT:
        raise MlcrDatasetError(f"Expected {EXPECTED_CASE_COUNT} cases, got {len(grouped)}")

    cases = tuple(
        CaseRecord(
            case_uuid=case_uuid,
            documents=tuple(
                sorted(documents, key=lambda document: _natural_key(document.filename))
            ),
        )
        for case_uuid, documents in sorted(grouped.items())
    )
    pilot = case_by_uuid(cases, PILOT_CASE_UUID)
    if pilot.document_count != PILOT_DOCUMENT_COUNT:
        raise MlcrDatasetError(
            "Expected pilot case to contain "
            f"{PILOT_DOCUMENT_COUNT} documents, got {pilot.document_count}"
        )
    return cases


def case_by_uuid(cases: Iterable[CaseRecord], case_uuid: str) -> CaseRecord:
    """Return one case or raise a user-facing dataset error."""

    for case in cases:
        if case.case_uuid == case_uuid:
            return case
    raise MlcrDatasetError(f"Unknown MLCR case UUID: {case_uuid}")


def pilot_case(cases: Iterable[CaseRecord]) -> CaseRecord:
    """Return the selected 67-document pilot."""

    return case_by_uuid(cases, PILOT_CASE_UUID)


def render_case_document(
    case: CaseRecord,
    document: CaseDocument,
    document_index: int,
) -> str:
    """Render one case document into deterministic, source-traceable Markdown."""

    citation_stem = _BLOCK_ID_PART.sub(
        "-",
        document.markdown_filename.rsplit(".", 1)[0].casefold(),
    ).strip("-")
    citation_prefix = f"src-{citation_stem or document_index}"
    normalized_text = " ".join(document.text.split())
    source_sentences = (
        [
            sentence.strip()
            for sentence in _SENTENCE_BOUNDARY.split(normalized_text)
            if sentence.strip()
        ]
        if normalized_text
        else ["_No OCR text was available for this document._"]
    )
    cited_source = "\n\n".join(
        f"{sentence} ^{citation_prefix}-s{sentence_index:03d}"
        for sentence_index, sentence in enumerate(source_sentences, start=1)
    )
    citation_page = f"sources/{document.markdown_filename.rsplit('.', 1)[0]}"
    citation_example = f"[[{citation_page}#^{citation_prefix}-s001]]"

    lines = [
        "---",
        "type: source",
        f'dataset: "{DATASET_ID}"',
        f'dataset_revision: "{DATASET_REVISION}"',
        f'dataset_config: "{DATASET_CONFIG}"',
        f'case_uuid: "{case.case_uuid}"',
        f'summary_file: "{document.filename}"',
        f"document_index: {document_index}",
        f"document_count: {case.document_count}",
        f'citation_page: "{citation_page}"',
        f'citation_block_prefix: "{citation_prefix}"',
        "synthetic: true",
        'license: "Apache-2.0"',
        "---",
        "",
        f"# MLCR Case Document `{document.filename}`",
        "",
        (
            f"This is document {document_index} of {case.document_count} in synthetic "
            f"MLCR case `{case.case_uuid}`. It contains no benchmark questions, "
            "reference answers, or filler documents."
        ),
        "",
        (
            "Direct citation format for this document: "
            f"`{citation_example}`. Use the exact block ID printed after the "
            "supporting sentence; never copy a bare `^src-...` ID into a wiki page."
        ),
        "",
        "## Source text",
        "",
        cited_source,
        "",
    ]
    return "\n".join(lines)


def render_case_documents(case: CaseRecord) -> tuple[tuple[str, str], ...]:
    """Return naturally ordered ``(Markdown filename, content)`` inputs."""

    rendered = tuple(
        (
            document.markdown_filename,
            render_case_document(case, document, document_index),
        )
        for document_index, document in enumerate(case.documents, start=1)
    )
    filenames = [filename.casefold() for filename, _ in rendered]
    if len(filenames) != len(set(filenames)):
        raise MlcrDatasetError(
            f"Case {case.case_uuid} has summary files that map to duplicate Markdown names"
        )
    return rendered


def iter_case_summaries(cases: Iterable[CaseRecord]) -> Iterator[tuple[str, int]]:
    """Yield case UUIDs and document counts without exposing case content."""

    for case in cases:
        yield case.case_uuid, case.document_count
