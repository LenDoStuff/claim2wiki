from __future__ import annotations

from typing import Any

import pytest

from claim2wiki.constants import (
    DATASET_CONFIG,
    DATASET_ID,
    DATASET_REVISION,
    EXPECTED_CASE_COUNT,
    EXPECTED_SUMMARY_ROWS,
    PILOT_CASE_UUID,
    PILOT_DOCUMENT_COUNT,
)
from claim2wiki.mlcr import (
    CaseDocument,
    CaseRecord,
    MlcrDatasetError,
    case_by_uuid,
    load_cases,
    pilot_case,
    render_case_document,
    render_case_documents,
)


def _rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    other_case_count = EXPECTED_CASE_COUNT - 1
    remaining_rows = EXPECTED_SUMMARY_ROWS - PILOT_DOCUMENT_COUNT
    base, extra = divmod(remaining_rows, other_case_count)
    counts = [base + (1 if index < extra else 0) for index in range(other_case_count)]

    for number in range(PILOT_DOCUMENT_COUNT, 0, -1):
        rows.append(
            {
                "case_uuid": PILOT_CASE_UUID,
                "summary_file": f"{number:03d}.txt",
                "summary_text": "" if number == 10 else f"Pilot document {number}",
            }
        )
    for case_index, count in enumerate(counts):
        case_uuid = f"00000000-0000-0000-0000-{case_index:012d}"
        for number in range(1, count + 1):
            rows.append(
                {
                    "case_uuid": case_uuid,
                    "summary_file": f"{number:03d}.txt",
                    "summary_text": f"Case {case_index} document {number}",
                }
            )
    return rows


def test_loader_requests_pinned_split_and_orders_documents():
    calls = []

    def loader(**kwargs):
        calls.append(kwargs)
        return _rows()

    cases = load_cases(loader)
    pilot = pilot_case(cases)

    assert calls == [{"split": "train", "revision": DATASET_REVISION}]
    assert len(cases) == EXPECTED_CASE_COUNT
    assert pilot.document_count == PILOT_DOCUMENT_COUNT
    assert pilot.documents[0].filename == "001.txt"
    assert pilot.documents[-1].filename == "067.txt"
    assert case_by_uuid(cases, PILOT_CASE_UUID) is pilot


def test_default_loader_requests_only_cases_summaries(monkeypatch):
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return _rows()

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)

    load_cases()

    assert calls == [
        (
            (DATASET_ID, DATASET_CONFIG),
            {"split": "train", "revision": DATASET_REVISION},
        )
    ]


def test_render_creates_one_source_per_document_with_traceable_metadata():
    cases = load_cases(lambda **kwargs: _rows())
    rendered = render_case_documents(pilot_case(cases))

    assert len(rendered) == PILOT_DOCUMENT_COUNT
    assert rendered[0][0] == "001.md"
    assert rendered[-1][0] == "067.md"
    first = rendered[0][1]
    empty = rendered[9][1]
    assert f'case_uuid: "{PILOT_CASE_UUID}"' in first
    assert f'dataset_revision: "{DATASET_REVISION}"' in first
    assert 'summary_file: "001.txt"' in first
    assert "document_index: 1" in first
    assert "document_count: 67" in first
    assert 'citation_page: "sources/001"' in first
    assert 'citation_block_prefix: "src-001"' in first
    assert "# MLCR Case Document `001.txt`" in first
    assert "^src-001-s001" in first
    assert "[[sources/001#^src-001-s001]]" in first
    assert "never copy a bare `^src-...` ID" in first
    assert "_No OCR text was available for this document._ ^src-010-s001" in empty
    assert "benchmark questions, reference answers, or filler documents" in first


def test_render_assigns_stable_sentence_level_obsidian_block_ids():
    case = CaseRecord(
        case_uuid="case-id",
        documents=(
            CaseDocument(
                filename="001.txt",
                text="First fact wraps\nacross a line. Second fact!",
            ),
        ),
    )

    rendered = render_case_document(case, case.documents[0], 1)

    assert "First fact wraps across a line. ^src-001-s001" in rendered
    assert "Second fact! ^src-001-s002" in rendered
    assert "[[sources/001#^src-001-s001]]" in rendered


def test_wrong_row_count_fails_before_compilation():
    with pytest.raises(MlcrDatasetError, match="Expected 1071"):
        load_cases(lambda **kwargs: _rows()[:-1])


def test_duplicate_document_id_is_rejected():
    rows = _rows()
    rows[-1] = dict(rows[0])
    with pytest.raises(MlcrDatasetError, match="Duplicate summary file"):
        load_cases(lambda **kwargs: rows)


def test_unsafe_summary_filename_is_rejected():
    rows = _rows()
    rows[0]["summary_file"] = "../067.txt"
    with pytest.raises(MlcrDatasetError, match="unsafe summary_file"):
        load_cases(lambda **kwargs: rows)


def test_duplicate_markdown_name_is_rejected():
    case = pilot_case(load_cases(lambda **kwargs: _rows()))
    documents = list(case.documents)
    documents[1] = type(documents[1])(filename="001.pdf", text="Duplicate stem")
    duplicate_case = type(case)(case_uuid=case.case_uuid, documents=tuple(documents))

    with pytest.raises(MlcrDatasetError, match="duplicate Markdown names"):
        render_case_documents(duplicate_case)


def test_unknown_case_is_explicit():
    cases = load_cases(lambda **kwargs: _rows())
    with pytest.raises(MlcrDatasetError, match="Unknown MLCR case UUID"):
        case_by_uuid(cases, "missing")
