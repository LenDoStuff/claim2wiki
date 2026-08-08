import os
from pathlib import Path

import pytest

from claim2wiki.constants import PILOT_DOCUMENT_COUNT
from claim2wiki.mlcr import load_cases, pilot_case
from claim2wiki.nim import NimSettings, check_nim
from claim2wiki.openkb_runner import OpenKBCaseBuilder

pytestmark = pytest.mark.live_pilot


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_PILOT") != "1",
    reason="set RUN_LIVE_PILOT=1 to compile and query the paid live pilot",
)
def test_live_pilot_compiles_lints_and_queries():
    root = Path.cwd()
    settings = NimSettings.load(root / ".env")
    check_nim(settings)
    builder = OpenKBCaseBuilder(root, settings)
    selected = pilot_case(load_cases())

    validation = builder.build_case(selected)
    answer = builder.query_smoke(selected.case_uuid)

    assert len(validation.source_paths) == PILOT_DOCUMENT_COUNT
    assert len(validation.summary_paths) == PILOT_DOCUMENT_COUNT
    assert str(PILOT_DOCUMENT_COUNT) in validation.status_output
    assert validation.concept_paths
    assert answer.strip()
