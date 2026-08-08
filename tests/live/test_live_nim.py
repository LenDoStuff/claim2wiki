import os
from pathlib import Path

import pytest

from claim2wiki.nim import NimSettings, check_nim

pytestmark = pytest.mark.live_nim


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_NIM") != "1",
    reason="set RUN_LIVE_NIM=1 to call NVIDIA NIM",
)
def test_live_nim_contracts():
    check_nim(NimSettings.load(Path(".env")))
