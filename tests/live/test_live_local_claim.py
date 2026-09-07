import os
from pathlib import Path

import pytest

from claim2wiki.ai import NimSettings
from claim2wiki.claims.manifests import load_local_manifest
from claim2wiki.claims.models import PartyKind
from claim2wiki.claims.preprocess import new_local_preprocessor

pytestmark = pytest.mark.live_nim


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_NIM") != "1",
    reason="set RUN_LIVE_NIM=1 to call NVIDIA NIM",
)
def test_live_document_first_preprocessor_promotes_shared_party_once(tmp_path: Path):
    (tmp_path / "incident.txt").write_text(
        "John Smith reported that a vehicle struck a fence on 2026-01-04.",
        encoding="utf-8",
    )
    (tmp_path / "letter.txt").write_text(
        "The insurer sent a letter to John Smith about the reported incident.",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "claim.yaml"
    manifest_path.write_text(
        "version: 1\ndocuments:\n"
        "  - path: incident.txt\n"
        "  - path: letter.txt\n",
        encoding="utf-8",
    )
    settings = NimSettings.load(Path(".env"))
    manifest = load_local_manifest(manifest_path, "live-local-claim")

    claim = new_local_preprocessor(tmp_path / "runtime", settings).preprocess(manifest)

    people = [party for party in claim.synthesis.parties if party.kind is PartyKind.PERSON]
    john = [party for party in people if party.canonical_label.casefold() == "john smith"]
    assert len(john) == 1
    assert john[0].party_id.startswith("per-")
    assert len(john[0].citations) >= 1
