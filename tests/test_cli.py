from __future__ import annotations

from claim2wiki import cli
from claim2wiki.constants import PILOT_CASE_UUID


def test_build_defaults_to_selected_pilot(monkeypatch, tmp_path):
    calls = []

    monkeypatch.setattr(
        cli, "_run_build", lambda root, case, all_cases: calls.append((root, case, all_cases)) or 0
    )

    result = cli.main(["--project-root", str(tmp_path), "build"])

    assert result == 0
    assert calls == [(tmp_path.resolve(), None, False)]


def test_build_case_and_all_are_mutually_exclusive(tmp_path):
    try:
        cli.main(
            [
                "--project-root",
                str(tmp_path),
                "build",
                "--case",
                PILOT_CASE_UUID,
                "--all",
            ]
        )
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("argparse should reject --case with --all")


def test_build_local_requires_manifest_and_claim_id(monkeypatch, tmp_path):
    manifest = tmp_path / "claim.yaml"
    manifest.write_text("version: 1\ndocuments: []\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        cli,
        "_run_build_local",
        lambda root, selected_manifest, claim_id: calls.append(
            (root, selected_manifest, claim_id)
        )
        or 0,
    )

    result = cli.main(
        [
            "--project-root",
            str(tmp_path),
            "build-local",
            str(manifest),
            "--claim-id",
            "CLM-123",
        ]
    )

    assert result == 0
    assert calls == [(tmp_path.resolve(), manifest.resolve(), "CLM-123")]
