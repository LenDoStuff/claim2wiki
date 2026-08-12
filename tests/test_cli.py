from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from claim2wiki import cli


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


def test_frontend_command_uses_streamlit_defaults(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        cli,
        "_run_frontend",
        lambda root, host, port: calls.append((root, host, port)) or 0,
    )

    result = cli.main(["--project-root", str(tmp_path), "frontend"])

    assert result == 0
    assert calls == [(tmp_path.resolve(), "127.0.0.1", 8501)]


def test_frontend_launcher_propagates_project_root_host_and_port(monkeypatch, tmp_path):
    invocation = {}

    def run(command, **kwargs):
        invocation["command"] = command
        invocation.update(kwargs)
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(cli.subprocess, "run", run)

    result = cli._run_frontend(tmp_path.resolve(), "0.0.0.0", 8502)

    assert result == 7
    assert invocation["cwd"] == tmp_path.resolve()
    assert invocation["env"]["CLAIM2WIKI_PROJECT_ROOT"] == str(tmp_path.resolve())
    assert invocation["check"] is False
    command = invocation["command"]
    assert command[:3] == [cli.sys.executable, "-m", "streamlit"]
    assert Path(command[4]).as_posix().endswith("claim2wiki/web/app.py")
    assert command[command.index("--server.address") + 1] == "0.0.0.0"
    assert command[command.index("--server.port") + 1] == "8502"
