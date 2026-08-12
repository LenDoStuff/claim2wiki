"""Command-line interface for Claim2Wiki."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from claim2wiki.ai.clients import check_llm
from claim2wiki.ai.settings import (
    AIServiceError,
    AzureLlmSettings,
    LlmSettings,
    NimSettings,
    load_llm_settings,
    load_ocr_settings,
    load_splitter_settings,
)
from claim2wiki.claims.models import LocalClaimError
from claim2wiki.wiki.builder import WikiBuilder


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claim2wiki",
        description="Build private claim-document wikis.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root containing .env and wikis/ (default: current directory).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check", help="Check the configured AI providers.")

    local_parser = subparsers.add_parser(
        "build-local",
        help="Compile a manifest-listed claim into a compact handler wiki.",
    )
    local_parser.add_argument("manifest", type=Path)
    local_parser.add_argument("--claim-id", required=True)

    frontend_parser = subparsers.add_parser(
        "frontend",
        help="Start the Streamlit browser and PDF upload workflow.",
    )
    frontend_parser.add_argument("--host", default="127.0.0.1")
    frontend_parser.add_argument("--port", type=int, default=8501)
    return parser


def _settings(project_root: Path) -> LlmSettings:
    return load_llm_settings(project_root / ".env")


def _run_check(project_root: Path) -> int:
    settings = _settings(project_root)
    splitter = load_splitter_settings(project_root / ".env")
    ocr = load_ocr_settings(project_root / ".env")
    provider = "Azure AI Projects" if isinstance(settings, AzureLlmSettings) else "NVIDIA NIM"
    print(f"Checking {provider} model {settings.model}...")
    check_llm(settings)
    print(f"{provider} structured output: OK")
    splitter_name = (
        f"NVIDIA NIM model {splitter.model}"
        if isinstance(splitter, NimSettings)
        else f"Azure vision deployment {splitter.vision_deployment}"
    )
    ocr_name = "Azure Document Intelligence" if ocr is not None else "disabled"
    print(f"Splitter: {splitter_name}")
    print(f"OCR: {ocr_name}")
    return 0


def _run_build_local(project_root: Path, manifest: Path, claim_id: str) -> int:
    validation = WikiBuilder(project_root, _settings(project_root)).build_local(
        manifest,
        claim_id,
    )
    print(
        f"OK: {validation.kb_dir / 'wiki'} "
        f"({len(validation.source_paths)} documents)"
    )
    return 0


def _run_frontend(project_root: Path, host: str, port: int) -> int:
    app_path = Path(__file__).with_name("web") / "app.py"
    environment = os.environ.copy()
    environment["CLAIM2WIKI_PROJECT_ROOT"] = str(project_root)
    print(f"Serving Claim2Wiki frontend at http://{host}:{port}/")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.address",
            host,
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=project_root,
        env=environment,
        check=False,
    )
    return completed.returncode


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    project_root = args.project_root.resolve()
    try:
        if args.command == "check":
            return _run_check(project_root)
        if args.command == "build-local":
            return _run_build_local(project_root, args.manifest.resolve(), args.claim_id)
        if args.command == "frontend":
            return _run_frontend(project_root, args.host, args.port)
    except (LocalClaimError, AIServiceError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
