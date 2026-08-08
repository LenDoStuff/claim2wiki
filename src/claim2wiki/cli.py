"""Command-line interface for Claim2Wiki."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from claim2wiki.constants import NIM_MODEL, PILOT_CASE_UUID
from claim2wiki.local_claims import LocalClaimError
from claim2wiki.local_runner import OpenKBLocalBuilder
from claim2wiki.mlcr import (
    MlcrDatasetError,
    case_by_uuid,
    iter_case_summaries,
    load_cases,
    pilot_case,
)
from claim2wiki.nim import (
    NimCompatibilityError,
    NimConfigurationError,
    NimSettings,
    check_nim,
)
from claim2wiki.openkb_runner import OpenKBCaseBuilder, OpenKBError


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claim2wiki",
        description="Compile Wisedocs MLCR cases into isolated OpenKB wikis.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root containing .env and wikis/ (default: current directory).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check", help="Run the two live NVIDIA NIM compatibility checks.")
    subparsers.add_parser("cases", help="List case UUIDs and document counts.")

    build_parser = subparsers.add_parser("build", help="Compile one or all MLCR case wikis.")
    selection = build_parser.add_mutually_exclusive_group()
    selection.add_argument("--case", dest="case_uuid", help="Compile one case UUID.")
    selection.add_argument(
        "--all",
        action="store_true",
        help="Compile all ten cases sequentially.",
    )

    local_parser = subparsers.add_parser(
        "build-local",
        help="Compile a manifest-listed local claim into a compact handler wiki.",
    )
    local_parser.add_argument(
        "manifest",
        type=Path,
        help="YAML manifest containing an ordered documents list.",
    )
    local_parser.add_argument(
        "--claim-id",
        required=True,
        help="Stable claim identifier used for promoted-object IDs and the wiki name.",
    )

    serve_parser = subparsers.add_parser("serve", help="Start the OpenKB Workbench.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=7566)
    return parser


def _settings(project_root: Path) -> NimSettings:
    return NimSettings.load(project_root / ".env")


def _run_check(project_root: Path) -> int:
    settings = _settings(project_root)
    print(f"Checking NVIDIA NIM model {NIM_MODEL}...")
    check_nim(settings)
    print("NIM structured output: OK")
    print("OpenKB LiteLLM Chat Completions JSON: OK")
    return 0


def _run_cases() -> int:
    cases = load_cases()
    for case_uuid, document_count in iter_case_summaries(cases):
        marker = " (pilot)" if case_uuid == PILOT_CASE_UUID else ""
        print(f"{case_uuid}  {document_count:3d} documents{marker}")
    return 0


def _run_build(project_root: Path, case_uuid: str | None, build_all: bool) -> int:
    settings = _settings(project_root)
    cases = load_cases()
    if build_all:
        selected = cases
    else:
        selected_case = (
            case_by_uuid(cases, case_uuid) if case_uuid is not None else pilot_case(cases)
        )
        selected = (selected_case,)

    builder = OpenKBCaseBuilder(project_root, settings)
    failures: list[tuple[str, str]] = []
    for index, case in enumerate(selected, start=1):
        print(
            f"[{index}/{len(selected)}] Building {case.case_uuid} "
            f"({case.document_count} documents)..."
        )
        try:
            validation = builder.build_case(case)
        except Exception as exc:
            if not build_all:
                raise
            failures.append((case.case_uuid, str(exc)))
            print(f"  FAILED: {exc}", file=sys.stderr)
            continue
        print(
            f"  OK: {validation.kb_dir / 'wiki'} "
            f"({len(validation.source_paths)} source documents, "
            f"{len(validation.concept_paths)} concept pages)"
        )

    if failures:
        print("One or more case builds failed:", file=sys.stderr)
        for failed_uuid, message in failures:
            print(f"- {failed_uuid}: {message}", file=sys.stderr)
        return 1
    return 0


def _run_build_local(project_root: Path, manifest: Path, claim_id: str) -> int:
    settings = _settings(project_root)
    builder = OpenKBLocalBuilder(project_root, settings)
    print(f"Building local claim {claim_id} from {manifest}...")
    validation = builder.build_local(manifest, claim_id)
    print(
        f"  OK: {validation.kb_dir / 'wiki'} "
        f"({len(validation.source_paths)} source documents, "
        f"{len(validation.summary_paths)} coherent document briefs, "
        f"4 consolidated handler pages, {len(validation.entity_paths)} automatic entity pages)"
    )
    return 0


def _run_serve(project_root: Path, host: str, port: int) -> int:
    settings = _settings(project_root)
    builder = OpenKBCaseBuilder(project_root, settings)
    print(f"Serving OpenKB Workbench at http://{host}:{port}/")
    return builder.serve(host=host, port=port)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and convert expected failures into concise messages."""

    args = _parser().parse_args(argv)
    project_root = args.project_root.resolve()
    try:
        if args.command == "check":
            return _run_check(project_root)
        if args.command == "cases":
            return _run_cases()
        if args.command == "build":
            return _run_build(project_root, args.case_uuid, args.all)
        if args.command == "build-local":
            return _run_build_local(project_root, args.manifest.resolve(), args.claim_id)
        if args.command == "serve":
            return _run_serve(project_root, args.host, args.port)
    except (
        MlcrDatasetError,
        LocalClaimError,
        NimCompatibilityError,
        NimConfigurationError,
        OpenKBError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
