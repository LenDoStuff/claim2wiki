"""Orchestrate upstream OpenKB without modifying or vendoring it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import yaml

from claim2wiki.constants import (
    OPENKB_ENTITY_TYPES,
    OPENKB_MODEL,
    WIKI_GUIDANCE,
    WIKI_GUIDANCE_MARKER,
)
from claim2wiki.mlcr import CaseRecord, render_case_documents
from claim2wiki.nim import NimSettings


class OpenKBError(RuntimeError):
    """Raised when an upstream OpenKB command or structural check fails."""


@dataclass(frozen=True)
class CommandResult:
    """Small subprocess result protocol used by production code and tests."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


CommandRunner = Callable[
    [Sequence[str], Path, Mapping[str, str], str | None, bool],
    CommandResult,
]
KBInitializer = Callable[[Path, str], None]
Sleeper = Callable[[float], None]

DEFAULT_RATE_LIMIT_DELAYS = (120.0, 300.0, 900.0)
_TRANSIENT_FAILURE_MARKERS = (
    "429",
    "too many requests",
    "rate limit",
    "529",
    "overloaded",
    "503",
    "service unavailable",
    "504",
    "gateway timeout",
    "timed out",
    "timeout",
    "connection reset",
    "connection error",
)


def run_openkb_command(
    args: Sequence[str],
    cwd: Path,
    env: Mapping[str, str],
    input_text: str | None,
    capture_output: bool,
) -> CommandResult:
    """Run the upstream CLI, inheriting output for long compilation steps."""

    completed = subprocess.run(
        [sys.executable, "-m", "claim2wiki.openkb_cli", *args],
        cwd=cwd,
        env=dict(env),
        input=input_text,
        text=True,
        capture_output=capture_output,
        check=False,
    )
    return CommandResult(
        returncode=completed.returncode,
        stdout=completed.stdout or "",
        stderr=completed.stderr or "",
    )


def initialize_openkb_kb(kb_dir: Path, model: str) -> None:
    """Use OpenKB's non-interactive initializer without copying project secrets.

    OpenKB inherits a template `.env` from its current working directory. Run
    initialization from the empty target KB so the shared project secret stays
    in one gitignored file and reaches commands only through the explicit
    subprocess environment.
    """

    from openkb.cli import initialize_kb

    kb_dir.mkdir(parents=True, exist_ok=True)
    previous_cwd = Path.cwd()
    try:
        os.chdir(kb_dir)
        initialize_kb(kb_dir, model=model)
    finally:
        os.chdir(previous_cwd)


@dataclass(frozen=True)
class WikiValidation:
    """Paths and command output proving a case wiki compiled successfully."""

    kb_dir: Path
    source_paths: tuple[Path, ...]
    summary_paths: tuple[Path, ...]
    concept_paths: tuple[Path, ...]
    status_output: str
    lint_output: str


class OpenKBCaseBuilder:
    """Create, configure, compile, and validate one isolated OpenKB per case."""

    def __init__(
        self,
        project_root: Path,
        settings: NimSettings,
        *,
        command_runner: CommandRunner = run_openkb_command,
        kb_initializer: KBInitializer = initialize_openkb_kb,
        retry_delays: Sequence[float] = DEFAULT_RATE_LIMIT_DELAYS,
        sleeper: Sleeper = time.sleep,
    ) -> None:
        self.project_root = project_root.resolve()
        self.wikis_root = self.project_root / "wikis"
        self.settings = settings
        self.command_runner = command_runner
        self.kb_initializer = kb_initializer
        self.retry_delays = tuple(retry_delays)
        if any(delay < 0 for delay in self.retry_delays):
            raise ValueError("retry delays must be non-negative")
        self.sleeper = sleeper

    @staticmethod
    def kb_name(case_uuid: str) -> str:
        return f"mlcr-{case_uuid}"

    def kb_dir(self, case_uuid: str) -> Path:
        return self.wikis_root / self.kb_name(case_uuid)

    def _environment(self) -> dict[str, str]:
        return self.settings.openkb_environment(wikis_root=self.wikis_root)

    def _run(
        self,
        args: Sequence[str],
        cwd: Path,
        *,
        input_text: str | None = None,
        capture_output: bool = False,
    ) -> CommandResult:
        result = self._invoke(
            args,
            cwd,
            input_text=input_text,
            capture_output=capture_output,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()
            suffix = f": {detail}" if detail else ""
            raise OpenKBError(f"OpenKB command failed ({' '.join(args)}){suffix}")
        return result

    def _invoke(
        self,
        args: Sequence[str],
        cwd: Path,
        *,
        input_text: str | None = None,
        capture_output: bool = False,
    ) -> CommandResult:
        """Invoke OpenKB without interpreting its process return code."""

        return self.command_runner(
            args,
            cwd,
            self._environment(),
            input_text,
            capture_output,
        )

    def _initialize(self, kb_dir: Path) -> None:
        if (kb_dir / ".openkb").is_dir():
            return
        self.kb_initializer(kb_dir, OPENKB_MODEL)

    @staticmethod
    def _read_hash_registry(kb_dir: Path) -> dict[str, dict[str, object]]:
        registry_path = kb_dir / ".openkb" / "hashes.json"
        if not registry_path.is_file():
            raise OpenKBError(f"OpenKB hash registry does not exist: {registry_path}")
        try:
            raw_registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise OpenKBError(f"Cannot read OpenKB hash registry {registry_path}") from exc
        if not isinstance(raw_registry, dict):
            raise OpenKBError(f"OpenKB hash registry is not an object: {registry_path}")
        return {
            str(file_hash): metadata
            for file_hash, metadata in raw_registry.items()
            if isinstance(metadata, dict)
        }

    @classmethod
    def _registered_document(
        cls,
        kb_dir: Path,
        filename: str,
    ) -> dict[str, object] | None:
        """Return OpenKB metadata for an exact original filename."""

        matches = [
            metadata
            for metadata in cls._read_hash_registry(kb_dir).values()
            if metadata.get("name") == filename
        ]
        if len(matches) > 1:
            raise OpenKBError(f"OpenKB registered {filename!r} more than once")
        return matches[0] if matches else None

    @classmethod
    def _registered_document_paths(
        cls,
        kb_dir: Path,
        filename: str,
    ) -> tuple[Path, Path] | None:
        """Resolve source and summary paths only after OpenKB registers a document."""

        metadata = cls._registered_document(kb_dir, filename)
        if metadata is None:
            return None
        doc_name = metadata.get("doc_name")
        if not isinstance(doc_name, str) or not doc_name:
            raise OpenKBError(f"OpenKB registration for {filename!r} has no doc_name")
        recorded_source = metadata.get("source_path")
        source_path = (
            kb_dir / recorded_source
            if isinstance(recorded_source, str) and recorded_source
            else kb_dir / "wiki" / "sources" / f"{doc_name}.md"
        )
        summary_path = kb_dir / "wiki" / "summaries" / f"{doc_name}.md"
        missing = [path for path in (source_path, summary_path) if not path.is_file()]
        if missing:
            raise OpenKBError(
                f"OpenKB registered {filename!r}, but its compiled artifact(s) are missing: "
                + ", ".join(str(path) for path in missing)
            )
        return source_path, summary_path

    @staticmethod
    def _legacy_aggregate_metadata(kb_dir: Path, case_uuid: str) -> dict[str, str] | None:
        """Find the pre-multi-document aggregate in OpenKB's hash registry."""

        legacy_filename = f"mlcr-case-{case_uuid}.md"
        for metadata in OpenKBCaseBuilder._read_hash_registry(kb_dir).values():
            if metadata.get("name") == legacy_filename:
                return {str(key): str(value) for key, value in metadata.items()}
        return None

    def _migrate_legacy_aggregate(self, kb_dir: Path, case_uuid: str) -> None:
        """Remove the old one-file-per-case source before adding documents."""

        legacy_stem = f"mlcr-case-{case_uuid}"
        legacy_source = kb_dir / "wiki" / "sources" / f"{legacy_stem}.md"
        legacy_summary = kb_dir / "wiki" / "summaries" / f"{legacy_stem}.md"
        metadata = self._legacy_aggregate_metadata(kb_dir, case_uuid)
        if metadata is None:
            if legacy_source.exists() or legacy_summary.exists():
                raise OpenKBError(
                    "Legacy aggregate wiki artifacts exist without an OpenKB registry entry; "
                    "refusing to mix source layouts"
                )
            return

        self._run(["remove", str(metadata["name"]), "--yes"], kb_dir)
        if legacy_source.exists() or legacy_summary.exists():
            raise OpenKBError("OpenKB did not fully remove the legacy aggregate source")

    @staticmethod
    def _stage_documents(kb_dir: Path, case: CaseRecord) -> tuple[Path, ...]:
        """Write only this case's deterministic document inputs under raw/."""

        document_dir = kb_dir / "raw" / "documents"
        document_dir.mkdir(parents=True, exist_ok=True)
        rendered = render_case_documents(case)
        expected_names = {filename.casefold() for filename, _ in rendered}
        for existing in document_dir.glob("*.md"):
            if existing.name.casefold() not in expected_names:
                existing.unlink()

        paths: list[Path] = []
        for filename, content in rendered:
            path = document_dir / filename
            path.write_text(content, encoding="utf-8")
            paths.append(path)
        return tuple(paths)

    @staticmethod
    def _configure(kb_dir: Path) -> None:
        config_path = kb_dir / ".openkb" / "config.yaml"
        if not config_path.is_file():
            raise OpenKBError(f"OpenKB did not create {config_path}")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        config.update(
            {
                "model": OPENKB_MODEL,
                "language": "en",
                "concurrency": 1,
                "parallel_tool_calls": False,
                "entity_types": list(OPENKB_ENTITY_TYPES),
            }
        )
        config_path.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=True),
            encoding="utf-8",
        )

        agents_path = kb_dir / "wiki" / "AGENTS.md"
        if not agents_path.is_file():
            raise OpenKBError(f"OpenKB did not create {agents_path}")
        agents_text = agents_path.read_text(encoding="utf-8")
        if WIKI_GUIDANCE_MARKER in agents_text:
            upstream_text = agents_text.partition(WIKI_GUIDANCE_MARKER)[0]
        else:
            upstream_text = agents_text
        agents_path.write_text(
            upstream_text.rstrip() + "\n" + WIKI_GUIDANCE,
            encoding="utf-8",
        )

    @staticmethod
    def _emit_captured_output(result: CommandResult) -> None:
        if result.stdout:
            print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
        if result.stderr:
            print(
                result.stderr,
                end="" if result.stderr.endswith("\n") else "\n",
                file=sys.stderr,
            )

    @staticmethod
    def _is_transient_failure(result: CommandResult) -> bool:
        output = f"{result.stdout}\n{result.stderr}".casefold()
        return any(marker in output for marker in _TRANSIENT_FAILURE_MARKERS)

    def _add_document_with_retry(
        self,
        kb_dir: Path,
        document_path: Path,
        document_index: int,
        document_count: int,
    ) -> tuple[Path, Path]:
        """Add one document, using OpenKB's registry as the only checkpoint."""

        registered_paths = self._registered_document_paths(kb_dir, document_path.name)
        if registered_paths is not None:
            print(
                f"[{document_index}/{document_count}] "
                f"{document_path.name}: already registered, skipping"
            )
            return registered_paths

        attempts = len(self.retry_delays) + 1
        for attempt in range(attempts):
            print(
                f"[{document_index}/{document_count}] Adding {document_path.name} "
                f"(attempt {attempt + 1}/{attempts})..."
            )
            result = self._invoke(
                ["add", str(document_path)],
                kb_dir,
                capture_output=True,
            )
            self._emit_captured_output(result)

            registered_paths = self._registered_document_paths(kb_dir, document_path.name)
            if registered_paths is not None:
                return registered_paths

            if not self._is_transient_failure(result):
                detail = (result.stderr or result.stdout).strip()
                suffix = f": {detail}" if detail else ""
                raise OpenKBError(f"OpenKB did not register {document_path.name!r}{suffix}")
            if attempt == len(self.retry_delays):
                break

            delay = self.retry_delays[attempt]
            print(
                f"  Transient NIM failure for {document_path.name}; retrying in {delay:g} seconds."
            )
            self.sleeper(delay)

        raise OpenKBError(
            f"OpenKB did not register {document_path.name!r} after {attempts} attempts"
        )

    def build_case(self, case: CaseRecord) -> WikiValidation:
        """Build one multi-document case wiki with OpenKB-managed deduplication."""

        kb_dir = self.kb_dir(case.case_uuid)
        self._initialize(kb_dir)
        self._configure(kb_dir)
        document_paths = self._stage_documents(kb_dir, case)
        if not document_paths:
            raise OpenKBError(f"Case {case.case_uuid} contains no source documents")
        self._migrate_legacy_aggregate(kb_dir, case.case_uuid)

        for document_index, document_path in enumerate(document_paths, start=1):
            self._add_document_with_retry(
                kb_dir,
                document_path,
                document_index,
                len(document_paths),
            )
        return self.validate_case(case)

    def validate_case(self, case: CaseRecord) -> WikiValidation:
        kb_dir = self.kb_dir(case.case_uuid)
        wiki_root = kb_dir / "wiki"
        registered_paths = [
            self._registered_document_paths(kb_dir, document.markdown_filename)
            for document in case.documents
        ]
        unregistered = [
            document.markdown_filename
            for document, paths in zip(case.documents, registered_paths)
            if paths is None
        ]
        if unregistered:
            raise OpenKBError(
                "OpenKB did not register expected document(s): " + ", ".join(unregistered)
            )
        complete_paths = [paths for paths in registered_paths if paths is not None]
        source_paths = tuple(paths[0] for paths in complete_paths)
        summary_paths = tuple(paths[1] for paths in complete_paths)
        concept_paths = tuple(sorted((wiki_root / "concepts").glob("*.md")))

        if not (wiki_root / "index.md").is_file():
            raise OpenKBError(f"Compiled wiki is missing required file: {wiki_root / 'index.md'}")
        if not concept_paths:
            raise OpenKBError("Compiled wiki did not contain any concept pages")

        status = self._run(["status"], kb_dir, capture_output=True)
        lint = self._run(["lint"], kb_dir, capture_output=True)
        return WikiValidation(
            kb_dir=kb_dir,
            source_paths=source_paths,
            summary_paths=summary_paths,
            concept_paths=concept_paths,
            status_output=status.stdout,
            lint_output=lint.stdout,
        )

    def query_smoke(self, case_uuid: str) -> str:
        """Run a non-persisted factual query to validate NIM tool calling."""

        result = self._run(
            [
                "query",
                (
                    "What was the initial injury and what were the major treatment "
                    "milestones? Cite the relevant wiki pages."
                ),
                "--raw",
            ],
            self.kb_dir(case_uuid),
            capture_output=True,
        )
        answer = result.stdout.strip()
        if not answer:
            raise OpenKBError("OpenKB query smoke check returned an empty answer")
        return answer

    def serve(self, host: str = "127.0.0.1", port: int = 7566) -> int:
        """Start the bundled multi-KB Workbench in the foreground."""

        self.wikis_root.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "claim2wiki.openkb_web",
                "--host",
                host,
                "--port",
                str(port),
            ],
            cwd=self.project_root,
            env=self._environment(),
            check=False,
        )
        return completed.returncode
