"""Render a compact claims-handler wiki from document-first preprocessing."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import yaml

from claim2wiki.constants import (
    LOCAL_OPENKB_ENTITY_TYPES,
    LOCAL_WIKI_GUIDANCE,
    LOCAL_WIKI_GUIDANCE_MARKER,
    OPENKB_MODEL,
)
from claim2wiki.local_claims import (
    CitedStatement,
    ClaimDocumentType,
    LocalClaimError,
    LocalClaimPreprocessor,
    PreprocessedClaim,
    PreprocessedDocument,
    load_local_manifest,
    new_local_preprocessor,
)
from claim2wiki.nim import NimSettings
from claim2wiki.openkb_runner import (
    DEFAULT_RATE_LIMIT_DELAYS,
    CommandRunner,
    KBInitializer,
    OpenKBCaseBuilder,
    OpenKBError,
    Sleeper,
    initialize_openkb_kb,
    run_openkb_command,
)

LOCAL_BUILD_STATE_VERSION = 2
_FRONTMATTER_RE = re.compile(r"\A---\n(?P<yaml>.*?)\n---\n?", re.DOTALL)


@dataclass(frozen=True)
class LocalWikiValidation:
    """Paths proving that the compact local claim wiki was rendered and linted."""

    kb_dir: Path
    source_paths: tuple[Path, ...]
    summary_paths: tuple[Path, ...]
    overview_path: Path
    parties_path: Path
    timeline_path: Path
    issues_path: Path
    documents_path: Path
    status_output: str
    lint_output: str

    @property
    def entity_paths(self) -> tuple[Path, ...]:
        """Compatibility: v2 creates no page-per-object entities."""

        return ()

    @property
    def documents_by_type_path(self) -> Path:
        return self.documents_path

    @property
    def canonical_objects_path(self) -> Path:
        return self.parties_path

    @property
    def duplicate_report_path(self) -> Path:
        return self.kb_dir / "wiki" / "reports" / "claim2wiki-v1-retired.md"


PreprocessorFactory = Callable[[Path, NimSettings], LocalClaimPreprocessor]


def _frontmatter_and_body(text: str) -> tuple[dict[str, object], str]:
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, text.lstrip("\n")
    try:
        data = yaml.safe_load(match.group("yaml")) or {}
    except yaml.YAMLError as exc:
        raise LocalClaimError("Cannot read generated page frontmatter") from exc
    if not isinstance(data, dict):
        raise LocalClaimError("Generated page frontmatter must be a YAML object")
    return {str(key): value for key, value in data.items()}, text[match.end() :]


def _frontmatter(data: Mapping[str, object]) -> str:
    return "---\n" + yaml.safe_dump(
        dict(data), allow_unicode=True, sort_keys=False
    ).strip() + "\n---\n\n"


def _clean_inline(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class OpenKBLocalBuilder(OpenKBCaseBuilder):
    """Build a fixed, handler-facing wiki without OpenKB entity expansion."""

    def __init__(
        self,
        project_root: Path,
        settings: NimSettings,
        *,
        preprocessor_factory: PreprocessorFactory = new_local_preprocessor,
        command_runner: CommandRunner = run_openkb_command,
        kb_initializer: KBInitializer = initialize_openkb_kb,
        retry_delays: Sequence[float] = DEFAULT_RATE_LIMIT_DELAYS,
        sleeper: Sleeper = time.sleep,
    ) -> None:
        super().__init__(
            project_root,
            settings,
            command_runner=command_runner,
            kb_initializer=kb_initializer,
            retry_delays=retry_delays,
            sleeper=sleeper,
        )
        self.preprocessor_factory = preprocessor_factory

    def local_kb_dir(self, claim_slug: str) -> Path:
        return self.wikis_root / f"claim-v2-{claim_slug}"

    @staticmethod
    def _configure_local(kb_dir: Path) -> None:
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
                "entity_types": list(LOCAL_OPENKB_ENTITY_TYPES),
            }
        )
        config_path.write_text(
            yaml.safe_dump(config, allow_unicode=True, sort_keys=True),
            encoding="utf-8",
        )

        agents_path = kb_dir / "wiki" / "AGENTS.md"
        if not agents_path.is_file():
            raise OpenKBError(f"OpenKB did not create {agents_path}")
        existing = agents_path.read_text(encoding="utf-8")
        upstream = (
            existing.partition(LOCAL_WIKI_GUIDANCE_MARKER)[0]
            if LOCAL_WIKI_GUIDANCE_MARKER in existing
            else existing
        )
        agents_path.write_text(
            upstream.rstrip() + "\n" + LOCAL_WIKI_GUIDANCE,
            encoding="utf-8",
        )

    @staticmethod
    def _state_path(kb_dir: Path) -> Path:
        return kb_dir / ".claim2wiki" / "build-state.json"

    @classmethod
    def _read_state(cls, kb_dir: Path, claim_id: str) -> dict[str, object]:
        path = cls._state_path(kb_dir)
        if not path.is_file():
            return {
                "version": LOCAL_BUILD_STATE_VERSION,
                "claim_id": claim_id,
                "pipeline": "document-brief-v2",
                "documents": {},
            }
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LocalClaimError(f"Cannot read local build state {path}") from exc
        if not isinstance(state, dict):
            raise LocalClaimError(f"Local build state is not an object: {path}")
        if state.get("version") not in {1, LOCAL_BUILD_STATE_VERSION}:
            raise LocalClaimError("Unsupported local build-state version")
        if state.get("claim_id") != claim_id:
            raise LocalClaimError("Local build-state claim ID does not match --claim-id")
        if not isinstance(state.get("documents"), dict):
            raise LocalClaimError("Local build state has invalid documents")
        if state.get("version") == 1:
            state["pipeline"] = "id-first-v1"
        return state

    @classmethod
    def _write_state(cls, kb_dir: Path, claim: PreprocessedClaim) -> None:
        path = cls._state_path(kb_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": LOCAL_BUILD_STATE_VERSION,
            "pipeline": "document-brief-v2",
            "claim_id": claim.manifest.claim_id,
            "documents": {
                document.manifest_document.relative_path: {
                    "source_sha256": document.record.source_sha256,
                    "staged_filename": document.manifest_document.staged_filename,
                    "document_id": document.manifest_document.document_id,
                    "wiki_stem": document.manifest_document.wiki_stem,
                }
                for document in claim.documents
            },
        }
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _retire_v1_outputs(self, kb_dir: Path, state: Mapping[str, object]) -> None:
        """Remove only registered v1 documents and Claim2Wiki-owned entity pages."""

        if state.get("pipeline") != "id-first-v1":
            return
        documents = state.get("documents", {})
        assert isinstance(documents, dict)
        for metadata in documents.values():
            if not isinstance(metadata, dict):
                continue
            filename = metadata.get("staged_filename")
            if isinstance(filename, str) and self._registered_document(kb_dir, filename):
                self._run(["remove", filename, "--yes"], kb_dir)

        targets = state.get("entity_targets", [])
        if isinstance(targets, list):
            entities_root = (kb_dir / "wiki" / "entities").resolve()
            for target in targets:
                if not isinstance(target, str):
                    continue
                candidate = (kb_dir / "wiki" / f"{target}.md").resolve()
                if not candidate.is_relative_to(entities_root) or not candidate.is_file():
                    continue
                data, _ = _frontmatter_and_body(candidate.read_text(encoding="utf-8"))
                if data.get("claim_object_id"):
                    candidate.unlink()

        report = kb_dir / "wiki" / "reports" / "claim2wiki-v1-retired.md"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            "# Claim2Wiki v1 migration\n\n"
            "The page-per-object local pipeline was retired. Handler navigation now uses "
            "the consolidated overview, parties, timeline, issues, and documents pages.\n",
            encoding="utf-8",
        )

    @staticmethod
    def _remove_deleted_v2_documents(
        kb_dir: Path,
        state: Mapping[str, object],
        claim: PreprocessedClaim,
    ) -> None:
        if state.get("pipeline") != "document-brief-v2":
            return
        old_documents = state.get("documents", {})
        assert isinstance(old_documents, dict)
        current_paths = {
            document.manifest_document.relative_path for document in claim.documents
        }
        for relative_path, metadata in old_documents.items():
            if relative_path in current_paths or not isinstance(metadata, dict):
                continue
            stem = metadata.get("wiki_stem")
            filename = metadata.get("staged_filename")
            if isinstance(stem, str) and stem:
                (kb_dir / "wiki" / "sources" / f"{stem}.md").unlink(missing_ok=True)
                (kb_dir / "wiki" / "summaries" / f"{stem}.md").unlink(missing_ok=True)
            if isinstance(filename, str) and Path(filename).name == filename:
                (kb_dir / "raw" / "documents" / filename).unlink(missing_ok=True)

    @staticmethod
    def _stage_documents(kb_dir: Path, claim: PreprocessedClaim) -> tuple[Path, ...]:
        document_dir = kb_dir / "raw" / "documents"
        document_dir.mkdir(parents=True, exist_ok=True)
        expected = {
            document.manifest_document.staged_filename.casefold()
            for document in claim.documents
        }
        for existing in document_dir.glob("*.md"):
            if existing.name.casefold() not in expected:
                existing.unlink()
        staged: list[Path] = []
        for document in claim.documents:
            target = document_dir / document.manifest_document.staged_filename
            shutil.copyfile(document.source_markdown, target)
            staged.append(target)
        return tuple(staged)

    @staticmethod
    def _citation_targets(claim: PreprocessedClaim) -> dict[str, str]:
        targets: dict[str, str] = {}
        for document in claim.documents:
            stem = document.manifest_document.wiki_stem
            for block_id in document.record.source_block_ids:
                if block_id in targets:
                    raise LocalClaimError(f"Duplicate source block ID: {block_id}")
                targets[block_id] = f"[[sources/{stem}#^{block_id}]]"
        return targets

    @staticmethod
    def _citation_text(citations: Sequence[str], targets: Mapping[str, str]) -> str:
        try:
            return " ".join(targets[citation] for citation in dict.fromkeys(citations))
        except KeyError as exc:
            raise LocalClaimError(f"Unknown citation while rendering: {exc.args[0]}") from exc

    @classmethod
    def _render_statements(
        cls,
        items: Sequence[CitedStatement],
        targets: Mapping[str, str],
        *,
        empty: str = "_Nothing material identified._",
    ) -> list[str]:
        if not items:
            return [empty]
        return [
            f"- {_clean_inline(item.text)} {cls._citation_text(item.citations, targets)}"
            for item in items
        ]

    @classmethod
    def _render_document_summary(
        cls,
        document: PreprocessedDocument,
        targets: Mapping[str, str],
        party_links: Mapping[tuple[str, str], str],
        event_links: Mapping[str, str],
    ) -> str:
        source = document.manifest_document
        brief = document.record.brief
        metadata = {
            "type": "Summary",
            "description": _clean_inline(brief.summary[0].text)[:180],
            "claim_id": document.record.claim_id,
            "document_id": source.document_id,
            "claim_document_type": brief.document_type.value,
            "sources": [f"sources/{source.wiki_stem}.md"],
        }
        lines = [
            f"# {brief.title}",
            "",
            f"**Document:** `{source.relative_path}`  ",
            f"**Type:** {brief.document_type.value.title()}  ",
            f"**Source:** [[sources/{source.wiki_stem}|Open full source]]",
            "",
            "## Summary",
            "",
            *cls._render_statements(brief.summary, targets),
            "",
            "## Important facts",
            "",
            *cls._render_statements(brief.important_facts, targets),
            "",
            "## Material parties mentioned",
            "",
        ]
        if brief.parties:
            for party in brief.parties:
                label = _clean_inline(party.label)
                key = (party.kind.value, label.casefold())
                display = f"[[{party_links[key]}|{label}]]" if key in party_links else label
                lines.append(
                    f"- **{display}** — {_clean_inline(party.role)} "
                    f"{cls._citation_text(party.citations, targets)}"
                )
        else:
            lines.append("_No party was important enough to retain in this brief._")
        lines.extend(["", "## Material events", ""])
        if brief.events:
            for event in brief.events:
                label = _clean_inline(event.label)
                target = event_links.get(label.casefold())
                display = f"[[{target}|{label}]]" if target else label
                date = f" ({_clean_inline(event.date)})" if event.date else ""
                lines.append(
                    f"- **{display}**{date} — {_clean_inline(event.significance)} "
                    f"{cls._citation_text(event.citations, targets)}"
                )
        else:
            lines.append("_No event was important enough to retain in this brief._")
        lines.extend(
            [
                "",
                "## Questions raised by this document",
                "",
                *cls._render_statements(brief.open_questions, targets),
                "",
                "## Actions suggested by this document",
                "",
                *cls._render_statements(brief.next_actions, targets),
                "",
            ]
        )
        return _frontmatter(metadata) + "\n".join(lines)

    @classmethod
    def _write_document_pages(
        cls,
        kb_dir: Path,
        claim: PreprocessedClaim,
        targets: Mapping[str, str],
    ) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
        sources_dir = kb_dir / "wiki" / "sources"
        summaries_dir = kb_dir / "wiki" / "summaries"
        sources_dir.mkdir(parents=True, exist_ok=True)
        summaries_dir.mkdir(parents=True, exist_ok=True)
        party_links = {
            (party.kind.value, party.canonical_label.casefold()): (
                f"concepts/claim-parties#^{party.party_id}"
            )
            for party in claim.synthesis.parties
        }
        for party in claim.synthesis.parties:
            for alias in party.aliases:
                party_links.setdefault(
                    (party.kind.value, alias.casefold()),
                    f"concepts/claim-parties#^{party.party_id}",
                )
        event_links = {
            event.canonical_label.casefold(): f"concepts/claim-timeline#^{event.event_id}"
            for event in claim.synthesis.timeline
        }

        source_paths: list[Path] = []
        summary_paths: list[Path] = []
        for document in claim.documents:
            stem = document.manifest_document.wiki_stem
            source_path = sources_dir / f"{stem}.md"
            summary_path = summaries_dir / f"{stem}.md"
            shutil.copyfile(document.source_markdown, source_path)
            summary_path.write_text(
                cls._render_document_summary(
                    document, targets, party_links, event_links
                ),
                encoding="utf-8",
            )
            source_paths.append(source_path)
            summary_paths.append(summary_path)
        return tuple(source_paths), tuple(summary_paths)

    @staticmethod
    def _sync_openkb_registry(
        kb_dir: Path,
        claim: PreprocessedClaim,
        staged_paths: Sequence[Path],
    ) -> None:
        """Register precompiled documents so the OpenKB Workbench can enumerate them."""

        registry_path = kb_dir / ".openkb" / "hashes.json"
        try:
            existing = json.loads(registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LocalClaimError(f"Cannot read OpenKB registry {registry_path}") from exc
        if not isinstance(existing, dict):
            raise LocalClaimError(f"OpenKB registry is not an object: {registry_path}")

        registry = {
            str(file_hash): metadata
            for file_hash, metadata in existing.items()
            if isinstance(metadata, dict) and not metadata.get("claim2wiki_managed")
        }
        for document, staged_path in zip(claim.documents, staged_paths, strict=True):
            digest = hashlib.sha256(staged_path.read_bytes()).hexdigest()
            source = document.manifest_document
            metadata = {
                "name": staged_path.name,
                "doc_name": source.wiki_stem,
                "type": "md",
                "path": f"raw/documents/{staged_path.name}",
                "raw_path": f"raw/documents/{staged_path.name}",
                "source_path": f"wiki/sources/{source.wiki_stem}.md",
                "claim2wiki_managed": True,
                "claim_id": claim.manifest.claim_id,
                "document_id": source.document_id,
                "source_relative_path": source.relative_path,
            }
            previous = registry.get(digest)
            if previous is not None and previous != metadata:
                raise LocalClaimError(
                    f"OpenKB registry hash conflict for {source.relative_path}: {digest}"
                )
            registry[digest] = metadata

        temporary = registry_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
        temporary.replace(registry_path)

    @classmethod
    def _render_parties(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
    ) -> Path:
        path = kb_dir / "wiki" / "concepts" / "claim-parties.md"
        lines = ["# Material Parties", ""]
        if not claim.synthesis.parties:
            lines.append("_No party has yet been promoted to the handler overview._")
        for party in claim.synthesis.parties:
            aliases = (
                f" Aliases: {', '.join(_clean_inline(alias) for alias in party.aliases)}."
                if party.aliases
                else ""
            )
            lines.append(
                f"- **{_clean_inline(party.canonical_label)}** ({party.kind.value}) — "
                f"{_clean_inline(party.role)}.{aliases} "
                f"{cls._citation_text(party.citations, targets)} ^{party.party_id}"
            )
        path.write_text(
            _frontmatter(
                {
                    "type": "Concept",
                    "description": "Parties material to handling this claim.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines)
            + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def _render_timeline(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
    ) -> Path:
        path = kb_dir / "wiki" / "concepts" / "claim-timeline.md"
        lines = ["# Material Timeline", ""]
        if not claim.synthesis.timeline:
            lines.append("_No event has yet been promoted to the handler timeline._")
        for event in claim.synthesis.timeline:
            date = _clean_inline(event.date) if event.date else "Date not established"
            lines.append(
                f"- **{date} — {_clean_inline(event.canonical_label)}:** "
                f"{_clean_inline(event.significance)} "
                f"{cls._citation_text(event.citations, targets)} ^{event.event_id}"
            )
        path.write_text(
            _frontmatter(
                {
                    "type": "Concept",
                    "description": "Material events affecting the claim.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines)
            + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def _render_issues(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
    ) -> Path:
        path = kb_dir / "wiki" / "concepts" / "claim-issues.md"
        sections = [
            ("Key issues", claim.synthesis.issues),
            ("Recovery considerations", claim.synthesis.recovery_considerations),
            ("Open questions", claim.synthesis.open_questions),
            ("Next actions", claim.synthesis.next_actions),
        ]
        lines = ["# Issues and Actions", ""]
        for title, items in sections:
            lines.extend(
                [
                    f"## {title}",
                    "",
                    *cls._render_statements(items, targets),
                    "",
                ]
            )
        path.write_text(
            _frontmatter(
                {
                    "type": "Concept",
                    "description": "Material issues, questions, recovery signals, and actions.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines),
            encoding="utf-8",
        )
        return path

    @staticmethod
    def _render_documents(kb_dir: Path, claim: PreprocessedClaim) -> Path:
        path = kb_dir / "wiki" / "concepts" / "claim-documents.md"
        lines = ["# Claim Documents", ""]
        for document_type in ClaimDocumentType:
            lines.extend([f"## {document_type.value.title()}", ""])
            matching = [
                document
                for document in claim.documents
                if document.record.document_type is document_type
            ]
            if not matching:
                lines.append("_No documents._")
            for document in matching:
                source = document.manifest_document
                lines.append(
                    f"- [[summaries/{source.wiki_stem}|{source.relative_path}]] — "
                    f"{_clean_inline(document.record.brief.summary[0].text)}"
                )
            lines.append("")
        path.write_text(
            _frontmatter(
                {
                    "type": "Concept",
                    "description": "All claim documents grouped by broad type.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines),
            encoding="utf-8",
        )
        return path

    @classmethod
    def _render_overview(
        cls, kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
    ) -> Path:
        path = kb_dir / "wiki" / "index.md"
        lines = [
            f"# Claim {claim.manifest.claim_id}",
            "",
            "## Handler overview",
            "",
            *cls._render_statements(claim.synthesis.overview, targets),
            "",
            "## Current position",
            "",
            *cls._render_statements(claim.synthesis.current_position, targets),
            "",
            "## Claims handler views",
            "",
            "- [[concepts/claim-timeline|Timeline]] — material events only.",
            "- [[concepts/claim-parties|Parties]] — parties whose roles matter to handling.",
            "- [[concepts/claim-issues|Issues and actions]] — issues, recovery signals, "
            "questions, and work.",
            "- [[concepts/claim-documents|Documents]] — every document and its coherent brief.",
            "",
            "## Documents",
            "",
        ]
        lines.extend(
            f"- [[summaries/{document.manifest_document.wiki_stem}|"
            f"{document.manifest_document.relative_path}]]"
            for document in claim.documents
        )
        lines.extend(
            [
                "",
                "## Concepts",
                "",
                "- [[concepts/claim-timeline]] — consolidated material chronology.",
                "- [[concepts/claim-parties]] — consolidated material parties.",
                "- [[concepts/claim-issues]] — consolidated issues and actions.",
                "- [[concepts/claim-documents]] — consolidated document register.",
                "",
                "## Entities",
                "",
                "_No automatic entity pages. Material parties are consolidated in "
                "[[concepts/claim-parties]]._",
                "",
                "## Explorations",
                "",
                "_No saved explorations._",
                "",
            ]
        )
        path.write_text(
            _frontmatter(
                {
                    "type": "Index",
                    "description": "Claims-handler overview and current position.",
                    "claim_id": claim.manifest.claim_id,
                }
            )
            + "\n".join(lines),
            encoding="utf-8",
        )
        return path

    def build_local(self, manifest_path: Path | str, claim_id: str) -> LocalWikiValidation:
        """Preprocess every document, then atomically refresh the compact wiki views."""

        manifest = load_local_manifest(manifest_path, claim_id)
        kb_dir = self.local_kb_dir(manifest.claim_slug)
        runtime_dir = kb_dir / ".claim2wiki"
        preprocessor = self.preprocessor_factory(runtime_dir, self.settings)

        # No wiki mutation occurs before every changed document and the whole-claim pass succeed.
        claim = preprocessor.preprocess(manifest)

        self._initialize(kb_dir)
        self._configure_local(kb_dir)
        state = self._read_state(kb_dir, manifest.claim_id)
        self._retire_v1_outputs(kb_dir, state)
        self._remove_deleted_v2_documents(kb_dir, state, claim)
        for old_root_page in ("timeline.md", "parties.md", "issues.md", "documents.md"):
            (kb_dir / "wiki" / old_root_page).unlink(missing_ok=True)
        staged_paths = self._stage_documents(kb_dir, claim)

        targets = self._citation_targets(claim)
        source_paths, summary_paths = self._write_document_pages(kb_dir, claim, targets)
        parties_path = self._render_parties(kb_dir, claim, targets)
        timeline_path = self._render_timeline(kb_dir, claim, targets)
        issues_path = self._render_issues(kb_dir, claim, targets)
        documents_path = self._render_documents(kb_dir, claim)
        overview_path = self._render_overview(kb_dir, claim, targets)
        self._sync_openkb_registry(kb_dir, claim, staged_paths)

        status = self._run(["status"], kb_dir, capture_output=True)
        lint = self._run(["lint"], kb_dir, capture_output=True)
        self._write_state(kb_dir, claim)
        return LocalWikiValidation(
            kb_dir=kb_dir,
            source_paths=source_paths,
            summary_paths=summary_paths,
            overview_path=overview_path,
            parties_path=parties_path,
            timeline_path=timeline_path,
            issues_path=issues_path,
            documents_path=documents_path,
            status_output=status.stdout,
            lint_output=lint.stdout,
        )
