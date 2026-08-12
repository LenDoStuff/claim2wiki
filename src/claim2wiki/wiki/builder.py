"""Build a compact claims-handler wiki from document-first preprocessing."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from claim2wiki.ai.settings import LlmSettings
from claim2wiki.claims.manifests import load_local_manifest
from claim2wiki.claims.models import (
    CitedStatement,
    ClaimDocumentType,
    LocalClaimError,
    PreprocessedClaim,
    PreprocessedDocument,
)
from claim2wiki.claims.preprocess import new_local_preprocessor
from claim2wiki.storage import atomic_write_text
from claim2wiki.wiki.render import clean_inline as _clean_inline
from claim2wiki.wiki.render import frontmatter as _frontmatter
from claim2wiki.wiki.validation import find_broken_wikilinks


@dataclass(frozen=True)
class WikiBuildResult:
    """Paths proving that the compact local claim wiki was rendered and validated."""

    kb_dir: Path
    source_paths: tuple[Path, ...]
    summary_paths: tuple[Path, ...]
    overview_path: Path
    parties_path: Path
    timeline_path: Path
    issues_path: Path
    documents_path: Path


class WikiBuilder:
    """Build a fixed, handler-facing wiki."""

    def __init__(
        self,
        project_root: Path,
        settings: LlmSettings,
        *,
        wikis_root: Path | None = None,
        kb_prefix: str = "claim-v2",
    ) -> None:
        self.wikis_root = (
            wikis_root.resolve() if wikis_root is not None else project_root.resolve() / "wikis"
        )
        self.settings = settings
        self.kb_prefix = kb_prefix

    def local_kb_dir(self, claim_slug: str) -> Path:
        return self.wikis_root / f"{self.kb_prefix}-{claim_slug}"

    @staticmethod
    def _stage_documents(kb_dir: Path, claim: PreprocessedClaim) -> None:
        document_dir = kb_dir / "raw" / "documents"
        document_dir.mkdir(parents=True, exist_ok=True)
        expected = {
            document.manifest_document.staged_filename.casefold()
            for document in claim.documents
        }
        for existing in document_dir.glob("*.md"):
            if existing.name.casefold() not in expected:
                existing.unlink()
        for document in claim.documents:
            target = document_dir / document.manifest_document.staged_filename
            shutil.copyfile(document.source_markdown, target)

    @staticmethod
    def _stage_pdf_sources(kb_dir: Path, claim: PreprocessedClaim) -> None:
        originals_dir = kb_dir / "raw" / "originals"
        maps_dir = kb_dir / "raw" / "pdf-maps"
        originals_dir.mkdir(parents=True, exist_ok=True)
        maps_dir.mkdir(parents=True, exist_ok=True)
        pdf_documents = tuple(
            document
            for document in claim.documents
            if document.manifest_document.path.suffix.casefold() == ".pdf"
        )
        expected_stems = {
            document.manifest_document.wiki_stem.casefold() for document in pdf_documents
        }
        for existing in originals_dir.glob("*.pdf"):
            if existing.stem.casefold() not in expected_stems:
                existing.unlink()
        for existing in maps_dir.glob("*.json"):
            if existing.stem.casefold() not in expected_stems:
                existing.unlink()

        for document in pdf_documents:
            pdf_map = document.record.pdf_map
            if pdf_map is None:
                raise LocalClaimError(
                    f"PDF checkpoint has no coordinate map: "
                    f"{document.manifest_document.relative_path}"
                )
            stem = document.manifest_document.wiki_stem
            shutil.copyfile(document.manifest_document.path, originals_dir / f"{stem}.pdf")
            target = maps_dir / f"{stem}.json"
            atomic_write_text(
                target,
                json.dumps(pdf_map.model_dump(mode="json"), indent=2) + "\n",
            )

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
        expected = {
            document.manifest_document.wiki_stem.casefold() for document in claim.documents
        }
        for directory in (sources_dir, summaries_dir):
            for existing in directory.glob("*.md"):
                if existing.stem.casefold() not in expected:
                    existing.unlink()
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
                    f"- [[summaries/{source.wiki_stem}|{document.record.brief.title}]] — "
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
            f"{document.record.brief.title}]]"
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

    def build_local(
        self,
        manifest_path: Path | str,
        claim_id: str,
        progress: Callable[[str, int, int, str], None] | None = None,
    ) -> WikiBuildResult:
        """Preprocess every document, then atomically refresh the compact wiki views."""

        manifest = load_local_manifest(manifest_path, claim_id)
        kb_dir = self.local_kb_dir(manifest.claim_slug)
        runtime_dir = kb_dir / ".claim2wiki"
        preprocessor = new_local_preprocessor(runtime_dir, self.settings)

        # No wiki mutation occurs before every changed document and the whole-claim pass succeed.
        claim = preprocessor.preprocess(manifest, progress=progress)
        (runtime_dir / "build-state.json").unlink(missing_ok=True)

        (kb_dir / "wiki" / "concepts").mkdir(parents=True, exist_ok=True)
        self._stage_documents(kb_dir, claim)
        self._stage_pdf_sources(kb_dir, claim)

        targets = self._citation_targets(claim)
        source_paths, summary_paths = self._write_document_pages(kb_dir, claim, targets)
        parties_path = self._render_parties(kb_dir, claim, targets)
        timeline_path = self._render_timeline(kb_dir, claim, targets)
        issues_path = self._render_issues(kb_dir, claim, targets)
        documents_path = self._render_documents(kb_dir, claim)
        overview_path = self._render_overview(kb_dir, claim, targets)
        broken_links = find_broken_wikilinks(kb_dir / "wiki")
        if broken_links:
            raise LocalClaimError(
                "Generated wiki contains broken link(s): " + "; ".join(broken_links[:10])
            )
        return WikiBuildResult(
            kb_dir=kb_dir,
            source_paths=source_paths,
            summary_paths=summary_paths,
            overview_path=overview_path,
            parties_path=parties_path,
            timeline_path=timeline_path,
            issues_path=issues_path,
            documents_path=documents_path,
        )
