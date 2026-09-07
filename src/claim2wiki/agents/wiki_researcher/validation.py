"""Citation and output validation for wiki research."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from claim2wiki.agents.wiki_researcher.models import (
    AnswerDraft,
    CitedParagraph,
    EvidenceItem,
    ReportDraft,
    ResearchFinding,
    ResearchQuery,
)


def unique_text(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def unique_queries(queries: Iterable[ResearchQuery]) -> list[ResearchQuery]:
    unique: list[ResearchQuery] = []
    seen: set[str] = set()
    for query in queries:
        key = " ".join(query.query.casefold().split())
        if key and key not in seen:
            seen.add(key)
            unique.append(query)
    return unique


def validate_findings(
    findings: Sequence[ResearchFinding],
    evidence: Sequence[EvidenceItem],
) -> list[ResearchFinding]:
    allowed = {item.source_ref for item in evidence}
    validated: list[ResearchFinding] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for finding in findings:
        refs = unique_text(finding.source_refs)
        invalid = [source_ref for source_ref in refs if source_ref not in allowed]
        if invalid:
            raise ValueError(f"Finding cites evidence that was not retrieved: {invalid}")
        key = (finding.insight, tuple(refs))
        if key not in seen:
            seen.add(key)
            validated.append(finding.model_copy(update={"source_refs": refs}))
    return validated


def _validate_paragraphs(
    paragraphs: Iterable[CitedParagraph],
    allowed: set[str],
) -> list[str]:
    used: list[str] = []
    for paragraph in paragraphs:
        invalid = [source_ref for source_ref in paragraph.source_refs if source_ref not in allowed]
        if invalid:
            raise ValueError(f"Final text cites sources outside validated findings: {invalid}")
        used.extend(paragraph.source_refs)
    return unique_text(used)


def validate_answer(draft: AnswerDraft, findings: Sequence[ResearchFinding]) -> list[str]:
    allowed = {source_ref for finding in findings for source_ref in finding.source_refs}
    return _validate_paragraphs(draft.paragraphs, allowed)


def validate_report(draft: ReportDraft, findings: Sequence[ResearchFinding]) -> list[str]:
    allowed = {source_ref for finding in findings for source_ref in finding.source_refs}
    paragraphs = [
        *draft.executive_summary,
        *(paragraph for section in draft.sections for paragraph in section.paragraphs),
        *draft.conflicts_and_uncertainties,
    ]
    return _validate_paragraphs(paragraphs, allowed)
