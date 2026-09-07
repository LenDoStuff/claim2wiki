"""Deterministic rendering for answers and downloadable reports."""

from __future__ import annotations

import re

from claim2wiki.agents.wiki_researcher.models import AnswerDraft, CitedParagraph, ReportDraft
from claim2wiki.wiki.models import WikiVault


def _inline(value: str) -> str:
    return " ".join(value.split())


def _paragraph(item: CitedParagraph) -> str:
    citations = " ".join(f"[[{source_ref}]]" for source_ref in item.source_refs)
    return f"{item.text.strip()} {citations}".strip()


def render_answer(draft: AnswerDraft) -> str:
    sections = [_paragraph(paragraph) for paragraph in draft.paragraphs]
    if draft.limitations:
        limitations = "\n".join(f"- {item.strip()}" for item in draft.limitations)
        sections.append(f"**Limitations**\n\n{limitations}")
    return "\n\n".join(sections).strip()


def render_report(question: str, draft: ReportDraft, source_refs: list[str]) -> str:
    lines = [
        f"# {_inline(draft.title)}",
        "",
        "## Research question",
        "",
        question.strip(),
        "",
        "## Executive summary",
        "",
    ]
    lines.extend(_paragraph(paragraph) for paragraph in draft.executive_summary)
    for section in draft.sections:
        lines.extend(("", f"## {_inline(section.heading)}", ""))
        lines.extend(_paragraph(paragraph) for paragraph in section.paragraphs)
    if draft.conflicts_and_uncertainties:
        lines.extend(("", "## Conflicts and uncertainties", ""))
        lines.extend(_paragraph(paragraph) for paragraph in draft.conflicts_and_uncertainties)
    lines.extend(("", "## Gaps and limitations", ""))
    if draft.gaps_and_limitations:
        lines.extend(f"- {item.strip()}" for item in draft.gaps_and_limitations)
    else:
        lines.append("- No additional research limitations were identified.")
    lines.extend(("", "## Sources", ""))
    lines.extend(f"- [[{source_ref}]]" for source_ref in source_refs)
    return "\n".join(lines).strip() + "\n"


def render_empty_report(question: str) -> str:
    title = _inline(question)[:100] or "Wiki research report"
    return (
        f"# Research report: {title}\n\n"
        "## Research question\n\n"
        f"{question.strip()}\n\n"
        "## Gaps and limitations\n\n"
        "- No validated source evidence was found for this question.\n\n"
        "## Sources\n\n"
        "_No sources cited._\n"
    )


def report_filename(vault: WikiVault, title: str) -> str:
    claim_id = vault.overview.metadata.get("claim_id")
    prefix = str(claim_id).strip() if claim_id else vault.name
    slug = re.sub(r"[^a-z0-9]+", "-", f"{prefix}-{title}".casefold()).strip("-")
    return f"{slug[:120] or 'wiki-research-report'}.md"
