"""Reader-facing case articles and their document navigation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from claim2wiki.claims.models import CaseArticle, CitedStatement, PreprocessedClaim
from claim2wiki.claims.synthesis import _all_citation_lists
from claim2wiki.storage import atomic_write_text
from claim2wiki.wiki.catalog import parse_markdown
from claim2wiki.wiki.render import clean_inline, frontmatter


def cited(item: CitedStatement, targets: Mapping[str, str]) -> str:
    label = {"documented": "", "synthesis": "**Synthesis:** ", "question": "**Open question:** "}[
        item.origin
    ]
    attribution = f"{clean_inline(item.attribution)} — " if item.attribution else ""
    refs = " ".join(targets[ref] for ref in dict.fromkeys(item.citations))
    return f"{label}{attribution}{clean_inline(item.text)} {refs}"


def article_refs(article: CaseArticle) -> set[str]:
    return {ref for citations in _all_citation_lists(article) for ref in citations}


def document_backlinks(claim: PreprocessedClaim, block_ids: list[str]) -> str:
    references = set(block_ids)
    links = [
        f"- [[articles/{article.article_id}|{clean_inline(article.title)}]]"
        for article in claim.synthesis.articles
        if article_refs(article) & references
    ]
    links.extend(
        f"- [[concepts/claim-parties#^{party.party_id}|{clean_inline(party.canonical_label)}]]"
        for party in claim.synthesis.parties
        if references.intersection(party.citations)
    )
    links.extend(
        f"- [[concepts/claim-timeline#^{event.event_id}|{clean_inline(event.canonical_label)}]]"
        for event in claim.synthesis.timeline
        if references.intersection(event.citations)
    )
    return "\n## Used in this case\n\n" + "\n".join(links) + "\n" if links else ""


def _related_content(article: CaseArticle, claim: PreprocessedClaim) -> list[str]:
    references = article_refs(article)
    links = []
    for party in claim.synthesis.parties:
        if references.intersection(party.citations):
            links.append(
                f"- [[concepts/claim-parties#^{party.party_id}|"
                f"{clean_inline(party.canonical_label)}]]"
            )
    for event in claim.synthesis.timeline:
        if references.intersection(event.citations):
            links.append(
                f"- [[concepts/claim-timeline#^{event.event_id}|"
                f"{clean_inline(event.canonical_label)}]]"
            )
    for other in claim.synthesis.articles:
        if other.article_id in article.related_article_ids:
            links.append(f"- [[articles/{other.article_id}|{clean_inline(other.title)}]]")
    documents = [
        document
        for document in claim.documents
        if references.intersection(document.record.source_block_ids)
    ]
    lines = ["## Related pages", "", *links, ""] if links else []
    if documents:
        lines.extend(["## Key documents", ""])
        doc_links = [
            f"- [[summaries/{document.record.wiki_stem}|"
            f"{clean_inline(document.record.brief.title)}]] — "
            f"[[sources/{document.record.wiki_stem}|Original source]]"
            for document in documents
        ]
        lines.extend(doc_links[:5])
        if len(doc_links) > 5:
            lines.extend(
                [
                    "",
                    "<details><summary>More supporting documents</summary>",
                    "",
                    *doc_links[5:],
                    "",
                    "</details>",
                ]
            )
    return lines


def render_articles(
    kb_dir: Path, claim: PreprocessedClaim, targets: Mapping[str, str]
) -> tuple[Path, ...]:
    root = kb_dir / "wiki" / "articles"
    root.mkdir(parents=True, exist_ok=True)
    expected = {article.article_id for article in claim.synthesis.articles}
    for path in root.glob("*.md"):
        if path.stem not in expected:
            page = parse_markdown(path, target=f"articles/{path.stem}", section="articles")
            if page.metadata.get("generated_by") == "claim2wiki":
                path.unlink()
    paths = []
    for article in claim.synthesis.articles:
        lines = [
            f"# {clean_inline(article.title)}",
            "",
            "## Why this matters",
            "",
            cited(
                CitedStatement(
                    text=article.rationale, citations=article.citations, origin="synthesis"
                ),
                targets,
            ),
            "",
        ]
        for section in article.sections:
            lines.extend([f"## {clean_inline(section.title)}", ""])
            for paragraph in section.paragraphs:
                lines.extend([cited(paragraph, targets), ""])
            for highlight in section.highlights:
                lines.extend(["> " + cited(highlight, targets), ""])
            if section.columns:

                def cell(value: str) -> str:
                    return clean_inline(value).replace("|", "\\|")

                lines.append(
                    "| " + " | ".join(cell(value) for value in section.columns) + " | Sources |"
                )
                lines.append("| " + " | ".join("---" for _ in [*section.columns, "Sources"]) + " |")
                for row in section.rows:
                    refs = " ".join(
                        targets[ref].split("|", 1)[0] + "]]" for ref in dict.fromkeys(row.citations)
                    )
                    lines.append(
                        "| " + " | ".join(cell(value) for value in row.cells) + " | " + refs + " |"
                    )
                lines.append("")
        lines.extend(_related_content(article, claim))
        path = root / f"{article.article_id}.md"
        atomic_write_text(
            path,
            frontmatter(
                {
                    "type": article.kind.title(),
                    "description": article.rationale,
                    "claim_id": claim.manifest.claim_id,
                    "page_id": article.article_id,
                    "generated_by": "claim2wiki",
                    "aliases": article.aliases,
                }
            )
            + "\n".join(lines)
            + "\n",
        )
        paths.append(path)
    index = kb_dir / "wiki" / "concepts" / "claim-topics.md"
    lines = ["# Case articles", ""]
    for article in claim.synthesis.articles:
        lines.extend(
            [
                f"- [[articles/{article.article_id}|{clean_inline(article.title)}]] — "
                + cited(
                    CitedStatement(
                        text=article.rationale, citations=article.citations, origin="synthesis"
                    ),
                    targets,
                ),
                "",
            ]
        )
    if not claim.synthesis.articles:
        lines.append("The overview, timeline and document briefs contain the current case reading.")
    atomic_write_text(
        index,
        frontmatter(
            {
                "type": "Index",
                "claim_id": claim.manifest.claim_id,
                "description": "Focused explanations and case questions.",
            }
        )
        + "\n".join(lines)
        + "\n",
    )
    return tuple(paths)


def write_editorial_state(kb_dir: Path, claim: PreprocessedClaim) -> None:
    path = kb_dir / "raw" / "editorial" / "state.json"
    current = claim.synthesis.model_dump(mode="json")
    state = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    previous = state["synthesis"] if state else None
    documents = {
        document.record.document_id: document.record.source_sha256 for document in claim.documents
    }
    lines = ["# Recent changes", ""]
    if previous is None:
        lines.append("Initial case wiki created.")
    elif previous == current:
        lines.append("No changes to the case reading in this build.")
    else:
        old_articles = {article["article_id"]: article for article in previous.get("articles", [])}
        for article in claim.synthesis.articles:
            old = old_articles.pop(article.article_id, None)
            if old != article.model_dump(mode="json"):
                verb = "Added" if old is None else "Updated"
                lines.append(
                    f"- {verb} [[articles/{article.article_id}|{clean_inline(article.title)}]]."
                )
        lines.extend(
            f"- Removed article: {clean_inline(article['title'])}."
            for article in old_articles.values()
        )
        if any(
            previous.get(field) != current.get(field)
            for field in ("overview", "current_position", "issues", "open_questions")
        ):
            lines.append("- Updated the case overview or open issues.")
        if previous.get("parties") != current.get("parties"):
            lines.append("- Updated the party register.")
        if previous.get("timeline") != current.get("timeline"):
            lines.append("- Updated the timeline.")
    if state and state.get("documents", {}) != documents:
        old_documents = dict(state.get("documents", {}))
        for document in claim.documents:
            old_hash = old_documents.pop(document.record.document_id, None)
            if old_hash != document.record.source_sha256:
                verb = "Added" if old_hash is None else "Updated"
                lines.append(
                    f"- {verb} document [[summaries/{document.record.wiki_stem}|"
                    f"{clean_inline(document.record.brief.title)}]]."
                )
        if old_documents:
            lines.append(f"- Removed {len(old_documents)} document(s) from the case.")
    atomic_write_text(
        kb_dir / "wiki" / "concepts" / "claim-changes.md",
        frontmatter(
            {
                "type": "Index",
                "claim_id": claim.manifest.claim_id,
                "description": "Changes made by the most recent wiki build.",
            }
        )
        + "\n".join(lines)
        + "\n",
    )
    atomic_write_text(
        path,
        json.dumps(
            {
                "schema_version": 1,
                "claim_id": claim.manifest.claim_id,
                "synthesis": current,
                "documents": documents,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
