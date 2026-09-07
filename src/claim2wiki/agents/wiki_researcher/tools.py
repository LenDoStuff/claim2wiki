"""Deterministic lexical search and wiki-to-source traversal tools."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from claim2wiki.agents.wiki_researcher.models import EvidenceItem, ResearchStep
from claim2wiki.wiki.evidence import parse_source_blocks, source_refs_in_markdown
from claim2wiki.wiki.markdown import build_browse_url
from claim2wiki.wiki.models import WikiPage, WikiSourceBlock, WikiVault

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class _NavigationFragment:
    page: WikiPage
    index: int
    text: str
    source_refs: tuple[str, ...]


@dataclass(frozen=True)
class ResearchIndex:
    vault: WikiVault
    navigation: tuple[_NavigationFragment, ...]
    blocks: tuple[WikiSourceBlock, ...]
    blocks_by_ref: dict[str, WikiSourceBlock]
    blocks_by_page: dict[str, tuple[WikiSourceBlock, ...]]


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(value.casefold()))


def _fragments(page: WikiPage) -> tuple[str, ...]:
    parts = re.split(r"\n{2,}|(?m:(?=^\s*[-*]\s+))", page.article_body)
    return tuple(part.strip() for part in parts if part.strip())


def build_research_index(vault: WikiVault) -> ResearchIndex:
    """Build a small, run-local index without writing anything to the vault."""

    navigation = tuple(
        _NavigationFragment(
            page=page,
            index=index,
            text=fragment,
            source_refs=source_refs_in_markdown(vault, page, fragment),
        )
        for page in vault.pages
        if page.section in {"overview", "concepts", "articles", "entities", "summaries"}
        for index, fragment in enumerate(_fragments(page))
    )
    blocks = tuple(
        block
        for page in vault.pages_in_section("sources")
        for block in parse_source_blocks(page)
    )
    blocks_by_page = {
        page.target: tuple(block for block in blocks if block.page_target == page.target)
        for page in vault.pages_in_section("sources")
    }
    return ResearchIndex(
        vault=vault,
        navigation=navigation,
        blocks=blocks,
        blocks_by_ref={block.source_ref: block for block in blocks},
        blocks_by_page=blocks_by_page,
    )


def _score(query_tokens: tuple[str, ...], text: str, *, boost: int = 1) -> int:
    counts = Counter(_tokens(text))
    return boost * sum(counts[token] for token in query_tokens)


def _neighbor_refs(index: ResearchIndex, source_ref: str) -> tuple[str, ...]:
    block = index.blocks_by_ref[source_ref]
    page_blocks = index.blocks_by_page.get(block.page_target, ())
    position = next(i for i, candidate in enumerate(page_blocks) if candidate == block)
    start, end = max(0, position - 1), min(len(page_blocks), position + 2)
    return tuple(candidate.source_ref for candidate in page_blocks[start:end])


def search_index(
    index: ResearchIndex,
    query: str,
    *,
    top_k: int,
    evidence_limit: int,
) -> tuple[tuple[EvidenceItem, ...], tuple[ResearchStep, ...]]:
    """Search navigation text, follow source links, and search sources directly."""

    query_tokens = _tokens(query)
    if not query_tokens:
        raise ValueError("research query must contain searchable text")

    steps = [ResearchStep(stage="search", message=f'Searched for "{query}"', query=query)]
    navigation_hits: list[tuple[int, _NavigationFragment]] = []
    for fragment in index.navigation:
        score = _score(query_tokens, fragment.text)
        score += _score(query_tokens, fragment.page.title, boost=3)
        score += _score(query_tokens, fragment.page.description, boost=2)
        if score:
            navigation_hits.append((score, fragment))
    navigation_hits.sort(
        key=lambda hit: (-hit[0], hit[1].page.target, hit[1].index)
    )

    candidates: dict[str, tuple[int, list[str]]] = {}
    for score, fragment in navigation_hits[:top_k]:
        steps.append(
            ResearchStep(
                stage="navigation",
                message=f"Visited {fragment.page.title}",
                query=query,
                page_target=fragment.page.target,
            )
        )
        for source_ref in fragment.source_refs:
            current_score, paths = candidates.get(source_ref, (0, []))
            path = f"{fragment.page.target} via lexical navigation"
            candidates[source_ref] = (max(score, current_score), [*paths, path])

    direct_hits: list[tuple[int, WikiSourceBlock]] = []
    for block in index.blocks:
        score = _score(query_tokens, block.text)
        score += _score(query_tokens, block.source_title, boost=2)
        if score:
            direct_hits.append((score, block))
    direct_hits.sort(key=lambda hit: (-hit[0], hit[1].source_ref))
    for score, block in direct_hits[:top_k]:
        current_score, paths = candidates.get(block.source_ref, (0, []))
        candidates[block.source_ref] = (
            max(score, current_score),
            [*paths, "direct source-block search"],
        )

    primary = sorted(candidates.items(), key=lambda item: (-item[1][0], item[0]))[:top_k]
    expanded: dict[str, tuple[int, list[str]]] = {}
    for source_ref, (score, paths) in primary:
        for neighbor_ref in _neighbor_refs(index, source_ref):
            neighbor_score, neighbor_paths = expanded.get(neighbor_ref, (0, []))
            reason = paths if neighbor_ref == source_ref else [f"context for {source_ref}"]
            expanded[neighbor_ref] = (
                max(neighbor_score, score if neighbor_ref == source_ref else max(score - 1, 0)),
                [*neighbor_paths, *reason],
            )

    evidence = []
    for source_ref, (score, paths) in sorted(
        expanded.items(), key=lambda item: (-item[1][0], item[0])
    )[:evidence_limit]:
        block = index.blocks_by_ref[source_ref]
        item = EvidenceItem(
            source_ref=block.source_ref,
            page_target=block.page_target,
            block_id=block.block_id,
            text=block.text,
            source_title=block.source_title,
            document_id=block.document_id,
            document_type=block.document_type,
            pdf_pages=list(block.pdf_pages),
            browse_url=build_browse_url(index.vault.name, block.page_target, block.block_id),
            reached_from=list(dict.fromkeys(paths)),
            score=float(score),
        )
        evidence.append(item)
        steps.append(
            ResearchStep(
                stage="source",
                message=f"Opened {block.source_title} · {block.block_id}",
                query=query,
                page_target=block.page_target,
                source_ref=block.source_ref,
            )
        )
    return tuple(evidence), tuple(steps)
