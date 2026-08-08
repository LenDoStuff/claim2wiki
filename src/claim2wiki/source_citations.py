"""Teach pinned OpenKB to preserve Obsidian links to exact source blocks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

_BLOCK_ID_RE = re.compile(r"(?m)(?:^|\s)\^([A-Za-z0-9-]+)\s*$")
_BARE_SOURCE_BLOCK_RE = re.compile(
    r"(?<![\w#])\^(?P<block_id>src-(?P<source_stem>[a-z0-9-]+)-s\d{3})\b"
)
_PATCH_MARKER = "_claim2wiki_source_citations"


def source_citation_targets(wiki_dir: Path) -> set[str]:
    """Return valid source-page and source-block wikilink targets."""

    targets: set[str] = set()
    sources_dir = wiki_dir / "sources"
    if not sources_dir.is_dir():
        return targets
    for source_path in sources_dir.glob("*.md"):
        page_target = f"sources/{source_path.stem}"
        targets.add(page_target)
        text = source_path.read_text(encoding="utf-8")
        targets.update(
            f"{page_target}#^{block_id}"
            for block_id in _BLOCK_ID_RE.findall(text)
        )
    return targets


def obsidian_block_targets(wiki_dir: Path) -> dict[str, Path]:
    """Index block anchors on every Markdown page, including consolidated views."""

    targets: dict[str, Path] = {}
    for page in wiki_dir.rglob("*.md"):
        relative_target = page.relative_to(wiki_dir).with_suffix("").as_posix()
        text = page.read_text(encoding="utf-8")
        for block_id in _BLOCK_ID_RE.findall(text):
            targets[f"{relative_target}#^{block_id}"] = page
    return targets


def install_openkb_source_citations() -> None:
    """Extend OpenKB's runtime target index without editing its package."""

    import openkb.lint as openkb_lint

    if getattr(openkb_lint, _PATCH_MARKER, False):
        return

    original_list_targets: Callable[[Path], set[str]] = (
        openkb_lint.list_existing_wiki_targets
    )
    original_all_pages = openkb_lint._all_wiki_pages
    original_strip_ghosts = openkb_lint.strip_ghost_wikilinks

    def list_existing_wiki_targets(wiki_dir: Path) -> set[str]:
        return (
            original_list_targets(wiki_dir)
            | source_citation_targets(wiki_dir)
            | set(obsidian_block_targets(wiki_dir))
        )

    def all_wiki_pages(wiki_dir: Path) -> dict[str, Path]:
        pages = original_all_pages(wiki_dir)
        sources_dir = wiki_dir / "sources"
        for target in source_citation_targets(wiki_dir):
            source_stem = target.removeprefix("sources/").split("#^", 1)[0]
            pages[target] = sources_dir / f"{source_stem}.md"
        pages.update(obsidian_block_targets(wiki_dir))
        return pages

    def strip_ghost_wikilinks(
        content: str,
        known_targets: set[str],
        *,
        norm_index: dict[str, str] | None = None,
    ) -> tuple[str, list[str]]:
        def replace_bare_block(match: re.Match[str]) -> str:
            block_id = match.group("block_id")
            source_stem = match.group("source_stem")
            target = f"sources/{source_stem}#^{block_id}"
            return f"[[{target}]]" if target in known_targets else match.group(0)

        expanded = _BARE_SOURCE_BLOCK_RE.sub(replace_bare_block, content)
        return original_strip_ghosts(
            expanded,
            known_targets,
            norm_index=norm_index,
        )

    openkb_lint.list_existing_wiki_targets = list_existing_wiki_targets
    openkb_lint._all_wiki_pages = all_wiki_pages
    openkb_lint.strip_ghost_wikilinks = strip_ghost_wikilinks
    setattr(openkb_lint, _PATCH_MARKER, True)
