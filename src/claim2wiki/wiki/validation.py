"""Validate internal wiki links without an external knowledge-base runtime."""

from __future__ import annotations

import re
from pathlib import Path

_BLOCK_ID_RE = re.compile(r"(?m)(?<!\S)\^([A-Za-z0-9][A-Za-z0-9._:-]*)(?=\s*$)")
_WIKILINK_RE = re.compile(r"\[\[([^\[\]\n]+)\]\]")


def wiki_target_paths(wiki_dir: Path) -> dict[str, Path]:
    """Index every Markdown page and exact block anchor in one filesystem pass."""

    targets: dict[str, Path] = {}
    for page in sorted(wiki_dir.rglob("*.md")):
        page_target = page.relative_to(wiki_dir).with_suffix("").as_posix()
        targets[page_target] = page
        for block_id in _BLOCK_ID_RE.findall(page.read_text(encoding="utf-8")):
            targets[f"{page_target}#^{block_id}"] = page
    return targets


def find_broken_wikilinks(wiki_dir: Path) -> list[str]:
    """Return file, line, and target for unresolved Obsidian-style links."""

    known = {target.casefold() for target in wiki_target_paths(wiki_dir)}
    broken: list[str] = []
    for page in sorted(wiki_dir.rglob("*.md")):
        relative = page.relative_to(wiki_dir).as_posix()
        if relative.startswith("notes/"):
            continue
        current_target = page.relative_to(wiki_dir).with_suffix("").as_posix()
        text = page.read_text(encoding="utf-8")
        for match in _WIKILINK_RE.finditer(text):
            raw_target = match.group(1).split("|", 1)[0].strip().replace("\\", "/")
            page_target, separator, fragment = raw_target.partition("#")
            if page_target.endswith(".md"):
                page_target = page_target[:-3]
            page_target = page_target or current_target
            lookup = (
                f"{page_target}#{fragment}"
                if separator and fragment.startswith("^")
                else page_target
            )
            if not raw_target or lookup.casefold() not in known:
                line = text.count("\n", 0, match.start()) + 1
                broken.append(f"{relative}:{line}: {raw_target or '<empty>'}")
    return broken
