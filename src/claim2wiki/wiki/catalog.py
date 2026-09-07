"""Discovery, parsing, and search for generated wiki vaults."""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

import yaml

from claim2wiki.wiki.models import SearchResult, WikiPage, WikiVault
from claim2wiki.wiki.pdf import load_pdf_source

SECTION_SPECS = (
    ("overview", "Overview"),
    ("concepts", "Case guides"),
    ("articles", "Case articles"),
    ("entities", "People and organisations"),
    ("summaries", "Documents"),
    ("sources", "Sources"),
    ("reports", "Reports"),
    ("log", "Log"),
)
_SECTION_ORDER = {name: index for index, (name, _) in enumerate(SECTION_SPECS)}
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|\Z)", re.DOTALL)
_TITLE_RE = re.compile(r"(?m)^#\s+(.+?)\s*$")
_LOGGER = logging.getLogger(__name__)


def _display_name(target: str) -> str:
    name = PurePosixPath(target).name.replace("--", " ").replace("-", " ").replace("_", " ")
    return " ".join(word.capitalize() for word in name.split()) or "Untitled"


def _source_filename(path: Path, metadata: Mapping[str, Any]) -> str:
    source_path = metadata.get("source_relative_path")
    if isinstance(source_path, str) and source_path.strip():
        return PurePosixPath(source_path.strip().replace("\\", "/")).name
    return path.name


def parse_markdown(path: Path, *, target: str, section: str) -> WikiPage:
    """Parse frontmatter and display metadata without modifying the Markdown file."""

    text = path.read_text(encoding="utf-8")
    metadata: dict[str, Any] = {}
    body = text
    match = _FRONTMATTER_RE.match(text)
    if match:
        try:
            loaded = yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError:
            loaded = {}
        if isinstance(loaded, dict):
            metadata = loaded
        body = text[match.end() :]

    title_match = _TITLE_RE.search(body)
    title = title_match.group(1).strip() if title_match else _display_name(target)
    if section == "sources":
        title = _source_filename(path, metadata)
    description_value = metadata.get("description", "")
    description = str(description_value).strip() if description_value is not None else ""
    return WikiPage(
        target=target,
        path=path.resolve(),
        section=section,
        title=title,
        description=description,
        metadata=MappingProxyType(metadata),
        body=body.strip(),
    )


def _page_specs(wiki_root: Path) -> list[tuple[Path, str, str]]:
    specs = [(wiki_root / "index.md", "index", "overview")]
    for section in ("concepts", "articles", "entities", "summaries", "sources", "reports"):
        section_root = wiki_root / section
        if not section_root.is_dir():
            continue
        for path in sorted(section_root.glob("*.md"), key=lambda item: item.name.casefold()):
            if not path.resolve().is_relative_to(wiki_root):
                continue
            specs.append((path, f"{section}/{path.stem}", section))
    log_path = wiki_root / "log.md"
    if log_path.is_file():
        specs.append((log_path, "log", "log"))
    return specs


def load_vault(vault_dir: Path) -> WikiVault | None:
    """Load a vault only when it has the required wiki index."""

    resolved_vault = vault_dir.resolve()
    wiki_root = (resolved_vault / "wiki").resolve()
    if not wiki_root.is_relative_to(resolved_vault):
        return None
    if not (wiki_root / "index.md").is_file():
        return None

    pages = tuple(
        parse_markdown(path, target=target, section=section)
        for path, target, section in _page_specs(wiki_root)
    )
    pages = tuple(
        replace(page, pdf_source=pdf_source, pdf_warning=pdf_warning)
        for page in pages
        for pdf_source, pdf_warning in [load_pdf_source(resolved_vault, page)]
    )
    pages = tuple(
        sorted(
            pages,
            key=lambda page: (
                _SECTION_ORDER[page.section],
                page.title.casefold(),
                page.target.casefold(),
            ),
        )
    )
    page_index = MappingProxyType({page.target: page for page in pages})
    return WikiVault(vault_dir.name, wiki_root, pages, page_index)


def discover_vaults(project_root: Path) -> tuple[WikiVault, ...]:
    """Discover readable generated wikis in deterministic, useful order."""

    resolved_project = project_root.resolve()
    roots = (
        (resolved_project / "wikis").resolve(),
        (resolved_project / ".claim2wiki" / "vaults").resolve(),
    )

    def priority(path: Path) -> tuple[int, str]:
        if path.name.startswith("uploaded-claim-"):
            rank = 0
        elif path.name.startswith("claim-v2-"):
            rank = 1
        else:
            rank = 2
        return rank, path.name.casefold()

    vaults = []
    candidates = [
        path
        for root in roots
        if root.is_dir()
        for path in root.iterdir()
        if path.is_dir() and path.resolve().is_relative_to(root)
    ]
    for vault_dir in sorted(candidates, key=priority):
        try:
            vault = load_vault(vault_dir)
        except (OSError, UnicodeError) as exc:
            _LOGGER.warning("Skipping unreadable wiki vault %s: %s", vault_dir.name, exc)
            continue
        if vault is not None:
            vaults.append(vault)
    return tuple(vaults)


def normalize_route_target(raw_target: str | None) -> str | None:
    """Normalize a URL page target and reject absolute or traversing paths."""

    if raw_target is None or not raw_target.strip():
        return "index"
    candidate = raw_target.strip().replace("\\", "/")
    if re.match(r"^[A-Za-z]:/", candidate):
        return None
    if candidate.endswith(".md"):
        candidate = candidate[:-3]
    path = PurePosixPath(candidate)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        return None
    return path.as_posix()


def select_page(vault: WikiVault, raw_target: str | None) -> WikiPage | None:
    target = normalize_route_target(raw_target)
    return vault.pages_by_target.get(target) if target is not None else None


def search_vault(vault: WikiVault, query: str, *, limit: int = 20) -> tuple[SearchResult, ...]:
    """Search a selected vault, ranking page titles ahead of full text."""

    terms = tuple(part.casefold() for part in query.split() if part.strip())
    if not terms:
        return ()

    matches: list[tuple[int, WikiPage]] = []
    for page in vault.pages:
        if not all(term in page.search_text for term in terms):
            continue
        title = page.title.casefold()
        description = page.description.casefold()
        score = sum(
            12
            if title == term
            else 8
            if title.startswith(term)
            else 5
            if term in title
            else 2
            if term in description
            else 1
            for term in terms
        )
        matches.append((score, page))
    matches.sort(key=lambda item: (-item[0], item[1].title.casefold(), item[1].target))
    return tuple(
        SearchResult(page=page, excerpt=_search_excerpt(page, terms)) for _, page in matches[:limit]
    )


def _search_excerpt(page: WikiPage, terms: tuple[str, ...], *, width: int = 150) -> str:
    source = re.sub(r"\s+", " ", page.description or page.article_body).strip()
    if not source:
        return page.target
    folded = source.casefold()
    positions = [folded.find(term) for term in terms if folded.find(term) >= 0]
    start = max(0, min(positions, default=0) - 35)
    excerpt = source[start : start + width].strip()
    if start:
        excerpt = f"\\u2026{excerpt}"
    if start + width < len(source):
        excerpt = f"{excerpt}\\u2026"
    return excerpt
