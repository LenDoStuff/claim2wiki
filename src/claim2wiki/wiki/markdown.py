"""Safe wiki routes, link rewriting, and display metadata."""

from __future__ import annotations

import html
import posixpath
import re
from collections.abc import Iterator
from pathlib import PurePosixPath
from urllib.parse import quote, urlencode, urlsplit

from claim2wiki.wiki.catalog import _source_filename
from claim2wiki.wiki.models import WikiPage, WikiVault

_WIKILINK_RE = re.compile(r"\[\[([^\[\]\n]+)\]\]")
_MARKDOWN_LINK_RE = re.compile(r"(?<!!)\[([^\]\n]+)\]\(([^)\s]+)\)")
_BLOCK_ID_RE = re.compile(r"(?m)(?<!\S)\^([A-Za-z0-9][A-Za-z0-9._:-]*)(?=\s*$)")
_SAFE_EXTERNAL_SCHEMES = {"http", "https", "mailto"}


def build_page_url(vault_name: str, target: str, fragment: str | None = None) -> str:
    """Build a shareable, URL-encoded route for one cataloged wiki page."""

    parameters = {"wiki": vault_name, "page": target}
    if fragment:
        block_id = fragment.removeprefix("^")
        parameters["block"] = block_id
        route = f"?{urlencode(parameters)}#{quote(block_id, safe='-._:')}"
    else:
        route = f"?{urlencode(parameters)}"
    return route


def build_browse_url(vault_name: str, target: str, fragment: str | None = None) -> str:
    """Build a root-relative Browse URL usable from any native Streamlit page."""

    return f"/{build_page_url(vault_name, target, fragment)}"


def _normalize_relative_target(current_target: str, link_target: str) -> Iterator[str]:
    candidate = link_target.strip().replace("\\", "/")
    if candidate.endswith(".md"):
        candidate = candidate[:-3]
    if not candidate or candidate.startswith("/"):
        return None

    current_parent = posixpath.dirname(current_target)
    relative = posixpath.normpath(posixpath.join(current_parent, candidate))
    root_relative = posixpath.normpath(candidate)
    for normalized in (relative, root_relative):
        if normalized not in {"", ".", ".."} and not normalized.startswith("../"):
            yield normalized


def resolve_link_target(
    vault: WikiVault,
    current_page: WikiPage,
    link_target: str,
) -> WikiPage | None:
    """Resolve root-relative, page-relative, and unambiguous basename links."""

    candidates = tuple(_normalize_relative_target(current_page.target, link_target))
    for candidate in candidates:
        page = vault.pages_by_target.get(candidate)
        if page is not None:
            return page

    plain_name = PurePosixPath(link_target.removesuffix(".md")).name
    basename_matches = [
        page for page in vault.pages if PurePosixPath(page.target).name == plain_name
    ]
    return basename_matches[0] if len(basename_matches) == 1 else None


def _split_target(raw_target: str) -> tuple[str, str | None]:
    target, separator, fragment = raw_target.partition("#")
    return target.strip(), fragment.strip() if separator and fragment.strip() else None


def internal_link_html(label: str, route: str, *, preview: str | None = None) -> str:
    """Render a validated internal route without Streamlit's forced new-tab target."""

    tooltip = f' title="{html.escape(preview, quote=True)}"' if preview else ""
    return (
        f'<a class="wiki-link" href="{html.escape(route, quote=True)}" target="_self"{tooltip}>'
        f"{html.escape(label)}</a>"
    )


def _unavailable(label: str, target: str) -> str:
    return (
        '<span class="unavailable-link" title="Page not found: '
        f'{html.escape(target, quote=True)}">{html.escape(label)}</span>'
    )


def _source_citation_label(page: WikiPage, fragment: str) -> str:
    source_name = page.metadata.get("source_title") or _source_filename(page.path, page.metadata)
    block_id = fragment.removeprefix("^")
    if page.pdf_source:
        pages = sorted({rect.page for rect in page.pdf_source.blocks.get(block_id, ())})
        if pages:
            return f"{source_name}, p. {', '.join(map(str, pages))}"
    sentence_match = re.search(r"(?:^|-)s(\d+)$", block_id)
    block_label = f"s{sentence_match.group(1)}" if sentence_match else block_id
    return f"{source_name} · passage {block_label}"


def render_wiki_markdown(
    vault: WikiVault,
    page: WikiPage,
    *,
    active_block: str | None = None,
) -> str:
    """Translate wiki navigation into safe, shareable Streamlit routes."""
    from claim2wiki.wiki.evidence import parse_source_blocks

    source_previews: dict[str, dict[str, str]] = {}

    def replace_wikilink(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        raw_target, separator, alias = inner.partition("|")
        target, fragment = _split_target(raw_target)
        linked_page = page if not target and fragment else resolve_link_target(vault, page, target)
        label = alias.strip() if separator and alias.strip() else ""
        if linked_page is None:
            return _unavailable(label or target or raw_target, raw_target)
        display = label or linked_page.title
        if not label and fragment and linked_page.section == "sources":
            display = _source_citation_label(linked_page, fragment)
        destination = build_page_url(vault.name, linked_page.target, fragment)
        preview = None
        if fragment and linked_page.section == "sources":
            if linked_page.target not in source_previews:
                source_previews[linked_page.target] = {
                    block.block_id: block.text for block in parse_source_blocks(linked_page)
                }
            preview = source_previews[linked_page.target].get(fragment.removeprefix("^"))
        return internal_link_html(display, destination, preview=preview[:700] if preview else None)

    rendered = _WIKILINK_RE.sub(replace_wikilink, page.article_body)

    def replace_markdown_link(match: re.Match[str]) -> str:
        label, destination = match.group(1), match.group(2)
        parsed = urlsplit(destination)
        scheme = parsed.scheme.casefold()
        if scheme in _SAFE_EXTERNAL_SCHEMES:
            return match.group(0)
        if scheme:
            return _unavailable(label, destination)
        if destination.startswith("?"):
            return match.group(0)
        if destination.startswith("#"):
            route = build_page_url(vault.name, page.target, destination[1:])
            return internal_link_html(label, route)

        target, fragment = _split_target(destination)
        if not target.endswith(".md"):
            return match.group(0)
        linked_page = resolve_link_target(vault, page, target)
        if linked_page is None:
            return _unavailable(label, destination)
        route = build_page_url(vault.name, linked_page.target, fragment)
        return internal_link_html(label, route)

    rendered = _MARKDOWN_LINK_RE.sub(replace_markdown_link, rendered)

    def replace_block_id(match: re.Match[str]) -> str:
        block_id = match.group(1)
        classes = "evidence-anchor"
        if block_id == active_block:
            classes += " evidence-anchor--active"
        return f'<span class="{classes}" id="{html.escape(block_id, quote=True)}"></span>'

    return _BLOCK_ID_RE.sub(
        replace_block_id,
        rendered,
    )


def metadata_badges(page: WikiPage) -> tuple[tuple[str, str], ...]:
    """Return the small, useful subset of frontmatter shown in the article header."""

    fields = (
        ("type", "Page"),
        ("claim_id", "Claim"),
        ("document_id", "Document"),
        ("claim_document_type", "Category"),
        ("source_relative_path", "Source"),
    )
    badges = []
    for key, label in fields:
        value = page.metadata.get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            badges.append((label, str(value).strip()))
    return tuple(badges)
