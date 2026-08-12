"""Parse and resolve exact evidence blocks inside a wiki vault."""

from __future__ import annotations

import re

from claim2wiki.wiki.markdown import resolve_link_target
from claim2wiki.wiki.models import WikiPage, WikiSourceBlock, WikiVault

_BLOCK_ANCHOR_RE = re.compile(
    r"(?m)(?<!\S)\^([A-Za-z0-9][A-Za-z0-9._:-]*)\s*$"
)
_WIKILINK_RE = re.compile(r"\[\[([^\[\]\n]+)\]\]")


def parse_source_blocks(page: WikiPage) -> tuple[WikiSourceBlock, ...]:
    """Return ordered source blocks from an indexed source Markdown page."""

    if page.section != "sources":
        raise ValueError(f"Page is not a source page: {page.target}")
    body = page.article_body
    cursor = 0
    blocks: list[WikiSourceBlock] = []
    for match in _BLOCK_ANCHOR_RE.finditer(body):
        text = body[cursor : match.start()].strip()
        cursor = match.end()
        if not text:
            continue
        block_id = match.group(1)
        pdf_pages = ()
        if page.pdf_source is not None:
            pdf_pages = tuple(
                dict.fromkeys(
                    rectangle.page
                    for rectangle in page.pdf_source.blocks.get(block_id, ())
                )
            )
        document_id = page.metadata.get("document_id")
        document_type = page.metadata.get("claim_document_type")
        blocks.append(
            WikiSourceBlock(
                source_ref=f"{page.target}#^{block_id}",
                page_target=page.target,
                block_id=block_id,
                text=text,
                source_title=page.title,
                document_id=document_id if isinstance(document_id, str) else None,
                document_type=document_type if isinstance(document_type, str) else None,
                pdf_pages=pdf_pages,
            )
        )
    return tuple(blocks)


def resolve_source_ref(vault: WikiVault, raw_ref: str) -> WikiSourceBlock:
    """Resolve a canonical source reference inside exactly one selected vault."""

    target, separator, fragment = raw_ref.strip().partition("#^")
    if not separator or not target or not fragment or any(char.isspace() for char in raw_ref):
        raise ValueError(f"Invalid source reference: {raw_ref}")
    page = vault.pages_by_target.get(target)
    if page is None or page.section != "sources":
        raise ValueError(f"Unknown source page in selected vault: {target}")
    block = next(
        (candidate for candidate in parse_source_blocks(page) if candidate.block_id == fragment),
        None,
    )
    if block is None:
        raise ValueError(f"Unknown source block in selected vault: {raw_ref}")
    return block


def source_refs_in_markdown(
    vault: WikiVault,
    page: WikiPage,
    markdown: str,
) -> tuple[str, ...]:
    """Return unique, valid source refs linked from a Markdown fragment."""

    references: list[str] = []
    for match in _WIKILINK_RE.finditer(markdown):
        raw_target = match.group(1).partition("|")[0].strip()
        target, separator, fragment = raw_target.partition("#^")
        if not separator or not fragment:
            continue
        linked_page = resolve_link_target(vault, page, target)
        if linked_page is None or linked_page.section != "sources":
            continue
        source_ref = f"{linked_page.target}#^{fragment}"
        try:
            resolve_source_ref(vault, source_ref)
        except ValueError:
            continue
        if source_ref not in references:
            references.append(source_ref)
    return tuple(references)
