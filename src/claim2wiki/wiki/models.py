"""Immutable models for readable generated wikis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from claim2wiki.claims.models import PdfRectangle

_FIRST_TITLE_RE = re.compile(r"\A\s*#\s+.+?\s*(?:\n+|\Z)")


@dataclass(frozen=True)
class PdfSource:
    """A vault-contained original PDF plus any validated coordinate map."""

    path: Path
    source_sha256: str
    page_count: int | None
    blocks: Mapping[str, tuple[PdfRectangle, ...]]
    warning: str | None = None


@dataclass(frozen=True)
class WikiPage:
    """One indexed Markdown page inside a wiki vault."""

    target: str
    path: Path
    section: str
    title: str
    description: str
    metadata: Mapping[str, Any]
    body: str
    pdf_source: PdfSource | None = None
    pdf_warning: str | None = None

    @property
    def article_body(self) -> str:
        """Return the page body without the H1 already shown by the UI."""

        return _FIRST_TITLE_RE.sub("", self.body, count=1).strip()

    @property
    def search_text(self) -> str:
        aliases = self.metadata.get("aliases", [])
        alias_text = " ".join(item for item in aliases if isinstance(item, str)) if isinstance(
            aliases, list
        ) else ""
        return "\n".join((self.title, alias_text, self.description, self.body)).casefold()


@dataclass(frozen=True)
class WikiVault:
    """An immutable, filesystem-contained catalog of a generated wiki."""

    name: str
    root: Path
    pages: tuple[WikiPage, ...]
    pages_by_target: Mapping[str, WikiPage]

    @property
    def overview(self) -> WikiPage:
        return self.pages_by_target["index"]

    @property
    def label(self) -> str:
        claim_id = self.overview.metadata.get("claim_id")
        if isinstance(claim_id, str) and claim_id.strip():
            prefix = (
                "Claim"
                if self.name.startswith(("claim-v2-", "uploaded-claim-"))
                else "Case"
            )
            return f"{prefix} {claim_id.strip()}"
        return self.name

    def pages_in_section(self, section: str) -> tuple[WikiPage, ...]:
        return tuple(page for page in self.pages if page.section == section)


@dataclass(frozen=True)
class SearchResult:
    page: WikiPage
    excerpt: str


@dataclass(frozen=True)
class WikiSourceBlock:
    """One exact, addressable evidence block from a source page."""

    source_ref: str
    page_target: str
    block_id: str
    text: str
    source_title: str
    document_id: str | None
    document_type: str | None
    pdf_pages: tuple[int, ...] = ()
