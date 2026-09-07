from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from claim2wiki.wiki.catalog import (
    discover_vaults,
    load_vault,
    normalize_route_target,
    search_vault,
    select_page,
)
from claim2wiki.wiki.markdown import build_page_url, metadata_badges, render_wiki_markdown
from claim2wiki.wiki.pdf import pdf_annotations


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("page", ["index.md", "sources/001.md"])
def test_unreadable_vault_does_not_hide_healthy_claims(tmp_path: Path, caplog, page):
    _make_vault(tmp_path, "claim-v2-healthy")
    _make_vault(tmp_path, "claim-v2-unreadable")
    (tmp_path / "wikis" / "claim-v2-unreadable" / "wiki" / page).write_bytes(b"\xff\xfe")

    assert [vault.name for vault in discover_vaults(tmp_path)] == ["claim-v2-healthy"]
    assert "Skipping unreadable wiki vault claim-v2-unreadable" in caplog.text


def _make_vault(
    project_root: Path,
    name: str = "claim-v2-demo",
    *,
    collection: str = "wikis",
):
    vault_dir = project_root / collection / name
    wiki = vault_dir / "wiki"
    _write(
        wiki / "index.md",
        """---
type: Index
description: Handler overview for the demo claim.
claim_id: CLM-123
---

# Demo claim

Review the [[concepts/claim-timeline|material timeline]] and the
[[summaries/001|first document]]. A missing [[entities/ghost|record]] is unavailable.
""",
    )
    _write(
        wiki / "concepts" / "claim-timeline.md",
        """---
type: Concept
description: Material claim events.
---

# Material Timeline

- **2026-01-01 â€” Injury:** Initial event. [[sources/001#^src-001-s001]] ^evt-one
""",
    )
    _write(
        wiki / "summaries" / "001.md",
        """---
type: Summary
document_id: doc-1
claim_document_type: evidence
---

# First Document

[Timeline](../concepts/claim-timeline.md#^evt-one)

[Project](https://example.com) [unsafe](javascript:alert)
""",
    )
    _write(
        wiki / "sources" / "001.md",
        """---
type: Source
source_relative_path: raw/documents/001.md
---

# Source document

The claimant reported an injury.
^src-001-s001
""",
    )
    _write(wiki / "log.md", "# Generation Log\n\nComplete.\n")
    return load_vault(vault_dir)


def _configure_pdf_source(
    vault_dir: Path,
    *,
    media_path: str = "raw/originals/001.pdf",
    map_path: str = "raw/pdf-maps/001.json",
    metadata_hash: str | None = None,
    map_hash: str | None = None,
    map_text: str | None = None,
) -> str:
    pdf_bytes = b"%PDF-1.7\nClaim2Wiki fixture\n%%EOF\n"
    pdf_path = vault_dir / "raw" / "originals" / "001.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(pdf_bytes)
    source_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    metadata_hash = metadata_hash or source_hash
    map_hash = map_hash or source_hash
    mapping = {
        "version": 1,
        "source_sha256": map_hash,
        "page_count": 2,
        "blocks": {
            "src-001-s001": [
                {"page": 2, "x": 72.0, "y": 91.5, "width": 180.0, "height": 12.0},
                {"page": 2, "x": 72.0, "y": 105.5, "width": 80.0, "height": 12.0},
            ]
        },
    }
    target_map = vault_dir / "raw" / "pdf-maps" / "001.json"
    _write(target_map, map_text if map_text is not None else json.dumps(mapping))
    _write(
        vault_dir / "wiki" / "sources" / "001.md",
        f"""---
type: Source
source_relative_path: report.pdf
source_sha256: {metadata_hash}
source_media_type: application/pdf
source_media_path: {media_path}
source_map_path: {map_path}
---

# Source document

The claimant reported an injury.
^src-001-s001
""",
    )
    return source_hash


def test_discover_vaults_prioritizes_claim_and_ignores_incomplete_directories(tmp_path):
    _make_vault(tmp_path, "archive-z")
    _make_vault(tmp_path, "other-case")
    _make_vault(tmp_path, "claim-v2-case")
    (tmp_path / "wikis" / "claim-v2-incomplete" / "wiki").mkdir(parents=True)

    vaults = discover_vaults(tmp_path)

    assert [vault.name for vault in vaults] == ["claim-v2-case", "archive-z", "other-case"]
    assert vaults[0].label == "Claim CLM-123"


def test_discover_vaults_includes_private_uploaded_claims(tmp_path):
    _make_vault(tmp_path, "claim-v2-normal")
    private = _make_vault(
        tmp_path / ".claim2wiki",
        "uploaded-claim-private",
        collection="vaults",
    )

    vaults = discover_vaults(tmp_path)

    assert [vault.name for vault in vaults] == [
        "uploaded-claim-private",
        "claim-v2-normal",
    ]
    assert vaults[0].root == private.root
    assert vaults[0].label == "Claim CLM-123"


def test_catalog_preserves_section_order_and_parses_frontmatter(tmp_path):
    vault = _make_vault(tmp_path)

    assert vault is not None
    assert [page.section for page in vault.pages] == [
        "overview",
        "concepts",
        "summaries",
        "sources",
        "log",
    ]
    assert vault.overview.title == "Demo claim"
    assert vault.overview.description == "Handler overview for the demo claim."
    summary = vault.pages_by_target["summaries/001"]
    assert ("Document", "doc-1") in metadata_badges(summary)
    assert summary.article_body.startswith("[Timeline]")
    assert vault.pages_by_target["sources/001"].title == "001.md"


def test_search_ranks_titles_and_returns_excerpts(tmp_path):
    vault = _make_vault(tmp_path)
    assert vault is not None

    results = search_vault(vault, "timeline")

    assert results[0].page.target == "concepts/claim-timeline"
    assert {result.page.target for result in results} >= {"index", "summaries/001"}
    assert "Timeline" in results[0].page.title
    assert search_vault(vault, "does-not-exist") == ()


def test_routes_are_encoded_and_path_traversal_is_rejected(tmp_path):
    vault = _make_vault(tmp_path)
    assert vault is not None

    assert build_page_url("claim v2", "sources/001", "^src-001-s001") == (
        "?wiki=claim+v2&page=sources%2F001&block=src-001-s001#src-001-s001"
    )
    assert normalize_route_target(None) == "index"
    assert normalize_route_target("concepts/claim-timeline.md") == "concepts/claim-timeline"
    assert normalize_route_target("../../README") is None
    assert normalize_route_target("C:\\Windows\\system.ini") is None
    assert select_page(vault, "../../README") is None
    assert select_page(vault, "sources/001") == vault.pages_by_target["sources/001"]


def test_renderer_converts_wikilinks_aliases_citations_and_missing_targets(tmp_path):
    vault = _make_vault(tmp_path)
    assert vault is not None

    overview = render_wiki_markdown(vault, vault.overview)
    timeline = render_wiki_markdown(vault, vault.pages_by_target["concepts/claim-timeline"])
    source = render_wiki_markdown(
        vault,
        vault.pages_by_target["sources/001"],
        active_block="src-001-s001",
    )

    assert (
        'href="?wiki=claim-v2-demo&amp;page=concepts%2Fclaim-timeline" target="_self">'
        "material timeline</a>" in overview
    )
    assert (
        'href="?wiki=claim-v2-demo&amp;page=summaries%2F001" target="_self">'
        "first document</a>" in overview
    )
    assert 'class="unavailable-link"' in overview
    assert (
        "?wiki=claim-v2-demo&amp;page=sources%2F001&amp;block=src-001-s001#src-001-s001" in timeline
    )
    assert ">001.md · passage s001</a>" in timeline
    assert '<span class="evidence-anchor" id="evt-one"></span>' in timeline
    assert (
        '<span class="evidence-anchor evidence-anchor--active" id="src-001-s001"></span>' in source
    )


def test_renderer_converts_relative_markdown_and_preserves_only_safe_external_links(tmp_path):
    vault = _make_vault(tmp_path)
    assert vault is not None

    rendered = render_wiki_markdown(vault, vault.pages_by_target["summaries/001"])

    assert (
        'href="?wiki=claim-v2-demo&amp;page=concepts%2Fclaim-timeline&amp;block=evt-one#evt-one" '
        'target="_self">Timeline</a>' in rendered
    )
    assert "[Project](https://example.com)" in rendered
    assert "javascript:alert" in rendered
    assert 'class="unavailable-link"' in rendered


def test_malformed_frontmatter_does_not_break_catalog(tmp_path):
    vault = _make_vault(tmp_path)
    assert vault is not None
    page_path = vault.root / "concepts" / "malformed.md"
    _write(page_path, "---\ndescription: [invalid\n---\n# Still readable\n")

    reloaded = load_vault(vault.root.parent)

    assert reloaded is not None
    assert reloaded.pages_by_target["concepts/malformed"].title == "Still readable"
    assert reloaded.pages_by_target["concepts/malformed"].description == ""


def test_pdf_source_paths_maps_and_annotations_are_validated(tmp_path):
    vault = _make_vault(tmp_path)
    assert vault is not None
    _configure_pdf_source(vault.root.parent)

    reloaded = load_vault(vault.root.parent)

    assert reloaded is not None
    page = reloaded.pages_by_target["sources/001"]
    assert page.pdf_warning is None
    assert page.pdf_source is not None
    assert page.pdf_source.path == (vault.root.parent / "raw" / "originals" / "001.pdf")
    annotations = pdf_annotations(page.pdf_source, "src-001-s001")
    assert len(annotations) == 2
    assert annotations[0]["page"] == 2
    assert annotations[0]["y"] == 97.5
    assert annotations[0]["height"] == 0.01
    assert annotations[0]["color"] == "rgba(255, 224, 51, 0.36)"
    assert "border" not in annotations[0]
    assert pdf_annotations(page.pdf_source, None) == []
    assert pdf_annotations(page.pdf_source, "src-unknown") == []


@pytest.mark.parametrize(
    "media_path",
    [
        "../outside.pdf",
        "C:/Windows/system.pdf",
        "raw/originals/001.txt",
        "raw/originals/missing.pdf",
    ],
)
def test_pdf_source_rejects_unsafe_or_missing_media_paths(tmp_path, media_path):
    vault = _make_vault(tmp_path)
    assert vault is not None
    _configure_pdf_source(vault.root.parent, media_path=media_path)

    reloaded = load_vault(vault.root.parent)

    assert reloaded is not None
    page = reloaded.pages_by_target["sources/001"]
    assert page.pdf_source is None
    assert "showing extracted text only" in (page.pdf_warning or "").casefold()


@pytest.mark.parametrize(
    ("map_path", "map_text", "mismatched_map"),
    [
        ("raw/pdf-maps/missing.json", None, False),
        ("raw/pdf-maps/001.txt", None, False),
        ("raw/pdf-maps/001.json", "{not-json", False),
        ("raw/pdf-maps/001.json", None, True),
    ],
)
def test_pdf_viewer_survives_missing_or_invalid_coordinate_maps(
    tmp_path, map_path, map_text, mismatched_map
):
    vault = _make_vault(tmp_path)
    assert vault is not None
    other_hash = "0" * 64 if mismatched_map else None
    _configure_pdf_source(
        vault.root.parent,
        map_path=map_path,
        map_text=map_text,
        map_hash=other_hash,
    )

    reloaded = load_vault(vault.root.parent)

    assert reloaded is not None
    page = reloaded.pages_by_target["sources/001"]
    assert page.pdf_source is not None
    assert page.pdf_source.blocks == {}
    assert "highlighting is disabled" in (page.pdf_warning or "")


def test_pdf_source_rejects_original_hash_mismatch(tmp_path):
    vault = _make_vault(tmp_path)
    assert vault is not None
    _configure_pdf_source(vault.root.parent, metadata_hash="f" * 64)

    reloaded = load_vault(vault.root.parent)

    assert reloaded is not None
    page = reloaded.pages_by_target["sources/001"]
    assert page.pdf_source is None
    assert "hash does not match" in (page.pdf_warning or "")
