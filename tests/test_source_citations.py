from pathlib import Path

from claim2wiki.source_citations import (
    install_openkb_source_citations,
    source_citation_targets,
)


def _wiki_with_source(tmp_path: Path) -> Path:
    wiki = tmp_path / "wiki"
    (wiki / "sources").mkdir(parents=True)
    (wiki / "summaries").mkdir()
    (wiki / "sources" / "001.md").write_text(
        "First source sentence. ^src-001-s001\n\n"
        "Second source sentence. ^src-001-s002\n",
        encoding="utf-8",
    )
    (wiki / "summaries" / "001.md").write_text(
        "Claim. [[sources/001#^src-001-s001]]\n",
        encoding="utf-8",
    )
    return wiki


def test_source_citation_targets_include_pages_and_exact_blocks(tmp_path: Path):
    wiki = _wiki_with_source(tmp_path)

    assert source_citation_targets(wiki) == {
        "sources/001",
        "sources/001#^src-001-s001",
        "sources/001#^src-001-s002",
    }


def test_openkb_preserves_and_lints_exact_source_block_links(tmp_path: Path):
    from openkb import lint as openkb_lint

    wiki = _wiki_with_source(tmp_path)
    install_openkb_source_citations()
    targets = openkb_lint.list_existing_wiki_targets(wiki)

    cleaned, ghosts = openkb_lint.strip_ghost_wikilinks(
        "Claim. [[sources/001#^src-001-s001]]",
        targets,
    )

    assert cleaned == "Claim. [[sources/001#^src-001-s001]]"
    assert ghosts == []
    assert openkb_lint.find_broken_links(wiki) == []


def test_openkb_expands_valid_bare_source_block_ids(tmp_path: Path):
    from openkb import lint as openkb_lint

    wiki = _wiki_with_source(tmp_path)
    install_openkb_source_citations()
    targets = openkb_lint.list_existing_wiki_targets(wiki)

    cleaned, ghosts = openkb_lint.strip_ghost_wikilinks(
        "Supported claim. ^src-001-s002",
        targets,
    )

    assert cleaned == "Supported claim. [[sources/001#^src-001-s002]]"
    assert ghosts == []
