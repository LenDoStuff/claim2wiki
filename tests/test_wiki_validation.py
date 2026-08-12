from pathlib import Path

from claim2wiki.wiki.validation import find_broken_wikilinks, wiki_target_paths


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


def test_wiki_target_paths_include_pages_and_exact_blocks(tmp_path: Path):
    wiki = _wiki_with_source(tmp_path)

    assert set(wiki_target_paths(wiki)) == {
        "sources/001",
        "sources/001#^src-001-s001",
        "sources/001#^src-001-s002",
        "summaries/001",
    }


def test_wiki_validator_accepts_exact_source_block_links(tmp_path: Path):
    assert find_broken_wikilinks(_wiki_with_source(tmp_path)) == []


def test_wiki_validator_reports_missing_page_and_block_targets(tmp_path: Path):
    wiki = _wiki_with_source(tmp_path)
    (wiki / "summaries" / "001.md").write_text(
        "Broken page [[entities/missing|missing]].\n"
        "Broken block [[sources/001#^src-001-s999]].\n",
        encoding="utf-8",
    )

    assert find_broken_wikilinks(wiki) == [
        "summaries/001.md:1: entities/missing",
        "summaries/001.md:2: sources/001#^src-001-s999",
    ]
