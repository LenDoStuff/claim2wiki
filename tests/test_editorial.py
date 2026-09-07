from __future__ import annotations

import json
from pathlib import Path

import pytest

from claim2wiki.bundles.export import export_claim_bundle
from claim2wiki.bundles.import_ import import_claim_bundle
from claim2wiki.claims.editorial import (
    ArticleBody,
    CaseEditor,
    CaseOutline,
    CaseOverview,
    EditorialReader,
    SelectiveDocumentReader,
)
from claim2wiki.claims.models import (
    ArticlePlan,
    ArticleSection,
    ArticleTableRow,
    CaseArticleDraft,
    CitedStatement,
    ClaimSynthesisDraft,
    DocumentBrief,
    LocalClaimError,
    PromotedEventDraft,
    SourceBlock,
    TopicCandidate,
)
from claim2wiki.claims.preprocess import LocalClaimPreprocessor
from claim2wiki.claims.synthesis import resolve_claim_synthesis
from claim2wiki.wiki.builder import WikiBuilder
from claim2wiki.wiki.catalog import load_vault, search_vault
from claim2wiki.wiki.evidence import parse_source_blocks
from claim2wiki.wiki.markdown import render_wiki_markdown
from claim2wiki.wiki.notes import publication_lock, read_note, save_note
from claim2wiki.wiki.validation import find_broken_wikilinks


class EditorialClient:
    model = "test/editor"

    def __init__(self):
        self.calls = []
        self.title = "Charging equipment and maintenance"
        self.fail_review = False

    def parse(self, *, output_type, user, system, label):
        payload = json.loads(user)["evidence"]
        self.calls.append((output_type, payload, system))
        if output_type is DocumentBrief and "brief" not in payload:
            passage = payload["source_passages"][0]
            return DocumentBrief(
                title=payload["title"] or "Inspection record",
                document_type="evidence",
                summary=[CitedStatement(text=passage["text"], citations=[passage["ref"]])],
            )
        if output_type is DocumentBrief:
            passages = payload["source_passages"]
            notes = [
                CitedStatement(text=p["text"], citations=[p["ref"]])
                for p in passages
                if "due on" in p["text"]
            ]
            candidates = [
                TopicCandidate(
                    title="Charging equipment",
                    text="Compare the accounts of cable maintenance.",
                    citations=[p["ref"]],
                    origin="question",
                )
                for p in passages
                if "contractor reports" in p["text"]
            ]
            return DocumentBrief(
                **{
                    **payload["brief"],
                    "notes": [n.model_dump() for n in notes],
                    "topic_candidates": [c.model_dump() for c in candidates],
                }
            )
        if output_type is CaseOutline:
            if "outline" in payload:
                return CaseOutline(**payload["outline"])
            readings = payload["readings"]
            brief = readings[0]["brief"]
            seed = brief["topic_candidates"][0]["citations"][0]
            return CaseOutline(
                case_notes=[CitedStatement(**note) for note in brief["notes"]],
                articles=[
                    ArticlePlan(
                        key="charging-equipment",
                        title=self.title,
                        aliases=["Charging equipment"],
                        rationale="Compare the maintenance accounts before drawing a conclusion.",
                        citations=[seed],
                        search_queries=["cable", "heat damage", "response due"],
                    )
                ],
            )
        if output_type is ArticleBody:
            if "Reviewing" in label and self.fail_review:
                raise LocalClaimError("Simulated invalid review")
            passages = payload["source_passages"]
            assert any("older heat damage" in p["text"] for p in passages)
            assert any("denies replacing" in p["text"] for p in passages)
            paragraphs = [
                CitedStatement(text=p["text"], citations=[p["ref"]])
                for p in passages
                if "cause remains uncertain" in p["text"]
            ]
            rows = [
                ArticleTableRow(cells=[p["title"], p["text"]], citations=[p["ref"]])
                for p in passages
                if "cable" in p["text"]
            ]
            return ArticleBody(
                sections=[
                    ArticleSection(
                        title="Different accounts",
                        paragraphs=paragraphs,
                        columns=["Document", "Account"],
                        rows=rows,
                    )
                ]
            )
        if output_type is CaseOverview:
            if "reading" in payload:
                return CaseOverview(**payload["reading"])
            return CaseOverview(overview=[CitedStatement(**payload["readings"][0]["overview"][0])])
        raise AssertionError(f"Unexpected stage {output_type}")


def setup_case(tmp_path: Path):
    (tmp_path / "report.txt").write_text(
        "Alex inspected the warehouse.\n\n"
        "The contractor reports replacing the cable on 4 May.\n\n"
        "The engineer observed older heat damage and said the cause remains uncertain.\n\n"
        "A response is due on 20 May.",
        encoding="utf-8",
    )
    (tmp_path / "letter.txt").write_text(
        "The insurer requested laboratory testing.\n\nThe electrician denies replacing the cable.",
        encoding="utf-8",
    )
    path = tmp_path / "claim.yaml"
    path.write_text(
        "version: 1\ndocuments:\n  - path: report.txt\n  - path: letter.txt\n", encoding="utf-8"
    )
    return path


def editor_builder(monkeypatch, tmp_path, client):
    def factory(runtime, settings):
        return LocalClaimPreprocessor(
            runtime, SelectiveDocumentReader(client, runtime), CaseEditor(client, runtime)
        )

    monkeypatch.setattr("claim2wiki.wiki.builder.new_local_preprocessor", factory)
    return WikiBuilder(tmp_path, None)


def test_selective_pipeline_rereads_sources_and_builds_connected_articles(monkeypatch, tmp_path):
    client = EditorialClient()
    builder = editor_builder(monkeypatch, tmp_path, client)
    result = builder.build_local(setup_case(tmp_path), "READABLE-CASE")
    assert result.graph_path is None and result.evidence_path is None
    assert not (result.kb_dir / "raw" / "evidence" / "graph.json").exists()
    assert len(result.article_paths) == 1
    article = result.article_paths[0].read_text(encoding="utf-8")
    assert "cause remains uncertain" in article
    assert "denies replacing" in article
    assert "| Document | Account | Sources |" in article
    assert "## Key documents" in article
    assert "## Related pages" not in article  # optional sections remain absent
    summary = result.summary_paths[0].read_text(encoding="utf-8")
    assert "older heat damage" not in summary  # recovered from full sources, not a brief
    assert "due on 20 May" in summary  # omission review recovered a consequential singleton
    assert result.article_paths[0].stem in summary
    assert result.article_paths[0].stem in result.source_paths[0].read_text(encoding="utf-8")
    assert find_broken_wikilinks(result.kb_dir / "wiki") == []
    vault = load_vault(result.kb_dir)
    page = vault.pages_by_target[f"articles/{result.article_paths[0].stem}"]
    assert search_vault(vault, "charging equipment")[0].page == page
    rendered = render_wiki_markdown(vault, page)
    assert 'title="' in rendered  # citations expose source passage previews
    assert "[[" not in rendered
    blocks = [
        block
        for source in vault.pages_in_section("sources")
        for block in parse_source_blocks(source)
    ]
    assert len(blocks) == 6 and all("Used in this case" not in block.text for block in blocks)


def test_rebuild_reuses_articles_and_preserves_notes_and_bundle_identities(monkeypatch, tmp_path):
    client = EditorialClient()
    builder = editor_builder(monkeypatch, tmp_path, client)
    manifest = setup_case(tmp_path)
    first = builder.build_local(manifest, "READABLE-CASE")
    initial_calls = len(client.calls)
    builder.build_local(manifest, "READABLE-CASE")
    assert len(client.calls) == initial_calls
    vault = load_vault(first.kb_dir)
    page = vault.pages_by_target[f"articles/{first.article_paths[0].stem}"]
    save_note(vault, page, "Correction to review: [[a personal shorthand]]")
    client.title = "What do we know about the charging cable?"
    with (tmp_path / "report.txt").open("a", encoding="utf-8") as stream:
        stream.write("\n\nAn additional inspection was requested.")
    rebuilt = builder.build_local(manifest, "READABLE-CASE")
    assert rebuilt.article_paths == first.article_paths
    assert read_note(load_vault(rebuilt.kb_dir), page).startswith("Correction to review")
    changes = (rebuilt.kb_dir / "wiki" / "concepts" / "claim-changes.md").read_text(
        encoding="utf-8"
    )
    assert "Updated [[articles/" in changes
    bundle = export_claim_bundle(tmp_path, rebuilt.kb_dir.name)
    imported = import_claim_bundle(tmp_path / "restored", bundle.read_bytes())
    restored = tmp_path / "restored" / ".claim2wiki" / "vaults" / imported.wiki_name
    assert (restored / "raw" / "editorial" / "state.json").read_bytes() == (
        rebuilt.kb_dir / "raw" / "editorial" / "state.json"
    ).read_bytes()
    assert read_note(load_vault(restored), page).startswith("Correction to review")
    assert find_broken_wikilinks(restored / "wiki") == []


def test_note_saved_during_render_survives_publication(monkeypatch, tmp_path):
    client = EditorialClient()
    builder = editor_builder(monkeypatch, tmp_path, client)
    manifest = setup_case(tmp_path)
    first = builder.build_local(manifest, "READABLE-CASE")
    vault = load_vault(first.kb_dir)
    page = vault.pages_by_target[f"articles/{first.article_paths[0].stem}"]
    render = builder._render_claim

    def render_with_edit(*args):
        result = render(*args)
        save_note(vault, page, "A correction entered while this build was rendering.")
        return result

    monkeypatch.setattr(builder, "_render_claim", render_with_edit)
    builder.build_local(manifest, "READABLE-CASE")
    assert "while this build" in read_note(vault, page)
    with publication_lock(first.kb_dir):
        with pytest.raises(OSError, match="being published"):
            save_note(vault, page, "Should not overwrite")
    assert "while this build" in read_note(vault, page)


def test_invalid_article_citation_cannot_reference_unseen_but_real_block(tmp_path):
    class Client:
        model = "test/client"

        def parse(self, **kwargs):
            return ArticleBody(
                sections=[
                    ArticleSection(
                        title="Account",
                        paragraphs=[
                            CitedStatement(text="Unsupported", citations=["real-but-unseen"])
                        ],
                    )
                ]
            )

    reader = EditorialReader(Client(), tmp_path)
    with pytest.raises(LocalClaimError, match="failed citation/schema validation"):
        reader.call(
            ArticleBody,
            "Write an article",
            {
                "source_passages": [{"ref": "shown", "text": "Actual source"}],
            },
            {"shown": "shown", "real-but-unseen": "real-but-unseen"},
            "Writing",
        )
    assert not list((tmp_path / "editorial").glob("*.json"))


def test_article_failure_resumes_completed_readings_and_keeps_published_wiki(monkeypatch, tmp_path):
    client = EditorialClient()
    builder = editor_builder(monkeypatch, tmp_path, client)
    manifest = setup_case(tmp_path)
    first = builder.build_local(manifest, "READABLE-CASE")
    before = first.article_paths[0].read_bytes()
    with (tmp_path / "report.txt").open("a", encoding="utf-8") as stream:
        stream.write("\n\nFurther cable testing is pending.")
    client.fail_review = True
    with pytest.raises(LocalClaimError):
        builder.build_local(manifest, "READABLE-CASE")
    assert first.article_paths[0].read_bytes() == before
    reading_count = sum(kind is DocumentBrief for kind, _, _ in client.calls)
    client.fail_review = False
    builder.build_local(manifest, "READABLE-CASE")
    assert sum(kind is DocumentBrief for kind, _, _ in client.calls) == reading_count


def test_wording_changes_keep_event_and_article_identity():
    draft = ClaimSynthesisDraft(
        overview=[CitedStatement(text="Case", citations=["b1"])],
        timeline=[
            PromotedEventDraft(
                canonical_label="Site inspection",
                date="4 May",
                significance="Initial account",
                citations=["b1"],
            )
        ],
        articles=[
            CaseArticleDraft(
                key="cable",
                title="Cable maintenance",
                rationale="Compare",
                citations=["b1"],
                sections=[
                    ArticleSection(
                        title="Accounts",
                        paragraphs=[CitedStatement(text="Account", citations=["b1"])],
                    )
                ],
            )
        ],
    )
    original = resolve_claim_synthesis("CASE", draft, {"b1"})
    draft.timeline[0].canonical_label = "Inspection of charging equipment"
    draft.timeline[0].aliases = ["Site inspection"]
    draft.timeline[0].significance = "A revised explanation of its significance"
    draft.articles[0].title = "What happened to the cable?"
    revised = resolve_claim_synthesis("CASE", draft, {"b1"}, previous=original)
    assert revised.timeline[0].event_id == original.timeline[0].event_id
    assert revised.articles[0].article_id == original.articles[0].article_id
    draft.timeline[0].canonical_label = "A different event on the same date"
    draft.timeline[0].aliases = []
    distinct = resolve_claim_synthesis("CASE", draft, {"b1"}, previous=original)
    assert distinct.timeline[0].event_id != original.timeline[0].event_id


def test_invalid_article_links_and_comparison_rows_are_rejected():
    with pytest.raises(ValueError, match="equally sized"):
        ArticleSection(
            title="Comparison",
            columns=["Account", "Date"],
            rows=[ArticleTableRow(cells=["Only one cell"], citations=["b1"])],
        )
    draft = ClaimSynthesisDraft(
        overview=[CitedStatement(text="Case", citations=["b1"])],
        articles=[
            CaseArticleDraft(
                key="cable",
                title="Cable",
                rationale="Compare",
                citations=["b1"],
                related_keys=["invented"],
                sections=[
                    ArticleSection(
                        title="Account",
                        paragraphs=[CitedStatement(text="Account", citations=["b1"])],
                    )
                ],
            )
        ],
    )
    with pytest.raises(LocalClaimError, match="unknown article"):
        resolve_claim_synthesis("CASE", draft, {"b1"})


def test_unrelated_new_document_reuses_article_writing_and_review(monkeypatch, tmp_path):
    client = EditorialClient()
    builder = editor_builder(monkeypatch, tmp_path, client)
    manifest = setup_case(tmp_path)
    builder.build_local(manifest, "READABLE-CASE")
    article_calls = sum(kind is ArticleBody for kind, _, _ in client.calls)
    (tmp_path / "admin.txt").write_text("Administrative processing completed.", encoding="utf-8")
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("  - path: admin.txt\n")
    rebuilt = builder.build_local(manifest, "READABLE-CASE")
    assert len(rebuilt.source_paths) == 3
    assert sum(kind is ArticleBody for kind, _, _ in client.calls) == article_calls
    assert "Added document" in (
        rebuilt.kb_dir / "wiki" / "concepts" / "claim-changes.md"
    ).read_text(encoding="utf-8")


def test_large_document_reading_visits_every_batch_before_consolidating(tmp_path):
    from claim2wiki.claims.manifests import load_local_manifest

    manifest = load_local_manifest(setup_case(tmp_path), "LARGE-DOCUMENT")
    blocks = [SourceBlock(f"source-{i}", f"Passage {i}. " + "detail " * 400) for i in range(30)]

    class Client:
        model = "test/large-reader"
        seen = []

        def parse(self, **kwargs):
            payload = json.loads(kwargs["user"])["evidence"]
            if "brief" in payload:
                return DocumentBrief(**payload["brief"])
            if "source_passages" in payload:
                self.seen.extend(
                    passage["text"].split(".")[0] for passage in payload["source_passages"]
                )
                summaries = [
                    CitedStatement(text="Reading", citations=[payload["source_passages"][0]["ref"]])
                ]
            else:
                summaries = [
                    CitedStatement(**item)
                    for reading in payload["readings"]
                    for item in reading["summary"]
                ]
            return DocumentBrief(title="Large report", document_type="evidence", summary=summaries)

    client = Client()
    brief = SelectiveDocumentReader(client, tmp_path / "runtime")(
        claim_id=manifest.claim_id,
        document=manifest.documents[0],
        blocks=blocks,
    )
    assert client.seen == [f"Passage {i}" for i in range(30)]
    assert len(brief.summary) > 1
    assert all(ref.startswith("source-") for item in brief.summary for ref in item.citations)


def test_saved_brief_is_corrected_on_upgrade_without_reconverting_sources(monkeypatch, tmp_path):
    class Client(EditorialClient):
        def parse(self, **kwargs):
            result = super().parse(**kwargs)
            if kwargs["label"].startswith("Correcting saved reading"):
                payload = json.loads(kwargs["user"])["evidence"]
                assert payload["brief"]["summary"][0]["text"] == "Incorrect old reading"
                result.summary[0].text = payload["source_passages"][0]["text"]
            return result

    client = Client()
    builder = editor_builder(monkeypatch, tmp_path, client)
    manifest = setup_case(tmp_path)
    first = builder.build_local(manifest, "UPGRADE")
    record_path = next((first.kb_dir / ".claim2wiki/documents").glob("*.json"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["editorial_fingerprint"] = ""
    record["brief"]["summary"][0]["text"] = "Incorrect old reading"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    source_before = record_path.with_suffix(".md").read_bytes()
    count = len(client.calls)
    monkeypatch.setattr("claim2wiki.claims.preprocess.convert_local_document",
                        lambda *args: pytest.fail("Source conversion should be reused"))
    builder.build_local(manifest, "UPGRADE")
    corrected = json.loads(record_path.read_text(encoding="utf-8"))
    assert corrected["editorial_fingerprint"]
    assert "Incorrect old reading" not in corrected["brief"]["summary"][0]["text"]
    assert source_before == record_path.with_suffix(".md").read_bytes()
    assert sum(kind is DocumentBrief for kind, _, _ in client.calls[count:]) == 1


def test_switching_editor_model_reviews_saved_briefs_against_originals(monkeypatch, tmp_path):
    client = EditorialClient()
    builder = editor_builder(monkeypatch, tmp_path, client)
    manifest = setup_case(tmp_path)
    first = builder.build_local(manifest, "MODEL-SWITCH")
    count = len(client.calls)
    client.model = "test/second-editor"
    monkeypatch.setattr("claim2wiki.claims.preprocess.convert_local_document",
                        lambda *args: pytest.fail("Source conversion should be reused"))
    builder.build_local(manifest, "MODEL-SWITCH")
    readings = [payload for kind, payload, _ in client.calls[count:] if kind is DocumentBrief]
    assert len(readings) == 2  # one corrective review per document, no separate extraction call
    assert all("brief" in payload and "source_passages" in payload for payload in readings)
    records = [json.loads(p.read_text(encoding="utf-8"))
               for p in (first.kb_dir / ".claim2wiki/documents").glob("*.json")]
    assert all(record["model"] == client.model for record in records)
