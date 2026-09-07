from __future__ import annotations

import json
from pathlib import Path

import pytest

from claim2wiki.claims.editorial import (
    CaseOutline,
    CaseOverview,
    SelectiveDocumentReader,
    _condense,
    _normalise_brief,
    _outline_quality,
)
from claim2wiki.claims.editorial_runtime import EditorialReader, short_evidence
from claim2wiki.claims.models import (
    ArticlePlan,
    CitedStatement,
    DocumentBrief,
    LocalClaimError,
    ManifestDocument,
    PromotedPartyDraft,
    SourceBlock,
)


def test_recorded_filename_citations_repair_only_the_bad_article(tmp_path):
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/editorial/invented-filename-citations.json").read_text(
            encoding="utf-8"
        )
    )
    references = {p["ref"]: p["ref"] for p in fixture["source_passages"]}
    labels = {ref: f"B{i:04d}" for i, ref in enumerate(sorted(references), 1)}
    plan = fixture["plan"]
    plan["citations"] = [labels.get(ref, ref) for ref in plan["citations"]]
    plan["related_keys"] = []

    class Client:
        model = "test/recorded-failure"
        calls = []

        def parse(self, *, output_type, user, **kwargs):
            data = json.loads(user)
            self.calls.append(output_type)
            if output_type is CaseOutline:
                return CaseOutline(
                    parties=[
                        PromotedPartyDraft(
                            kind="organization",
                            canonical_label="Insurer",
                            role="Insurer",
                            citations=["B0001"],
                        )
                    ],
                    articles=[ArticlePlan(**plan)],
                )
            assert output_type is ArticlePlan
            feedback = data["validation_feedback"]
            assert len(feedback["errors"]) == 2
            assert all(e["path"].startswith("articles[0].citations") for e in feedback["errors"])
            assert feedback["errors"][0]["reference"].endswith(".pdf")
            assert set(feedback["allowed_citations"]) == set(labels.values())
            assert feedback["invalid_item"]["key"] == plan["key"]
            return ArticlePlan(
                **{
                    **plan,
                    "rationale": "Explain the supplied policy conditions.",
                    "citations": ["B0001"],
                }
            )

    client = Client()
    reader = EditorialReader(client, tmp_path)
    args = (
        CaseOutline,
        "Organise",
        {"source_passages": fixture["source_passages"]},
        references,
        "Organising case articles",
    )
    outline = reader.call(*args, validate=_outline_quality)
    assert client.calls == [CaseOutline, ArticlePlan]
    assert outline.parties[0].canonical_label == "Insurer"
    assert outline.parties[0].citations == [sorted(references)[0]]
    assert outline.articles[0].citations == [sorted(references)[0]]
    assert reader.call(*args, validate=_outline_quality) == outline
    assert len(client.calls) == 2
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (tmp_path / "editorial-diagnostics").glob("*.json")
    ]
    assert any(len(r.get("validation_errors", [])) == 2 for r in records)


def test_short_handles_are_request_local_and_do_not_mutate_input():
    payload = {
        "source_passages": [{"ref": "legacy-B1", "text": "Source"}],
        "brief": {"summary": [{"text": "Source", "citations": ["long-source-id"]}]},
    }
    before = json.dumps(payload)
    supplied, mapping = short_evidence(
        payload,
        {"legacy-B1": "long-source-id", "long-source-id": "long-source-id", "unseen": "unseen"},
    )
    assert mapping == {"B0001": "long-source-id"}
    assert supplied["source_passages"][0]["ref"] == "B0001"
    assert supplied["brief"]["summary"][0]["citations"] == ["B0001"]
    assert json.dumps(payload) == before


def test_invalid_page_links_get_precise_feedback_and_are_not_cached(tmp_path):
    class Client:
        model = "test/keys"
        attempts = 0

        def parse(self, *, user, **kwargs):
            self.attempts += 1
            feedback = json.loads(user)["validation_feedback"]
            if self.attempts > 1:
                assert "unresolved related_keys" in feedback["errors"]
                assert "missing-page" in feedback["errors"]
                assert feedback["previous_response"]["articles"][0]["related_keys"]
            return CaseOutline(
                articles=[
                    ArticlePlan(
                        key="topic",
                        title="Topic",
                        rationale="Useful",
                        citations=["B0001"],
                        related_keys=["missing-page"] if self.attempts == 1 else [],
                    )
                ]
            )

    client = Client()
    reader = EditorialReader(client, tmp_path)
    result = reader.call(
        CaseOutline,
        "Plan",
        {"source_passages": [{"ref": "s1", "text": "A"}]},
        {"s1": "s1"},
        "Plan",
        validate=_outline_quality,
    )
    assert client.attempts == 2
    assert result.articles[0].related_keys == []
    assert len(list((tmp_path / "editorial").glob("*.json"))) == 1


def test_corrective_review_replaces_errors_and_retains_supporting_notes(tmp_path):
    class Client:
        model = "test/review"

        def parse(self, *, user, system, **kwargs):
            data = json.loads(user)["evidence"]
            assert "COMPLETE CORRECTED" in system
            assert "seven days" in data["brief"]["summary"][0]["text"]
            assert "26-30 May" in data["source_passages"][0]["text"]
            return DocumentBrief(
                title="Invoice",
                document_type="financial",
                summary=[
                    CitedStatement(
                        text="Site sheets are missing for 26-30 May (five days).",
                        citations=["B0001"],
                    )
                ],
                notes=[CitedStatement(text="The invoice remains unpaid.", citations=["B0002"])],
            )

    brief = DocumentBrief(
        title="Invoice",
        document_type="financial",
        summary=[CitedStatement(text="Missing seven days.", citations=["s1"])],
    )
    reader = SelectiveDocumentReader(Client(), tmp_path)
    corrected = reader.review_existing(
        claim_id="CASE",
        document=ManifestDocument(tmp_path / "invoice.txt", "invoice.txt", "d", "d"),
        blocks=[
            SourceBlock("s1", "No site sheets for 26-30 May."),
            SourceBlock("s2", "Invoice unpaid."),
        ],
        brief=brief,
    )
    assert "five days" in corrected.summary[0].text
    assert corrected.notes[0].citations == ["s2"]
    assert brief.summary[0].text == "Missing seven days."


def test_large_readings_reduce_without_dropping_any_input(tmp_path):
    seen = set()

    class Client:
        model = "test/condensation"

        def parse(self, *, user, **kwargs):
            data = json.loads(user)["evidence"]
            seen.update(x["overview"][0]["text"].split()[0] for x in data["readings"])
            ref = data["readings"][0]["overview"][0]["citations"][0]
            return CaseOverview(
                overview=[CitedStatement(text="Consolidated case", citations=[ref])]
            )

    values = [
        CaseOverview(
            overview=[CitedStatement(text=f"item{i} " + "detail " * 700, citations=[f"source-{i}"])]
        )
        for i in range(30)
    ]
    reader = EditorialReader(Client(), tmp_path)
    compact = _condense(
        reader,
        CaseOverview,
        values,
        {f"source-{i}": f"source-{i}" for i in range(30)},
        "Condense",
        8000,
        "Preserve material details.",
    )
    assert {f"item{i}" for i in range(30)} <= seen
    assert len(compact.model_dump_json()) < 8000
    assert all(v.overview[0].text.startswith("item") for v in values)


def test_summary_overflow_moves_whole_paragraphs_to_notes_without_failing():
    items = [
        CitedStatement(text=f"Paragraph {i}. " + ("detail " * 60).strip(), citations=[f"s{i}"])
        for i in range(23)
    ]
    brief = DocumentBrief(title="Invoice", document_type="financial", summary=items)
    _normalise_brief(brief)
    assert len(brief.summary) <= 3
    assert brief.summary + brief.notes == items
    before = brief.model_dump()
    _normalise_brief(brief)
    assert brief.model_dump() == before
    long = CitedStatement(text="Detail " * 400 + "However the cause is disputed.", citations=["s1"])
    brief = DocumentBrief(title="Report", document_type="evidence", summary=[long])
    _normalise_brief(brief)
    assert brief.summary == [long]  # preserve the qualification rather than truncate


def test_reasoning_change_invalidates_editorial_cache(tmp_path):
    class Client:
        model = "same/model"
        cache_identity = {"model": model, "reasoning_effort": "low"}
        count = 0

        def parse(self, **kwargs):
            self.count += 1
            return CaseOutline(case_notes=[CitedStatement(text="Note", citations=["B0001"])])

    client = Client()
    reader = EditorialReader(client, tmp_path)
    args = (
        CaseOutline,
        "Plan",
        {"source_passages": [{"ref": "s1", "text": "A"}]},
        {"s1": "s1"},
        "Plan",
    )
    reader.call(*args)
    reader.call(*args)
    client.cache_identity = {"model": client.model, "reasoning_effort": "medium"}
    reader.call(*args)
    assert client.count == 2


def test_provider_failure_is_distinguished_from_invalid_model_output(tmp_path):
    from claim2wiki.ai.settings import AIServiceError

    class Client:
        model = "test/provider"
        count = 0

        def parse(self, **kwargs):
            self.count += 1
            running = list((tmp_path / "editorial-diagnostics").glob("*.json"))
            assert len(running) == 1
            assert json.loads(running[0].read_text(encoding="utf-8"))["state"] == "running"
            raise AIServiceError("Provider unavailable after transport retries")

    client = Client()
    reader = EditorialReader(client, tmp_path)
    with pytest.raises(LocalClaimError, match="AI service failed"):
        reader.call(
            CaseOutline,
            "Plan",
            {"source_passages": [{"ref": "s1", "text": "A"}]},
            {"s1": "s1"},
            "Plan",
        )
    assert client.count == 1
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (tmp_path / "editorial-diagnostics").glob("*.json")
    ]
    assert any(r.get("error_category") == "provider" and r["state"] == "failed" for r in records)
