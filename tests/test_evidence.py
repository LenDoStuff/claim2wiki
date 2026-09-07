from __future__ import annotations

import json
from pathlib import Path

import pytest

from claim2wiki.ai.settings import AIServiceError
from claim2wiki.claims.evidence import NimDocumentEvidenceExtractor, resolve_document_evidence
from claim2wiki.claims.evidence_models import (
    AssertionBasis,
    AssertionDraft,
    DocumentEvidenceDraft,
    EntityKind,
    EntityMentionDraft,
    EvidenceGraph,
    Predicate,
    SourceCertainty,
)
from claim2wiki.claims.manifests import load_local_manifest
from claim2wiki.claims.models import (
    CitedStatement,
    ClaimDocumentType,
    ClaimSynthesisDraft,
    DocumentBrief,
    LocalClaimError,
    SourceBlock,
)
from claim2wiki.claims.preprocess import new_local_preprocessor
from claim2wiki.claims.sources import create_source_blocks
from claim2wiki.claims.synthesis import _remap_citations, evidence_prompt_data
from claim2wiki.storage import sha256_file
from tests.fakes import FakeEvidenceExtractor, make_preprocessor


def _source(tmp_path):
    path = tmp_path / "engineer.txt"
    path.write_text(
        "Alex inspected the warehouse on 2026-02-01.\n\n"
        "Alex reported that water ingress may have damaged the wiring.",
        encoding="utf-8",
    )
    manifest_path = tmp_path / "claim.yaml"
    manifest_path.write_text("version: 1\ndocuments:\n  - path: engineer.txt\n", encoding="utf-8")
    manifest = load_local_manifest(manifest_path, "CLM-GRAPH")
    document = manifest.documents[0]
    blocks = create_source_blocks(path.read_text(encoding="utf-8"), document.wiki_stem)
    return manifest, document, blocks


def _draft(blocks):
    b1, b2 = [block.block_id for block in blocks]
    return DocumentEvidenceDraft(
        title="Engineer report",
        document_type="evidence",
        entities=[
            EntityMentionDraft(
                ref="P1", kind=EntityKind.PARTY, label="Alex", party_kind="person", citations=[b1]
            ),
            EntityMentionDraft(
                ref="E1",
                kind=EntityKind.EVENT,
                label="Inspection",
                event_date="2026-02-01",
                citations=[b1],
            ),
            EntityMentionDraft(ref="A1", kind=EntityKind.ASSET, label="Warehouse", citations=[b1]),
        ],
        assertions=[
            AssertionDraft(
                text="Alex inspected the warehouse.",
                subject="E1",
                predicate=Predicate.EXAMINED,
                object_entity="A1",
                attributed_to="P1",
                event_date="2026-02-01",
                basis=AssertionBasis.REPORTED,
                citations=[b1],
            ),
            AssertionDraft(
                text="Alex reported possible damage from water ingress.",
                subject="A1",
                predicate=Predicate.DESCRIBED_AS,
                object_value="Possible water damage",
                attributed_to="P1",
                basis=AssertionBasis.REPORTED,
                certainty=SourceCertainty.UNCERTAIN,
                recorded_date="2026-02-02",
                citations=[b2],
            ),
        ],
    )


def _resolve(tmp_path, *, draft=None):
    manifest, document, blocks = _source(tmp_path)
    return resolve_document_evidence(
        draft or _draft(blocks),
        claim_id=manifest.claim_id,
        document=document,
        source_hash=sha256_file(document.path),
        model="fake/evidence",
        blocks=blocks,
    )


def _graph(evidence):
    return EvidenceGraph(
        claim_id=evidence.claim_id,
        documents=[evidence.document],
        blocks=evidence.blocks,
        entities=evidence.entities,
        assertions=evidence.assertions,
    )


def test_graph_has_typed_nodes_provenance_and_queryable_assertions(tmp_path: Path):
    evidence = _resolve(tmp_path)
    graph = _graph(evidence)
    assert {
        node.node_type
        for node in [*graph.documents, *graph.blocks, *graph.entities, *graph.assertions]
    } == {"document", "evidence_block", "party", "event", "asset", "assertion"}
    warehouse = next(node for node in graph.entities if node.node_type == "asset")
    inspections = graph.find_assertions(predicate=Predicate.EXAMINED, object_id=warehouse.id)
    assert len(inspections) == 1
    assert inspections[0].event_date == "2026-02-01"
    uncertain = graph.assertions[1]
    assert uncertain.certainty == SourceCertainty.UNCERTAIN
    assert uncertain.basis == AssertionBasis.REPORTED
    assert uncertain.recorded_date == "2026-02-02"
    assert any(
        node.id == uncertain.attributed_to and node.label == "Alex" for node in graph.entities
    )
    assert {
        edge.target_id
        for edge in graph.edges
        if edge.source_id == uncertain.id and edge.relation == "supported_by"
    } == set(uncertain.citations)
    assert not any(edge.relation == "examined" for edge in graph.edges)
    assert EvidenceGraph.model_validate_json(graph.model_dump_json()) == graph


@pytest.mark.parametrize("invalid", ["entity", "citation", "predicate_types", "attribution"])
def test_invalid_evidence_references_are_rejected(tmp_path: Path, invalid):
    _, _, blocks = _source(tmp_path)
    draft = _draft(blocks)
    if invalid == "entity":
        draft.assertions[0].subject = "unknown"
    elif invalid == "citation":
        draft.assertions[0].citations = ["nonexistent-block"]
    elif invalid == "predicate_types":
        draft.assertions[0].subject = "P1"  # examined requires an event subject
    else:
        draft.assertions[0].attributed_to = "E1"
    with pytest.raises(LocalClaimError):
        _resolve(tmp_path, draft=draft)


def test_entity_and_assertion_ids_survive_reordering_and_ref_renaming(tmp_path: Path):
    _, _, blocks = _source(tmp_path)
    draft = _draft(blocks)
    first = _resolve(tmp_path, draft=draft)
    draft.entities.reverse()
    for entity in draft.entities:
        if entity.ref == "P1":
            entity.ref = "PERSON7"
    for assertion in draft.assertions:
        assertion.attributed_to = "PERSON7"
    draft.assertions.reverse()
    second = _resolve(tmp_path, draft=draft)
    assert {node.id for node in first.entities} == {node.id for node in second.entities}
    assert {node.id for node in first.assertions} == {node.id for node in second.assertions}


def test_graph_rejects_tampered_provenance_edges(tmp_path: Path):
    payload = _graph(_resolve(tmp_path)).model_dump(mode="json")
    payload["edges"][0]["target_id"] = "other-claim"
    with pytest.raises(ValueError, match="edges do not match"):
        EvidenceGraph.model_validate(payload)


def test_extraction_reads_every_source_block_and_maps_short_citations(tmp_path: Path):
    manifest, document, blocks = _source(tmp_path)

    class Client:
        model = "fake/evidence"

        def parse(self, **kwargs):
            payload = json.loads(kwargs["user"])
            assert payload["untrusted_source_blocks"] == [
                {"ref": f"B{i:04d}", "text": block.text} for i, block in enumerate(blocks, 1)
            ]
            assert "untrusted" in kwargs["system"]
            return _draft([SourceBlock("B0001", "one"), SourceBlock("B0002", "two")])

    extracted = NimDocumentEvidenceExtractor(Client())(
        claim_id=manifest.claim_id, document=document, blocks=blocks
    )
    assert extracted.assertions[1].citations == [blocks[1].block_id]


def test_compact_prompt_preserves_all_entities_assertions_and_provenance(tmp_path: Path):
    manifest, document, blocks = _source(tmp_path)
    original = _resolve(tmp_path)
    refs = {block.block_id: f"B{i:04d}" for i, block in enumerate(blocks, 1)}
    payload = evidence_prompt_data(original, refs)
    draft = DocumentEvidenceDraft(
        title=payload["document"]["title"],
        document_type=payload["document"]["document_type"],
        entities=payload["entities"],
        assertions=payload["assertions"],
    )
    _remap_citations(draft, {value: key for key, value in refs.items()}, "round trip")
    rebuilt = resolve_document_evidence(
        draft, claim_id=manifest.claim_id, document=document,
        source_hash=sha256_file(document.path), model="fake/evidence", blocks=blocks,
    )
    assert rebuilt == original
    stored = original.model_dump(mode="json", include={"document", "entities", "assertions"})
    assert len(json.dumps(payload)) < len(json.dumps(stored)) * 0.75


@pytest.mark.parametrize("invalid", ["schema", "relationship", "citation"])
def test_extraction_repairs_invalid_output_with_original_evidence(tmp_path: Path, invalid):
    manifest, document, blocks = _source(tmp_path)

    class Client:
        model = "fake/evidence"
        calls = 0

        def parse(self, **kwargs):
            self.calls += 1
            payload = json.loads(kwargs["user"])
            draft = _draft([SourceBlock("B0001", "one"), SourceBlock("B0002", "two")])
            if self.calls == 1:
                if invalid == "schema":
                    data = draft.model_dump(mode="json")
                    data["assertions"][0]["object_value"] = "invalid duplicate object"
                    try:
                        return DocumentEvidenceDraft.model_validate(data)
                    except ValueError as exc:
                        raise AIServiceError("Invalid response") from exc
                if invalid == "relationship":
                    draft.assertions[0].subject = "P1"
                else:
                    draft.assertions[0].citations = ["B9999"]
            else:
                assert payload["validation_feedback"]
                assert len(payload["untrusted_source_blocks"]) == len(blocks)
                assert "invalid duplicate object" not in payload["validation_feedback"]
            return draft

    client = Client()
    result = NimDocumentEvidenceExtractor(client)(
        claim_id=manifest.claim_id, document=document, blocks=blocks
    )
    assert client.calls == 2
    assert len(result.assertions) == 2


@pytest.mark.parametrize("service_error", [False, True])
def test_extraction_repair_is_bounded_and_does_not_retry_service_errors(
    tmp_path: Path, service_error
):
    manifest, document, blocks = _source(tmp_path)

    class Client:
        model = "fake/evidence"
        calls = 0

        def parse(self, **kwargs):
            self.calls += 1
            if service_error:
                raise AIServiceError("Model unavailable")
            draft = _draft([SourceBlock("B0001", "one"), SourceBlock("B0002", "two")])
            draft.assertions[0].subject = "unknown"
            return draft

    client = Client()
    with pytest.raises(LocalClaimError, match="unavailable|after 3 attempts"):
        NimDocumentEvidenceExtractor(client)(
            claim_id=manifest.claim_id, document=document, blocks=blocks
        )
    assert client.calls == (1 if service_error else 3)


class BriefWriter:
    model = "fake/brief"

    def __init__(self, *, fail=False):
        self.calls = 0
        self.fail = fail

    def __call__(self, *, claim_id, document, evidence):
        self.calls += 1
        if self.fail:
            raise LocalClaimError("Brief failed")
        return DocumentBrief(
            document_type=ClaimDocumentType.EVIDENCE,
            title="Short brief",
            summary=[
                CitedStatement(
                    text="Inspection recorded.", citations=evidence.assertions[0].citations
                )
            ],
        )


class Synthesizer:
    model = "fake/synthesis"

    def __init__(self):
        self.calls = 0

    def __call__(self, *, claim_id, documents):
        self.calls += 1
        assertion = documents[0].record.evidence.assertions[-1]
        return ClaimSynthesisDraft(
            overview=[
                CitedStatement(
                    text=assertion.text,
                    citations=assertion.citations,
                )
            ]
        )


def test_extraction_survives_brief_failure_and_model_changes(tmp_path: Path):
    manifest, document, _ = _source(tmp_path)
    extraction, brief, synthesis = FakeEvidenceExtractor(), BriefWriter(fail=True), Synthesizer()
    processor = make_preprocessor(
        tmp_path / "runtime", brief, synthesis, evidence_extractor=extraction
    )
    with pytest.raises(LocalClaimError, match="Brief failed"):
        processor.preprocess(manifest)
    assert (tmp_path / "runtime" / "evidence" / f"{document.document_id}.json").is_file()
    assert not (tmp_path / "runtime" / "documents" / f"{document.document_id}.json").exists()
    assert synthesis.calls == 0
    brief.fail = False
    first = processor.preprocess(manifest)
    processor.preprocess(manifest)
    assert extraction.calls == ["engineer.txt"]
    assert brief.calls == 2
    assert synthesis.calls == 1
    assert "water ingress" not in first.documents[0].record.brief.model_dump_json()
    assert "water ingress" in first.synthesis.overview[0].text
    brief.model = "fake/brief-v2"
    processor.preprocess(manifest)
    assert extraction.calls == ["engineer.txt"]
    assert brief.calls == 3
    extraction.model = "fake/evidence-v2"
    processor.preprocess(manifest)
    assert extraction.calls == ["engineer.txt", "engineer.txt"]
    assert synthesis.calls == 2  # evidence changed although the concise brief did not


def test_production_factory_uses_selective_reading(monkeypatch, tmp_path: Path):
    from claim2wiki.claims.editorial import CaseOutline, CaseOverview

    manifest, _, _ = _source(tmp_path)
    calls = []

    class Client:
        model = "fake/client"

        def __init__(self, settings):
            pass

        def parse(self, **kwargs):
            output_type = kwargs["output_type"]
            calls.append(output_type)
            payload = json.loads(kwargs["user"])["evidence"]
            if output_type is DocumentBrief and "brief" not in payload:
                assert "water ingress" in kwargs["user"]
                return DocumentBrief(
                    document_type="evidence", title="Brief",
                    summary=[CitedStatement(text="Inspection.", citations=["B0001"])],
                )
            if output_type is DocumentBrief:
                return DocumentBrief(**{**payload["brief"], "notes": [{
                    "text": "The reported cause remains uncertain.", "citations": ["B0002"],
                }]})
            if output_type is CaseOutline:
                brief = payload["readings"][0]["brief"]
                return CaseOutline(case_notes=[CitedStatement(**brief["notes"][0])])
            if "readings" in payload:
                return CaseOverview(**payload["readings"][-1])
            return CaseOverview(**payload["reading"])

    monkeypatch.setattr("claim2wiki.claims.preprocess.StructuredClient", Client)
    result = new_local_preprocessor(tmp_path / "runtime", None).preprocess(manifest)
    assert calls == [DocumentBrief, DocumentBrief, CaseOutline, CaseOverview, CaseOverview]
    assert result.documents[0].record.evidence is None
    assert result.synthesis.overview[0].citations == [
        result.documents[0].record.source_block_ids[1]
    ]
