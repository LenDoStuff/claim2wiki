"""Small, assertion-based vocabulary for source-grounded claim knowledge."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

EVIDENCE_SCHEMA_VERSION = 1


class EvidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EntityKind(StrEnum):
    PARTY = "party"
    EVENT = "event"
    ASSET = "asset"


class Predicate(StrEnum):
    AUTHORED = "authored"
    PARTICIPATED_IN = "participated_in"
    EXAMINED = "examined"
    DAMAGED = "damaged"
    OWNS = "owns"
    HAS_ROLE = "has_role"
    OCCURRED_ON = "occurred_on"
    LOCATED_AT = "located_at"
    ESTIMATED_AMOUNT = "estimated_amount"
    CAUSED_BY = "caused_by"
    DESCRIBED_AS = "described_as"


# Each assertion keeps the relationship inside its provenance and uncertainty.
# These are allowed subject kinds and object kinds (or a literal value).
PREDICATE_TYPES: dict[Predicate, tuple[set[str], set[str]]] = {
    Predicate.AUTHORED: ({"party"}, {"document"}),
    Predicate.PARTICIPATED_IN: ({"party"}, {"event"}),
    Predicate.EXAMINED: ({"event"}, {"asset"}),
    Predicate.DAMAGED: ({"event"}, {"asset"}),
    Predicate.OWNS: ({"party"}, {"asset"}),
    Predicate.HAS_ROLE: ({"party"}, {"literal"}),
    Predicate.OCCURRED_ON: ({"event"}, {"literal"}),
    Predicate.LOCATED_AT: ({"event", "asset"}, {"asset", "literal"}),
    Predicate.ESTIMATED_AMOUNT: ({"document", "event", "asset"}, {"literal"}),
    Predicate.CAUSED_BY: ({"event"}, {"party", "event", "asset", "literal"}),
    Predicate.DESCRIBED_AS: ({"document", "party", "event", "asset"}, {"literal"}),
}


class AssertionBasis(StrEnum):
    OBSERVED = "observed"
    REPORTED = "reported"
    ESTIMATED = "estimated"
    OPINION = "opinion"
    UNSPECIFIED = "unspecified"


class SourceCertainty(StrEnum):
    CERTAIN = "certain"
    UNCERTAIN = "uncertain"
    CONDITIONAL = "conditional"
    UNSPECIFIED = "unspecified"


class EntityMentionDraft(EvidenceModel):
    ref: str = Field(min_length=1, description="Document-local reference, such as P1 or E1.")
    kind: EntityKind
    label: str = Field(min_length=1)
    party_kind: Literal["person", "organization"] | None = None
    event_date: str | None = None
    citations: list[str] = Field(min_length=1)


class AssertionDraft(EvidenceModel):
    model_config = ConfigDict(json_schema_extra={
        "anyOf": [
            {"required": ["object_entity"], "properties": {
                "object_entity": {"type": "string", "minLength": 1},
                "object_value": {"type": "null"},
            }},
            {"required": ["object_value"], "properties": {
                "object_entity": {"type": "null"},
                "object_value": {"type": "string", "minLength": 1},
            }},
        ],
    })

    text: str = Field(min_length=1, description="Atomic assertion preserving the source's wording.")
    subject: str = Field(description="An entity ref, or 'document' for the current document.")
    predicate: Predicate
    object_entity: str | None = None
    object_value: str | None = None
    attributed_to: str | None = Field(default=None, description="Party ref, when explicitly known.")
    basis: AssertionBasis = AssertionBasis.UNSPECIFIED
    certainty: SourceCertainty = SourceCertainty.UNSPECIFIED
    polarity: Literal["affirmed", "denied"] = "affirmed"
    event_date: str | None = None
    recorded_date: str | None = None
    citations: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def one_object(self) -> Self:
        if (self.object_entity is None) == (self.object_value is None):
            raise ValueError("An assertion needs exactly one entity object or literal value")
        if self.object_value is not None and not self.object_value.strip():
            raise ValueError("An assertion literal must not be empty")
        return self


class DocumentEvidenceDraft(EvidenceModel):
    title: str = Field(min_length=1)
    document_type: Literal["evidence", "financial", "correspondence", "administrative"]
    entities: list[EntityMentionDraft] = Field(default_factory=list)
    assertions: list[AssertionDraft] = Field(min_length=1)


class EvidenceDocument(EvidenceModel):
    node_type: Literal["document"] = "document"
    id: str
    title: str
    relative_path: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    document_type: Literal["evidence", "financial", "correspondence", "administrative"]
    extraction_model: str


class EvidenceBlock(EvidenceModel):
    node_type: Literal["evidence_block"] = "evidence_block"
    id: str
    document_id: str
    text: str = Field(min_length=1)
    pdf_pages: list[int] = Field(default_factory=list)


class EvidenceEntity(EvidenceModel):
    node_type: EntityKind
    id: str
    document_id: str
    label: str = Field(min_length=1)
    party_kind: Literal["person", "organization"] | None = None
    event_date: str | None = None
    citations: list[str] = Field(min_length=1)


class EvidenceAssertion(EvidenceModel):
    node_type: Literal["assertion"] = "assertion"
    id: str
    document_id: str
    text: str = Field(min_length=1)
    subject_id: str
    predicate: Predicate
    object_id: str | None = None
    object_value: str | None = None
    attributed_to: str | None = None
    basis: AssertionBasis
    certainty: SourceCertainty
    polarity: Literal["affirmed", "denied"]
    event_date: str | None = None
    recorded_date: str | None = None
    citations: list[str] = Field(min_length=1)


def validate_evidence(
    documents: list[EvidenceDocument],
    blocks: list[EvidenceBlock],
    entities: list[EvidenceEntity],
    assertions: list[EvidenceAssertion],
) -> None:
    nodes = [*documents, *blocks, *entities, *assertions]
    if len({node.id for node in nodes}) != len(nodes):
        raise ValueError("Evidence node IDs must be unique")
    document_ids = {document.id for document in documents}
    block_documents = {block.id: block.document_id for block in blocks}
    subjects = {node.id: node for node in [*documents, *entities]}
    for node in [*blocks, *entities, *assertions]:
        if node.document_id not in document_ids:
            raise ValueError("Evidence node references an unknown document")
    for entity in entities:
        if (entity.node_type == EntityKind.PARTY) != (entity.party_kind is not None):
            raise ValueError("Only parties must specify person or organization")
        if entity.node_type != EntityKind.EVENT and entity.event_date is not None:
            raise ValueError("Only events may have an event date")
    for node in [*entities, *assertions]:
        if any(block_documents.get(ref) != node.document_id for ref in node.citations):
            raise ValueError("Evidence citations must reference source blocks in their document")
    for assertion in assertions:
        if (assertion.object_id is None) == (assertion.object_value is None):
            raise ValueError("An assertion needs exactly one object")
        if assertion.object_value is not None and not assertion.object_value.strip():
            raise ValueError("An assertion literal must not be empty")
        for ref in (assertion.subject_id, assertion.object_id, assertion.attributed_to):
            if ref is None:
                continue
            node = subjects.get(ref)
            if (
                node is None
                or (node.id if isinstance(node, EvidenceDocument) else node.document_id)
                != assertion.document_id
            ):
                raise ValueError("Assertion references an unknown or foreign entity")
        subject_kind = subjects[assertion.subject_id].node_type
        object_kind = subjects[assertion.object_id].node_type if assertion.object_id else "literal"
        allowed_subjects, allowed_objects = PREDICATE_TYPES[assertion.predicate]
        if subject_kind not in allowed_subjects or object_kind not in allowed_objects:
            raise ValueError(f"Invalid entity types for relationship {assertion.predicate}")
        if assertion.attributed_to and subjects[assertion.attributed_to].node_type != "party":
            raise ValueError("Assertion attribution must reference a party")


class DocumentEvidence(EvidenceModel):
    schema_version: Literal[1] = EVIDENCE_SCHEMA_VERSION
    claim_id: str
    extraction_model: str
    manifest_metadata_sha256: str
    document: EvidenceDocument
    blocks: list[EvidenceBlock] = Field(min_length=1)
    entities: list[EvidenceEntity]
    assertions: list[EvidenceAssertion] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_references(self) -> Self:
        validate_evidence([self.document], self.blocks, self.entities, self.assertions)
        return self


class EvidenceEdge(EvidenceModel):
    source_id: str
    relation: Literal[
        "contains", "mentions", "recorded_in", "subject", "object", "attributed_to", "supported_by"
    ]
    target_id: str


class EvidenceGraph(EvidenceModel):
    schema_version: Literal[1] = EVIDENCE_SCHEMA_VERSION
    claim_id: str
    documents: list[EvidenceDocument]
    blocks: list[EvidenceBlock]
    entities: list[EvidenceEntity]
    assertions: list[EvidenceAssertion]
    edges: list[EvidenceEdge] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_references(self) -> Self:
        validate_evidence(self.documents, self.blocks, self.entities, self.assertions)
        edges = [
            EvidenceEdge(source_id=block.document_id, relation="contains", target_id=block.id)
            for block in self.blocks
        ]
        for entity in self.entities:
            edges.extend(
                EvidenceEdge(source_id=ref, relation="mentions", target_id=entity.id)
                for ref in dict.fromkeys(entity.citations)
            )
        for assertion in self.assertions:
            edges.append(
                EvidenceEdge(
                    source_id=assertion.id, relation="recorded_in", target_id=assertion.document_id
                )
            )
            edges.append(
                EvidenceEdge(
                    source_id=assertion.id, relation="subject", target_id=assertion.subject_id
                )
            )
            if assertion.object_id:
                edges.append(
                    EvidenceEdge(
                        source_id=assertion.id, relation="object", target_id=assertion.object_id
                    )
                )
            if assertion.attributed_to:
                edges.append(
                    EvidenceEdge(
                        source_id=assertion.id,
                        relation="attributed_to",
                        target_id=assertion.attributed_to,
                    )
                )
            edges.extend(
                EvidenceEdge(source_id=assertion.id, relation="supported_by", target_id=ref)
                for ref in dict.fromkeys(assertion.citations)
            )
        if self.edges and self.edges != edges:
            raise ValueError("Evidence graph edges do not match its records")
        self.edges = edges
        return self

    def find_assertions(
        self,
        *,
        predicate: Predicate | None = None,
        subject_id: str | None = None,
        object_id: str | None = None,
    ) -> list[EvidenceAssertion]:
        """Query asserted relationships without promoting them to established facts."""
        return [
            item
            for item in self.assertions
            if (predicate is None or item.predicate == predicate)
            and (subject_id is None or item.subject_id == subject_id)
            and (object_id is None or item.object_id == object_id)
        ]
