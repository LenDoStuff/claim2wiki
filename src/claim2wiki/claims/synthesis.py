"""LLM extraction and whole-claim synthesis."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Protocol

from pydantic import BaseModel

from claim2wiki.ai.clients import StructuredClient
from claim2wiki.ai.settings import AIServiceError
from claim2wiki.claims.models import (
    BriefEvent,
    BriefParty,
    CitedStatement,
    ClaimSynthesis,
    ClaimSynthesisDraft,
    DocumentBrief,
    LocalClaimError,
    ManifestDocument,
    PartyKind,
    PreprocessedDocument,
    PromotedEvent,
    PromotedEventDraft,
    PromotedParty,
    PromotedPartyDraft,
    SourceBlock,
)

_WHITESPACE_RE = re.compile(r"\s+")
_CITATION_RANGE_RE = re.compile(
    r"^\[?([A-Z][A-Z0-9-]*?)(\d+)\]?\s*[-\u2013\u2014]\s*\[?\1(\d+)\]?$"
)


class DocumentBriefExtractor(Protocol):
    model: str

    def __call__(
        self,
        *,
        claim_id: str,
        document: ManifestDocument,
        blocks: Sequence[SourceBlock],
    ) -> DocumentBrief: ...


class ClaimSynthesizer(Protocol):
    model: str

    def __call__(
        self,
        *,
        claim_id: str,
        documents: Sequence[PreprocessedDocument],
    ) -> ClaimSynthesisDraft: ...


def _all_citation_lists(value: BaseModel) -> Iterable[list[str]]:
    if isinstance(value, (CitedStatement, BriefParty, BriefEvent)):
        yield value.citations
    elif isinstance(value, (PromotedPartyDraft, PromotedEventDraft)):
        yield value.citations
    for field_value in value.__dict__.values():
        if isinstance(field_value, BaseModel):
            yield from _all_citation_lists(field_value)
        elif isinstance(field_value, list):
            for item in field_value:
                if isinstance(item, BaseModel):
                    yield from _all_citation_lists(item)


def _remap_citations(value: BaseModel, mapping: dict[str, str], context: str) -> None:
    for citations in _all_citation_lists(value):
        remapped: list[str] = []
        for citation in citations:
            reference = citation.strip().strip("`").strip()
            match = _CITATION_RANGE_RE.fullmatch(reference)
            if match and int(match[3]) >= int(match[2]):
                prefix, start_text, end_text = match.groups()
                references = (
                    f"{prefix}{number:0{len(start_text)}d}"
                    for number in range(int(start_text), int(end_text) + 1)
                )
            else:
                references = (reference.strip("[]").strip(),)
            for expanded in references:
                target = mapping.get(expanded)
                if target is None:
                    raise LocalClaimError(
                        f"{context} returned unknown evidence reference {citation!r}"
                    )
                if target not in remapped:
                    remapped.append(target)
        citations[:] = remapped


class NimDocumentBriefExtractor:
    """Read one complete logical document through the shared NIM client."""

    def __init__(self, client: StructuredClient) -> None:
        self.client = client
        self.model = client.model

    def __call__(
        self,
        *,
        claim_id: str,
        document: ManifestDocument,
        blocks: Sequence[SourceBlock],
    ) -> DocumentBrief:
        reference_map = {
            f"B{index:04d}": block.block_id for index, block in enumerate(blocks, start=1)
        }
        document_text = "\n\n".join(
            f"[{reference}]\n{block.text}" for reference, block in zip(reference_map, blocks)
        )
        system = (
            "Create one coherent claims-handler brief from the ENTIRE logical document. "
            "This is selective summarization, not named-entity extraction. Retain only facts "
            "that may affect claim understanding, liability, coverage, exposure, recovery, "
            "deadlines, contradictions, or next actions. Include a party only when its role "
            "matters. Include an event only when it changes the claim state or chronology. "
            "Do not enumerate every provider, treatment, place, mention, or repeated detail. "
            "Do not use a document-type-specific template. Preserve attribution, uncertainty, "
            "and conflicting accounts. Do not infer legal, medical, coverage, causation, or "
            "subrogation conclusions. Use exactly one broad document_type: evidence, financial, "
            "correspondence, or administrative. Every output item must cite one or more exact "
            "short block references printed in square brackets. A compact brief is preferred; "
            "there is no fixed item quota when additional facts are genuinely material."
        )
        hints = []
        if document.title:
            hints.append(f"Reviewed title (use exactly): {document.title}")
        if document.split_category:
            hints.append(f"Splitter category (advisory): {document.split_category}")
        hint_text = "\n".join(hints)
        user = (
            f"Claim: {claim_id}\nDocument: {document.relative_path}\n"
            f"{hint_text}\n\nRead the complete document and return its structured brief:\n\n"
            + document_text
        )
        try:
            parsed = self.client.parse(
                system=system,
                user=user,
                output_type=DocumentBrief,
                label=document.relative_path,
            )
        except AIServiceError as exc:
            raise LocalClaimError(str(exc)) from exc
        assert isinstance(parsed, DocumentBrief)
        _remap_citations(parsed, reference_map, f"Document brief for {document.relative_path}")
        if document.title:
            parsed = parsed.model_copy(update={"title": document.title})
        return parsed


def _claim_evidence_map(
    documents: Sequence[PreprocessedDocument],
) -> tuple[dict[str, str], dict[str, str]]:
    short_to_block: dict[str, str] = {}
    block_to_short: dict[str, str] = {}
    for doc_index, document in enumerate(documents, start=1):
        for block_index, block_id in enumerate(document.record.source_block_ids, start=1):
            short = f"D{doc_index:03d}-B{block_index:04d}"
            short_to_block[short] = block_id
            block_to_short[block_id] = short
    return short_to_block, block_to_short


def _citation_lists_in_data(value: object) -> Iterable[list[str]]:
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "citations" and isinstance(child, list):
                yield child
            else:
                yield from _citation_lists_in_data(child)
    elif isinstance(value, list):
        for child in value:
            yield from _citation_lists_in_data(child)


class NimClaimSynthesizer:
    """Compress all document briefs through the shared NIM client."""

    def __init__(self, client: StructuredClient) -> None:
        self.client = client
        self.model = client.model

    def __call__(
        self,
        *,
        claim_id: str,
        documents: Sequence[PreprocessedDocument],
    ) -> ClaimSynthesisDraft:
        short_to_block, block_to_short = _claim_evidence_map(documents)
        payload: list[dict[str, object]] = []
        for index, document in enumerate(documents, start=1):
            brief = document.record.brief.model_dump(mode="json")
            for citations in _citation_lists_in_data(brief):
                citations[:] = [block_to_short[citation] for citation in citations]
            payload.append(
                {
                    "document_ref": f"D{index:03d}",
                    "document_id": document.manifest_document.document_id,
                    "path": document.manifest_document.relative_path,
                    "brief": brief,
                }
            )
        system = (
            "Create a compact whole-claim view for a claims handler from document briefs. "
            "Promote only parties and events that materially help a handler understand or act "
            "on the claim. Consolidate items that the briefs clearly describe as the same, but "
            "do not guess at uncertain identity. Importance is based on consequence, not mention "
            "frequency. Preserve disagreements and attribution. Recovery considerations must be "
            "documented indicators or questions, never an unsupported subrogation conclusion. "
            "Do not create a comprehensive entity inventory. Every item must reuse the exact "
            "D###-B#### evidence references present in the briefs. Keep the result concise even "
            "when the claim contains many documents."
        )
        try:
            draft = self.client.parse(
                system=system,
                user=(
                    f"Claim: {claim_id}\n\nSynthesize these ordered document briefs:\n"
                    + json.dumps(payload, ensure_ascii=False)
                ),
                output_type=ClaimSynthesisDraft,
                label=f"claim synthesis {claim_id}",
            )
        except AIServiceError as exc:
            raise LocalClaimError(str(exc)) from exc
        assert isinstance(draft, ClaimSynthesisDraft)
        _remap_citations(draft, short_to_block, f"Claim synthesis for {claim_id}")
        return draft


def _normalize_label(label: str) -> str:
    normalized = unicodedata.normalize("NFKC", label).casefold().strip()
    return _WHITESPACE_RE.sub(" ", normalized).strip(" \t\r\n.,;:!?")


def _promoted_id(claim_id: str, prefix: str, label: str) -> str:
    key = _normalize_label(label)
    if not key:
        raise LocalClaimError("Claim synthesis returned an empty promoted label")
    material = f"{claim_id}\0{prefix}\0{key}".encode()
    return f"{prefix}-{hashlib.sha256(material).hexdigest()[:10]}"


def resolve_claim_synthesis(
    claim_id: str,
    draft: ClaimSynthesisDraft,
    valid_block_ids: set[str],
) -> ClaimSynthesis:
    for citations in _all_citation_lists(draft):
        unknown = sorted(set(citations) - valid_block_ids)
        if unknown:
            raise LocalClaimError(
                "Claim synthesis references unknown source blocks: " + ", ".join(unknown)
            )

    parties: dict[tuple[PartyKind, str], PromotedParty] = {}
    id_keys: dict[str, tuple[str, str]] = {}
    for candidate in draft.parties:
        key = _normalize_label(candidate.canonical_label)
        prefix = "per" if candidate.kind is PartyKind.PERSON else "org"
        party_id = _promoted_id(claim_id, prefix, key)
        collision_key = (candidate.kind.value, key)
        if id_keys.setdefault(party_id, collision_key) != collision_key:
            raise LocalClaimError(f"Promoted party ID collision: {party_id}")
        map_key = (candidate.kind, key)
        existing = parties.get(map_key)
        if existing is None:
            data = candidate.model_dump()
            data.update(
                {
                    "canonical_label": candidate.canonical_label.strip(),
                    "aliases": sorted(set(candidate.aliases), key=str.casefold),
                    "citations": list(dict.fromkeys(candidate.citations)),
                    "party_id": party_id,
                }
            )
            parties[map_key] = PromotedParty.model_validate(data)
        else:
            parties[map_key] = existing.model_copy(
                update={
                    "aliases": sorted(
                        set(existing.aliases) | set(candidate.aliases), key=str.casefold
                    ),
                    "citations": list(dict.fromkeys([*existing.citations, *candidate.citations])),
                }
            )

    events: dict[str, PromotedEvent] = {}
    for candidate in draft.timeline:
        key = _normalize_label(candidate.canonical_label)
        event_id = _promoted_id(claim_id, "evt", key)
        collision_key = ("event", key)
        if id_keys.setdefault(event_id, collision_key) != collision_key:
            raise LocalClaimError(f"Promoted event ID collision: {event_id}")
        existing = events.get(key)
        if existing is None:
            data = candidate.model_dump()
            data.update(
                {
                    "canonical_label": candidate.canonical_label.strip(),
                    "citations": list(dict.fromkeys(candidate.citations)),
                    "event_id": event_id,
                }
            )
            events[key] = PromotedEvent.model_validate(data)
        else:
            events[key] = existing.model_copy(
                update={
                    "citations": list(dict.fromkeys([*existing.citations, *candidate.citations]))
                }
            )

    return ClaimSynthesis(
        overview=draft.overview,
        current_position=draft.current_position,
        parties=list(parties.values()),
        timeline=list(events.values()),
        issues=draft.issues,
        recovery_considerations=draft.recovery_considerations,
        open_questions=draft.open_questions,
        next_actions=draft.next_actions,
    )
