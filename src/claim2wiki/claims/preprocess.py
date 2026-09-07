"""Checkpointed preprocessing workflow for a local claim."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from claim2wiki.ai.clients import StructuredClient
from claim2wiki.ai.settings import LlmSettings
from claim2wiki.claims.editorial import CaseEditor, SelectiveDocumentReader, _normalise_brief
from claim2wiki.claims.evidence import (
    DocumentEvidenceExtractor,
    resolve_document_evidence,
)
from claim2wiki.claims.evidence_models import DocumentEvidence
from claim2wiki.claims.manifests import manifest_metadata_sha256
from claim2wiki.claims.models import (
    ClaimDocumentType,
    ClaimSynthesis,
    ClaimSynthesisRecord,
    EditorialState,
    LocalClaimError,
    LocalClaimManifest,
    ManifestDocument,
    PdfSourceMap,
    PreprocessedClaim,
    PreprocessedDocument,
    PreprocessedDocumentRecord,
    SourceBlock,
)
from claim2wiki.claims.sources import (
    PDF_SOURCE_MAP_VERSION,
    PREPROCESS_SCHEMA_VERSION,
    _extract_pdf,
    convert_local_document,
    create_source_blocks,
    render_source_markdown,
)
from claim2wiki.claims.synthesis import (
    ClaimSynthesizer,
    DocumentBriefExtractor,
    _all_citation_lists,
    resolve_claim_synthesis,
)
from claim2wiki.storage import atomic_write_text, sha256_file

ProgressCallback = Callable[[str, int, int, str], None]
SYNTHESIS_SCHEMA_VERSION = 9


class LocalClaimPreprocessor:
    """Checkpoint selective readings and case articles, retaining original source blocks."""

    def __init__(
        self,
        runtime_dir: Path,
        document_extractor: DocumentBriefExtractor,
        claim_synthesizer: ClaimSynthesizer,
        *,
        evidence_extractor: DocumentEvidenceExtractor | None = None,
    ) -> None:
        self.runtime_dir = runtime_dir
        self.document_extractor = document_extractor
        self.claim_synthesizer = claim_synthesizer
        self.evidence_extractor = evidence_extractor

    def _checkpoint_paths(self, document: ManifestDocument) -> tuple[Path, Path]:
        root = self.runtime_dir / "documents"
        return root / f"{document.document_id}.json", root / f"{document.document_id}.md"

    def _load_document_checkpoint(
        self,
        manifest: LocalClaimManifest,
        document: ManifestDocument,
        source_hash: str,
    ) -> PreprocessedDocument | None:
        record_path, source_path = self._checkpoint_paths(document)
        if not record_path.is_file() or not source_path.is_file():
            return None
        try:
            record = PreprocessedDocumentRecord.model_validate_json(
                record_path.read_text(encoding="utf-8")
            )
        except Exception:
            return None
        if (
            record.schema_version != PREPROCESS_SCHEMA_VERSION
            or (record.model != self.document_extractor.model
                and not isinstance(self.document_extractor, SelectiveDocumentReader))
            or record.claim_id != manifest.claim_id
            or record.document_id != document.document_id
            or record.relative_path != document.relative_path
            or record.source_sha256 != source_hash
            or record.manifest_metadata_sha256 != manifest_metadata_sha256(document)
            or record.wiki_stem != document.wiki_stem
            or [block.block_id for block in record.source_blocks] != record.source_block_ids
        ):
            return None
        if self.evidence_extractor is not None and (
            record.evidence is None
            or record.evidence.extraction_model != self.evidence_extractor.model
            or record.evidence.document.id != document.document_id
            or record.evidence.document.source_sha256 != source_hash
            or record.evidence.claim_id != manifest.claim_id
            or record.evidence.manifest_metadata_sha256 != manifest_metadata_sha256(document)
        ):
            return None
        if document.path.suffix.casefold() == ".pdf":
            pdf_map = record.pdf_map
            if (
                pdf_map is None
                or pdf_map.version != PDF_SOURCE_MAP_VERSION
                or pdf_map.source_sha256 != source_hash
                or set(pdf_map.blocks) != set(record.source_block_ids)
                or any(not rectangles for rectangles in pdf_map.blocks.values())
            ):
                return None
        return PreprocessedDocument(document, record, source_path)

    def _extract_evidence(
        self, manifest: LocalClaimManifest, document: ManifestDocument,
        source_hash: str, blocks: Sequence[SourceBlock],
    ) -> DocumentEvidence:
        assert self.evidence_extractor is not None
        path = self.runtime_dir / "evidence" / f"{document.document_id}.json"
        if path.is_file():
            try:
                cached = DocumentEvidence.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached = None
            if (
                cached is not None
                and cached.claim_id == manifest.claim_id
                and cached.document.id == document.document_id
                and cached.document.source_sha256 == source_hash
                and cached.document.relative_path == document.relative_path
                and cached.extraction_model == self.evidence_extractor.model
                and cached.manifest_metadata_sha256 == manifest_metadata_sha256(document)
                and [(block.id, block.text) for block in cached.blocks]
                == [(block.block_id, block.text) for block in blocks]
            ):
                return cached
        draft = self.evidence_extractor(
            claim_id=manifest.claim_id, document=document, blocks=blocks
        )
        evidence = resolve_document_evidence(
            draft, claim_id=manifest.claim_id, document=document, source_hash=source_hash,
            model=self.evidence_extractor.model, blocks=blocks,
        )
        atomic_write_text(path, evidence.model_dump_json(indent=2) + "\n")
        return evidence

    def _preprocess_document(
        self,
        manifest: LocalClaimManifest,
        document: ManifestDocument,
    ) -> PreprocessedDocument:
        source_hash = sha256_file(document.path)
        checkpoint = self._load_document_checkpoint(manifest, document, source_hash)
        if checkpoint is not None:
            before = checkpoint.record.model_dump_json()
            if (isinstance(self.document_extractor, SelectiveDocumentReader)
                    and checkpoint.record.editorial_fingerprint
                    != self.document_extractor.fingerprint):
                corrected = self.document_extractor.review_existing(
                    claim_id=manifest.claim_id, document=document,
                    blocks=checkpoint.record.source_blocks, brief=checkpoint.record.brief,
                )
                if document.title:
                    corrected.title = document.title
                checkpoint.record.brief = corrected
                checkpoint.record.model = self.document_extractor.model
                checkpoint.record.editorial_fingerprint = self.document_extractor.fingerprint
            if isinstance(self.document_extractor, SelectiveDocumentReader):
                _normalise_brief(checkpoint.record.brief)
            if checkpoint.record.model_dump_json() != before:
                record_path, _ = self._checkpoint_paths(document)
                atomic_write_text(record_path, checkpoint.record.model_dump_json(indent=2) + "\n")
            return checkpoint

        pdf_map: PdfSourceMap | None = None
        if document.path.suffix.casefold() == ".pdf":
            pdf_extraction = _extract_pdf(document.path, document.wiki_stem)
            blocks = pdf_extraction.blocks
            pdf_map = PdfSourceMap(
                version=PDF_SOURCE_MAP_VERSION,
                source_sha256=source_hash,
                page_count=pdf_extraction.page_count,
                blocks={block.block_id: list(block.pdf_rects) for block in blocks},
            )
        else:
            converted = convert_local_document(document.path)
            blocks = create_source_blocks(converted, document.wiki_stem)
        evidence = None
        if self.evidence_extractor is not None:
            # Compatibility for explicit legacy extractors; normal builds read sources directly.
            evidence = self._extract_evidence(manifest, document, source_hash, blocks)
            brief = self.document_extractor(
                claim_id=manifest.claim_id, document=document, evidence=evidence,
            )
            brief = brief.model_copy(update={
                "document_type": ClaimDocumentType(evidence.document.document_type)
            })
        else:
            brief = self.document_extractor(
                claim_id=manifest.claim_id, document=document, blocks=blocks,
            )
        if document.title and brief.title != document.title:
            brief = brief.model_copy(update={"title": document.title})
        valid_blocks = {block.block_id for block in blocks}
        for citations in _all_citation_lists(brief):
            unknown = sorted(set(citations) - valid_blocks)
            if unknown:
                raise LocalClaimError(
                    f"Document brief for {document.relative_path} references unknown blocks: "
                    + ", ".join(unknown)
                )

        record_path, source_path = self._checkpoint_paths(document)
        source_markdown = render_source_markdown(
            manifest=manifest,
            document=document,
            source_hash=source_hash,
            document_type=brief.document_type,
            blocks=blocks,
            pdf_map=pdf_map,
        )
        atomic_write_text(source_path, source_markdown)
        record = PreprocessedDocumentRecord(
            schema_version=PREPROCESS_SCHEMA_VERSION,
            model=self.document_extractor.model,
            editorial_fingerprint=getattr(self.document_extractor, "fingerprint", ""),
            claim_id=manifest.claim_id,
            document_id=document.document_id,
            relative_path=document.relative_path,
            source_sha256=source_hash,
            manifest_metadata_sha256=manifest_metadata_sha256(document),
            wiki_stem=document.wiki_stem,
            source_block_ids=[block.block_id for block in blocks],
            pdf_map=pdf_map,
            evidence=evidence,
            source_blocks=list(blocks),
            brief=brief,
        )
        atomic_write_text(record_path, record.model_dump_json(indent=2) + "\n")
        return PreprocessedDocument(document, record, source_path)

    @staticmethod
    def _synthesis_input_hash(documents: Sequence[PreprocessedDocument]) -> str:
        payload = [
            {
                "document_id": document.record.document_id,
                "source_sha256": document.record.source_sha256,
                "brief": document.record.brief.model_dump(mode="json"),
                "evidence": (document.record.evidence.model_dump(mode="json")
                             if document.record.evidence is not None else None),
            }
            for document in documents
        ]
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _synthesize(
        self,
        manifest: LocalClaimManifest,
        documents: Sequence[PreprocessedDocument],
        progress: ProgressCallback | None = None,
    ) -> ClaimSynthesis:
        path = self.runtime_dir / "claim-synthesis.json"
        input_hash = self._synthesis_input_hash(documents)
        if path.is_file():
            try:
                checkpoint = ClaimSynthesisRecord.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
            except Exception:
                checkpoint = None
            if (
                checkpoint is not None
                and checkpoint.schema_version == SYNTHESIS_SCHEMA_VERSION
                and checkpoint.model == self.claim_synthesizer.model
                and checkpoint.editorial_fingerprint
                == getattr(self.claim_synthesizer, "fingerprint", "")
                and checkpoint.claim_id == manifest.claim_id
                and checkpoint.input_sha256 == input_hash
            ):
                return checkpoint.synthesis

        previous = None
        state_path = self.runtime_dir.parent / "raw" / "editorial" / "state.json"
        if state_path.is_file():
            try:
                state = EditorialState.model_validate_json(state_path.read_text(encoding="utf-8"))
                if state.claim_id != manifest.claim_id:
                    raise LocalClaimError("Editorial state belongs to a different claim")
                previous = state.synthesis
            except (OSError, ValueError, KeyError) as exc:
                raise LocalClaimError("Cannot read the saved editorial identities") from exc
        kwargs = {"claim_id": manifest.claim_id, "documents": tuple(documents)}
        if isinstance(self.claim_synthesizer, CaseEditor):
            kwargs["previous"] = previous
            kwargs["progress"] = progress
        draft = self.claim_synthesizer(**kwargs)
        valid_blocks = {
            block_id for document in documents for block_id in document.record.source_block_ids
        }
        synthesis = resolve_claim_synthesis(manifest.claim_id, draft, valid_blocks, previous)
        checkpoint = ClaimSynthesisRecord(
            schema_version=SYNTHESIS_SCHEMA_VERSION,
            model=self.claim_synthesizer.model,
            editorial_fingerprint=getattr(self.claim_synthesizer, "fingerprint", ""),
            claim_id=manifest.claim_id,
            input_sha256=input_hash,
            synthesis=synthesis,
        )
        atomic_write_text(path, checkpoint.model_dump_json(indent=2) + "\n")
        return synthesis

    def preprocess(
        self,
        manifest: LocalClaimManifest,
        progress: ProgressCallback | None = None,
    ) -> PreprocessedClaim:
        documents = []
        total = len(manifest.documents)
        for index, document in enumerate(manifest.documents, start=1):
            documents.append(self._preprocess_document(manifest, document))
            if progress is not None:
                progress(
                    "preprocess",
                    index,
                    total,
                    "Processed document "
                    f"{index} of {total}: {document.title or document.path.name}",
                )
        processed = tuple(documents)
        if progress is not None:
            progress("synthesis", 0, 1, "Synthesizing claim overview")
        synthesis = self._synthesize(manifest, processed, progress)
        if progress is not None:
            progress("synthesis", 1, 1, "Claim overview synthesized")
        return PreprocessedClaim(manifest, processed, synthesis)


def new_local_preprocessor(
    runtime_dir: Path,
    settings: LlmSettings,
) -> LocalClaimPreprocessor:
    client = StructuredClient(settings)
    return LocalClaimPreprocessor(
        runtime_dir,
        SelectiveDocumentReader(client, runtime_dir),
        CaseEditor(client, runtime_dir),
    )
