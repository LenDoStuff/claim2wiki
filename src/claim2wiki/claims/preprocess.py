"""Checkpointed preprocessing workflow for a local claim."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from claim2wiki.ai.clients import StructuredClient
from claim2wiki.ai.settings import LlmSettings
from claim2wiki.claims.manifests import manifest_metadata_sha256
from claim2wiki.claims.models import (
    ClaimSynthesis,
    ClaimSynthesisRecord,
    LocalClaimError,
    LocalClaimManifest,
    ManifestDocument,
    PdfSourceMap,
    PreprocessedClaim,
    PreprocessedDocument,
    PreprocessedDocumentRecord,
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
    NimClaimSynthesizer,
    NimDocumentBriefExtractor,
    _all_citation_lists,
    resolve_claim_synthesis,
)
from claim2wiki.storage import atomic_write_text, sha256_file

ProgressCallback = Callable[[str, int, int, str], None]


class LocalClaimPreprocessor:
    """Checkpoint full-document briefs, then synthesize the complete claim."""

    def __init__(
        self,
        runtime_dir: Path,
        document_extractor: DocumentBriefExtractor,
        claim_synthesizer: ClaimSynthesizer,
    ) -> None:
        self.runtime_dir = runtime_dir
        self.document_extractor = document_extractor
        self.claim_synthesizer = claim_synthesizer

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
            or record.model != self.document_extractor.model
            or record.claim_id != manifest.claim_id
            or record.document_id != document.document_id
            or record.relative_path != document.relative_path
            or record.source_sha256 != source_hash
            or record.manifest_metadata_sha256 != manifest_metadata_sha256(document)
            or record.wiki_stem != document.wiki_stem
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

    def _preprocess_document(
        self,
        manifest: LocalClaimManifest,
        document: ManifestDocument,
    ) -> PreprocessedDocument:
        source_hash = sha256_file(document.path)
        checkpoint = self._load_document_checkpoint(manifest, document, source_hash)
        if checkpoint is not None:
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
        brief = self.document_extractor(
            claim_id=manifest.claim_id,
            document=document,
            blocks=blocks,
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
            claim_id=manifest.claim_id,
            document_id=document.document_id,
            relative_path=document.relative_path,
            source_sha256=source_hash,
            manifest_metadata_sha256=manifest_metadata_sha256(document),
            wiki_stem=document.wiki_stem,
            source_block_ids=[block.block_id for block in blocks],
            pdf_map=pdf_map,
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
            }
            for document in documents
        ]
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _synthesize(
        self,
        manifest: LocalClaimManifest,
        documents: Sequence[PreprocessedDocument],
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
                and checkpoint.schema_version == PREPROCESS_SCHEMA_VERSION
                and checkpoint.model == self.claim_synthesizer.model
                and checkpoint.claim_id == manifest.claim_id
                and checkpoint.input_sha256 == input_hash
            ):
                return checkpoint.synthesis

        draft = self.claim_synthesizer(claim_id=manifest.claim_id, documents=documents)
        valid_blocks = {
            block_id for document in documents for block_id in document.record.source_block_ids
        }
        synthesis = resolve_claim_synthesis(manifest.claim_id, draft, valid_blocks)
        checkpoint = ClaimSynthesisRecord(
            schema_version=PREPROCESS_SCHEMA_VERSION,
            model=self.claim_synthesizer.model,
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
        synthesis = self._synthesize(manifest, processed)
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
        NimDocumentBriefExtractor(client),
        NimClaimSynthesizer(client),
    )
