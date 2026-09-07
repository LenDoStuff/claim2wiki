"""Deterministic evidence extraction for tests of the real preprocessing workflow."""

from claim2wiki.claims.evidence_models import AssertionDraft, DocumentEvidenceDraft, Predicate
from claim2wiki.claims.preprocess import LocalClaimPreprocessor


class FakeEvidenceExtractor:
    model = "fake/evidence-model"

    def __init__(self, *, first_only=False):
        self.calls = []
        self.first_only = first_only

    def __call__(self, *, claim_id, document, blocks):
        self.calls.append(document.relative_path)
        return DocumentEvidenceDraft(
            title=document.title or document.path.stem,
            document_type="correspondence" if "letter" in document.relative_path else "evidence",
            assertions=[
                AssertionDraft(
                    text=block.text,
                    subject="document",
                    predicate=Predicate.DESCRIBED_AS,
                    object_value=block.text,
                    citations=[block.block_id],
                )
                for block in (blocks[:1] if self.first_only else blocks)
            ],
        )


def make_preprocessor(
    runtime_dir,
    document_extractor,
    claim_synthesizer,
    *,
    evidence_extractor=None,
):
    return LocalClaimPreprocessor(
        runtime_dir,
        document_extractor,
        claim_synthesizer,
        evidence_extractor=evidence_extractor or FakeEvidenceExtractor(),
    )
