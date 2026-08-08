"""Stable identifiers shared by the dataset, NIM, and OpenKB adapters."""

from __future__ import annotations

DATASET_ID = "Wisedocs/mlcr-dataset"
DATASET_CONFIG = "cases_summaries"
DATASET_SPLIT = "train"
DATASET_REVISION = "81e1e35d32ac1bbfe4ed0449de720d241f4a2e0f"
EXPECTED_CASE_COUNT = 10
EXPECTED_SUMMARY_ROWS = 1_071

PILOT_CASE_UUID = "f1f8078e-23b3-4351-9c8d-01f26a90dc18"
PILOT_DOCUMENT_COUNT = 67

NIM_MODEL = "deepseek-ai/deepseek-v4-flash-0731"
OPENKB_MODEL = f"nvidia_nim/{NIM_MODEL}"
DEFAULT_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"

OPENKB_ENTITY_TYPES = [
    "person",
    "organization",
    "place",
    "medication",
    "diagnosis",
    "procedure",
    "event",
    "other",
]

LOCAL_OPENKB_ENTITY_TYPES = [*OPENKB_ENTITY_TYPES, "asset"]

WIKI_GUIDANCE_MARKER = "<!-- claim2wiki-domain-guidance -->"
WIKI_GUIDANCE = f"""\

{WIKI_GUIDANCE_MARKER}
## MLCR claim-case guidance

- This knowledge base contains one synthetic medical/insurance claim case.
- Preserve exact dates, measured values, diagnoses, severity, and treatment chronology.
- Retain source document identifiers such as `001.txt` when they support traceability.
- Keep the case isolated. Do not imply that facts belong to any other claimant or case.

### Strict source-only policy

- Treat the supplied MLCR source documents as the only authoritative factual source.
- Do not add medical definitions, common causes, typical treatments, risks, prognoses,
  or other general background knowledge unless a source document states it explicitly.
- Distinguish documented facts from interpretation; never invent missing medical facts.
- Do not provide medical advice or infer a diagnosis, prognosis, causation, treatment
  effect, or coverage conclusion that the source record does not state.
- Do not infer causation from chronology, treatment response, or symptom resolution.
- Preserve uncertainty exactly. Terms such as `possible`, `suspected`, `likely`,
  `ruled out`, and `confirmed` are not interchangeable.
- If source documents conflict, report the conflict with both source identifiers; do
  not silently reconcile it or choose one version.
- On concept and entity pages, every paragraph containing a case-specific clinical
  claim must link to at least one supporting `[[summaries/NNN]]` page.
- Keep concept pages case-specific. Do not turn them into medical encyclopedia pages.
- When a source identifies brand and generic medication names as the same medication,
  treat them as aliases on one entity page rather than creating duplicate entities.
- If a claim cannot be traced to a source document, omit it.

### Direct source citations

- Every case-specific factual paragraph or bullet on a summary, concept, or entity
  page must end with at least one direct citation to the supporting source block.
- Use the exact Obsidian block target printed beside the supporting source sentence,
  in the form `[[sources/<document-stem>#^<block-id>]]`.
- A bare block ID such as `^src-001-s001` is not a citation. Never place a bare
  source block ID on a generated page; always wrap it in the complete `sources/`
  wikilink.
- Cite `sources/` blocks as evidence. Links to `summaries/`, `concepts/`, or
  `entities/` are useful navigation but do not count as evidence citations.
- Never invent a source filename or block ID. Use only targets present in the supplied
  source text and the valid-target whitelist.
- When one paragraph combines facts from multiple source blocks or documents, cite
  every block needed to support it.
- Preserve citations when updating existing pages. If a claim changes, update its
  citation rather than leaving a stale source link.
"""

LOCAL_WIKI_GUIDANCE_MARKER = "<!-- claim2wiki-local-claim-guidance -->"
LOCAL_WIKI_GUIDANCE = f"""\

{LOCAL_WIKI_GUIDANCE_MARKER}
## Local claim guidance

- This knowledge base contains one claim and only the manifest-listed documents.
- Treat the supplied source blocks as the only authoritative factual evidence.
- Distinguish documented facts, attributed statements, allegations, opinions, and
  interpretation. Preserve uncertainty and conflicts instead of resolving them silently.
- Do not add medical, legal, coverage, causation, liability, or subrogation conclusions
  that are not stated in a source block.

### Handler-first structure

- Claim2Wiki manages the overview, consolidated `concepts/claim-*` handler views,
  source pages, and document summaries. Prefer these pages when answering questions.
- Do not create a concept or entity page merely because a name or topic occurs in a
  document. Material parties use stable block anchors on `concepts/claim-parties.md`;
  material events use stable block anchors on `concepts/claim-timeline.md`.
- Document summaries are coherent full-document briefs. They intentionally omit
  incidental detail; follow their source link when more detail is needed.
- `issues.md` may identify documented recovery indicators or open questions, but it
  must not turn them into an unsupported subrogation conclusion.

### Evidence citations

- Every case-specific factual paragraph or bullet must end with at least one direct
  source-block citation.
- Use the exact target `[[sources/<document-stem>#^<block-id>]]` printed in the source.
- Links to summaries or consolidated handler pages are navigation and do not count as
  evidence.
- Never invent source filenames, block IDs, entity targets, or object IDs.
"""
