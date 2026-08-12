# Claim2Wiki architecture

This is the canonical design document for Claim2Wiki. The README remains the operator
quick-start; this file describes ownership, data flow, checkpoints, and trust boundaries.

## Purpose

Claim2Wiki turns one combined claim PDF, or an existing path-based claim manifest, into a
read-only Markdown wiki. The generated wiki keeps citations connected to exact source blocks and,
for PDFs, to page coordinates in the original document.

The application is local and single-operator. Cloud calls are limited to configured AI providers;
uploaded files, checkpoints, split documents, bundles, and generated wikis remain under the
project root.

## Packages

| Package | Owns |
| --- | --- |
| `ai` | Provider settings, authenticated clients, retries, and structured output |
| `claims` | Manifest loading, source conversion, citation blocks, briefs, and synthesis |
| `splitter` | PDF inspection, page classification, boundaries, review, splitting, and OCR |
| `ingestion` | Private uploaded-claim workspaces and synchronous orchestration |
| `wiki` | Deterministic Markdown rendering, discovery, browsing, and citation resolution |
| `bundles` | Integrity-checked ZIP export and import |
| `agents` | Bounded, source-grounded research over one completed vault |
| `web` | Streamlit pages and small shared presentation components |

Modules inside a package import the defining module directly. Package `__init__.py` files expose
only stable workflow entry points.

## Configuration and providers

`claim2wiki.toml` chooses providers independently:

```toml
[llm]
provider = "nim"       # nim or azure

[splitter]
provider = "nim"       # nim or azure

[ocr]
provider = "none"      # none or azure
```

Environment variables and `.env` provide endpoints, deployments, and credentials. NIM uses an
OpenAI-compatible client. Azure AI Projects uses `DefaultAzureCredential` and
`get_openai_client()`. Azure Document Intelligence uses the same credential chain for searchable
PDF OCR.

Only `claim2wiki.ai` opens provider SDK clients. Text briefs, synthesis, and wiki research use
`StructuredClient`; Azure page vision and Document Intelligence remain separate operations.

## Uploaded-claim pipeline

The public workflow is:

1. `create_claim_workspace` validates and stores one PDF.
2. `analyze_claim` classifies pages and detects logical documents.
3. The user reviews start pages, titles, and categories.
4. `build_claim` materializes reviewed splits, applies OCR where required, preprocesses every
   document, and renders the wiki.
5. The browser opens the completed private vault.

Each claim has a stable slug and source SHA-256. Reusing the same claim ID with the same PDF
resumes the workspace. Reusing it with different bytes is rejected.

### PDF validation

PyMuPDF validates uploads before cloud calls. Empty, malformed, encrypted, oversized, and
over-page-limit PDFs are rejected. The original upload is retained unchanged as
`source/original.pdf`.

### Boundary detection

The splitter processes five-page batches by default. Azure mode renders target pages at 160 DPI
and sends those images plus compact rolling context. NIM mode sends locally extracted page text
and rejects sparse or image-only pages that cannot be classified reliably.

Classifier output is normalized into document-level ranges. Page 1 always begins the first
document. Batch-boundary reconciliation prevents an uncertain first page in a later batch from
silently fragmenting the open document.

`detected.json` is reusable only when all identity inputs match:

- combined-source SHA-256;
- provider model or deployment;
- splitter configuration fingerprint;
- page count; and
- splitter schema version.

### Review and materialization

Review rows specify `start_page`, title, and category. Starts must be unique, ascending, within
the source page count, and begin at page 1. End pages are derived from the next row, so reviewed
ranges cannot overlap or leave gaps.

Applying a review writes ordered page-preserving PDFs and a version-1 `claim.yaml`. Manifest
entries retain the reviewed title, split category, original page range, combined-source hash, and
OCR status.

### OCR

Documents with insufficient extracted text are sent to Azure Document Intelligence
`prebuilt-read` when OCR is enabled. The exact pre-OCR split is retained. A searchable derivative
is accepted only when it has the same page count and now satisfies extraction requirements;
otherwise the build stops and identifies the affected document.

## Claim preprocessing

The manifest loader resolves every source beneath the manifest directory and rejects unsupported
or escaping paths. PDFs are extracted directly with PyMuPDF. Other supported documents are
converted locally before source blocks are created.

Each source block has a deterministic ID. PDF blocks also carry page rectangles, allowing wiki
citations to highlight the corresponding source text in the embedded viewer.

Preprocessing has two model stages:

1. one structured brief per complete document; and
2. one whole-claim synthesis over the ordered briefs.

The reviewed title is authoritative. The split category is advisory prompt context; the broad wiki
document type remains model-selected. Returned citations are validated against the supplied block
IDs before any wiki is changed.

Document checkpoints are keyed by source hash, manifest metadata, model, document identity, and
preprocessing schema. The synthesis checkpoint is keyed by the ordered document records and model.
Changed inputs therefore invalidate only the necessary work.

## Wiki rendering

`WikiBuilder` renders a compact fixed structure:

```text
wiki/
  index.md
  concepts/
    claim-documents.md
    claim-issues.md
    claim-parties.md
    claim-timeline.md
  sources/
  summaries/
raw/
  documents/
  originals/
  pdf-maps/
```

The current preprocessed document list is the authority for managed source, summary, raw document,
original PDF, and PDF-map cleanup. There is no second wiki build-state registry. Broken wiki links
are checked before a successful result is returned.

Normal CLI builds remain under `wikis/`. Uploaded private vaults live under
`.claim2wiki/vaults/`; discovery presents both collections.

## Concurrency and progress

Uploaded builds are synchronous. A nonblocking operating-system file lock is held for the build
duration, preventing duplicate work for the same claim while allowing different claims to build
independently. The kernel releases the lock if the process exits.

`build-status.json` is durable presentation state. It records the active stage, item counts,
message, owner metadata, completion, or a safe error summary. Streamlit reads this file to show
document-level progress and preserved failure state.

## Portable bundles

An export ZIP contains the completed wiki and, for uploaded claims, its workspace material:
original combined PDF, reviewed manifest, split documents, OCR derivatives, and relevant state.
The bundle manifest records hashes and paths.

Import validates archive size, member count, normalized paths, declared hashes, claim identity,
and destination containment before installation. Existing unrelated claims and vaults are never
overwritten. These checks are trust-boundary code and intentionally remain explicit.

## Wiki research

Research is read-only and bounded:

1. plan a limited set of lexical queries;
2. search navigation pages and exact source blocks;
3. extract findings citing only retrieved block references;
4. perform at most the configured follow-up gap searches; and
5. write an answer or report citing only validated findings.

Wiki content is always delimited as untrusted evidence. It cannot change tools, limits, provider
settings, or workflow instructions. If no validated findings exist, the result states that the
available evidence is insufficient.

## Runtime layout

```text
.claim2wiki/
  claims/<claim-slug>/
    claim.json
    build.lease
    build-status.json
    source/original.pdf
    split/
    exports/
  vaults/uploaded-claim-<claim-slug>/
```

The runtime root is gitignored. Import and export are the supported way to move private claims
between sessions or machines.

## Invariants

- source documents are never silently omitted;
- reviewed ranges cover every source page exactly once;
- OCR never replaces the preserved original split;
- model output cannot introduce unknown citations;
- generated links resolve inside the selected vault;
- provider secrets are never written to vaults or bundles;
- paths crossing manifests, ZIPs, or runtime roots are validated; and
- failed builds retain resumable input and checkpoints.
