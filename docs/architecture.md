# Claim2Wiki architecture

This is the canonical design document for Claim2Wiki. The README remains the operator
quick-start; this file describes ownership, data flow, checkpoints, and trust boundaries.

## Purpose

Claim2Wiki turns one combined claim PDF, or an existing path-based claim manifest, into a
readable Markdown wiki with separately saved operator notes. The generated wiki keeps citations connected to exact source blocks and,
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
is accepted only when it has the same page count and now satisfies extraction requirements.
Each sparse image page must become readable, and previously readable pages must retain
extractable text. Original blank separator pages may remain blank. Reviewed checkpoints undergo
the same validation before reuse; otherwise the document is prepared again or the build stops.

## Claim preprocessing

The manifest loader resolves every source beneath the manifest directory and rejects unsupported
or escaping paths. PDFs are extracted directly with PyMuPDF. Other supported documents are
converted locally before source blocks are created.

Each source block has a deterministic ID. PDF blocks also carry page rectangles, allowing wiki
citations to highlight the corresponding source text in the embedded viewer.

The default workflow uses `SelectiveDocumentReader` and `CaseEditor`:

1. write a document brief and selective cited notes directly from original passages;
2. reread the originals to check for consequential omissions;
3. organise key parties, timeline entries and optional case articles;
4. retrieve each article's seeds, neighboring context and lexical matches across all sources;
5. write and review each article against those original passages; and
6. write the case overview from the organised case and article readings.

The small ontology consists of case, document, party, event, topic, and optional asset or
location articles. Cited prose distinguishes documented accounts, synthesis and questions.
The model chooses useful article titles, sections, highlights and comparison tables. Atomic
assertions and domain relationship extraction are not prerequisites for a normal build.
See [the case wiki guide](case-wiki.md) for promotion rules and reading budgets.

Every original source block remains stored and searchable. Article retrieval can therefore
recover details left out of document briefs. Model outputs may cite only references supplied
to their particular call. Structural validation checks references and table shapes; a separate
article review examines semantic support, without claiming to prove correctness.

The reviewed document title remains authoritative and the split category remains advisory.
Large inputs are read and consolidated in bounded batches. An oversized reading unit or
outline fails explicitly rather than silently truncating the case.

Document checkpoints identify source bytes, manifest metadata, source blocks, reader model
and preprocessing version. Editorial calls have independent checkpoints keyed by input,
references, instructions, editorial version and model. Unchanged article inputs reuse prior
writing and review work. Whole-case fingerprints include source hashes, so changes outside
briefs still trigger case organisation. Existing graph extractors remain supported only for
explicit legacy callers; normal builds do not call them.

## Wiki rendering

`WikiBuilder` renders navigation pages and selected case articles:

```text
wiki/
  index.md
  concepts/
    claim-documents.md
    claim-topics.md
    claim-changes.md
    claim-issues.md
    claim-parties.md
    claim-timeline.md
  articles/
  sources/
  summaries/
  notes/
raw/
  editorial/state.json
  documents/
  originals/
  pdf-maps/
```

Saved editorial state preserves article identities separately from their titles. The latest
source fingerprints and synthesis also produce a recent-changes page. Personal notes are
kept separately from generated prose, preserved during publication under a short shared lock,
and excluded from original-evidence research. Article cleanup only removes managed pages.

The current preprocessed document list is the authority for managed source, summary, raw document,
original PDF, and PDF-map cleanup. There is no second wiki build-state registry. A small
`.claim2wiki/claim-identity.json` reservation prevents distinct claim IDs that normalize to the same
directory name from replacing one another. Older vaults are checked against their index metadata
or preprocessing checkpoints before that reservation is created.

Rendering and managed-file cleanup run in a temporary copy of the vault. After its links validate,
the existing vault is moved to a backup and the replacement is published. A publication failure
restores the backup; if restoration also fails, the error identifies the preserved backup path.
Checkpoints from completed preprocessing remain available after rendering failures. Staging needs
temporary disk space for another copy of the vault. The directory swap uses two renames, so a
process termination between them may require restoring the preserved backup manually.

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
The bundle manifest records hashes and paths. Editorial state and personal notes are included;
editorial identities and references between articles are validated on import. Legacy evidence
graphs are also included and validated when present. Bundles without either remain readable.

Import validates archive size, member count, normalized paths, declared hashes, claim identity,
and destination containment before installation. Dot segments, repeated separators, Windows path
aliases, and duplicate destinations are rejected. Wiki Markdown must decode as UTF-8 before any
files are installed. Discovery logs and skips unreadable existing vaults so other claims remain
accessible. Existing unrelated claims and vaults are never overwritten. These checks are
trust-boundary code and intentionally remain explicit.

## Wiki research

Research is read-only and bounded:

1. plan a limited set of lexical queries;
2. search navigation pages, case articles and exact source blocks;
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
