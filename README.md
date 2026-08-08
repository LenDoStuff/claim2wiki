# Claim2Wiki

Claim2Wiki compiles each synthetic medical/insurance case from
[Wisedocs MLCR](https://huggingface.co/datasets/Wisedocs/mlcr-dataset) into its
own [OpenKB](https://github.com/VectifyAI/OpenKB) wiki. NVIDIA
`deepseek-ai/deepseek-v4-flash-0731` is accessed through NVIDIA NIM's
OpenAI-compatible endpoint with reasoning explicitly disabled.

The default build is the smallest public case:
`f1f8078e-23b3-4351-9c8d-01f26a90dc18` (67 source documents). Each
`summary_file` becomes an independent OpenKB document inside that one case
wiki. Questions, reference answers, and benchmark filler documents are
deliberately excluded.

## Setup

Python 3.12 is required.

```powershell
uv sync --python 3.12 --extra dev
uv run python scripts/copy_nim_env.py `
  --source ..\GitHub\knowledge-agent\.env `
  --target .env
```

The copy helper selects only `nvidia_base_url` and `nvidia_api_key_ds4`, writes
the target with restrictive permissions where supported, and never prints
either value. Alternatively, copy `.env.example` to `.env` and fill it manually.

## Commands

```powershell
claim2wiki check
claim2wiki cases
claim2wiki build
claim2wiki build --case <case-uuid>
claim2wiki build --all
claim2wiki build-local <manifest.yaml> --claim-id <stable-id>
claim2wiki serve
```

- `check` runs both the direct structured-output check (Responses when available,
  Chat Completions JSON Schema otherwise) and the LiteLLM Chat Completions JSON
  check used by OpenKB.
- `cases` lists the ten case UUIDs and their document counts.
- `build` compiles the 67-document pilot. `--case` selects one case and `--all`
  builds every case sequentially. Compatibility checks are intentionally kept
  in the explicit `check` command so transient Responses endpoint congestion
  cannot block Chat-based OpenKB compilation.
- `serve` starts the OpenKB Workbench at <http://127.0.0.1:7566/>.

## Local claim manifests

`build-local` creates a document-first claims-handler wiki from pre-separated
files listed in a YAML manifest. Paths are relative to the manifest and their
order is preserved throughout the wiki:

```yaml
version: 1
documents:
  - path: documents/accident-report.pdf
  - path: correspondence/insurer-letter.docx
```

```powershell
claim2wiki build-local .\claims\example\claim.yaml --claim-id CLM-2026-001
```

The output is written to `wikis/claim-v2-<claim-id>/`. Claim2Wiki first converts
each logical document, assigns stable source-block anchors, and sends the whole
document through one selective extraction call. That call produces one coherent
document brief: a short summary, material facts, role-bearing parties, material
events, questions, and actions. Source blocks are citation units only; they do
not cause separate fact-extraction calls or wiki nodes.

After every document brief is ready, one claim-level call compresses all briefs
into the handler view. Only parties and events promoted by this whole-claim pass
receive deterministic IDs. Their IDs are block anchors on the consolidated
parties and timeline pages, not separate entity pages. The fixed wiki is:

- `index.md` — handler overview and current position
- `concepts/claim-timeline.md` — material events
- `concepts/claim-parties.md` — material role-bearing parties
- `concepts/claim-issues.md` — issues, recovery indicators, questions, and next actions
- `concepts/claim-documents.md` — all documents grouped by broad type
- `summaries/` — one coherent brief per logical document
- `sources/` — derived source text with exact evidence anchors

OpenKB initializes, serves, queries, and lints the vault, but `build-local` does
not invoke OpenKB's expensive per-document concept/entity compiler. This avoids
automatic page proliferation and keeps navigation stable as the claim grows. The four
fixed views live under `concepts/` because that is an OpenKB Workbench-enumerated page
type; they are managed consolidated views, not model-generated topic pages.
Original manifest files are never modified. Document briefs and the claim
synthesis are checkpointed under the KB's gitignored `.claim2wiki/` directory;
changing one input regenerates one brief and then recomputes the whole-claim
view from all current briefs.

Documents are still assigned one broad type: `evidence`, `financial`,
`correspondence`, or `administrative`. There are no document-type-specific
prompts, hard entity quotas, fuzzy identity merging, legal subrogation decisions,
or combined-PDF splitting. Recovery content is limited to documented indicators
and open questions. PDFs with insufficient extractable text stop with an
OCR-required error. The original remains the authoritative external file.

Each knowledge base is written to `wikis/mlcr-<case-uuid>/`. Its source
documents are staged independently under `raw/documents/`, then passed one at
a time to the normal OpenKB ingestion command. Compilation concurrency remains
one, so documents and cases are processed predictably and sequentially.

OpenKB's hash registry is the build checkpoint. Registered documents are
skipped on subsequent builds. When a document is not registered after a
transient `429`, `529`, `503`, `504`, overload, connection, or timeout failure,
Claim2Wiki stops advancing and retries that same document after 2, 5, and 15
minutes. Permanent failures stop immediately, and exhausting the retries
returns the failed document name. No separate progress database is maintained.

Claim2Wiki launches the unchanged upstream OpenKB CLI and Workbench through a
thin local bridge that adds NVIDIA's
`chat_template_kwargs: {"thinking": false}` request flag. No OpenKB source is
patched or vendored.

Rendered MLCR source sentences receive deterministic Obsidian block IDs such as
`^src-001-s001`. The same local bridge extends OpenKB's valid-link index so
generated pages can retain direct citations such as
`[[sources/001#^src-001-s001]]`; upstream OpenKB itself remains unchanged.

Generated Markdown under `wiki/` is intended to be versioned. Raw inputs,
Obsidian vault settings, and `.openkb` runtime state are
deterministic/rebuildable and remain ignored. If an earlier one-file-per-case
pilot is present, the next explicit build removes that registered aggregate
through `openkb remove` before adding the individual documents.

## Reproducibility and safety

- Dataset: `Wisedocs/mlcr-dataset`, config `cases_summaries`, revision
  `81e1e35d32ac1bbfe4ed0449de720d241f4a2e0f`.
- OpenKB: commit `ff54396e575ee6feb0113b631a34caa082b441cc`.
- The source dataset is synthetic and Apache-2.0 licensed.
- Each wiki contains one case only and many case documents. No benchmark
  question, answer, or filler row is requested by the loader.
- No fallback LLM provider is configured. Rate-limit retries are bounded,
  visible, and performed around individual OpenKB document ingestions.
