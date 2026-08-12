# Claim2Wiki

Claim2Wiki turns one combined claim PDF, or a manifest of pre-separated claim
documents, into a private claims-handler wiki. Text briefs and synthesis can use
NVIDIA NIM or Azure AI Projects. Azure vision and Document Intelligence support
image-based splitting and OCR.

## Setup

Python 3.12 is required.

```powershell
uv sync --python 3.12 --extra dev
Copy-Item .env.example .env
```

Select each AI workload independently in `claim2wiki.toml`:

```toml
[llm]
provider = "nim"       # "nim" or "azure"

[splitter]
provider = "azure"     # "nim" or "azure"

[ocr]
provider = "azure"     # "azure" or "none"

[nim]
model = "deepseek-ai/deepseek-v4-flash-0731"
```

NIM uses `nvidia_base_url` and `nvidia_api_key_ds4` from `.env`. Azure uses
`DefaultAzureCredential`; run `az login` locally or use managed identity in a
deployment. Azure mode also reads:

```dotenv
azure_project_endpoint=https://<resource>.services.ai.azure.com/api/projects/<project>
azure_llm_deployment=<text-model-deployment>
azure_vision_deployment=<vision-model-deployment>
azure_document_intelligence_endpoint=https://<resource>.cognitiveservices.azure.com
```

This example uses NIM for text briefs and synthesis, Azure vision for splitting,
and Azure Document Intelligence for OCR. `CLAIM2WIKI_LLM_PROVIDER`,
`CLAIM2WIKI_SPLITTER_PROVIDER`, `CLAIM2WIKI_OCR_PROVIDER`, and
`CLAIM2WIKI_NIM_MODEL` override their TOML values.

## Commands

```powershell
claim2wiki check
claim2wiki build-local <manifest.yaml> --claim-id <stable-id>
claim2wiki frontend --port 8502
```

`check` validates the configured providers. `build-local` writes a normal,
versionable vault under `wikis/`. `frontend` starts the five-page Streamlit app:
Browse, Research, Upload, Import, and Export.

**Research** answers questions or creates downloadable Markdown reports from one
selected vault. It searches wiki views, follows their citations to exact source
blocks, and exposes the source trail; research never modifies the vault.

## Combined PDF workflow

Open **Upload**, enter a stable claim ID, and upload one PDF. Files
that are empty, invalid, encrypted, larger than 500 MB, or longer than 2,000
pages are rejected before cloud calls.

The Azure splitter classifies rendered page images in five-page batches at 160
DPI. The NIM splitter classifies locally extracted page text and stops on sparse
or image-only pages. The review screen lets you add or remove boundaries and edit
titles and categories; end pages are derived so the split cannot contain gaps or
overlaps.

Approval creates exact page-preserving PDFs and a version-1 `claim.yaml`.
Sparse documents use Azure Document Intelligence `prebuilt-read` when `[ocr]` is
set to `azure`. OCR output must preserve page count and contain sufficient text.
The wiki build reports split, document, and synthesis progress and resumes from
checkpoints after a failure. Each claim has a filesystem lease, so another claim
can build concurrently while duplicate builds of the same claim are rejected.
The latest `building`, `failed`, or `complete` state is stored under the claim
workspace and shown in Upload after a reload.

Re-uploading identical bytes under the same claim ID resumes the job. Reusing
the ID with a different PDF is rejected. Upload state uses workspace schema v2:

```text
.claim2wiki/
  claims/<claim-slug>/
    claim.json
    source/original.pdf
    split/
    exports/
  vaults/<wiki-name>/
    wiki/
    raw/
```

Older `.claim2wiki/uploads/` and `.claim2wiki/wikis/` directories are ignored.

## Export and import

The **Export** page prepares a `.claim2wiki.zip` for the selected vault and
defaults to the wiki most recently opened on **Browse**. The **Import** page
restores a bundle and leaves a receipt with an explicit **Open wiki** link.

Bundle schema v2 has two kinds: `claim` bundles contain the combined PDF,
reviewed manifest, searchable splits, exact pre-OCR splits, wiki Markdown, and
PDF maps; `vault` bundles contain the complete readable vault and PDF assets.
Every member is SHA-256 verified. Credentials and transient build state are
excluded, and version-1 bundles are rejected without being written.

## Local manifests

`build-local` accepts an ordered version-1 manifest:

```yaml
version: 1
documents:
  - path: documents/accident-report.pdf
  - path: correspondence/insurer-letter.docx
```

Each document produces one brief and one source page with stable evidence
anchors. A claim-level synthesis creates the fixed handler views:

- `index.md`
- `concepts/claim-timeline.md`
- `concepts/claim-parties.md`
- `concepts/claim-issues.md`
- `concepts/claim-documents.md`
- `summaries/`
- `sources/`

For PDFs, the original bytes and a sentence-coordinate map are stored under
`raw/`. The frontend uses them to open and highlight exact source citations.
Changed documents and claim synthesis are checkpointed under the vault's
gitignored `.claim2wiki/` directory.

## Development

```powershell
uv run pytest -q
uv run ruff check src tests
```

Restart Streamlit after changing imported application modules. Ingesting a new
claim does not require clearing Streamlit or browser caches.
