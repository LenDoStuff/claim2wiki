# A readable case wiki

Claim2Wiki organises a case for a human reader. Its ontology describes useful
destinations and source references, with selective cited prose providing the detail.
Every source remains available even when its details do not appear in the brief.

## Small core, flexible articles

| Object | Representation |
| --- | --- |
| Case | A short narrative overview, current position and reading paths |
| Document | A brief, selected notes, original passages and optional PDF highlights |
| Party | A material party and its aliases in the party register; optional profile |
| Event | A dated or explicitly undated timeline entry; optional detailed article |
| Topic | An issue, question, background explanation or comparison across documents |
| Asset or location | An optional article when a machine, property or place is central |

`DocumentBrief` contains summary paragraphs, important facts, parties, events,
open questions, next actions, selective notes and topic candidates. No field requires
turning prose into atomic assertions or subject–predicate–object triples.

`ArticlePlan` records a key, kind, title, aliases, reader-value rationale, seed
citations, search queries and related article keys. Articles contain flexible
sections with cited paragraphs, highlights and comparison tables. Every table row
has its own citations; it must have one cell per heading.

`CitedStatement.origin` distinguishes a documented account, synthesis, and an open
question. Optional attribution identifies whose account is being reported. Source
uncertainty remains explicit in the wording. A relationship between pages is a
navigation aid, not an assertion that one party caused something or owns an asset.

## Editorial freedom

Create a page when it answers a useful case question, connects material information
across documents, or explains one consequential item needing its own treatment.
Importance follows consequence, not mention frequency. A deadline mentioned once
may be important; a copied company name need not be a separate article.

The model chooses titles, useful sections, highlights, comparisons and case-specific
topics. It is instructed to merge overlapping topics, avoid duplicating summaries,
and leave routine events as timeline entries. It cannot invent new ontology fields,
source references, facts or findings. Empty optional sections are omitted.

## Reading and writing workflow

1. Preserve original files and create addressable source passages locally.
2. Read each document directly into a brief and selective notes. Large documents
   are read in bounded batches and their readings consolidated.
3. Review the complete brief against the original passages. The reviewer can correct
   dates, amounts, attribution and unsupported claims as well as restore consequential
   omissions. Summaries target three paragraphs and 1,800 characters of text;
   overflow moves into notes with its citations intact. Complete paragraphs are never
   truncated to meet a length target. Suggested investigations remain
   questions, separately from documented next actions.
4. Prepare a compact planning view for each document, retaining the fuller notes on
   its document page. Organise the case into key parties, chronology and article plans.
   Review the reading paths to merge overlapping topics and remove pages duplicating
   the case overview or document summaries. Large readings are reduced hierarchically.
5. For each article, retrieve its seed passages, neighboring context and lexical
   matches across the **complete** source corpus. Include matches from different
   documents before allowing one verbose document to dominate.
6. Write the article, then review its statements against the retrieved original
   passages. Preserve conflicting accounts and label synthesis and questions.
7. Condense document readings, case notes and article openings into a short case
   overview. The overview has its own small output schema; it does not regenerate
   the parties, chronology or articles.
8. Validate citations, tables, identities and links in a staged vault, then publish
   using the existing rollback mechanism.

An ordinary one-batch document uses a brief call and a corrective-review call.
Each article uses writing and review calls. Planning condensation, organisation,
reading-path review, overview writing and large-input consolidation add further calls.
Completed calls are checkpointed by model, reasoning settings, editorial version,
instructions, supplied input and citation map. Older document checkpoints are reviewed
against their saved source text before reuse, without repeating source conversion.
Switching models also reviews saved briefs against the original passages, rather than
discarding both the brief and local source conversion. The resulting reading records
the new reviewing model. Long documents are reread in source batches when the saved
brief cannot be checked alongside all of its original passages in one request.

All stages use request-local citation labels such as `B0001`, mapped back to persistent
source identities by code. Filenames and documents mentioned in an index are not
accepted as citations. Repairs receive the exact invalid fields, rejected references
and allowed labels. Citation repairs replace only affected items; valid siblings are
retained. Page-key constraints are checked before successful outputs are cached.

Private diagnostic records under `.claim2wiki/editorial-diagnostics/` inside each vault
include the stage, request, response, attempt, validation details, elapsed time and
available provider metadata. They may contain case text and remain local runtime
artifacts outside the exported wiki. Credentials are not part of the recorded settings.
Malformed Chat Completions output is retained with its finish reason when available;
Responses API parsing failures may provide validation details without raw output.

There is no claim of exhaustive fact extraction. Reading batches use a 32,000-character
source budget. Planning views target 4,000 characters per document, consolidated
outlines 14,000 and overview readings 8,000; these limits apply to compact JSON with
short citations. Those are editorial targets, not fatal length limits. Condensed
outputs must fit within 16,000 characters so two can be combined in a reduction batch.
Reduction batches allow 40,000 characters, leaving room for instructions.
Article retrieval has a 48,000-character passage budget. These are character budgets,
not token limits. Oversized source blocks are read in pieces; large collections are
condensed without discarding unread batches. An indivisible oversized reading or seed
set still stops explicitly. Retrieval is lexical and bounded; it can miss synonyms or
poorly extracted text. Original sources remain searchable through Research.

## Navigation and persistence

The homepage contains an overview, current position, leading issues, reading paths
and selected documents. The complete document register has its own page. Articles
link to supporting document briefs and originals, related pages, parties and events.
Document briefs and sources link back to the pages that cite them. Citation labels
show document titles and PDF pages when known; hovering reveals a passage preview.

Article filenames use persistent IDs, separately from titles. The editor receives
existing article keys and reuses them when revising a topic. Resolvers preserve
unambiguous party aliases and event identities using prior records and supporting
passages; ambiguous identities are not guessed. A changed title alone does not
require a new article URL. The latest synthesis and document fingerprints are saved
in `raw/editorial/state.json`, included in both bundle kinds and validated on import.

Changed sources trigger a new case organisation pass. Article drafting and review
are reused when their plans and retrieved passages are unchanged. Recent changes
lists added, updated or removed articles and source documents. Removed generated
articles are cleaned up; independently written pages are preserved.

Browse's **Your notes and corrections** form saves separate Markdown under
`wiki/notes/`, keyed by the page or document identity. Notes survive rebuilding and
export/import. They are displayed alongside the page, not applied automatically to
generated claims or treated as original evidence by Research. A short publication
lock prevents a note saved during rendering from being lost in the final vault swap.

## Evaluation and compatibility

The test suite covers retrieval of material passages omitted from briefs, one-off
deadline recovery, conflicting accounts, unknown and unseen citations, malformed
comparison tables, unknown page links, identity continuity, article checkpoint reuse,
failed-build recovery, notes saved during a build, and portable editorial state.
Recovery tests include an actual failed article plan from the synthetic case, targeted
repair without replacing valid siblings, precise page-link feedback, corrective review,
checkpoint upgrades, reasoning-setting changes and multi-batch condensation.

Structural validation proves that references resolve; it cannot prove semantic
support. The model review is an additional check, not a guarantee. Live-provider
quality should be evaluated with representative case questions and human review:
understanding the case, finding supporting documents, recognising disagreements,
and avoiding redundant pages are the main success criteria.

The legacy evidence-graph models and importer remain available for older bundles
and explicit callers. The default factory uses selective reading and the case
editor. Rebuilding refreshes old checkpoints and replaces the legacy generated
evidence register with the new case views; original documents and personal notes
remain preserved.
