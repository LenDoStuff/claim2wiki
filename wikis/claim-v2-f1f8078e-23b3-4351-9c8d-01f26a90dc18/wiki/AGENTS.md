# Wiki Schema

## Directory Structure
- sources/ — Document content. Short docs as .md, long docs as .json (per-page). Do not modify directly.
- sources/images/ — Extracted images from documents, referenced by sources.
- summaries/ — One per source document. Summary of key content.
- concepts/ — Cross-document topic synthesis. Created when a theme spans multiple documents.
- entities/ — Specific named things: people, organizations, places, products, named works, events. One page per entity, accumulated across documents.
- explorations/ — Saved query results, analyses, and comparisons worth keeping.
- reports/ — Lint health check reports. Auto-generated.

## Special Files
- index.md — Content catalog: every page with link, one-line summary, organized by category.
- log.md — Chronological append-only record of operations (ingests, queries, lints).

## Page Types
- **Summary Page** (summaries/): Key content of a single source document.
- **Concept Page** (concepts/): Cross-document topic synthesis with [[wikilinks]].
- **Entity Page** (entities/): A specific named thing (proper noun) — e.g. a person, organization, place, product, named work, or event. Each page has a `type:` frontmatter field; the exact allowed type set is configurable (default: person, organization, place, product, work, event, other) and the authoritative set for this run is given in the compilation prompt. An entity differs from a concept: a concept is an abstract recurring idea; an entity is a specific named thing. Create an entity page only when the entity is central to a document or recurs across sources — do not page passing mentions.
- **Exploration Page** (explorations/): Saved query results — analyses, comparisons, syntheses.
- **Index Page** (index.md): One-liner summary of every page in the wiki. Auto-maintained.

## Index Page Format
index.md lists all documents, concepts, entities, and explorations with metadata:
- Documents: name, one-liner description, type (short|pageindex), detail access path
- Concepts: name, one-liner description
- Entities: name, type, one-liner description
- Explorations: name, one-liner description

## Log Format
Each log entry: `## [YYYY-MM-DD HH:MM:SS] operation | description`
Operations: ingest, query, lint

## Format
- Use [[wikilink]] to link other wiki pages (e.g., [[concepts/attention]])
- Standard Markdown heading hierarchy
- Keep each page focused on a single topic

## Frontmatter (managed by code — do NOT emit it in generated content)
- Every summary/concept/entity page carries a non-empty `type:` — `Summary`,
  `Concept`, or a capitalized entity subtype (e.g. `Organization`). This is the
  one field OKF requires; consumers use it for routing/filtering/presentation.
- `description:` — a single-sentence one-liner (the field formerly named `brief`).
- Do not include YAML frontmatter (---) in generated content; it is managed by code.

<!-- claim2wiki-local-claim-guidance -->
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
