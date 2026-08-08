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

<!-- claim2wiki-domain-guidance -->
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
