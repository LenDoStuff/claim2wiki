# Legacy evidence graph format

Normal builds now use the selective [case wiki workflow](case-wiki.md). This guide
documents the retained graph format for older vaults and explicit legacy extractors.
Rebuilding with the default factory does not perform graph extraction.


The graph records what the documents say, with provenance and uncertainty. A concise wiki brief
is one view of those records. Omitting an assertion from a brief does not remove it from the
graph or from the input to claim synthesis.

## Pipeline

```text
Original documents → source blocks → extracted entities and assertions
                                       ├→ selective document briefs
                                       ├→ whole-claim handler views
                                       ├→ wiki evidence register
                                       └→ raw/evidence/graph.json
```

The source-block stage is local. Extraction, brief writing, and claim synthesis use the configured
text provider. Extraction reads all supplied blocks in a document without an overview-only item
quota. This is an extraction objective, not a guarantee that the model finds every material fact.

## Six node types

| Node | Meaning | Example |
| --- | --- | --- |
| Document | One source file, with its identity, hash, path, and extraction model | Engineer report |
| Evidence block | An exact text passage, with PDF page numbers where available | Page 4, sentence 12 |
| Party | A document-local person or organization mention | Alex, the engineer |
| Event | A document-local occurrence mention | Inspection on 1 February |
| Asset | A document-local object or property mention | Warehouse |
| Assertion | One source-backed statement about a relationship or value | The inspection examined the warehouse |

Party, event, and asset IDs are derived from their document identity and extracted mention data,
including source citations. Renaming a model's temporary reference such as `P1` does not change
the resolved ID. Identical resolved mention records are deduplicated; names alone are not merged
across documents. Assertion IDs include the relationship, wording, provenance, and qualifiers.
They remain stable for unchanged records. This version does not maintain historical revisions.

## Relationship vocabulary

Domain relationships live inside assertions. Every assertion has exactly one entity object or
literal value. A literal retains source wording, including units, currency and qualifiers; it is
not automatically converted into a numeric amount or normalized date.

| Predicate | Subject | Object | Question it helps answer |
| --- | --- | --- | --- |
| `authored` | Party | Document | Who authored this report? |
| `participated_in` | Party | Event | Who participated in the inspection? |
| `examined` | Event | Asset | Which inspections examined this asset? |
| `damaged` | Event | Asset | What damage does this account associate with the event? |
| `owns` | Party | Asset | Who is reported to own the asset? |
| `has_role` | Party | Literal | What role does the source assign to this party? |
| `occurred_on` | Event | Literal | When did the source say this happened? |
| `located_at` | Event or asset | Asset or literal | Where does the source place it? |
| `estimated_amount` | Document, event or asset | Literal | What amount was estimated? |
| `caused_by` | Event | Party, event, asset or literal | What cause does this account propose? |
| `described_as` | Document, party, event or asset | Literal | What other supported statement was recorded? |

`described_as` preserves supported information that does not fit a more specific predicate.
Extend the vocabulary when a concrete question needs more structure. For example, repeated
queries about invoice line items would justify introducing dedicated financial records.

The graph also generates structural edges: `contains` from document to block, `mentions` from
block to entity, and `recorded_in`, `subject`, `object`, `attributed_to`, and `supported_by` from
an assertion to its related nodes. These edges are regenerated and checked against the records.

## Preserve the account, including uncertainty

Suppose a source says: “Alex believes water ingress may have damaged the wiring.” Preserve the
statement as an assertion attributed to Alex, with uncertain source certainty and exact citations.
Do not turn it into an unqualified graph edge declaring that water ingress caused the damage.

Each assertion stores:

- `text`, `subject_id`, `predicate`, and either `object_id` or `object_value`;
- `citations` identifying the exact source blocks;
- `attributed_to`, when a party is explicitly identified;
- `basis`: observed, reported, estimated, opinion, or unspecified;
- `certainty`: certain, uncertain, conditional, or unspecified;
- `polarity`: affirmed or denied;
- `event_date` and `recorded_date`, when available.

Source certainty is separate from confidence in extraction. No model confidence score is
invented. Validation verifies structure, references, and compatible node types; it cannot prove
that a cited passage semantically supports an assertion. Human review and a curated evaluation
set remain useful future work.

## Query a saved graph

Legacy graph builds write `raw/evidence/graph.json`. The wiki overview links to the Evidence
Register, which shows all extracted assertions with source links, attribution, and uncertainty.
For a Python query, set `graph_path` to that file in the selected vault:

```python
from pathlib import Path
from claim2wiki.claims.evidence_models import EvidenceGraph, Predicate

graph_path = Path("wikis/claim-v2-example/raw/evidence/graph.json")
graph = EvidenceGraph.model_validate_json(graph_path.read_text(encoding="utf-8"))
assets = [entity for entity in graph.entities if entity.node_type == "asset"]
blocks = {block.id: block for block in graph.blocks}

for asset in assets:
    for assertion in graph.find_assertions(predicate=Predicate.EXAMINED, object_id=asset.id):
        print(asset.label, assertion.text, assertion.certainty, assertion.polarity)
        for citation in assertion.citations:
            print(blocks[citation].text, blocks[citation].pdf_pages)
```

Always inspect certainty and polarity alongside the relationship. An assertion returned by a
query may describe an uncertain or denied account. Entity mentions are document-local, so an
asset-name search may return several mentions requiring review rather than one merged identity.

## Persistence and upgrades

Extraction checkpoints are stored separately under `.claim2wiki/evidence/` inside the vault.
A failed brief or changed brief model can reuse extraction. Changed source bytes, metadata,
extraction model, or evidence schema invalidate the affected extraction. Claim synthesis hashes
the full evidence collection, including statements left out of briefs.

Extraction retries invalid structured responses up to three times with validation feedback and
the original source blocks. Invalid citations or relationships are never accepted into a
checkpoint. Prompts use short entity references and omit storage metadata while retaining every
entity, assertion, attribution, date, certainty, polarity, and citation.

The graph is rebuilt from the current manifest, removing records for removed documents. Both
claim and vault bundles include it when present. Import validates its references and schema before
writing any files. Older bundles remain readable; default rebuilds use the selective case wiki workflow.

The implementation uses existing Python and Pydantic dependencies. It does not require a graph
database, RDF store, or a cross-document entity-resolution service.
