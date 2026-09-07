# PROP-B2B-2026-0417 test claim

Synthetic commercial-property claim for Nordhafen Precision Parts GmbH.

- `claim.yaml` contains the complete ordered 14-document claim file.
- `claim-00.yaml` is the one-document smoke run containing only the claim index.
- `documents/` contains immutable copies of the supplied PDF fixtures.

Run the one-document version from the repository root:

```powershell
uv run claim2wiki build-local `
  .\claims\prop-b2b-2026-0417\claim-00.yaml `
  --claim-id PROP-B2B-2026-0417
```

Use the same claim ID with `claim.yaml` to expand the existing vault to the
complete document set.
