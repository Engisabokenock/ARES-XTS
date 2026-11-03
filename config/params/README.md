# Parameter files

Every fitted number the live bot uses arrives through one versioned JSON file in
this directory (contract 3, [docs/contracts/README.md](../../docs/contracts/README.md)).

- `schema.json` — the JSON Schema both Python and C++ enforce. Rows of `hmm.A`
  must also sum to 1.
- `example.json` — illustrative numbers only, in the shape the contract fixes.
- Real files are named `<YYYY-MM-DD>_v<N>.json` and are never edited after release:
  a change is a new version.

A file whose `validation` block does not pass (`dsr` ≥ `live.dsr_min`,
`pbo` ≤ `live.pbo_max` in `config/base.json`) is refused by the live loop.
