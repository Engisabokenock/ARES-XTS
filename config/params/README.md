# Parameter files

Every fitted number the live bot uses arrives through one versioned JSON file in
this directory (contract 3, [docs/contracts/README.md](../../docs/contracts/README.md)).

- `schema.json` — the JSON Schema (version 2) both Python and C++ enforce, plus
  the rules it cannot express: every per-state array has K entries (2 to 4) and
  `hmm.A` is K x K, rows of `hmm.A` and `hmm.pi0` sum to 1, `hmm.sigma` is sorted
  ascending (state K-1 is the liquidation regime).
- `example.json` — illustrative numbers only, in the shape the contract fixes.
- Real files are named `<YYYY-MM-DD>_v<N>.json` and are never edited after release:
  a change is a new version. `python -m ares fit --from <day> --to <day>` writes the
  next free version (it never overwrites one) and a regime report under
  `data/reports/params/`. The quoting and risk numbers in a fitted file are a
  policy carried over from an earlier file (`--policy-from`), not fitted.

A file whose `validation` block does not pass (`dsr` ≥ `live.dsr_min`,
`pbo` ≤ `live.pbo_max` in `config/base.json`) is refused by the live loop.
