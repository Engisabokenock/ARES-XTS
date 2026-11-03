# Working rules

- **`main` is always deployable.** Work happens on short branches merged by pull
  request, only with CI green. Protect `main` on GitHub: Settings → Branches →
  require a pull request and the four `ci` checks (`cpp-release`,
  `cpp-sanitize`, `python`, `typescript`); disallow force pushes.
- **Conventional Commits**: `feat:`, `fix:`, `test:`, `refactor:`, `docs:`,
  `build:`, `ci:`, `perf:`, `chore:`. A breaking contract change uses `feat!:` and
  names the contract and its new version.
- **Numbers that matter live in `config/`**: fees, limits, thresholds and
  intervals in `config/base.json`, fitted numbers in `config/params/`. Code has
  no trading literals; tests may use explicit fixture values.
- **Units in names on the hot path**: every function that takes or returns money,
  size, rate or time says so in its signature or name (`px_usdt`, `qty_btc`,
  `sigma_bps`, `tau_s`, `ts_ns`).
- **Contracts change together**: the C interface, the wire protocol, the parameter
  file and the dashboard API ([docs/contracts](docs/contracts/README.md)) change
  only in a pull request that updates both sides, the fixtures and the version.
- **Every model has a test file**: each module in `strategy/ares/{models,control,execution,adaptive}/`
  needs `strategy/tests/test_<module>.py`; CI fails otherwise.
- **Before pushing**: `make lint test` (or at least `make lint test-py-fast`).
