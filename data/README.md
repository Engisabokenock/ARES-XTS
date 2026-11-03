# data/

Never committed except this file.

- `raw/<SYMBOL>/<YYYY-MM-DD>.ndjson.gz` — gateway recordings (copied nightly to object storage)
- `clean/<SYMBOL>/<YYYY-MM-DD>.npz` — one columnar file per day (`python -m ares convert`)
- `reports/` — quality, validation and backtest reports
