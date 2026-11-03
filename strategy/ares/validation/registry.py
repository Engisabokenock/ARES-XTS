"""Trial registry: every configuration ever tested is logged, because the
number of trials N enters the deflated Sharpe ratio. Append-only JSON lines."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


class TrialRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, experiment: str, config: dict, sharpe: float, **metrics) -> None:
        record = {"ts": time.time(), "experiment": experiment, "config": config, "sharpe": float(sharpe)}
        record.update({k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in metrics.items()})
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def records(self, experiment: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return [r for r in rows if experiment is None or r["experiment"] == experiment]

    def n_trials(self, experiment: str | None = None) -> int:
        return len(self.records(experiment))

    def sharpes(self, experiment: str | None = None) -> np.ndarray:
        return np.array([r["sharpe"] for r in self.records(experiment)])
