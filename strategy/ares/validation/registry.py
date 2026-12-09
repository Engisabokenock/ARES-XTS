"""Trial registry: every configuration ever tested is logged, because the number
of trials N enters the deflated Sharpe ratio and the return series of every
trial enter the probability of backtest overfitting.

One SQLite file (append-only by convention: there is no delete). Each trial
stores its experiment name, configuration and metrics as canonical JSON (sorted
keys, exact float repr), its Sharpe ratio, and optionally its per-period return
series as little-endian float64 bytes, so anything computed from the registry
(DSR, PBO, the validation report) can be recomputed bit for bit later.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL    NOT NULL,
    experiment TEXT    NOT NULL,
    config     TEXT    NOT NULL,
    sharpe     REAL    NOT NULL,
    metrics    TEXT    NOT NULL,
    returns    BLOB
);
CREATE INDEX IF NOT EXISTS trials_experiment ON trials (experiment, id);
"""


def _plain(v: Any) -> Any:
    """JSON-safe copy: numpy scalars and arrays become Python numbers and lists."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def canonical_json(v: Any) -> str:
    return json.dumps(_plain(v), sort_keys=True, allow_nan=True, separators=(",", ":"))


class TrialRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def log(
        self,
        experiment: str,
        config: dict[str, Any],
        sharpe: float,
        returns: np.ndarray | None = None,
        **metrics: Any,
    ) -> int:
        """Append one trial; returns its id."""
        blob = None if returns is None else np.ascontiguousarray(returns, dtype="<f8").tobytes()
        with closing(self._connect()) as db, db:
            cur = db.execute(
                "INSERT INTO trials (ts, experiment, config, sharpe, metrics, returns) VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), experiment, canonical_json(config), float(sharpe), canonical_json(metrics), blob),
            )
            return int(cur.lastrowid or 0)

    def _rows(self, where: str = "", args: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with closing(self._connect()) as db:
            return list(
                db.execute(f"SELECT id, ts, experiment, config, sharpe, metrics FROM trials {where} ORDER BY id", args)
            )

    @staticmethod
    def _record(row: tuple[Any, ...]) -> dict[str, Any]:
        tid, ts, exp, cfg, sharpe, metrics = row
        rec: dict[str, Any] = {"id": tid, "ts": ts, "experiment": exp, "config": json.loads(cfg), "sharpe": sharpe}
        rec.update(json.loads(metrics))
        return rec

    def records(self, experiment: str | None = None) -> list[dict[str, Any]]:
        rows = self._rows("WHERE experiment = ?", (experiment,)) if experiment is not None else self._rows()
        return [self._record(r) for r in rows]

    def get(self, trial_id: int) -> dict[str, Any]:
        rows = self._rows("WHERE id = ?", (trial_id,))
        if not rows:
            raise KeyError(f"no trial {trial_id} in {self.path}")
        return self._record(rows[0])

    def experiments(self) -> list[str]:
        with closing(self._connect()) as db:
            return [r[0] for r in db.execute("SELECT DISTINCT experiment FROM trials ORDER BY experiment")]

    def n_trials(self, experiment: str | None = None) -> int:
        return len(self._rows("WHERE experiment = ?", (experiment,)) if experiment is not None else self._rows())

    def sharpes(self, experiment: str | None = None) -> np.ndarray:
        return np.array([r["sharpe"] for r in self.records(experiment)], dtype=float)

    def returns(self, trial_id: int) -> np.ndarray | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT returns FROM trials WHERE id = ?", (trial_id,)).fetchone()
        if row is None:
            raise KeyError(f"no trial {trial_id} in {self.path}")
        return None if row[0] is None else np.frombuffer(row[0], dtype="<f8").copy()

    def returns_matrix(self, experiment: str) -> tuple[list[int], np.ndarray]:
        """(trial ids, (T, N) matrix) of every trial of an experiment that stored returns of the common length T."""
        with closing(self._connect()) as db:
            rows = list(
                db.execute(
                    "SELECT id, returns FROM trials WHERE experiment = ? AND returns IS NOT NULL ORDER BY id",
                    (experiment,),
                )
            )
        if not rows:
            return [], np.zeros((0, 0))
        series = [(tid, np.frombuffer(b, dtype="<f8")) for tid, b in rows]
        lengths = {len(s) for _, s in series}
        if len(lengths) != 1:
            raise ValueError(f"{experiment}: trials stored returns of different lengths {sorted(lengths)}")
        return [tid for tid, _ in series], np.stack([s for _, s in series], axis=1).copy()
