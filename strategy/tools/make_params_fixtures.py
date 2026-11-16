"""Regenerate the parameter-file contract fixtures from config/params/example.json.

    python tools/make_params_fixtures.py          (run from strategy/)

docs/contracts/params_invalid/      each file breaks exactly one rule; Python and C++ must reject all
docs/contracts/params_live_refused/ valid, but the live loop refuses them (validation block)
docs/contracts/params_valid/        valid files with 2 and 4 states, accepted by both sides

The fixtures are committed; this script only keeps them consistent with the example
when the schema changes. `not_json.json` is written verbatim.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "config" / "params" / "example.json"
OUT = ROOT / "docs" / "contracts"

Doc = dict[str, Any]


def _resize(doc: Doc, k: int) -> Doc:
    """The example with k states: A gets 0.99 on the diagonal, the rest spread evenly."""
    d = copy.deepcopy(doc)
    h = d["hmm"]
    off = round(0.01 / (k - 1), 12)
    h["A"] = [[0.99 if i == j else off for j in range(k)] for i in range(k)]
    h["A"] = [[*row[:-1], round(1.0 - sum(row[:-1]), 12)] for row in h["A"]]
    h["mu"] = [0.0] * k
    h["sigma"] = [1.0 * 3**i for i in range(k)]
    h["lam"] = [0.01 * 10**i for i in range(k)]
    h["muJ"] = [0.0] * (k - 1) + [-15.0]
    h["sigJ"] = [2.0 + 3 * i for i in range(k)]
    h["pi0"] = [1.0 / k] * (k - 1) + [round(1.0 - (k - 1) / k, 12)]
    h["labels"] = [f"state{i}" for i in range(k)]
    d["fills"] = {"k": [1.5 / (i + 1) for i in range(k)], "A": [2.0 / (i + 1) for i in range(k)]}
    return d


def _set(path: str, value: Any) -> Callable[[Doc], None]:
    keys = path.split(".")

    def f(d: Doc) -> None:
        node = d
        for key in keys[:-1]:
            node = node[int(key)] if isinstance(node, list) else node[key]
        last = keys[-1]
        if isinstance(node, list):
            node[int(last)] = value
        else:
            node[last] = value

    return f


def _del(path: str) -> Callable[[Doc], None]:
    keys = path.split(".")

    def f(d: Doc) -> None:
        node = d
        for key in keys[:-1]:
            node = node[key]
        del node[keys[-1]]

    return f


INVALID: dict[str, Callable[[Doc], None]] = {
    "empty_version": _set("version", ""),
    "fills_k_zero": _set("fills.k.1", 0),
    "fills_k_wrong_length": _set("fills.k", [1.5, 0.8]),
    "fitted_on_bad_date": _set("fitted_on.from", "2026-11-9"),
    "hawkes_negative_alpha": _set(
        "hawkes",
        {"mu": [0.1] * 4, "beta": [1.0] * 4, "alpha": [[0.1] * 4, [0.1] * 4, [0.1, 0.1, -0.1, 0.1], [0.1] * 4]},
    ),
    "hmm_A_negative": _set("hmm.A.0", [0.997, -0.002, 0.005]),
    "hmm_A_row_sum": _set("hmm.A.1", [0.5, 0.3, 0.3]),
    "hmm_A_wrong_shape": _set("hmm.A", [[0.995, 0.004, 0.001], [0.01, 0.985, 0.005]]),
    "hmm_dt_zero": _set("hmm.dt_s", 0),
    "hmm_labels_wrong_length": _set("hmm.labels", ["calm", "wild"]),
    "hmm_pi0_row_sum": _set("hmm.pi0", [0.6, 0.3, 0.2]),
    "hmm_sigma_negative": _set("hmm.sigma.0", -1.0),
    "hmm_sigma_two_states": _set("hmm.sigma", [1.0, 3.0]),
    "hmm_sigma_unsorted": _set("hmm.sigma", [3.0, 1.0, 8.0]),
    "missing_validation": _del("validation"),
    "quoting_gamma_zero": _set("quoting.gamma", 0),
    "quoting_pull_above_one": _set("quoting.pull_liquidation", 1.2),
    "quoting_tau_string": _set("quoting.tau_s", "60"),
    "risk_drawdown_one": _set("risk.max_drawdown", 1.0),
    "risk_missing_q_max": _del("risk.q_max"),
    "schema_version_1": _set("schema", 1),
    "validation_dsr_above_one": _set("validation.dsr", 1.5),
}

LIVE_REFUSED: dict[str, Callable[[Doc], None]] = {
    "dsr_low": _set("validation.dsr", 0.5),
    "pbo_high": _set("validation.pbo", 0.5),
}


def _write(path: Path, doc: Doc) -> None:
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    example: Doc = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    inv = OUT / "params_invalid"
    keep = inv / "not_json.json"
    saved = keep.read_bytes() if keep.exists() else b'{"schema": 2, "version": "x",\n'
    shutil.rmtree(inv, ignore_errors=True)
    inv.mkdir(parents=True)
    keep.write_bytes(saved)
    for name, mutate in INVALID.items():
        d = copy.deepcopy(example)
        mutate(d)
        _write(inv / f"{name}.json", d)
    # Structural fixtures that need whole-document rewrites.
    five = _resize(example, 4)
    for key in ("mu", "lam", "muJ"):
        five["hmm"][key].append(0.0)
    five["hmm"]["sigma"].append(200.0)
    five["hmm"]["sigJ"].append(40.0)
    five["hmm"]["A"] = [[*row, 0.0] for row in five["hmm"]["A"]] + [[0.0, 0.0, 0.0, 0.0, 1.0]]
    five["hmm"]["pi0"] = [0.2] * 5
    five["hmm"]["labels"].append("state4")
    five["fills"] = {"k": [1.0] * 5, "A": [1.0] * 5}
    _write(inv / "hmm_five_states.json", five)
    one = copy.deepcopy(example)
    h = one["hmm"]
    h.update(A=[[1.0]], mu=[0.0], sigma=[1.0], lam=[0.01], muJ=[0.0], sigJ=[2.0], pi0=[1.0], labels=["only"])
    one["fills"] = {"k": [1.5], "A": [2.0]}
    _write(inv / "hmm_one_state.json", one)

    refused = OUT / "params_live_refused"
    refused.mkdir(exist_ok=True)
    for name, mutate in LIVE_REFUSED.items():
        d = copy.deepcopy(example)
        mutate(d)
        _write(refused / f"{name}.json", d)

    valid = OUT / "params_valid"
    valid.mkdir(exist_ok=True)
    _write(valid / "two_states.json", _resize(example, 2))
    _write(valid / "four_states.json", _resize(example, 4))
    print(f"wrote {len(INVALID) + 2} invalid, {len(LIVE_REFUSED)} live-refused and 2 valid fixtures")


if __name__ == "__main__":
    main()
