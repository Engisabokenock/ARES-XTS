"""Fitted parameter files (contract 3, config/params/schema.json, schema 2).

Validation is the JSON Schema plus the rules it cannot express, applied in the
same way by the C++ engine (engine/include/ares/params.hpp):

  * every per-state array has the same length K (2 to 4) and hmm.A is K x K
  * each row of hmm.A, and hmm.pi0 when present, sums to 1 (within 1e-6)
  * hmm.sigma is sorted ascending: state 0 is the calmest, state K-1 the
    liquidation regime the pull threshold applies to

Both sides reject every fixture in docs/contracts/params_invalid/ and accept
every file in docs/contracts/params_valid/.

Released files are named <YYYY-MM-DD>_v<N>.json and never edited: writing a
file whose name exists takes the next free version instead.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from ares.core.paths import PARAMS_DIR

SCHEMA_VERSION = 2
ROW_SUM_TOL = 1e-6
MIN_STATES, MAX_STATES = 2, 4
STATE_KEYS = ("mu", "sigma", "lam", "muJ", "sigJ")
_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2})_v(\d+)\.json$")


class ParamsError(ValueError):
    """The parameter file is malformed or breaks its schema."""


def _validator() -> Draft202012Validator:
    schema = json.loads((PARAMS_DIR / "schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def n_states(doc: dict[str, Any]) -> int:
    """K, the number of regimes in a (valid) parameter file."""
    return len(doc["hmm"]["sigma"])


def validate_params(doc: Any) -> None:
    errors = sorted(_validator().iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = ".".join(str(p) for p in e.path) or "(root)"
        raise ParamsError(f"{where}: {e.message}")
    hmm = doc["hmm"]
    k = n_states(doc)
    arrays = {f"hmm.{key}": hmm[key] for key in STATE_KEYS}
    arrays.update({f"hmm.{key}": hmm[key] for key in ("pi0", "labels") if key in hmm})
    arrays.update({"fills.k": doc["fills"]["k"], "fills.A": doc["fills"]["A"]})
    for where, arr in arrays.items():
        if len(arr) != k:
            raise ParamsError(f"{where}: has {len(arr)} states, expected {k} (the length of hmm.sigma)")
    if len(hmm["A"]) != k or any(len(row) != k for row in hmm["A"]):
        raise ParamsError(f"hmm.A: must be a {k}x{k} array")
    for i, row in enumerate(hmm["A"]):
        if not math.isclose(math.fsum(row), 1.0, abs_tol=ROW_SUM_TOL):
            raise ParamsError(f"hmm.A[{i}]: row must sum to 1")
    if "pi0" in hmm and not math.isclose(math.fsum(hmm["pi0"]), 1.0, abs_tol=ROW_SUM_TOL):
        raise ParamsError("hmm.pi0: must sum to 1")
    sig = hmm["sigma"]
    if any(b < a for a, b in zip(sig, sig[1:], strict=False)):
        raise ParamsError("hmm.sigma: states must be sorted by volatility, calmest first")


def load_params(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        doc: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ParamsError(f"{p}: {exc}") from exc
    validate_params(doc)
    return doc


def dumps_params(doc: dict[str, Any]) -> str:
    """Canonical text of a parameter file: validated, sorted nowhere (field order is the contract's)."""
    validate_params(doc)
    return json.dumps(doc, indent=2, allow_nan=False) + "\n"


def next_version_path(day: str, directory: str | Path | None = None) -> Path:
    """config/params/<day>_v<N>.json with N one above the highest existing version for that day."""
    d = Path(directory) if directory is not None else PARAMS_DIR
    taken = [int(m.group(2)) for p in d.glob(f"{day}_v*.json") if (m := _NAME.match(p.name)) and m.group(1) == day]
    return d / f"{day}_v{max(taken, default=0) + 1}.json"


def write_params(doc: dict[str, Any], day: str, directory: str | Path | None = None) -> Path:
    """Validate and write a new released file; never overwrites one. Sets doc['version'] to match the name."""
    path = next_version_path(day, directory)
    doc = {**doc, "version": path.stem}
    text = dumps_params(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:  # "x": fails rather than overwrite
        f.write(text)
    return path


def live_refusal(params: dict[str, Any], config: dict[str, Any]) -> str | None:
    """Why the live loop refuses this parameter file, or None if it may be used."""
    live = config["live"]
    if not live["require_validation"]:
        return None
    v = params["validation"]
    if v["dsr"] < live["dsr_min"]:
        return f"validation.dsr {v['dsr']} below live.dsr_min {live['dsr_min']}"
    if v["pbo"] > live["pbo_max"]:
        return f"validation.pbo {v['pbo']} above live.pbo_max {live['pbo_max']}"
    return None
