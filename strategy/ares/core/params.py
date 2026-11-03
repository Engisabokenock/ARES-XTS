"""Fitted parameter files (contract 3, config/params/schema.json).

Validation is the JSON Schema plus one rule the schema cannot express: each
row of hmm.A sums to 1. The C++ engine applies the same rules
(engine/include/ares/config.hpp); both reject every fixture in
docs/contracts/params_invalid/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from ares.core.paths import PARAMS_DIR

ROW_SUM_TOL = 1e-6


class ParamsError(ValueError):
    """The parameter file is malformed or breaks its schema."""


def _validator() -> Draft202012Validator:
    schema = json.loads((PARAMS_DIR / "schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate_params(doc: Any) -> None:
    errors = sorted(_validator().iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = ".".join(str(p) for p in e.path) or "(root)"
        raise ParamsError(f"{where}: {e.message}")
    for i, row in enumerate(doc["hmm"]["A"]):
        if not math.isclose(math.fsum(row), 1.0, abs_tol=ROW_SUM_TOL):
            raise ParamsError(f"hmm.A[{i}]: row must sum to 1")


def load_params(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    try:
        doc: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ParamsError(f"{p}: {exc}") from exc
    validate_params(doc)
    return doc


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
