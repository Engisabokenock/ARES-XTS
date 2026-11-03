"""Operational configuration (config/base.json): numbers that matter but are not fitted.

Fees, exchange filters, thresholds and intervals live here, never as literals
in code. The file is validated against config/schema.json before use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from ares.core.paths import CONFIG_DIR


class ConfigError(ValueError):
    """The configuration file is missing, malformed or breaks its schema."""


def _validator() -> Draft202012Validator:
    schema = json.loads((CONFIG_DIR / "schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate_config(doc: dict[str, Any]) -> None:
    errors = sorted(_validator().iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = ".".join(str(p) for p in e.path) or "(root)"
        raise ConfigError(f"{where}: {e.message}")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else CONFIG_DIR / "base.json"
    try:
        doc: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{p}: {exc}") from exc
    validate_config(doc)
    return doc
