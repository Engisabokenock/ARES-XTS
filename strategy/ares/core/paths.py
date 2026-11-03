"""Repository locations shared by the Python package."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"
PARAMS_DIR = CONFIG_DIR / "params"
CONTRACTS_DIR = REPO_ROOT / "docs" / "contracts"
DATA_DIR = REPO_ROOT / "data"
