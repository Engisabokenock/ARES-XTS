"""Contract 3: parameter files and the operational config. Same fixtures as engine/tests/test_config.cpp."""

import copy
import json

import pytest

from ares.core.config import ConfigError, load_config, validate_config
from ares.core.params import ParamsError, live_refusal, load_params, validate_params
from ares.core.paths import CONTRACTS_DIR, PARAMS_DIR

INVALID = sorted((CONTRACTS_DIR / "params_invalid").glob("*.json"))


def test_example_params_are_valid_and_live_ready():
    p = load_params(PARAMS_DIR / "example.json")
    assert p["symbol"] == "BTCUSDT" and len(p["hmm"]["A"]) == 3
    assert live_refusal(p, load_config()) is None


def test_fixture_set_is_complete():
    assert len(INVALID) >= 15


@pytest.mark.parametrize("path", INVALID, ids=lambda p: p.stem)
def test_every_invalid_fixture_is_rejected(path):
    with pytest.raises(ParamsError):
        load_params(path)


@pytest.mark.parametrize("name", ["dsr_low", "pbo_high"])
def test_failing_validation_parses_but_is_refused_live(name):
    p = load_params(CONTRACTS_DIR / "params_live_refused" / f"{name}.json")
    reason = live_refusal(p, load_config())
    assert reason is not None and name.split("_")[0] in reason


def test_live_gate_can_be_disabled_offline():
    cfg = load_config()
    cfg["live"]["require_validation"] = False
    p = load_params(CONTRACTS_DIR / "params_live_refused" / "dsr_low.json")
    assert live_refusal(p, cfg) is None


def test_row_sum_rule_is_enforced_beyond_the_schema():
    p = json.loads((PARAMS_DIR / "example.json").read_text())
    p["hmm"]["A"][0] = [0.5, 0.3, 0.3]  # each entry a valid probability, row sums to 1.1
    with pytest.raises(ParamsError, match="sum to 1"):
        validate_params(p)


def test_base_config_is_valid_and_rejects_unsafe_values():
    cfg = load_config()
    assert cfg["dashboard"]["host"] == "127.0.0.1"
    bad = copy.deepcopy(cfg)
    bad["dashboard"]["host"] = "0.0.0.0"  # the dashboard must never bind publicly
    with pytest.raises(ConfigError):
        validate_config(bad)
    bad = copy.deepcopy(cfg)
    del bad["exchange"]["maker_fee_rate"]
    with pytest.raises(ConfigError):
        validate_config(bad)
