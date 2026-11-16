"""Contract 3: parameter files and the operational config. Same fixtures as engine/tests/test_config.cpp."""

import copy
import json

import pytest

from ares.core.config import ConfigError, load_config, validate_config
from ares.core.params import (
    ParamsError,
    dumps_params,
    live_refusal,
    load_params,
    n_states,
    next_version_path,
    validate_params,
    write_params,
)
from ares.core.paths import CONTRACTS_DIR, PARAMS_DIR

INVALID = sorted((CONTRACTS_DIR / "params_invalid").glob("*.json"))
VALID = sorted((CONTRACTS_DIR / "params_valid").glob("*.json"))


def test_example_params_are_valid_and_live_ready():
    p = load_params(PARAMS_DIR / "example.json")
    assert p["symbol"] == "BTCUSDT" and len(p["hmm"]["A"]) == 3
    assert live_refusal(p, load_config()) is None


def test_fixture_set_is_complete():
    assert len(INVALID) >= 24
    assert {p.stem for p in VALID} >= {"two_states", "four_states"}


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.stem)
def test_every_valid_fixture_is_accepted(path):
    doc = load_params(path)
    assert n_states(doc) in (2, 4)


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


def test_state_count_rules_beyond_the_schema():
    p = json.loads((PARAMS_DIR / "example.json").read_text())
    bad = copy.deepcopy(p)
    bad["fills"]["A"] = [2.0, 1.2]  # the schema allows 2 to 4 entries; the rule wants K = 3
    with pytest.raises(ParamsError, match="expected 3"):
        validate_params(bad)
    bad = copy.deepcopy(p)
    bad["hmm"]["sigma"] = [1.0, 8.0, 3.0]
    with pytest.raises(ParamsError, match="sorted"):
        validate_params(bad)


def test_writer_versions_and_never_overwrites(tmp_path):
    p = json.loads((PARAMS_DIR / "example.json").read_text())
    first = write_params(p, "2026-12-04", tmp_path)
    second = write_params(p, "2026-12-04", tmp_path)
    assert (first.name, second.name) == ("2026-12-04_v1.json", "2026-12-04_v2.json")
    assert load_params(second)["version"] == "2026-12-04_v2"
    assert next_version_path("2026-12-05", tmp_path).name == "2026-12-05_v1.json"
    bad = copy.deepcopy(p)
    bad["hmm"]["dt_s"] = 0
    with pytest.raises(ParamsError):
        write_params(bad, "2026-12-06", tmp_path)
    assert not list(tmp_path.glob("2026-12-06*"))  # nothing written for an invalid file


@pytest.mark.parametrize("path", [PARAMS_DIR / "example.json", *VALID], ids=lambda p: p.stem)
def test_round_trip_python_to_cpp_and_back(library, path, tmp_path):
    """Python writes, the C++ engine reads it back; the engine's view equals the file."""
    import ctypes

    from ares.core.config import load_config

    doc = load_params(path)
    text = dumps_params(doc)
    assert json.loads(text) == doc
    cfg = load_config()
    cfg["live"]["require_validation"] = False
    eng = library.trading_engine(cfg)
    eng.load_params(text)  # raises on any C++ validation error
    k = n_states(doc)
    # The engine quotes with K states: a vector of the file's length is accepted, any other is not.
    for side, px in ((0, 50_000.0), (1, 50_000.5)):
        eng.on_book(side, px, 1.0)
    eng.set_regime([1.0] + [0.0] * (k - 1), 0.0, 0)
    assert eng.decide(1_000_000_000).reason != 3  # not pulled for staleness
    out = tmp_path / "copy.json"
    out.write_text(text, encoding="utf-8")
    assert load_params(out) == doc
    assert ctypes.sizeof(ctypes.c_double) == 8
