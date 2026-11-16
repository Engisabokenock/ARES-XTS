"""Contract 1: the C interface. ABI version, struct layouts, status codes and the engine behind it."""

import ctypes
import json

import numpy as np
import pytest

from ares.core import engine as E
from ares.core.config import load_config
from ares.core.params import load_params
from ares.core.paths import CONFIG_DIR, CONTRACTS_DIR, PARAMS_DIR

SEC = 1_000_000_000


@pytest.fixture()
def config():
    return load_config()


@pytest.fixture()
def params():
    return load_params(PARAMS_DIR / "example.json")


def book(eng, bid=50_000.0, ask=50_000.5):
    for side, px in ((0, bid), (0, bid - 1.0), (1, ask), (1, ask + 1.0)):
        eng.on_book(side, px, 1.0)


def test_abi_version_matches(library):
    assert int(library.lib.ares_abi_version()) == E.ABI_VERSION


def test_every_struct_layout_matches_the_c_side(library):
    for which, cls in E.STRUCTS.items():
        reported = library.layout(which)
        assert reported[0] == ctypes.sizeof(cls), cls.__name__
        assert reported[1:] == [getattr(cls, f[0]).offset for f in cls._fields_], cls.__name__
    library.check_layout()  # raises on any mismatch


def test_python_refuses_an_abi_mismatch(library, monkeypatch):
    monkeypatch.setattr(E, "ABI_VERSION", E.ABI_VERSION + 1)
    with pytest.raises(RuntimeError, match="ABI"):
        E.Library(library.path)


def test_invalid_config_is_refused_with_a_message(library, config):
    bad = dict(config)
    bad.pop("exchange")
    with pytest.raises(E.EngineError, match="exchange"):
        library.trading_engine(bad)


def test_params_status_codes(library, config, params):
    eng = library.trading_engine(config)
    eng.load_params(params)
    with pytest.raises(E.EngineError) as e:
        eng.load_params("{not json")
    assert e.value.status == E.ERR_JSON
    with pytest.raises(E.EngineError) as e:
        eng.load_params(json.loads((CONTRACTS_DIR / "params_live_refused" / "dsr_low.json").read_text()))
    assert e.value.status == E.ERR_VALIDATION
    with pytest.raises(E.EngineError) as e:
        eng.load_params({**params, "symbol": "ETHUSDT"})
    assert e.value.status == E.ERR_SYMBOL


def test_engine_decides_through_ctypes(library, config, params):
    eng = library.trading_engine(config)
    book(eng)
    eng.set_regime([1.0, 0.0, 0.0], 0.0, 0)
    assert eng.decide(1 * SEC).reason == E.REASON_NO_PARAMS
    eng.load_params(params)
    book(eng)
    eng.set_regime([1.0, 0.0, 0.0], 0.0, 0)
    d = eng.decide(2 * SEC)
    assert d.reason == E.REASON_QUOTE and d.cancel_all == 0
    assert 0 < d.bid_px_usdt < 50_000.5 and d.ask_px_usdt > 50_000.0
    assert d.bid_qty_btc == pytest.approx(config["quoting"]["quote_size_btc"])
    eng.set_regime([0.1, 0.1, 0.8], 0.8, 0)
    assert eng.decide(3 * SEC).reason == E.REASON_PULLED


def test_fills_portfolio_and_kill_switch(library, config, params):
    eng = library.trading_engine(config)
    eng.load_params(params)
    eng.on_fill(0.002, 50_000.0, 0.075)
    p = eng.portfolio()
    assert p.inventory_btc == pytest.approx(0.002)
    assert p.cash_usdt == pytest.approx(config["account"]["start_cash_usdt"] - 100.0 - 0.075)
    eng.kill(1)
    assert eng.portfolio().risk_state == 2
    book(eng)
    eng.set_regime([1.0, 0.0, 0.0], 0.0, 0)
    assert eng.decide(1 * SEC).reason == E.REASON_KILLED
    eng.resume()
    assert eng.decide(2 * SEC).reason == E.REASON_QUOTE


def _sim():
    return json.loads((CONFIG_DIR / "sim.json").read_text())


def test_sim_run_on_an_empty_day(library, config, params):
    empty = E.EventArrays(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    run = E.sim_run(library, empty, config, params, _sim())
    assert run.result["status"] == E.OK and run.result["n_fills"] == 0
    assert len(run.fills) == 0 and run.fills.dtype == E.FILL_DTYPE


def test_sim_run_status_codes(library, config, params):
    empty = E.EventArrays(np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0))
    with pytest.raises(E.EngineError) as e:
        E.sim_run(library, empty, config, params, {**_sim(), "typo_ms": 1})
    assert e.value.status == E.ERR_SCHEMA
    backwards = E.EventArrays([2, 1], [E.EV_TRADE] * 2, [1, 1], [100.0, 100.0], [1.0, 1.0])
    with pytest.raises(E.EngineError) as e:
        E.sim_run(library, backwards, config, params, _sim())
    assert e.value.status == E.ERR_VALIDATION
    with pytest.raises(E.EngineError) as e:  # the example file passes validation, an unvalidated one does not
        E.sim_run(library, empty, config, {**params, "validation": {**params["validation"], "dsr": 0.0}}, _sim())
    assert e.value.status == E.ERR_VALIDATION


def test_regime_vector_length_must_match_the_parameter_file(library, config):
    two = load_params(CONTRACTS_DIR / "params_valid" / "two_states.json")
    eng = library.trading_engine({**config, "live": {**config["live"], "require_validation": False}})
    eng.load_params(two)
    book(eng)
    eng.set_regime([0.6, 0.3, 0.1], 0.5, 0)  # three states for a two-state model: ignored
    assert eng.decide(1 * SEC).reason == E.REASON_PULLED  # no valid regime yet: stale
    book(eng)
    eng.set_regime([0.9, 0.1], 0.47, 0)
    assert eng.decide(2 * SEC).reason in (E.REASON_QUOTE, E.REASON_NO_QUOTE)
    book(eng)
    eng.set_regime([0.3, 0.7], 0.88, 0)  # the last state is liquidation
    assert eng.decide(3 * SEC).reason == E.REASON_PULLED


def test_on_depth_feeds_one_event_per_call(library, config, params):
    eng = library.trading_engine(config)
    eng.load_params(params)
    eng.on_depth(0, [[50_000.0, 1.0], [49_999.0, 2.0]], [[50_000.5, 1.0], [50_001.0, 2.0]], replace=True)
    eng.on_depth(SEC // 10, [[50_000.0, 2.0]], [])
    eng.on_depth(SEC // 5, [], np.empty((0, 2)))
    eng.set_regime([1.0, 0.0, 0.0], 0.0, 0)
    d = eng.decide(SEC)
    assert d.reason == E.REASON_QUOTE
    assert int(library.lib.ares_on_depth(None, 0, 0, None, None, 0, None, None, 0)) == E.ERR_NULL
