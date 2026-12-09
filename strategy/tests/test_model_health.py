"""Model health (adaptive/model_health.py): the ladder's rules, the reference, and the
monitors staying quiet on data from the model while alarming on data that is not."""

import numpy as np
import pytest
from test_mm_backtest import tight_params

from ares.adaptive import model_health as H
from ares.live.regime_stream import hmm_from_params
from ares.models import regime as R

SMALL = H.HealthConfig(
    pit_window=500,
    pit_every=100,
    w1_window=500,
    w1_every=100,
    w1_persist=2,
    w1_quantile=0.999,
    threshold_draws=200,
    reference_steps=60_000,
)
DAY = H.DAY_MS


def test_ladder_rules():
    lad = H.HealthLadder()
    assert lad.update(0, {"market_w1": True}) == H.AMBER and lad.refit_queued
    assert lad.update(1, {"market_w1": False}) == H.GREEN
    assert lad.update(2, {"hmm_cusum": True}) == H.RED  # any HMM alarm is red on its own
    assert lad.update(3, {"hmm_cusum": False}) == H.GREEN
    # Two alarms make red, and it is the day's second red: stop.
    assert lad.update(4, {"market_w1": True, "fill_brier": True}) == H.STOP
    assert lad.reds_today(4) == 2 and lad.stopped
    assert lad.update(5, {"market_w1": False, "fill_brier": False}) == H.STOP  # latched
    lad.resume(6)
    assert lad.level == H.GREEN and not lad.stopped and lad.reds_today(6) == 0
    # Reds on different UTC days do not add up.
    lad2 = H.HealthLadder()
    lad2.update(DAY - 10, {"hmm_pit": True})
    lad2.update(DAY - 5, {"hmm_pit": False})
    assert lad2.update(DAY + 5, {"hmm_pit": True}) == H.RED and not lad2.stopped
    # History stays bounded however long it runs.
    lad3 = H.HealthLadder()
    for i in range(5000):
        lad3.update(i * 10 * DAY, {"market_w1": i % 2 == 0})
    assert len(lad3.transitions) <= 1000 and len(lad3.reds_by_day) <= 2


def test_reference_from_series_recovers_expected_loss(library):
    p = hmm_from_params(tight_params())
    x, _ = R.simulate(p.copy(pi0=p.stationary()), 40_000, np.random.default_rng(3))
    ref = H.health_reference([x[:20_000], x[20_000:]], p, library, SMALL)
    assert set(ref) >= {"logloss_by_state", "logloss_sd", "returns_q", "pit_q", "w1_threshold", "pit_threshold"}
    lbar = np.array(ref["logloss_by_state"])
    # Calmer states expect a smaller log-loss (sigma 1, 3, 10 bps).
    assert lbar[0] < lbar[1] < lbar[2]
    assert ref["window"] == SMALL.w1_window and ref["n"] == 40_000
    pit_q = np.array(ref["pit_q"])
    assert np.allclose(pit_q, np.linspace(0.0025, 0.9975, 200), atol=0.03)  # PIT uniform on model data


def test_monitors_quiet_on_model_data_and_alarm_off_model(library):
    p = hmm_from_params(tight_params())
    stat = p.stationary()
    ref = H.simulated_reference(p, library, SMALL)
    assert H.simulated_reference(p, library, SMALL) == ref  # cached, deterministic

    def run(x):
        mh = H.MarketHealth(p, library, SMALL, ref)
        assert mh.reference_source == "parameter file"
        f = H.make_filter(p, library)
        f.set_reference(mh.expected_loss)
        f.reset(stat)
        _, st = f.run(H.price_path(x))
        alarms = {"hmm_cusum": 0, "hmm_pit": 0, "market_w1": 0}
        for row in st:
            for k, v in mh.on_step(*map(float, row)).items():
                alarms[k] += v
        return alarms, mh.summary()

    x, _ = R.simulate(p.copy(pi0=stat), 20_000, np.random.default_rng(11))
    quiet, summ = run(x)
    assert quiet == {"hmm_cusum": 0, "hmm_pit": 0, "market_w1": 0}, (quiet, summ)
    wild = np.random.default_rng(12).standard_t(2, 20_000) * 8.0  # heavy tails, far more volatile
    loud, _ = run(wild)
    assert loud["hmm_cusum"] > 0 and loud["market_w1"] > 0


def test_unusable_reference_falls_back_to_simulation(library):
    p = hmm_from_params(tight_params())
    mh = H.MarketHealth(p, library, SMALL, {"logloss_by_state": [1.0], "window": 1})
    assert mh.reference_source == "simulated from the HMM"
    with pytest.raises(ValueError):
        bad = dict(H.simulated_reference(p, library, SMALL))
        bad["pit_q"] = [0.5]
        H.MarketHealth(p, library, SMALL, bad)


def test_config_from_base_json():
    cfg = H.HealthConfig.from_config({"health": {"pit_window": 1234, "unknown": 1}})
    assert cfg.pit_window == 1234 and cfg.w1_window == H.HealthConfig().w1_window
