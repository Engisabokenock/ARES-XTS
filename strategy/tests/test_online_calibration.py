"""Online calibration (adaptive/online_calibration.py): the fill check alarms only when the
fill model is wrong, k and A are recovered from exposure, sigma per regime, and a proposal is
written but can never go live."""

import math

import numpy as np
import pytest

from ares.adaptive import online_calibration as OC
from ares.core.config import load_config
from ares.core.params import live_refusal, load_params, validate_params
from ares.core.paths import PARAMS_DIR


def simulate_quotes(cal, k_true, A_true, n, seed, pi=(1.0, 0.0, 0.0), dt=0.1, tick=0.01):
    rng = np.random.default_rng(seed)
    alarms = 0
    for _ in range(n):
        delta = rng.integers(0, 40) * tick
        lam = sum(w * a * math.exp(-k * delta) for w, a, k in zip(pi, A_true, k_true, strict=True))
        filled = rng.random() < 1.0 - math.exp(-lam * dt)
        alarms += cal.observe(delta, pi, dt, filled)
    return alarms


def test_fill_probability():
    assert OC.fill_probability(0.0, [1, 0], [10, 1], [2, 1], 0.5) == pytest.approx(1 - math.exp(-1.0))
    assert OC.fill_probability(-1.0, [1, 0], [10, 1], [2, 1], 0.5) == OC.fill_probability(
        0.0, [1, 0], [10, 1], [2, 1], 0.5
    )
    assert OC.fill_probability(1.0, [0.5, 0.5], [0, 0], [1, 3], 1.0) == pytest.approx(1 - math.exp(-2.0))


def test_calibrated_model_stays_quiet_and_recovers_k_and_A():
    k, A = [20.0, 10.0, 5.0], [3.0, 2.0, 1.0]
    cal = OC.FillCalibration(k, A, 0.01)
    assert simulate_quotes(cal, k, A, 60_000, 1) == 0 and not cal.alarm
    est = cal.estimate_k_A(min_exposure_s=5.0)
    assert est[0] is not None
    assert est[0][0] == pytest.approx(20.0, rel=0.15) and est[0][1] == pytest.approx(3.0, rel=0.15)
    assert est[1] is None and est[2] is None  # no exposure in regimes the market never visited


def test_wrong_fill_model_alarms_after_min_obs():
    cal = OC.FillCalibration([20.0, 10.0, 5.0], [3.0, 2.0, 1.0], 0.01, min_obs=2000)
    n_alarm = simulate_quotes(cal, [5.0, 5.0, 5.0], [8.0, 8.0, 8.0], 20_000, 2)  # fills far more often
    assert n_alarm > 0 and cal.alarm and cal.n >= 2000
    early = OC.FillCalibration([20.0, 10.0, 5.0], [3.0, 2.0, 1.0], 0.01, min_obs=10**9)
    assert simulate_quotes(early, [5.0, 5.0, 5.0], [8.0, 8.0, 8.0], 5000, 3) == 0  # never before min_obs


def test_sigma_estimator():
    est = OC.SigmaEstimator(2, 0.1)
    rng = np.random.default_rng(4)
    for x in rng.normal(0, 2.0, 20_000):
        est.observe(x, [1.0, 0.0])
    s = est.sigma()
    assert s[0] == pytest.approx(2.0 / math.sqrt(0.1), rel=0.03) and s[1] is None


def test_proposal_is_written_but_refused_live(tmp_path):
    cur = load_params(PARAMS_DIR / "example.json")
    cfg = load_config()
    sig = [1.5, None, 25.0]
    path = OC.propose(cur, sig, [(2.0, 3.0), None, (-1.0, 2.0)], "health amber", tmp_path)
    doc = OC.load_proposal(path)
    validate_params(doc)
    assert doc["version"].startswith(cur["version"] + "-proposal-")
    assert doc["hmm"]["sigma"][0] == 1.5 and doc["hmm"]["sigma"][1] == cur["hmm"]["sigma"][1]
    assert doc["fills"]["k"][0] == 2.0 and doc["fills"]["A"][0] == 3.0
    assert doc["fills"]["k"][2] == cur["fills"]["k"][2]  # a negative k estimate is ignored
    assert live_refusal(doc, cfg) is not None  # unvalidated: the live loop refuses it
    assert doc["fit"]["proposed_by"]["base"] == cur["version"]
    # sigma estimates that would break the calm-to-violent order keep the old sigma.
    p2 = OC.propose(cur, [100.0, None, None], [None] * 3, "x", tmp_path)
    assert p2 != path and OC.load_proposal(p2)["hmm"]["sigma"] == cur["hmm"]["sigma"]
