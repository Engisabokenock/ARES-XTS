"""`python -m ares fit`: parameter file v1 from recorded days, readable by Python and C++.

End to end on synthetic days whose truth is known: the number of states, the
volatilities and the fill curves must come back, the crash test must flag the
forced liquidation cascade, and the file must load in both languages.
"""

import json

import numpy as np
import pytest

from ares import calibration as C
from ares.__main__ import main
from ares.core.config import load_config
from ares.core.params import load_params, n_states
from ares.data.observations import load_day_obs
from ares.data.synthetic import save_synthetic_day, synthetic_day
from ares.models import regime as R

HMM = R.JumpHMMParams(
    mu=[0.0, 0.0, 0.0],
    sigma=[1.0, 3.0, 10.0],
    lam=[0.02, 0.2, 2.0],
    mu_j=[0.0, 0.0, -5.0],
    sigma_j=[2.0, 5.0, 15.0],
    A=[[0.9995, 0.0004, 0.0001], [0.002, 0.997, 0.001], [0.004, 0.006, 0.99]],
    pi0=[0.6, 0.3, 0.1],
)
K_TRUE, A_TRUE = [2.0, 1.0, 0.4], [1.5, 1.0, 0.5]
DAYS = ["2026-11-09", "2026-11-10", "2026-11-11"]


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    clean = tmp_path_factory.mktemp("clean")
    for i, d in enumerate(DAYS):
        arrays, _ = synthetic_day(
            d, HMM, K_TRUE, A_TRUE, hours=1.5, levels=3, seed=20 + i, gaps=[(900, 930)], force=[(2400, 2700, 2)]
        )
        save_synthetic_day(clean / f"{d}.npz", arrays)
    return clean


@pytest.fixture(scope="module")
def fitted(recorded, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    code = main(
        [
            "fit", "--from", DAYS[0], "--to", DAYS[-1], "--clean-dir", str(recorded),
            "--params-dir", str(out / "params"), "--report-dir", str(out / "reports"), "--date", "2026-11-15",
            "--starts", "4", "--sample-hours", "2", "--states", "2", "3", "4",
        ]
    )  # fmt: skip
    return code, out


@pytest.mark.slow
def test_fit_writes_a_valid_file_that_recovers_the_truth(fitted):
    code, out = fitted
    assert code == 0  # historical validation passed
    path = out / "params" / "2026-11-15_v1.json"
    doc = load_params(path)
    assert doc["version"] == "2026-11-15_v1"
    assert n_states(doc) == 3 and doc["fit"]["selected_n_states"] == 3
    np.testing.assert_allclose(doc["hmm"]["sigma"], HMM.sigma, rtol=0.05)
    np.testing.assert_allclose(doc["fills"]["k"], K_TRUE, rtol=0.12)
    np.testing.assert_allclose(doc["fills"]["A"], A_TRUE, rtol=0.12)
    assert doc["fitted_on"] == {"from": DAYS[0], "to": DAYS[1]}  # the last day was held out
    assert doc["fit"]["holdout_days"] == [DAYS[2]]
    assert all(doc["fit"]["gates"].values())
    # Not yet backtest-validated: the live loop refuses it, offline tools use it.
    assert doc["validation"]["dsr"] == 0.0
    from ares.core.params import live_refusal

    assert live_refusal(doc, load_config()) is not None
    report = out / "reports" / "2026-11-15_v1.md"
    assert report.exists() and "PASSED" in report.read_text(encoding="utf-8")
    assert json.loads((out / "reports" / "2026-11-15_v1.json").read_text())["crash_test"]["n_detected"] >= 1


@pytest.mark.slow
def test_the_fitted_file_loads_in_the_cpp_engine(fitted, library):
    _, out = fitted
    doc = load_params(out / "params" / "2026-11-15_v1.json")
    cfg = load_config()
    cfg["live"]["require_validation"] = False
    eng = library.trading_engine(cfg)
    eng.load_params(doc)  # raises on any C++ validation error
    cfg["live"]["require_validation"] = True
    live = library.trading_engine(cfg)
    from ares.core.engine import ERR_VALIDATION, EngineError

    with pytest.raises(EngineError) as e:
        live.load_params(doc)
    assert e.value.status == ERR_VALIDATION  # dsr 0 until the backtest gates pass


@pytest.mark.slow
def test_a_second_fit_is_a_new_version(recorded, fitted):
    _, out = fitted
    code = main(
        [
            "fit", "--from", DAYS[0], "--to", DAYS[-1], "--clean-dir", str(recorded),
            "--params-dir", str(out / "params"), "--report-dir", str(out / "reports"), "--date", "2026-11-15",
            "--starts", "2", "--sample-hours", "1", "--states", "3",
        ]
    )  # fmt: skip
    assert code == 0
    assert (out / "params" / "2026-11-15_v2.json").exists()
    assert load_params(out / "params" / "2026-11-15_v1.json")["version"] == "2026-11-15_v1"  # untouched


def test_crash_test_flags_a_forced_cascade_and_counts_false_alarms(recorded):
    day = load_day_obs(recorded / f"{DAYS[0]}.npz")
    t0 = int(day.segments[0].t_ms[0])
    day.windows = [{"start_ms": t0 + 2_400_000, "end_ms": t0 + 2_700_000, "peak_ratio": 9.0, "net_move_bps": -50.0}]
    res = C.crash_test([day], HMM, threshold=0.6)
    assert res["n_windows"] == 1 and res["n_detected"] == 1
    w = res["windows"][0]
    assert w["share_above"] > 0.8 and w["peak_pi"] > 0.99
    assert -60.0 <= w["lead_s"] < 30.0
    assert 0.0 <= res["false_alarm_share"] < 0.2


def test_split_and_sample_blocks():
    seqs = [np.zeros(36_000), np.zeros(18_000)]
    blocks = C.sample_blocks(seqs, hours=1.0, block_minutes=30.0, dt_s=0.1)
    assert len(blocks) == 2 and all(len(b) == 18_000 for b in blocks)
    assert len(C.sample_blocks(seqs, hours=10.0, block_minutes=30.0, dt_s=0.1)) == 3


def test_missing_days_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="convert"):
        C.run_fit(C.FitSettings("2026-01-01", "2026-01-02", clean_dir=tmp_path, verbose=False))
