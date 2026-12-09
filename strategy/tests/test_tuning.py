"""M5 end to end: `tune` on validation days, `validate` on test days, freeze and archive.

On synthetic days whose market rewards passive quoting (low volatility, uninformed
flow, a maker rebate) the pipeline must find feasible candidates, pass both gates
and archive the frozen file with its report; the report must regenerate byte for
byte from the registry. On a market where quoting loses, or with a rule broken,
nothing may be frozen. Periods may not overlap.
"""

import hashlib
import json

import pytest

from ares.__main__ import main
from ares.core.config import load_config
from ares.core.params import live_refusal, load_params
from ares.core.paths import PARAMS_DIR
from ares.data.synthetic import save_synthetic_day, synthetic_day
from ares.models import regime as R
from ares.tuning import TuneSettings, ValidateSettings, run_tune, run_validate
from ares.validation.registry import TrialRegistry
from ares.validation.report import render_html

HMM = R.JumpHMMParams([0, 0, 0], [0.05, 0.15, 0.6], [0.01, 0.05, 0.3], [0, 0, -0.5], [0.1, 0.3, 1.0],
                      [[0.9995, 0.0004, 0.0001], [0.002, 0.997, 0.001], [0.004, 0.006, 0.99]], [0.6, 0.3, 0.1])  # fmt: skip
DAYS = [f"2026-11-{d:02d}" for d in range(3, 9)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    out = tmp_path_factory.mktemp("m5")
    for i, d in enumerate(DAYS):
        arr, _ = synthetic_day(d, HMM, [0.5, 0.4, 0.3], [2.0, 1.5, 1.0], hours=0.5, levels=3, seed=100 + i)
        save_synthetic_day(out / "clean" / f"{d}.npz", arr)
    p = load_params(PARAMS_DIR / "example.json")
    p["hmm"].update(mu=HMM.mu.tolist(), sigma=HMM.sigma.tolist(), lam=HMM.lam.tolist(), muJ=HMM.mu_j.tolist(),
                    sigJ=HMM.sigma_j.tolist(), A=HMM.A.tolist())  # fmt: skip
    p["fills"] = {"k": [0.5, 0.4, 0.3], "A": [2.0, 1.5, 1.0]}
    p["fitted_on"] = {"from": "2026-11-01", "to": "2026-11-02"}
    p["validation"] = {"report": "pending", "dsr": 0.0, "pbo": 1.0}
    (out / "fitted.json").write_text(json.dumps(p), encoding="utf-8")
    vip = load_config()
    vip["exchange"].update(maker_fee_rate=-0.00005, min_notional_usdt=1.0)
    vip["risk"]["max_orders_per_min"] = 600
    (out / "vip.json").write_text(json.dumps(vip), encoding="utf-8")
    return out


def _tune_args(w, *extra):
    return ["tune", "--params", str(w / "fitted.json"), "--from", DAYS[0], "--to", DAYS[2], "--clean-dir",
            str(w / "clean"), "--params-dir", str(w / "params"), "--registry", str(w / "reg.sqlite"), *extra]  # fmt: skip


@pytest.mark.slow
def test_tune_validate_freeze_and_archive(world, library):
    assert main(_tune_args(world, "--trials", "16", "--config", str(world / "vip.json"))) == 0
    tuned = world / "params" / f"{DAYS[2]}_v1.json"
    doc = load_params(tuned)
    t = doc["fit"]["tuning"]
    assert t["n_trials"] == 16 and t["n_feasible"] >= 1
    reg = TrialRegistry(world / "reg.sqlite")
    trials = reg.records(t["experiment"])
    assert len(trials) == 16  # every trial logged
    best = reg.get(t["best_trial_id"])
    assert best["feasible"] and best["no_loss"] and min(best["daily_pnl"]) >= 0
    assert all(tr["score"] <= best["score"] for tr in trials if tr["feasible"])

    code = main(["validate", "--params", str(tuned), "--from", DAYS[3], "--to", DAYS[5], "--clean-dir",
                 str(world / "clean"), "--params-dir", str(world / "params"), "--report-dir", str(world / "reports"),
                 "--archive-dir", str(world / "archive"), "--config", str(world / "vip.json")])  # fmt: skip
    assert code == 0
    frozen = load_params(world / "params" / f"{DAYS[5]}_v1.json")
    assert frozen["fit"]["frozen"]["for"] == "testnet"
    assert frozen["validation"]["dsr"] > 0.95 and frozen["validation"]["pbo"] < 0.2
    assert live_refusal(frozen, load_config()) is None  # live-ready, unlike the fitted and tuned files
    eng = library.trading_engine(load_config())  # live config: require_validation on
    eng.load_params(frozen)

    arch = world / "archive" / frozen["version"]
    manifest = json.loads((arch / "manifest.json").read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((arch / name).read_bytes()).hexdigest() == digest
    assert json.loads((arch / "params.json").read_text()) == frozen
    run = json.loads((arch / "validation_run.json").read_text())
    assert run["passed"] and all(run["gate1"].values()) and all(run["gate2"].values())
    assert min(run["daily_pnl"]) >= 0  # no losing test day
    # The report regenerates byte for byte from the registry alone.
    out = world / "regen.html"
    assert main(["report", "--run", str(run["id"]), "--registry", str(world / "reg.sqlite"), "--out", str(out)]) == 0
    assert out.read_bytes() == (arch / "report.html").read_bytes()
    assert render_html(TrialRegistry(world / "reg.sqlite").get(run["id"])) == (arch / "report.html").read_text("utf-8")


@pytest.mark.slow
def test_quoting_that_never_trades_is_not_eligible(world, tmp_path):
    """At retail fees the fee floor forbids every quote: zero PnL is not a pass; nothing is written."""
    code = main(
        [
            "tune",
            "--params",
            str(world / "fitted.json"),
            "--from",
            DAYS[0],
            "--to",
            DAYS[1],
            "--clean-dir",
            str(world / "clean"),
            "--params-dir",
            str(tmp_path / "params"),
            "--registry",
            str(tmp_path / "r.sqlite"),
            "--trials",
            "3",
        ]  # fmt: skip
    )
    assert code == 3
    assert not (tmp_path / "params").exists() or not list((tmp_path / "params").glob("*.json"))
    recs = TrialRegistry(tmp_path / "r.sqlite").records()
    assert len(recs) == 3 and not any(r["feasible"] for r in recs) and all(r["fills"] == 0 for r in recs)


@pytest.mark.slow
def test_a_failed_gate_freezes_nothing(world, tmp_path):
    """Demanding an impossible Sharpe ratio: the report is written, no file is frozen, nothing archived."""
    out = run_tune(TuneSettings(world / "fitted.json", DAYS[0], DAYS[2], clean_dir=world / "clean",
                                params_dir=tmp_path / "params", registry=tmp_path / "r.sqlite", n_trials=6,
                                config=json.loads((world / "vip.json").read_text()), verbose=False))  # fmt: skip
    assert out.params_path is not None
    from ares.tuning import Gates

    v = run_validate(ValidateSettings(out.params_path, DAYS[3], DAYS[5], clean_dir=world / "clean",
                                      params_dir=tmp_path / "params", report_dir=tmp_path / "rep",
                                      archive_dir=tmp_path / "arch", gates=Gates(sharpe_min=1e12),
                                      config=json.loads((world / "vip.json").read_text()), verbose=False))  # fmt: skip
    assert not v.passed and v.frozen is None and v.archive is None
    assert v.report.exists() and "NOT PASSED" in v.report.read_text("utf-8")
    assert not (tmp_path / "arch").exists()
    assert sorted(p.name for p in (tmp_path / "params").glob("*.json")) == [out.params_path.name]


def test_periods_may_not_overlap(world, tmp_path):
    with pytest.raises(ValueError, match="look-ahead"):
        run_tune(TuneSettings(world / "fitted.json", "2026-11-02", DAYS[1], clean_dir=world / "clean",
                              params_dir=tmp_path, registry=tmp_path / "r.sqlite", n_trials=1, verbose=False))  # fmt: skip
    tuned = load_params(world / "fitted.json")
    tuned["fit"] = {"tuning": {"window": {"from": DAYS[0], "to": DAYS[2]}, "registry": str(tmp_path / "r.sqlite"),
                               "experiment": "x"}}  # fmt: skip
    (tmp_path / "tuned.json").write_text(json.dumps(tuned), encoding="utf-8")
    with pytest.raises(ValueError, match="look-ahead"):
        run_validate(ValidateSettings(tmp_path / "tuned.json", DAYS[2], DAYS[4], clean_dir=world / "clean",
                                      verbose=False))  # fmt: skip
    untuned = tmp_path / "untuned.json"
    untuned.write_text((world / "fitted.json").read_text(), encoding="utf-8")
    with pytest.raises(ValueError, match="tune it first"):
        run_validate(ValidateSettings(untuned, DAYS[3], DAYS[4], clean_dir=world / "clean", verbose=False))


def test_validation_must_use_the_tuning_settings(world, tmp_path):
    tuned = load_params(world / "fitted.json")
    tuned["fit"] = {"tuning": {"window": {"from": DAYS[0], "to": DAYS[2]}, "registry": str(tmp_path / "r.sqlite"),
                               "experiment": "x", "settings_sha256": "0" * 64}}  # fmt: skip
    (tmp_path / "tuned.json").write_text(json.dumps(tuned), encoding="utf-8")
    with pytest.raises(ValueError, match="same conditions"):
        run_validate(ValidateSettings(tmp_path / "tuned.json", DAYS[3], DAYS[4], clean_dir=world / "clean",
                                      verbose=False))  # fmt: skip
