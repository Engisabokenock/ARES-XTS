"""Verification step 4: the C++ engine and the Python reference agree to 1e-9."""

import numpy as np
import pytest

from ares.control import avellaneda as AS
from ares.core.engine import EngineError
from ares.models import regime as R


def _random_case(rng):
    k_states = int(rng.choice([2, 3, 4]))  # parameter files carry 2 to 4 regimes
    pi = rng.dirichlet([1.0] * (k_states - 1) + [0.6])
    reg = AS.RegimeInputs(
        pi=pi.tolist(),
        sigma_bps=sorted(rng.uniform(0.2, 25.0, k_states).tolist()),
        k=rng.uniform(0.05, 5.0, k_states).tolist(),
        alpha=float(rng.uniform(-1.5, 1.5)),
    )
    s = float(rng.uniform(1_000.0, 120_000.0))
    m = AS.MarketInputs(
        s=s,
        q=float(rng.uniform(-0.012, 0.012)),
        sigma_live=float(rng.uniform(0.0, 0.002) * s),
        best_bid=s - float(rng.uniform(0.0, 2.0)) if rng.random() < 0.7 else 0.0,
        best_ask=s + float(rng.uniform(0.0, 2.0)) if rng.random() < 0.7 else 0.0,
    )
    cfg = AS.QuoteConfig(
        gamma=float(rng.uniform(0.001, 0.5)),
        tau_s=float(rng.uniform(5.0, 300.0)),
        tick=0.01,
        lot=0.00001,
        base_size=float(rng.uniform(0.0001, 0.005)),
        q_max=0.01,
        maker_fee=float(rng.choice([0.0, 0.0001, 0.001])),
        pull_threshold=0.6,
        c_entropy_spread=float(rng.uniform(0, 1)),
        c_entropy_size=float(rng.uniform(0, 1)),
        c_alpha=float(rng.uniform(0, 0.3)),
        spread_multiplier=float(rng.choice([1.0, 1.5])),
        size_multiplier=float(rng.choice([1.0, 0.5])),
    )
    return m, reg, cfg


def test_scalar_formulas_agree(library):
    for args in [(50_000.0, 0.004, 0.05, 5.0, 60.0), (100.0, -3.0, 0.3, 0.2, 10.0)]:
        assert library.reservation(*args) == pytest.approx(AS.as_reservation(*args), abs=1e-9)
    for args in [(0.05, 5.0, 60.0, 2.0), (0.3, 0.2, 10.0, 0.01)]:
        assert library.total_spread(*args) == pytest.approx(AS.as_total_spread(*args), abs=1e-9)


def test_quotes_agree_on_random_inputs(library):
    rng = np.random.default_rng(2026)
    reasons = set()
    for _ in range(2000):
        m, reg, cfg = _random_case(rng)
        py = AS.compute_quotes(m, reg, cfg)
        cc = library.compute_quotes(m, reg, cfg)
        reasons.add(py.reason)
        assert cc.reason == py.reason
        assert (cc.bid_on, cc.ask_on) == (py.bid_on, py.ask_on)
        for f in ("bid", "ask", "bid_size", "ask_size", "reservation", "total_spread", "sigma", "k_eff", "entropy"):
            assert getattr(cc, f) == pytest.approx(getattr(py, f), abs=1e-9, rel=1e-12), f
    assert {AS.QUOTE_OK, AS.PULLED_LIQUIDATION} <= reasons  # both main paths exercised


def test_quotes_agree_on_malformed_regime_inputs(library):
    m, reg, cfg = _random_case(np.random.default_rng(7))
    for bad in (AS.RegimeInputs([0.2] * 5, [1.0] * 5, [1.0] * 5), AS.RegimeInputs([1.0, 0.0], [1.0], [1.0, 1.0])):
        assert AS.compute_quotes(m, bad, cfg).reason == AS.BAD_INPUT
        assert library.compute_quotes(m, bad, cfg).reason == AS.BAD_INPUT


def test_feature_engine_through_ctypes(library):
    fe = library.feature_engine(levels=2, ofi_level_decay=0.5)
    bids = np.array([[100.0, 2.0], [99.0, 3.0]])
    asks = np.array([[101.0, 1.0], [102.0, 4.0]])
    first = fe.update(bids, asks, 0.0)
    assert not first["ready"]
    assert first["microprice"] == pytest.approx(library.microprice(100.0, 2.0, 101.0, 1.0))
    f = fe.update(np.array([[100.0, 3.0], [99.0, 3.0]]), np.array([[101.0, 1.0], [102.0, 5.0]]), 0.1)
    assert f["ready"]
    assert f["ofi"] == pytest.approx((2 / 3) * 1.0 - (1 / 3) * 1.0, abs=1e-12)
    fe.close()


@pytest.mark.parametrize("K", [1, 2, 3, 4])
def test_hmm_recursions_match_the_python_reference(library, K):
    rng = np.random.default_rng(K)
    T = 2_000
    A = rng.dirichlet(np.ones(K) * 0.3, size=K) * 0.2 + np.eye(K) * 0.8
    A /= A.sum(axis=1, keepdims=True)
    pi0 = rng.dirichlet(np.ones(K))
    B = np.exp(-rng.exponential(3.0, (T, K)))
    B /= B.max(axis=1, keepdims=True)
    alpha, c = library.hmm_forward(B, pi0, A)
    ref_alpha, ref_c = R._forward_py(B, pi0, A)
    np.testing.assert_allclose(alpha, ref_alpha, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(c, ref_c, rtol=1e-12)
    np.testing.assert_allclose(library.hmm_backward(B, A, c), R._backward_py(B, A, ref_c), rtol=1e-11)


def test_hmm_fit_is_the_same_with_and_without_the_engine(library, monkeypatch):
    true = R.default_init(np.random.default_rng(0).standard_normal(500), 3, 0.1)
    x, _ = R.simulate(true, 5_000, np.random.default_rng(1))
    assert R._native() is not None  # the first fit really runs in C++
    native = R.fit(x, n_states=3, max_iter=15, warn=False)
    monkeypatch.setattr(R, "USE_NATIVE", False)
    python = R.fit(x, n_states=3, max_iter=15, warn=False)
    np.testing.assert_allclose(native.loglik_history, python.loglik_history, rtol=1e-10)
    np.testing.assert_allclose(native.params.A, python.params.A, rtol=1e-7, atol=1e-10)


def test_hmm_engine_rejects_a_step_no_state_explains(library):
    with pytest.raises(EngineError, match="zero likelihood"):
        library.hmm_forward(np.array([[0.0, 1.0]]), np.array([1.0, 0.0]), np.eye(2))


# Features: C++ FeatureEngine (through ares_fe_update) vs ares/features/reference.py


def _synthetic_book_rows(n: int, levels: int, seed: int = 3):
    """Top-`levels` views of a random-walk book on a 0.01 tick around 100000 USDT:
    updates near the touch and deep, removals, the touch moving, levels entering and
    leaving the view. Yields (t_sec, bids, asks) with each side best first."""
    rng = np.random.default_rng(seed)
    mid = 10_000_000
    bids = {mid - 1 - d: 1.0 for d in range(40)}
    asks = {mid + 1 + d: 1.0 for d in range(40)}
    t = 0.0
    for _ in range(n):
        for _ in range(int(rng.integers(1, 6))):
            if rng.random() < 0.03:
                if rng.random() < 0.5:
                    asks.pop(mid + 1, None)
                    bids[mid] = float(rng.uniform(0.01, 3.0))
                    mid += 1
                else:
                    bids.pop(mid - 1, None)
                    asks[mid] = float(rng.uniform(0.01, 3.0))
                    mid -= 1
                continue
            side = bids if rng.random() < 0.5 else asks
            d = int(min(rng.geometric(1 / 6), 60)) - 1
            tick = mid - 1 - d if side is bids else mid + 1 + d
            if rng.random() < 0.3:
                side.pop(tick, None)
            else:
                side[tick] = float(rng.uniform(0.001, 5.0))
        t += float(rng.exponential(0.1))
        bp = sorted(bids, reverse=True)[:levels]
        ap = sorted(asks)[:levels]
        yield t, [(p * 0.01, bids[p]) for p in bp], [(p * 0.01, asks[p]) for p in ap]


def _assert_features_agree(library, rows, levels=10):
    from ares.features import reference as F

    cfg = F.FeatureConfig(levels=levels)
    py = F.FeatureEngine(cfg)
    cc = library.feature_engine(
        levels=cfg.levels,
        ofi_level_decay=cfg.ofi_level_decay,
        ofi_norm_halflife_s=cfg.ofi_norm_halflife_s,
        vol_halflife_s=cfg.vol_halflife_s,
        imbalance_levels=cfg.imbalance_levels,
    )
    n = nonzero = 0
    worst = 0.0
    try:
        for t, bids, asks in rows:
            b = np.array(bids, dtype=float).reshape(-1, 2)
            a = np.array(asks, dtype=float).reshape(-1, 2)
            got = cc.update(b, a, t)
            want = py.update(bids, asks, t)
            assert got["ready"] == want.ready, f"row {n}"
            if want.ready:
                for f in ("ofi", "ofi_norm", "microprice", "imbalance", "var_rate", "sigma"):
                    x, y = float(got[f]), getattr(want, f)
                    err = abs(x - y) / max(1.0, abs(y))
                    worst = max(worst, err)
                    assert err <= 1e-9, f"row {n} {f}: C++ {x!r} vs Python {y!r}"
                nonzero += want.ofi != 0.0
            n += 1
    finally:
        cc.close()
    return n, nonzero, worst


def test_features_match_the_python_reference_on_a_book_stream(library):
    n, nonzero, worst = _assert_features_agree(library, _synthetic_book_rows(20_000, 10))
    assert n == 20_000
    assert nonzero > 10_000  # the stream exercises the OFI, not only quiet books
    assert worst <= 1e-9


def _recording_rows(path: str, seconds: float):
    from ares.data.ndjson import iter_records
    from ares.data.replay import replay_records

    day = replay_records(iter_records(path))
    t0 = day.book_t[0] if len(day.book_t) else 0
    for i in range(len(day.book_t)):
        if (day.book_t[i] - t0) / 1000.0 > seconds:
            break
        if day.crossed[i]:
            continue
        keep_b = ~np.isnan(day.bid_px[i])
        keep_a = ~np.isnan(day.ask_px[i])
        bids = list(zip(day.bid_px[i][keep_b].tolist(), day.bid_qty[i][keep_b].tolist(), strict=True))
        asks = list(zip(day.ask_px[i][keep_a].tolist(), day.ask_qty[i][keep_a].tolist(), strict=True))
        yield float(day.book_t[i]) / 1000.0, bids, asks


@pytest.mark.slow
def test_features_match_the_python_reference_on_a_recorded_hour(library):
    """The M2 gate on real data: set ARES_EQUIV_RECORDING to a raw recording (.ndjson.gz)."""
    import os

    path = os.environ.get("ARES_EQUIV_RECORDING")
    if not path:
        pytest.skip("set ARES_EQUIV_RECORDING to a recorded day to run the real-data equivalence")
    n, nonzero, worst = _assert_features_agree(library, _recording_rows(path, 3600.0))
    print(f"recorded hour: {n} book states, {nonzero} with nonzero OFI, worst relative error {worst:.2e}")
    assert n > 1000
