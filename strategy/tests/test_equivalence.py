"""Verification step 4: the C++ engine and the Python reference agree to 1e-9."""

import numpy as np
import pytest

from ares.control import avellaneda as AS
from ares.core.engine import EngineError
from ares.models import regime as R


def _random_case(rng):
    pi = rng.dirichlet([1.0, 1.0, 0.6])
    reg = AS.RegimeInputs(
        pi=pi.tolist(),
        sigma_bps=sorted(rng.uniform(0.2, 25.0, 3).tolist()),
        k=rng.uniform(0.05, 5.0, 3).tolist(),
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
