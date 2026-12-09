"""CVaR-penalised objective, robust scoring and the hard rules (control/objective.py)."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ares.control import objective as O


def test_cvar_hand_example():
    losses = np.arange(1.0, 101.0)  # 1, 2, ..., 100
    assert O.var(losses, 0.95) == 95.0
    assert O.cvar_tail(losses, 0.95) == pytest.approx((96 + 97 + 98 + 99 + 100) / 5)
    assert O.cvar_ru(losses, 0.95) == pytest.approx(98.0)
    # A fractional tail: 2.5 observations at alpha = 0.975 -> (100 + 99 + 0.5 * 98) / 2.5.
    assert O.cvar_ru(losses, 0.975) == pytest.approx((100 + 99 + 49) / 2.5)


@settings(max_examples=300, deadline=None)
@given(
    st.lists(st.floats(-1e3, 1e3, allow_nan=False), min_size=1, max_size=300),
    st.sampled_from([0.5, 0.9, 0.95, 0.975, 0.99, 0.999]),
)
def test_rockafellar_uryasev_equals_the_tail_mean(losses, alpha):
    a, b = O.cvar_ru(losses, alpha), O.cvar_tail(losses, alpha)
    assert a == pytest.approx(b, rel=1e-9, abs=1e-9)
    assert a >= O.var(losses, alpha) - 1e-9 and a <= max(losses) + 1e-9


def test_objective_terms():
    pnl = np.array([1.0, -2.0, 3.0, 0.0])
    w = O.ObjectiveWeights(cvar=0.5, inventory=10.0, cost=2.0, alpha=0.75)
    v = O.objective(pnl, inventory=[0.1, -0.1, 0.0, 0.2], cost=0.3, w=w)
    assert v.mean_pnl == pytest.approx(0.5)
    assert v.cvar_loss == pytest.approx(2.0)  # worst quarter of losses {-1, 2, -3, 0}: 2
    assert v.mean_q2 == pytest.approx((0.01 + 0.01 + 0 + 0.04) / 4)
    assert v.value == pytest.approx(0.5 - 0.5 * 2.0 - 10.0 * 0.015 - 2.0 * 0.3)
    assert O.objective([]).value == 0.0


def test_robust_score_and_rules():
    assert O.robust_score([3.0, -1.0, 2.0]) == -1.0
    assert O.robust_score(np.arange(11.0), mode="quantile", q=0.1) == pytest.approx(1.0)
    assert O.no_loss([0.0, 1.0, 2.0]).ok
    bad = O.no_loss([1.0, -0.000001, 2.0])
    assert not bad.ok and "day 1" in bad.violations[0]
    assert O.no_loss([-0.5], tolerance=1.0).ok
    assert O.loss_limit([-49.0, 10.0], 50.0).ok and not O.loss_limit([-51.0], 50.0).ok
    with pytest.raises(ValueError):
        O.cvar_ru([1.0], alpha=1.0)


def test_breach_probability_bound():
    # Zero breaches in n days: the 95% upper bound is 1 - 0.05^(1/n).
    for n in (10, 100, 300):
        assert O.breach_probability_upper(n, 0) == pytest.approx(1 - 0.05 ** (1 / n), rel=1e-9)
    # n > ln 0.05 / ln 0.99 = 298.07: 299 clean days push the bound under 1%.
    assert O.breach_probability_upper(298, 0) > 0.01 > O.breach_probability_upper(299, 0)
    assert O.breach_probability_upper(0, 0) == 1.0
    assert math.isclose(O.breach_probability_upper(5, 5), 1.0)
