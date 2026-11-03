"""Normalised regime entropy (README section 5, extension 1)."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from ares.models.entropy import normalized_entropy, size_multiplier, spread_multiplier


def test_reference_values():
    assert normalized_entropy([1.0, 0.0, 0.0]) == pytest.approx(0.0)
    assert normalized_entropy([1 / 3, 1 / 3, 1 / 3]) == pytest.approx(1.0)
    rows = normalized_entropy(np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]]))
    assert rows[1] == pytest.approx(math.log(2) / math.log(3))
    assert spread_multiplier([1 / 3] * 3, 0.5) == pytest.approx(1.5)
    assert size_multiplier([1 / 3] * 3, 2.0) == pytest.approx(0.0)


@given(st.lists(st.floats(0.0, 1.0), min_size=3, max_size=3).filter(lambda w: sum(w) > 1e-6))
def test_entropy_is_bounded_and_permutation_invariant(w):
    pi = np.asarray(w) / sum(w)
    h = float(normalized_entropy(pi))
    assert -1e-12 <= h <= 1.0 + 1e-12
    assert float(normalized_entropy(pi[::-1])) == pytest.approx(h, abs=1e-12)
