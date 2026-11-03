"""Regime uncertainty (README section 5, extension 1).

    H_bar = -(1 / ln K) * sum_i pi(i) ln pi(i)   in [0, 1]

The quote engine multiplies the spread by (1 + c_H * H_bar) and the size by
(1 - c_H' * H_bar); the C++ twin is ares::normalized_entropy in quoting.hpp.
"""

from __future__ import annotations

import numpy as np


def normalized_entropy(pi: np.ndarray) -> np.ndarray:
    """Normalised Shannon entropy of regime posteriors; works on one vector or a (T, K) array."""
    pi = np.asarray(pi, dtype=float)
    k = pi.shape[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(pi > 0.0, pi * np.log(pi), 0.0)
    return -terms.sum(axis=-1) / np.log(k)


def spread_multiplier(pi: np.ndarray, c_spread: float) -> np.ndarray:
    return 1.0 + c_spread * normalized_entropy(pi)


def size_multiplier(pi: np.ndarray, c_size: float) -> np.ndarray:
    return np.maximum(0.0, 1.0 - c_size * normalized_entropy(pi))
