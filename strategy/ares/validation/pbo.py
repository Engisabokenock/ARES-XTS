"""Probability of backtest overfitting via combinatorially symmetric cross-validation
(Bailey, Borwein, López de Prado, Zhu, 2017).

Split the history into S blocks. For every choice of S/2 blocks as in-sample,
pick the best configuration in-sample and find its relative rank out-of-sample.
PBO is the share of splits where that rank falls at or below the median.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def _sharpe_cols(m: np.ndarray) -> np.ndarray:
    sd = m.std(axis=0, ddof=1)
    return np.where(sd > 0, m.mean(axis=0) / np.where(sd > 0, sd, 1.0), 0.0)


def pbo_cscv(returns: np.ndarray, n_blocks: int = 16) -> tuple[float, np.ndarray]:
    """returns: (T, N) per-period returns of N configurations. Returns (PBO, logits)."""
    m = np.asarray(returns, dtype=float)
    if n_blocks % 2:
        raise ValueError("n_blocks must be even")
    T, N = m.shape
    blocks = np.array_split(np.arange(T), n_blocks)
    logits = []
    for is_blocks in combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[b] for b in is_blocks])
        oos_idx = np.concatenate([blocks[b] for b in range(n_blocks) if b not in is_blocks])
        best = int(np.argmax(_sharpe_cols(m[is_idx])))
        oos = _sharpe_cols(m[oos_idx])
        rank = (oos < oos[best]).sum() + 0.5 * ((oos == oos[best]).sum() - 1) + 1  # 1..N, ties averaged
        w = rank / (N + 1)
        logits.append(np.log(w / (1.0 - w)))
    logits = np.asarray(logits)
    return float(np.mean(logits <= 0.0)), logits
