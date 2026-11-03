"""Purged, embargoed splits so no future information leaks backward."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def purged_walk_forward(
    n: int,
    n_splits: int,
    test_size: int | None = None,
    label_horizon: int = 0,
    min_train: int = 1,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window walk-forward over n time-ordered samples.

    Test blocks are consecutive and cover the end of the series. Training uses
    everything before the test block minus the last `label_horizon` samples,
    whose labels would overlap the test window (the purge).
    """
    test_size = test_size or n // (n_splits + 1)
    first_test = n - n_splits * test_size
    if first_test <= 0:
        raise ValueError("not enough samples for the requested splits")
    for s in range(n_splits):
        t0 = first_test + s * test_size
        t1 = t0 + test_size
        train_end = t0 - label_horizon
        if train_end < min_train:
            continue
        yield np.arange(0, train_end), np.arange(t0, t1)


def purged_kfold(
    n: int, n_splits: int, label_horizon: int = 0, embargo: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """k-fold over contiguous blocks with training on both sides of the test block.

    Samples within `label_horizon` before the test block are purged, and an
    `embargo` gap after it is dropped, because serial correlation leaks forward.
    """
    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    idx = np.arange(n)
    for k in range(n_splits):
        t0, t1 = bounds[k], bounds[k + 1]
        keep = (idx < t0 - label_horizon) | (idx >= t1 + embargo)
        yield idx[keep], idx[t0:t1]
