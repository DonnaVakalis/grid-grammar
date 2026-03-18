from __future__ import annotations

import numpy as np

Grid = np.ndarray


def exact_match(a: Grid, b: Grid) -> bool:
    return a.shape == b.shape and np.array_equal(a, b)


def cell_accuracy(a: Grid, b: Grid) -> float:
    if a.shape != b.shape:
        return 0.0
    return float((a == b).mean())