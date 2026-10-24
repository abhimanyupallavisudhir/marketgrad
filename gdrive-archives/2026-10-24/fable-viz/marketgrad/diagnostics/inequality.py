from __future__ import annotations

import numpy as np


def gini(values) -> float:
    arr = np.sort(np.asarray(list(values), dtype=float))
    if arr.size == 0:
        return 0.0
    if np.all(arr == 0):
        return 0.0
    index = np.arange(1, arr.size + 1)
    return float((2 * index @ arr) / (arr.size * arr.sum()) - (arr.size + 1) / arr.size)


def wealth_gini(wealths) -> float:
    return gini(wealths.values())
