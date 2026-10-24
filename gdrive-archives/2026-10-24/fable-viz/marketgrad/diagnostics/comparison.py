from __future__ import annotations

import numpy as np


def planner_gap(planner_history, market_history) -> float:
    if not planner_history.welfare or not market_history.welfare:
        return 0.0
    return float(max(planner_history.welfare) - market_history.welfare[-1])


def allocation_distance(state_a, state_b) -> float:
    keys = set(state_a.q) & set(state_b.q)
    if not keys:
        return 0.0
    return float(np.linalg.norm(np.concatenate([(state_a.q[key] - state_b.q[key]).reshape(-1) for key in keys])))


def price_adjoint_correlation(prices, adjoints) -> float:
    common = set(prices) & set(adjoints)
    if not common:
        return 0.0
    x = np.concatenate([prices[key].reshape(-1) for key in common])
    y = np.concatenate([adjoints[key].reshape(-1) for key in common])
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])
