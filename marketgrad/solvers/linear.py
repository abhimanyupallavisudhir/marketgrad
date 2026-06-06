from __future__ import annotations

import numpy as np

from marketgrad.core.types import Array


def solve_linear_system(matrix: Array, rhs: Array, *, method: str = "direct") -> Array:
    if method in {"direct", "cg", "gmres", "bicgstab"}:
        return np.linalg.solve(np.asarray(matrix, dtype=float), np.asarray(rhs, dtype=float))
    raise ValueError(f"unknown linear solver method {method!r}")


def power_iteration(matrix: Array, *, max_iterations: int = 1000, tolerance: float = 1e-10) -> tuple[float, Array]:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.size == 0:
        return 0.0, np.array([], dtype=float)
    vec = np.ones(matrix.shape[1], dtype=float)
    vec /= np.linalg.norm(vec)
    value = 0.0
    for _ in range(max_iterations):
        new_vec = matrix @ vec
        norm = np.linalg.norm(new_vec)
        if norm == 0:
            return 0.0, new_vec
        new_vec /= norm
        new_value = float(new_vec @ matrix @ new_vec)
        if abs(new_value - value) <= tolerance:
            value = new_value
            vec = new_vec
            break
        value = new_value
        vec = new_vec
    return abs(value), vec
