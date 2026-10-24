from __future__ import annotations

import numpy as np

from marketgrad.solvers.adjoint import cyclic_jacobian_f_map


def spectral_radius_estimate(matrix, *, max_iterations: int = 1000, tolerance: float = 1e-10) -> float:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.size == 0:
        return 0.0
    vector = np.ones(matrix.shape[1], dtype=float)
    vector /= np.linalg.norm(vector)
    value = 0.0
    for _ in range(max_iterations):
        new_vector = matrix @ vector
        norm = np.linalg.norm(new_vector)
        if norm <= 0:
            return 0.0
        new_vector /= norm
        new_value = float(np.linalg.norm(matrix @ new_vector))
        if abs(new_value - value) <= tolerance:
            value = new_value
            break
        value = new_value
        vector = new_vector
    return abs(float(value))


def fixed_point_stability(graph, state, shares):
    matrix = cyclic_jacobian_f_map(graph, state, shares)
    rho = spectral_radius_estimate(matrix)
    if rho < 1 - 1e-6:
        status = "locally contractive"
    elif rho <= 1 + 1e-6:
        status = "near-critical / slow convergence likely"
    else:
        status = "unstable under naive fixed-point iteration"
    return {"spectral_radius_estimate": rho, "status": status}
