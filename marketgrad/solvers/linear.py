from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketgrad.core.types import Array
from marketgrad.functions.autodiff import get_backend


@dataclass
class LinearSolveResult:
    x: Array
    iterations: int
    converged: bool
    residual_norm: float
    method: str


def solve_linear_system(
    matrix: Array,
    rhs: Array,
    *,
    method: str = "direct",
    max_iterations: int = 10_000,
    tolerance: float = 1e-10,
    backend=None,
) -> Array:
    return solve_linear_system_result(
        matrix,
        rhs,
        method=method,
        max_iterations=max_iterations,
        tolerance=tolerance,
        backend=backend,
    ).x


def solve_linear_system_result(
    matrix: Array,
    rhs: Array,
    *,
    method: str = "direct",
    max_iterations: int = 10_000,
    tolerance: float = 1e-10,
    x0: Array | None = None,
    backend=None,
) -> LinearSolveResult:
    selected_backend = get_backend(backend)
    matrix = np.asarray(matrix, dtype=float)
    rhs = np.asarray(rhs, dtype=float)
    if rhs.size == 0:
        return LinearSolveResult(rhs.copy(), 0, True, 0.0, method)
    if method in {"direct", "implicit_autodiff"}:
        x = selected_backend.to_numpy(selected_backend.solve(matrix, rhs))
        residual_norm = _linear_residual_norm(matrix, x, rhs)
        return LinearSolveResult(x, 1, residual_norm <= tolerance, residual_norm, method)
    if method == "cg":
        return _cg_solve(matrix, rhs, max_iterations=max_iterations, tolerance=tolerance, x0=x0)
    if method == "gmres":
        return _gmres(matrix, rhs, max_iterations=max_iterations, tolerance=tolerance, x0=x0)
    if method == "bicgstab":
        return _bicgstab(matrix, rhs, max_iterations=max_iterations, tolerance=tolerance, x0=x0)
    raise ValueError(f"unknown linear solver method {method!r}")


def _linear_residual_norm(matrix: Array, x: Array, rhs: Array) -> float:
    return float(np.linalg.norm(matrix @ x - rhs))


def _initial_guess(rhs: Array, x0: Array | None) -> Array:
    if x0 is None:
        return np.zeros_like(rhs, dtype=float)
    return np.asarray(x0, dtype=float).copy()


def _cg_solve(matrix: Array, rhs: Array, *, max_iterations: int, tolerance: float, x0: Array | None) -> LinearSolveResult:
    if np.allclose(matrix, matrix.T, atol=1e-12, rtol=1e-12):
        return _cg(matrix, rhs, max_iterations=max_iterations, tolerance=tolerance, x0=x0)
    normal_matrix = matrix.T @ matrix
    normal_rhs = matrix.T @ rhs
    result = _cg(normal_matrix, normal_rhs, max_iterations=max_iterations, tolerance=tolerance, x0=x0)
    residual_norm = _linear_residual_norm(matrix, result.x, rhs)
    return LinearSolveResult(result.x, result.iterations, residual_norm <= tolerance, residual_norm, "cg")


def _cg(matrix: Array, rhs: Array, *, max_iterations: int, tolerance: float, x0: Array | None) -> LinearSolveResult:
    x = _initial_guess(rhs, x0)
    r = rhs - matrix @ x
    p = r.copy()
    rs_old = float(r @ r)
    residual_norm = float(np.sqrt(rs_old))
    if residual_norm <= tolerance:
        return LinearSolveResult(x, 0, True, residual_norm, "cg")
    converged = False
    iteration = 0
    for iteration in range(1, max_iterations + 1):
        ap = matrix @ p
        denom = float(p @ ap)
        if abs(denom) <= np.finfo(float).eps:
            break
        alpha = rs_old / denom
        x = x + alpha * p
        r = r - alpha * ap
        rs_new = float(r @ r)
        residual_norm = float(np.sqrt(max(rs_new, 0.0)))
        if residual_norm <= tolerance:
            converged = True
            break
        beta = rs_new / rs_old
        p = r + beta * p
        rs_old = rs_new
    return LinearSolveResult(x, iteration, converged, residual_norm, "cg")


def _gmres(matrix: Array, rhs: Array, *, max_iterations: int, tolerance: float, x0: Array | None) -> LinearSolveResult:
    x_start = _initial_guess(rhs, x0)
    r0 = rhs - matrix @ x_start
    beta = float(np.linalg.norm(r0))
    if beta <= tolerance:
        return LinearSolveResult(x_start, 0, True, beta, "gmres")
    n = rhs.size
    steps = min(max_iterations, n)
    q = np.zeros((n, steps + 1), dtype=float)
    h = np.zeros((steps + 1, steps), dtype=float)
    q[:, 0] = r0 / beta
    best_x = x_start.copy()
    best_residual = beta
    converged = False
    iteration = 0
    target = np.zeros(steps + 1, dtype=float)
    target[0] = beta
    for iteration in range(1, steps + 1):
        k = iteration - 1
        v = matrix @ q[:, k]
        for j in range(iteration):
            h[j, k] = q[:, j] @ v
            v = v - h[j, k] * q[:, j]
        h[iteration, k] = np.linalg.norm(v)
        if h[iteration, k] > np.finfo(float).eps and iteration < steps:
            q[:, iteration] = v / h[iteration, k]
        y, *_ = np.linalg.lstsq(h[: iteration + 1, :iteration], target[: iteration + 1], rcond=None)
        candidate = x_start + q[:, :iteration] @ y
        residual_norm = _linear_residual_norm(matrix, candidate, rhs)
        if residual_norm < best_residual:
            best_x = candidate
            best_residual = residual_norm
        if residual_norm <= tolerance:
            converged = True
            best_x = candidate
            best_residual = residual_norm
            break
        if h[iteration, k] <= np.finfo(float).eps:
            break
    return LinearSolveResult(best_x, iteration, converged, best_residual, "gmres")


def _bicgstab(matrix: Array, rhs: Array, *, max_iterations: int, tolerance: float, x0: Array | None) -> LinearSolveResult:
    x = _initial_guess(rhs, x0)
    r = rhs - matrix @ x
    r_hat = r.copy()
    rho_old = alpha = omega = 1.0
    v = np.zeros_like(rhs, dtype=float)
    p = np.zeros_like(rhs, dtype=float)
    residual_norm = float(np.linalg.norm(r))
    if residual_norm <= tolerance:
        return LinearSolveResult(x, 0, True, residual_norm, "bicgstab")
    converged = False
    iteration = 0
    for iteration in range(1, max_iterations + 1):
        rho_new = float(r_hat @ r)
        if abs(rho_new) <= np.finfo(float).eps:
            break
        beta = (rho_new / rho_old) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = matrix @ p
        denom = float(r_hat @ v)
        if abs(denom) <= np.finfo(float).eps:
            break
        alpha = rho_new / denom
        s = r - alpha * v
        s_norm = float(np.linalg.norm(s))
        if s_norm <= tolerance:
            x = x + alpha * p
            residual_norm = s_norm
            converged = True
            break
        t = matrix @ s
        tt = float(t @ t)
        if tt <= np.finfo(float).eps:
            break
        omega = float(t @ s) / tt
        if abs(omega) <= np.finfo(float).eps:
            break
        x = x + alpha * p + omega * s
        r = s - omega * t
        residual_norm = float(np.linalg.norm(r))
        if residual_norm <= tolerance:
            converged = True
            break
        rho_old = rho_new
    return LinearSolveResult(x, iteration, converged, residual_norm, "bicgstab")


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
