from __future__ import annotations

import numpy as np

from marketgrad.core.types import Array


def finite_difference_jacobian(fn, x: Array, *, epsilon: float = 1e-6) -> Array:
    x = np.asarray(x, dtype=float)
    y0 = np.asarray(fn(x), dtype=float)
    jac = np.zeros((y0.size, x.size), dtype=float)
    for k in range(x.size):
        delta = np.zeros_like(x)
        delta[k] = epsilon
        jac[:, k] = (np.asarray(fn(x + delta), dtype=float) - np.asarray(fn(x - delta), dtype=float)) / (2 * epsilon)
    return jac


def finite_difference_gradient(fn, x: Array, *, epsilon: float = 1e-6) -> Array:
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for k in range(x.size):
        delta = np.zeros_like(x)
        delta[k] = epsilon
        grad[k] = (float(fn(x + delta)) - float(fn(x - delta))) / (2 * epsilon)
    return grad


class Backend:
    array = staticmethod(np.asarray)
    solve = staticmethod(np.linalg.solve)

    @staticmethod
    def grad(fn, x: Array) -> Array:
        return finite_difference_gradient(fn, x)

    @staticmethod
    def jacobian(fn, x: Array) -> Array:
        return finite_difference_jacobian(fn, x)

    @staticmethod
    def vjp(fn, x: Array, cotangent: Array) -> Array:
        return finite_difference_jacobian(fn, x).T @ np.asarray(cotangent, dtype=float)

    @staticmethod
    def jvp(fn, x: Array, tangent: Array) -> Array:
        return finite_difference_jacobian(fn, x) @ np.asarray(tangent, dtype=float)

    @staticmethod
    def sparse_solve(matrix, rhs):
        return np.linalg.solve(matrix, rhs)
