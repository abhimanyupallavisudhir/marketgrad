from __future__ import annotations

from typing import Any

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


class BackendUnavailableError(ImportError):
    """Raised when an optional backend is requested but not installed."""


class NumpyBackend:
    name = "numpy"
    array = staticmethod(np.asarray)
    solve = staticmethod(np.linalg.solve)

    @staticmethod
    def to_numpy(value: Any) -> Array:
        return np.asarray(value, dtype=float)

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


class JaxBackend:
    """Thin optional JAX backend for autodiff and dense linear solves."""

    name = "jax"

    def __init__(self, *, enable_x64: bool = True):
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as exc:
            raise BackendUnavailableError("JAX backend requested, but jax is not installed") from exc
        if enable_x64:
            jax.config.update("jax_enable_x64", True)
        self.jax = jax
        self.jnp = jnp

    def array(self, value, dtype=float):
        return self.jnp.asarray(value, dtype=dtype)

    @staticmethod
    def to_numpy(value: Any) -> Array:
        return np.asarray(value, dtype=float)

    def grad(self, fn, x: Array) -> Array:
        x_jax = self.array(x)
        return self.to_numpy(self.jax.grad(fn)(x_jax))

    def jacobian(self, fn, x: Array) -> Array:
        x_jax = self.array(x)
        return self.to_numpy(self.jax.jacfwd(fn)(x_jax))

    def vjp(self, fn, x: Array, cotangent: Array) -> Array:
        x_jax = self.array(x)
        _, pullback = self.jax.vjp(fn, x_jax)
        return self.to_numpy(pullback(self.array(cotangent))[0])

    def jvp(self, fn, x: Array, tangent: Array) -> Array:
        x_jax = self.array(x)
        _, tangent_out = self.jax.jvp(fn, (x_jax,), (self.array(tangent),))
        return self.to_numpy(tangent_out)

    def solve(self, matrix, rhs):
        return self.to_numpy(self.jnp.linalg.solve(self.array(matrix), self.array(rhs)))

    def sparse_solve(self, matrix, rhs):
        return self.solve(matrix, rhs)


Backend = NumpyBackend


def is_jax_available() -> bool:
    try:
        import jax  # noqa: F401
    except ImportError:
        return False
    return True


def get_backend(backend: str | NumpyBackend | JaxBackend | None = None) -> NumpyBackend | JaxBackend:
    if backend is None:
        return NumpyBackend()
    if isinstance(backend, (NumpyBackend, JaxBackend)):
        return backend
    if backend == "numpy":
        return NumpyBackend()
    if backend == "jax":
        return JaxBackend()
    raise ValueError(f"unknown backend {backend!r}")
