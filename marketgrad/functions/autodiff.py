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


def is_torch_tensor(value) -> bool:
    return value.__class__.__module__.split(".", 1)[0] == "torch"


class NumpyBackend:
    name = "numpy"
    array = staticmethod(np.asarray)
    solve = staticmethod(np.linalg.solve)
    is_tensor = staticmethod(lambda value: False)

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
    is_tensor = staticmethod(lambda value: False)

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


class TorchBackend:
    name = "torch"

    def __init__(self, *, dtype=None, device=None):
        self.torch = _import_torch()
        self.dtype = self.torch.float64 if dtype is None else dtype
        self.device = device

    def is_tensor(self, value) -> bool:
        return is_torch_tensor(value)

    def _resolve_dtype(self, dtype):
        if dtype is None:
            return self.dtype
        if dtype in {float, np.float64, np.dtype("float64")}:
            return self.torch.float64
        if dtype in {np.float32, np.dtype("float32")}:
            return self.torch.float32
        if dtype in {int, np.int64, np.dtype("int64")}:
            return self.torch.int64
        if dtype in {np.int32, np.dtype("int32")}:
            return self.torch.int32
        return dtype

    def tensor(self, value, *, like=None, dtype=None, requires_grad: bool = False):
        target_dtype = self._resolve_dtype(dtype)
        target_device = self.device
        if like is not None and self.is_tensor(like):
            if dtype is None and like.dtype.is_floating_point:
                target_dtype = like.dtype
            if target_device is None:
                target_device = like.device
        if self.is_tensor(value):
            tensor = value
            if tensor.dtype != target_dtype:
                tensor = tensor.to(dtype=target_dtype)
            if target_device is not None and tensor.device != target_device:
                tensor = tensor.to(device=target_device)
        else:
            tensor = self.torch.as_tensor(value, dtype=target_dtype, device=target_device)
        if requires_grad:
            tensor = tensor.detach().clone().requires_grad_(True)
        return tensor

    def array(self, value, dtype=None):
        return self.tensor(value, dtype=dtype)

    @staticmethod
    def to_numpy(value: Any) -> Array:
        if is_torch_tensor(value):
            return value.detach().cpu().numpy()
        return np.asarray(value, dtype=float)

    def grad(self, fn, x: Array) -> Array:
        x_tensor = self.tensor(x, requires_grad=True)
        y = fn(x_tensor)
        if not self.is_tensor(y):
            y = self.tensor(y, like=x_tensor)
        if y.numel() != 1:
            raise ValueError("grad requires a scalar-valued function")
        (grad_x,) = self.torch.autograd.grad(y.reshape(()), x_tensor)
        return self.to_numpy(grad_x)

    def jacobian(self, fn, x: Array) -> Array:
        x_tensor = self.tensor(x, requires_grad=True)

        def wrapped(z):
            y = fn(z)
            if not self.is_tensor(y):
                y = self.tensor(y, like=z)
            return y

        jac = self.torch.autograd.functional.jacobian(wrapped, x_tensor)
        return self.to_numpy(jac)

    def vjp(self, fn, x: Array, cotangent: Array) -> Array:
        x_tensor = self.tensor(x, requires_grad=True)
        y = fn(x_tensor)
        if not self.is_tensor(y):
            y = self.tensor(y, like=x_tensor)
        cotangent_tensor = self.tensor(cotangent, like=y).reshape(y.shape)
        (grad_x,) = self.torch.autograd.grad(y, x_tensor, grad_outputs=cotangent_tensor)
        return self.to_numpy(grad_x)

    def jvp(self, fn, x: Array, tangent: Array) -> Array:
        x_tensor = self.tensor(x, requires_grad=True)
        tangent_tensor = self.tensor(tangent, like=x_tensor)

        def wrapped(z):
            y = fn(z)
            if not self.is_tensor(y):
                y = self.tensor(y, like=z)
            return y

        _, jvp = self.torch.autograd.functional.jvp(wrapped, x_tensor, tangent_tensor)
        return self.to_numpy(jvp)

    def solve(self, matrix, rhs):
        matrix_tensor = self.tensor(matrix)
        rhs_tensor = self.tensor(rhs, like=matrix_tensor)
        squeeze_rhs = rhs_tensor.ndim == 1
        if squeeze_rhs:
            rhs_tensor = rhs_tensor.unsqueeze(-1)
        solution = self.torch.linalg.solve(matrix_tensor, rhs_tensor)
        if squeeze_rhs:
            solution = solution.squeeze(-1)
        return solution

    def sparse_solve(self, matrix, rhs):
        return self.solve(matrix, rhs)


Backend = NumpyBackend


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise BackendUnavailableError("PyTorch backend requested, but torch is not installed. Install torch or marketgrad[torch].") from exc
    return torch


def is_jax_available() -> bool:
    try:
        import jax  # noqa: F401
    except ImportError:
        return False
    return True


def get_backend(backend: str | NumpyBackend | JaxBackend | TorchBackend | None = None) -> NumpyBackend | JaxBackend | TorchBackend:
    if backend is None:
        return NumpyBackend()
    if isinstance(backend, (NumpyBackend, JaxBackend, TorchBackend)):
        return backend
    if backend == "numpy":
        return NumpyBackend()
    if backend == "jax":
        return JaxBackend()
    if backend == "torch":
        return TorchBackend()
    if isinstance(backend, type) and issubclass(backend, (NumpyBackend, JaxBackend, TorchBackend)):
        return backend()
    raise ValueError(f"unknown backend {backend!r}")
