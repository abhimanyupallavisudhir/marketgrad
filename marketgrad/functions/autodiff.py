from __future__ import annotations

from typing import Literal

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


def is_torch_tensor(value) -> bool:
    return value.__class__.__module__.split(".", 1)[0] == "torch"


def _import_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch backend requested, but torch is not installed. Install torch or marketgrad[torch].") from exc
    return torch


def _to_numpy(value) -> Array:
    if is_torch_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


class Backend:
    name = "numpy"
    array = staticmethod(np.asarray)
    solve = staticmethod(np.linalg.solve)
    to_numpy = staticmethod(_to_numpy)
    is_tensor = staticmethod(lambda value: False)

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


NumpyBackend = Backend


class TorchBackend:
    name = "torch"

    def __init__(self, *, dtype=None, device=None):
        self.torch = _import_torch()
        self.dtype = dtype or self.torch.float64
        self.device = device

    def is_tensor(self, value) -> bool:
        return is_torch_tensor(value)

    def tensor(self, value, *, like=None, requires_grad: bool = False):
        if self.is_tensor(value):
            tensor = value
            if not tensor.dtype.is_floating_point:
                tensor = tensor.to(dtype=self.dtype)
            if self.device is not None:
                tensor = tensor.to(device=self.device)
        else:
            dtype = self.dtype
            device = self.device
            if like is not None and self.is_tensor(like):
                dtype = like.dtype if like.dtype.is_floating_point else self.dtype
                device = like.device
            tensor = self.torch.as_tensor(value, dtype=dtype, device=device)
        if tensor.ndim == 0:
            tensor = tensor.reshape(1)
        if requires_grad:
            tensor = tensor.detach().clone().requires_grad_(True)
        return tensor.reshape(-1)

    def array(self, value):
        return self.tensor(value)

    def to_numpy(self, value) -> Array:
        return _to_numpy(value)

    def _tensor_output(self, value, *, like):
        if self.is_tensor(value):
            return value.reshape(-1)
        return self.tensor(value, like=like)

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
            return self._tensor_output(fn(z), like=z)

        jac = self.torch.autograd.functional.jacobian(wrapped, x_tensor)
        return self.to_numpy(jac).reshape(-1, x_tensor.numel())

    def vjp(self, fn, x: Array, cotangent: Array) -> Array:
        x_tensor = self.tensor(x, requires_grad=True)
        y = self._tensor_output(fn(x_tensor), like=x_tensor)
        cotangent_tensor = self.tensor(cotangent, like=y).reshape(y.shape)
        (grad_x,) = self.torch.autograd.grad(y, x_tensor, grad_outputs=cotangent_tensor)
        return self.to_numpy(grad_x)

    def jvp(self, fn, x: Array, tangent: Array) -> Array:
        x_tensor = self.tensor(x, requires_grad=True)
        tangent_tensor = self.tensor(tangent, like=x_tensor)

        def wrapped(z):
            return self._tensor_output(fn(z), like=z)

        _, jvp = self.torch.autograd.functional.jvp(wrapped, x_tensor, tangent_tensor)
        return self.to_numpy(jvp)

    def sparse_solve(self, matrix, rhs):
        return self.torch.linalg.solve(self.tensor(matrix), self.tensor(rhs))


BackendName = Literal["numpy", "torch"]


def get_backend(backend: BackendName | object | None = None):
    if backend is None or backend == "numpy":
        return Backend()
    if backend == "torch":
        return TorchBackend()
    if isinstance(backend, type):
        return backend()
    return backend
