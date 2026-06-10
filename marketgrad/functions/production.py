from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np

from marketgrad.core.goods import Goods
from marketgrad.core.types import Array, as_array
from marketgrad.functions.autodiff import get_backend


class ProductionFunction(Protocol):
    def forward(self, x: Array) -> Array: ...
    def jacobian(self, x: Array) -> Array: ...
    def vjp(self, x: Array, cotangent: Array) -> Array: ...


class BindableBundle:
    def __init__(self) -> None:
        self.goods: Goods | None = None

    @property
    def n_goods(self) -> int:
        if self.goods is None:
            raise ValueError("function is not bound to a Goods object")
        return len(self.goods)

    def bind_goods(self, goods: Goods) -> None:
        self.goods = goods
        self._on_bind(goods)

    def _on_bind(self, goods: Goods) -> None:
        pass


class Sink(BindableBundle):
    """Consumes inputs and produces no output."""

    def __init__(self):
        super().__init__()

    def forward(self, x: Array) -> Array:
        return np.zeros_like(np.asarray(x, dtype=float))

    def jacobian(self, x: Array) -> Array:
        n = np.asarray(x).size
        return np.zeros((n, n), dtype=float)

    def vjp(self, x: Array, cotangent: Array) -> Array:
        return np.zeros_like(np.asarray(x, dtype=float))


class Identity(BindableBundle):
    def __init__(self):
        super().__init__()

    def forward(self, x: Array) -> Array:
        return np.asarray(x, dtype=float).copy()

    def jacobian(self, x: Array) -> Array:
        n = np.asarray(x).size
        return np.eye(n)

    def vjp(self, x: Array, cotangent: Array) -> Array:
        return np.asarray(cotangent, dtype=float).copy()


class FixedResource(BindableBundle):
    """Produces a fixed bundle independent of input."""

    def __init__(self, bundle):
        super().__init__()
        self.bundle_spec = bundle
        self.bundle: Array | None = None

    def _on_bind(self, goods: Goods) -> None:
        self.bundle = goods.bundle(self.bundle_spec)

    def forward(self, x: Array) -> Array:
        if self.bundle is not None:
            return self.bundle.copy()
        return as_array(self.bundle_spec, length=np.asarray(x).size).copy()

    def jacobian(self, x: Array) -> Array:
        n = np.asarray(x).size
        return np.zeros((n, n), dtype=float)

    def vjp(self, x: Array, cotangent: Array) -> Array:
        return np.zeros_like(np.asarray(x, dtype=float))


class LinearProduction(BindableBundle):
    """Linear production y = matrix @ x + bias."""

    def __init__(self, matrix, bias=None):
        super().__init__()
        self.matrix = np.asarray(matrix, dtype=float)
        if self.matrix.ndim == 0:
            self.matrix = self.matrix.reshape(1, 1)
        elif self.matrix.ndim == 1:
            self.matrix = np.diag(self.matrix)
        self.bias_spec = bias
        self.bias: Array | None = None

    def _on_bind(self, goods: Goods) -> None:
        if self.matrix.shape != (len(goods), len(goods)):
            raise ValueError(f"linear production matrix must have shape {(len(goods), len(goods))}, got {self.matrix.shape}")
        self.bias = goods.bundle(self.bias_spec)

    def forward(self, x: Array) -> Array:
        y = self.matrix @ np.asarray(x, dtype=float)
        if self.bias is not None:
            y = y + self.bias
        elif self.bias_spec is not None:
            y = y + as_array(self.bias_spec, length=np.asarray(x).size)
        return np.maximum(y, 0.0)

    def jacobian(self, x: Array) -> Array:
        return self.matrix.copy()

    def vjp(self, x: Array, cotangent: Array) -> Array:
        return self.matrix.T @ np.asarray(cotangent, dtype=float)


class CobbDouglasProduction(BindableBundle):
    """Cobb-Douglas-like vector output.

    Each output coordinate is scale[o] * prod_g max(x_g, eps) ** exponents[o, g].
    """

    def __init__(self, scales=1.0, exponents=1.0, *, epsilon: float = 1e-12):
        super().__init__()
        self.scales_spec = scales
        self.exponents_spec = exponents
        self.epsilon = epsilon
        self.scales: Array | None = None
        self.exponents: Array | None = None

    def _on_bind(self, goods: Goods) -> None:
        n = len(goods)
        self.scales = goods.bundle(self.scales_spec)
        exponents = np.asarray(self.exponents_spec, dtype=float)
        if exponents.ndim == 0:
            exponents = np.full((n, n), float(exponents))
        elif exponents.ndim == 1:
            if exponents.size != n:
                raise ValueError(f"exponents must have length {n}")
            exponents = np.tile(exponents, (n, 1))
        if exponents.shape != (n, n):
            raise ValueError(f"exponents must have shape {(n, n)}")
        self.exponents = exponents

    def forward(self, x: Array) -> Array:
        x_safe = np.maximum(np.asarray(x, dtype=float), self.epsilon)
        scales = self.scales if self.scales is not None else as_array(self.scales_spec, length=x_safe.size)
        exponents = self.exponents
        if exponents is None:
            raw = np.asarray(self.exponents_spec, dtype=float)
            exponents = np.tile(raw.reshape(1, -1), (x_safe.size, 1)) if raw.ndim == 1 else raw
        return scales * np.prod(x_safe[None, :] ** exponents, axis=1)

    def jacobian(self, x: Array) -> Array:
        x_safe = np.maximum(np.asarray(x, dtype=float), self.epsilon)
        y = self.forward(x_safe)
        exponents = self.exponents
        if exponents is None:
            raw = np.asarray(self.exponents_spec, dtype=float)
            exponents = np.tile(raw.reshape(1, -1), (x_safe.size, 1)) if raw.ndim == 1 else raw
        return y[:, None] * exponents / x_safe[None, :]

    def vjp(self, x: Array, cotangent: Array) -> Array:
        return self.jacobian(x).T @ np.asarray(cotangent, dtype=float)


class UserProduction(BindableBundle):
    """User-defined differentiable production with optional Jacobian/VJP.

    backend="numpy" uses finite differences when derivatives are not supplied.
    backend="torch" calls the function with torch tensors and uses autograd for
    missing Jacobian/VJP paths without making torch a required dependency.
    """

    def __init__(self, forward, jacobian=None, vjp=None, *, epsilon: float = 1e-6, backend="numpy"):
        super().__init__()
        self._forward = forward
        self._jacobian = jacobian
        self._vjp = vjp
        self.epsilon = epsilon
        self.backend = get_backend(backend)

    def forward(self, x: Array) -> Array:
        if getattr(self.backend, "name", None) == "torch":
            input_is_tensor = self.backend.is_tensor(x)
            x_arg = self.backend.tensor(x)
            result = self._forward(x_arg)
            if input_is_tensor:
                return result
            return np.asarray(self.backend.to_numpy(result), dtype=float).reshape(-1)
        return np.asarray(self._forward(np.asarray(x, dtype=float)), dtype=float)

    def jacobian(self, x: Array) -> Array:
        if self._jacobian is not None:
            if getattr(self.backend, "name", None) == "torch":
                x_arg = self.backend.tensor(x)
                return np.asarray(self.backend.to_numpy(self._jacobian(x_arg)), dtype=float)
            return np.asarray(self._jacobian(np.asarray(x, dtype=float)), dtype=float)
        if getattr(self.backend, "name", None) == "torch":
            return np.asarray(self.backend.jacobian(self._forward, x), dtype=float)
        x = np.asarray(x, dtype=float)
        y0 = self.forward(x)
        jac = np.zeros((y0.size, x.size), dtype=float)
        for k in range(x.size):
            delta = np.zeros_like(x)
            delta[k] = self.epsilon
            jac[:, k] = (self.forward(x + delta) - self.forward(x - delta)) / (2 * self.epsilon)
        return jac

    def vjp(self, x: Array, cotangent: Array) -> Array:
        if self._vjp is not None:
            if getattr(self.backend, "name", None) == "torch":
                x_arg = self.backend.tensor(x)
                cotangent_arg = self.backend.tensor(cotangent, like=x_arg)
                return np.asarray(self.backend.to_numpy(self._vjp(x_arg, cotangent_arg)), dtype=float)
            return np.asarray(self._vjp(np.asarray(x, dtype=float), np.asarray(cotangent, dtype=float)), dtype=float)
        if getattr(self.backend, "name", None) == "torch":
            return np.asarray(self.backend.vjp(self._forward, x, cotangent), dtype=float)
        return self.jacobian(x).T @ np.asarray(cotangent, dtype=float)


Linear = LinearProduction
CobbDouglas = CobbDouglasProduction
