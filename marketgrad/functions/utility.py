from __future__ import annotations

from typing import Protocol

import numpy as np

from marketgrad.core.goods import Goods
from marketgrad.core.types import Array, as_array
from marketgrad.functions.autodiff import get_backend


class UtilityFunction(Protocol):
    def value(self, x: Array, y: Array) -> float: ...
    def grad_x(self, x: Array, y: Array) -> Array: ...
    def grad_y(self, x: Array, y: Array) -> Array: ...


class BindableUtility:
    def __init__(self) -> None:
        self.goods: Goods | None = None

    def bind_goods(self, goods: Goods) -> None:
        self.goods = goods
        self._on_bind(goods)

    def _bundle(self, spec, length: int) -> Array:
        if self.goods is not None:
            return self.goods.bundle(spec)
        return as_array(spec, length=length)

    def _on_bind(self, goods: Goods) -> None:
        pass


class ZeroUtility(BindableUtility):
    def value(self, x: Array, y: Array) -> float:
        return 0.0

    def grad_x(self, x: Array, y: Array) -> Array:
        return np.zeros_like(np.asarray(x, dtype=float))

    def grad_y(self, x: Array, y: Array) -> Array:
        return np.zeros_like(np.asarray(y, dtype=float))


class LinearUtility(BindableUtility):
    def __init__(self, input_weights=None, output_weights=None):
        super().__init__()
        self.input_spec = input_weights
        self.output_spec = output_weights
        self.input_weights: Array | None = None
        self.output_weights: Array | None = None

    def _on_bind(self, goods: Goods) -> None:
        self.input_weights = goods.bundle(self.input_spec)
        self.output_weights = goods.bundle(self.output_spec)

    def _weights(self, x: Array, y: Array) -> tuple[Array, Array]:
        wx = self.input_weights if self.input_weights is not None else as_array(0.0 if self.input_spec is None else self.input_spec, length=np.asarray(x).size)
        wy = self.output_weights if self.output_weights is not None else as_array(0.0 if self.output_spec is None else self.output_spec, length=np.asarray(y).size)
        return wx, wy

    def value(self, x: Array, y: Array) -> float:
        wx, wy = self._weights(x, y)
        return float(wx @ np.asarray(x, dtype=float) + wy @ np.asarray(y, dtype=float))

    def grad_x(self, x: Array, y: Array) -> Array:
        return self._weights(x, y)[0].copy()

    def grad_y(self, x: Array, y: Array) -> Array:
        return self._weights(x, y)[1].copy()


class LogUtility(BindableUtility):
    def __init__(self, input_weights=None, output_weights=None, *, epsilon: float = 1e-12):
        super().__init__()
        self.input_spec = input_weights
        self.output_spec = output_weights
        self.epsilon = epsilon
        self.input_weights: Array | None = None
        self.output_weights: Array | None = None

    def _on_bind(self, goods: Goods) -> None:
        self.input_weights = goods.bundle(self.input_spec)
        self.output_weights = goods.bundle(self.output_spec)

    def _weights(self, x: Array, y: Array) -> tuple[Array, Array]:
        wx = self.input_weights if self.input_weights is not None else as_array(0.0 if self.input_spec is None else self.input_spec, length=np.asarray(x).size)
        wy = self.output_weights if self.output_weights is not None else as_array(0.0 if self.output_spec is None else self.output_spec, length=np.asarray(y).size)
        return wx, wy

    def value(self, x: Array, y: Array) -> float:
        x_arr = np.maximum(np.asarray(x, dtype=float), 0.0)
        y_arr = np.maximum(np.asarray(y, dtype=float), 0.0)
        wx, wy = self._weights(x_arr, y_arr)
        return float(np.sum(wx * np.log(x_arr + self.epsilon)) + np.sum(wy * np.log(y_arr + self.epsilon)))

    def grad_x(self, x: Array, y: Array) -> Array:
        wx, _ = self._weights(x, y)
        return wx / (np.maximum(np.asarray(x, dtype=float), 0.0) + self.epsilon)

    def grad_y(self, x: Array, y: Array) -> Array:
        _, wy = self._weights(x, y)
        return wy / (np.maximum(np.asarray(y, dtype=float), 0.0) + self.epsilon)


class CESUtility(BindableUtility):
    def __init__(self, input_weights=None, output_weights=None, *, rho: float = 0.5, epsilon: float = 1e-12):
        super().__init__()
        self.input_spec = input_weights
        self.output_spec = output_weights
        self.rho = rho
        self.epsilon = epsilon
        self.input_weights: Array | None = None
        self.output_weights: Array | None = None

    def _on_bind(self, goods: Goods) -> None:
        self.input_weights = goods.bundle(self.input_spec)
        self.output_weights = goods.bundle(self.output_spec)

    def _weights(self, value, spec, length) -> Array:
        return value if value is not None else as_array(0.0 if spec is None else spec, length=length)

    def _ces_value(self, z: Array, weights: Array) -> float:
        z = np.maximum(np.asarray(z, dtype=float), 0.0) + self.epsilon
        if np.all(weights == 0):
            return 0.0
        if abs(self.rho) < 1e-12:
            return float(np.exp(np.sum(weights * np.log(z)) / max(np.sum(weights), self.epsilon)))
        return float(np.sum(weights * z**self.rho) ** (1.0 / self.rho))

    def _ces_grad(self, z: Array, weights: Array) -> Array:
        z = np.maximum(np.asarray(z, dtype=float), 0.0) + self.epsilon
        if np.all(weights == 0):
            return np.zeros_like(z)
        if abs(self.rho) < 1e-12:
            val = self._ces_value(z, weights)
            return val * weights / max(np.sum(weights), self.epsilon) / z
        total = np.sum(weights * z**self.rho)
        if total <= 0:
            return np.zeros_like(z)
        return total ** (1.0 / self.rho - 1.0) * weights * z ** (self.rho - 1.0)

    def value(self, x: Array, y: Array) -> float:
        wx = self._weights(self.input_weights, self.input_spec, np.asarray(x).size)
        wy = self._weights(self.output_weights, self.output_spec, np.asarray(y).size)
        return self._ces_value(x, wx) + self._ces_value(y, wy)

    def grad_x(self, x: Array, y: Array) -> Array:
        return self._ces_grad(x, self._weights(self.input_weights, self.input_spec, np.asarray(x).size))

    def grad_y(self, x: Array, y: Array) -> Array:
        return self._ces_grad(y, self._weights(self.output_weights, self.output_spec, np.asarray(y).size))


class OutputDisutility(LinearUtility):
    def __init__(self, output_weights=None):
        super().__init__(input_weights=None, output_weights=None)
        self.disutility_spec = output_weights

    def _on_bind(self, goods: Goods) -> None:
        self.input_weights = goods.zeros()
        self.output_weights = -goods.bundle(self.disutility_spec)


class UserUtility(BindableUtility):
    def __init__(self, value, grad_x=None, grad_y=None, *, epsilon: float = 1e-6, backend="numpy"):
        super().__init__()
        self._value = value
        self._grad_x = grad_x
        self._grad_y = grad_y
        self.epsilon = epsilon
        self.backend = get_backend(backend)

    def value(self, x: Array, y: Array) -> float:
        if getattr(self.backend, "name", None) == "torch":
            input_is_tensor = self.backend.is_tensor(x) or self.backend.is_tensor(y)
            x_arg = self.backend.tensor(x)
            y_arg = self.backend.tensor(y, like=x_arg)
            result = self._value(x_arg, y_arg)
            if input_is_tensor:
                return result
            return float(np.asarray(self.backend.to_numpy(result), dtype=float).reshape(-1)[0])
        return float(self._value(np.asarray(x, dtype=float), np.asarray(y, dtype=float)))

    def grad_x(self, x: Array, y: Array) -> Array:
        if self._grad_x is not None:
            if getattr(self.backend, "name", None) == "torch":
                x_arg = self.backend.tensor(x)
                y_arg = self.backend.tensor(y, like=x_arg)
                return np.asarray(self.backend.to_numpy(self._grad_x(x_arg, y_arg)), dtype=float)
            return np.asarray(self._grad_x(np.asarray(x, dtype=float), np.asarray(y, dtype=float)), dtype=float)
        if getattr(self.backend, "name", None) == "torch":
            y_arg = self.backend.tensor(y)
            return np.asarray(self.backend.grad(lambda x_arg: self._value(x_arg, y_arg), x), dtype=float)
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        for k in range(x.size):
            delta = np.zeros_like(x)
            delta[k] = self.epsilon
            out[k] = (self.value(x + delta, y) - self.value(x - delta, y)) / (2 * self.epsilon)
        return out

    def grad_y(self, x: Array, y: Array) -> Array:
        if self._grad_y is not None:
            if getattr(self.backend, "name", None) == "torch":
                x_arg = self.backend.tensor(x)
                y_arg = self.backend.tensor(y, like=x_arg)
                return np.asarray(self.backend.to_numpy(self._grad_y(x_arg, y_arg)), dtype=float)
            return np.asarray(self._grad_y(np.asarray(x, dtype=float), np.asarray(y, dtype=float)), dtype=float)
        if getattr(self.backend, "name", None) == "torch":
            x_arg = self.backend.tensor(x)
            return np.asarray(self.backend.grad(lambda y_arg: self._value(x_arg, y_arg), y), dtype=float)
        y = np.asarray(y, dtype=float)
        out = np.zeros_like(y)
        for k in range(y.size):
            delta = np.zeros_like(y)
            delta[k] = self.epsilon
            out[k] = (self.value(x, y + delta) - self.value(x, y - delta)) / (2 * self.epsilon)
        return out


CES = CESUtility
