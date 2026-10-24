from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from .types import Array, as_array


@dataclass(frozen=True)
class Goods:
    """Finite-dimensional goods space with named coordinates."""

    names: tuple[str, ...]

    def __init__(self, names: Iterable[str]):
        names_tuple = tuple(names)
        if not names_tuple:
            raise ValueError("Goods must contain at least one good")
        if len(set(names_tuple)) != len(names_tuple):
            raise ValueError("Goods names must be unique")
        object.__setattr__(self, "names", names_tuple)
        object.__setattr__(self, "_index", {name: i for i, name in enumerate(names_tuple)})

    def __len__(self) -> int:
        return len(self.names)

    @property
    def n_goods(self) -> int:
        return len(self.names)

    def index(self, good: str | int) -> int:
        if isinstance(good, int):
            if good < 0 or good >= len(self):
                raise IndexError(good)
            return good
        return self._index[good]

    def zeros(self) -> Array:
        return np.zeros(len(self), dtype=float)

    def ones(self) -> Array:
        return np.ones(len(self), dtype=float)

    def bundle(self, values: Mapping[str, float] | Sequence[float] | float | Array | None) -> Array:
        if values is None:
            return self.zeros()
        if isinstance(values, Mapping):
            out = self.zeros()
            for good, value in values.items():
                out[self.index(good)] = float(value)
            return out
        return as_array(values, length=len(self))

    def mask(self, values: Iterable[str] | Mapping[str, bool] | Sequence[bool] | Array | None) -> Array:
        if values is None:
            return np.ones(len(self), dtype=bool)
        if isinstance(values, Mapping):
            out = np.zeros(len(self), dtype=bool)
            for good, allowed in values.items():
                out[self.index(good)] = bool(allowed)
            return out
        if all(isinstance(v, str) for v in values):  # type: ignore[arg-type]
            out = np.zeros(len(self), dtype=bool)
            for good in values:  # type: ignore[assignment]
                out[self.index(good)] = True
            return out
        return np.asarray(values, dtype=bool).reshape(-1)

    def to_dict(self, bundle: Array) -> dict[str, float]:
        arr = as_array(bundle, length=len(self))
        return {name: float(arr[i]) for i, name in enumerate(self.names)}
