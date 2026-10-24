from __future__ import annotations

from typing import TypeAlias

import numpy as np

Array: TypeAlias = np.ndarray
NodeId: TypeAlias = str
AgentId: TypeAlias = str
EdgeId: TypeAlias = tuple[NodeId, NodeId]


def as_array(value, *, length: int | None = None, dtype=float) -> Array:
    arr = np.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        if length is None:
            return arr.reshape(1)
        return np.full(length, float(arr), dtype=dtype)
    arr = arr.astype(dtype, copy=False).reshape(-1)
    if length is not None and arr.size != length:
        raise ValueError(f"expected vector of length {length}, got {arr.size}")
    return arr
