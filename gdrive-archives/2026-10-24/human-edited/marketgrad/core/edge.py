from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import Array, NodeId


@dataclass
class Edge:
    source: NodeId
    target: NodeId
    allowed_goods: Array | None = None
    capacity: Array | None = None
    transport_cost: Array | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> tuple[NodeId, NodeId]:
        return (self.source, self.target)
