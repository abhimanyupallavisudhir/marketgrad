from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import AgentId, Array, EdgeId, NodeId


@dataclass
class EconomyState:
    x: dict[NodeId, Array]
    y: dict[NodeId, Array]
    q: dict[EdgeId, Array]
    shares: dict[EdgeId, Array] | None = None
    input_values: dict[NodeId, Array] | None = None
    output_values: dict[NodeId, Array] | None = None
    prices: dict[NodeId, Array] | None = None
    wealths: dict[AgentId, float] | None = None
    inventories: dict[AgentId, Array] | None = None
    bids: dict[EdgeId, Array] | None = None
    multipliers: dict[str, Any] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
