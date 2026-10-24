from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import Any

from .types import AgentId, Array, NodeId


@dataclass
class Agent:
    id: AgentId = ""
    wealth: float = 0.0
    inventory: Array | None = None
    utility: object | None = None
    owned_nodes: list[NodeId] = field(default_factory=list)
    owned_resources: Array | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _: KW_ONLY
    budget: float | None = None
