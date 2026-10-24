from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .types import AgentId


@dataclass
class Node:
    id: str
    production: object
    utility: object | None = None
    owner: AgentId | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def resource(cls, id: str, bundle, *, owner: AgentId | None = None, metadata: dict | None = None):
        from marketgrad.functions.production import FixedResource

        return cls(id=id, production=FixedResource(bundle), owner=owner, metadata=metadata or {})

    @classmethod
    def factory(
        cls,
        id: str,
        production,
        *,
        utility=None,
        owner: AgentId | None = None,
        metadata: dict | None = None,
    ):
        return cls(id=id, production=production, utility=utility, owner=owner, metadata=metadata or {})

    @classmethod
    def consumer(cls, id: str, utility, *, owner: AgentId | None = None, metadata: dict | None = None):
        from marketgrad.functions.production import Sink

        return cls(id=id, production=Sink(), utility=utility, owner=owner, metadata=metadata or {})

    @classmethod
    def worker(
        cls,
        id: str,
        production=None,
        *,
        utility=None,
        owner: AgentId | None = None,
        metadata: dict | None = None,
    ):
        from marketgrad.functions.production import Identity

        return cls(id=id, production=production or Identity(), utility=utility, owner=owner, metadata=metadata or {})

    @classmethod
    def household(
        cls,
        id: str,
        production=None,
        *,
        utility=None,
        owner: AgentId | None = None,
        metadata: dict | None = None,
    ):
        from marketgrad.functions.production import Sink

        return cls(id=id, production=production or Sink(), utility=utility, owner=owner, metadata=metadata or {})

    @classmethod
    def firm(
        cls,
        id: str,
        production,
        *,
        utility=None,
        owner: AgentId | None = None,
        metadata: dict | None = None,
    ):
        return cls(id=id, production=production, utility=utility, owner=owner, metadata=metadata or {})
