from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from .edge import Edge
from .goods import Goods
from .node import Node
from .types import Array, EdgeId, NodeId


@dataclass
class GraphTopology:
    order: list[NodeId]
    is_acyclic: bool
    strongly_connected_components: list[list[NodeId]]


class EconomyGraph:
    def __init__(self, goods: Goods | Iterable[str]):
        self.goods = goods if isinstance(goods, Goods) else Goods(goods)
        self.nodes: dict[NodeId, Node] = {}
        self.edges: list[Edge] = []
        self.resources: dict[NodeId, Array] = {}
        self.topology: GraphTopology | None = None

    @property
    def n_goods(self) -> int:
        return len(self.goods)

    def add_node(
        self,
        node_or_id: Node | NodeId,
        production=None,
        utility=None,
        *,
        owner=None,
        resource=None,
        metadata: dict | None = None,
    ) -> Node:
        if isinstance(node_or_id, Node):
            node = node_or_id
        else:
            if production is None:
                raise ValueError("production is required when adding a node by id")
            node = Node(str(node_or_id), production=production, utility=utility, owner=owner, metadata=metadata or {})
        if node.id in self.nodes:
            raise ValueError(f"duplicate node id {node.id!r}")
        self._bind_function(node.production)
        if node.utility is not None:
            self._bind_function(node.utility)
        self.nodes[node.id] = node
        self.resources[node.id] = self.goods.bundle(resource)
        self.topology = None
        return node

    def add_edge(
        self,
        source: NodeId,
        target: NodeId,
        *,
        allowed_goods=None,
        capacity=None,
        transport_cost=None,
        metadata: dict | None = None,
    ) -> Edge:
        if source not in self.nodes:
            raise KeyError(f"unknown source node {source!r}")
        if target not in self.nodes:
            raise KeyError(f"unknown target node {target!r}")
        if (source, target) in self.edge_ids:
            raise ValueError(f"duplicate edge {(source, target)!r}")
        allowed = None if allowed_goods is None else self.goods.mask(allowed_goods)
        edge = Edge(
            source=source,
            target=target,
            allowed_goods=allowed,
            capacity=None if capacity is None else self.goods.bundle(capacity),
            transport_cost=None if transport_cost is None else self.goods.bundle(transport_cost),
            metadata=metadata or {},
        )
        self.edges.append(edge)
        self.topology = None
        return edge

    def add_resource(self, node: NodeId, bundle) -> None:
        if node not in self.nodes:
            raise KeyError(node)
        self.resources[node] = self.resources[node] + self.goods.bundle(bundle)

    @property
    def edge_ids(self) -> list[EdgeId]:
        return [edge.id for edge in self.edges]

    def edge(self, edge_id: EdgeId) -> Edge:
        for edge in self.edges:
            if edge.id == edge_id:
                return edge
        raise KeyError(edge_id)

    def out_edges(self, node: NodeId) -> list[Edge]:
        return [edge for edge in self.edges if edge.source == node]

    def in_edges(self, node: NodeId) -> list[Edge]:
        return [edge for edge in self.edges if edge.target == node]

    def out_neighbors(self, node: NodeId) -> list[NodeId]:
        return [edge.target for edge in self.out_edges(node)]

    def in_neighbors(self, node: NodeId) -> list[NodeId]:
        return [edge.source for edge in self.in_edges(node)]

    def is_acyclic(self) -> bool:
        return self._compute_topology().is_acyclic

    def topological_order(self) -> list[NodeId]:
        topo = self._compute_topology()
        if not topo.is_acyclic:
            raise ValueError("graph contains a cycle")
        return list(topo.order)

    def reverse_topological_order(self) -> list[NodeId]:
        return list(reversed(self.topological_order()))

    def strongly_connected_components(self) -> list[list[NodeId]]:
        return [list(component) for component in self._compute_topology().strongly_connected_components]

    def zero_node_dict(self) -> dict[NodeId, Array]:
        return {node_id: self.goods.zeros() for node_id in self.nodes}

    def _bind_function(self, fn) -> None:
        bind = getattr(fn, "bind_goods", None)
        if callable(bind):
            bind(self.goods)

    def _compute_topology(self) -> GraphTopology:
        if self.topology is not None:
            return self.topology
        indegree = {node: 0 for node in self.nodes}
        adjacency = {node: [] for node in self.nodes}
        for edge in self.edges:
            adjacency[edge.source].append(edge.target)
            indegree[edge.target] += 1
        queue = [node for node, degree in indegree.items() if degree == 0]
        order: list[NodeId] = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for target in adjacency[node]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        sccs = self._tarjan_scc(adjacency)
        self.topology = GraphTopology(order=order, is_acyclic=len(order) == len(self.nodes), strongly_connected_components=sccs)
        return self.topology

    def _tarjan_scc(self, adjacency: Mapping[NodeId, list[NodeId]]) -> list[list[NodeId]]:
        index = 0
        stack: list[NodeId] = []
        indices: dict[NodeId, int] = {}
        lowlinks: dict[NodeId, int] = {}
        on_stack: set[NodeId] = set()
        components: list[list[NodeId]] = []

        def visit(node: NodeId) -> None:
            nonlocal index
            indices[node] = index
            lowlinks[node] = index
            index += 1
            stack.append(node)
            on_stack.add(node)
            for target in adjacency[node]:
                if target not in indices:
                    visit(target)
                    lowlinks[node] = min(lowlinks[node], lowlinks[target])
                elif target in on_stack:
                    lowlinks[node] = min(lowlinks[node], indices[target])
            if lowlinks[node] == indices[node]:
                component: list[NodeId] = []
                while True:
                    member = stack.pop()
                    on_stack.remove(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(component)

        for node in self.nodes:
            if node not in indices:
                visit(node)
        return components

    def copy_shares(self, shares: Mapping[EdgeId, Array]) -> dict[EdgeId, Array]:
        return {edge_id: np.asarray(value, dtype=float).copy() for edge_id, value in shares.items()}
