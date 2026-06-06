from __future__ import annotations

import numpy as np

from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import Array, EdgeId


class ForwardFixedPointSolver:
    def __init__(
        self,
        method: str = "damped_picard",
        *,
        max_iterations: int = 10_000,
        tolerance: float = 1e-10,
        damping: float = 0.5,
    ):
        self.method = method
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.damping = damping

    def solve(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        initial_state: EconomyState | None = None,
    ) -> EconomyState:
        x = self._initial_x(graph, initial_state)
        damping = 1.0 if self.method == "picard" else self.damping
        converged = False
        residual_norm = np.inf
        iterations = 0
        for iterations in range(1, self.max_iterations + 1):
            f_x, y, q = fixed_point_map(graph, x, shares)
            residual = {node: f_x[node] - x[node] for node in graph.nodes}
            residual_norm = float(np.linalg.norm(_flatten(graph, residual)))
            if residual_norm <= self.tolerance:
                x = f_x
                converged = True
                break
            x = {node: np.maximum((1.0 - damping) * x[node] + damping * f_x[node], 0.0) for node in graph.nodes}
        f_x, y, q = fixed_point_map(graph, x, shares)
        residual_norm = float(np.linalg.norm(_flatten(graph, {node: f_x[node] - x[node] for node in graph.nodes})))
        state = EconomyState(
            x=x,
            y=y,
            q=q,
            shares={edge_id: value.copy() for edge_id, value in shares.items()},
            diagnostics={
                "forward_residual_norm": residual_norm,
                "forward_iterations": iterations,
                "converged": converged or residual_norm <= self.tolerance,
                "acyclic": False,
                "fixed_point_method": self.method,
            },
        )
        return state

    def _initial_x(self, graph: EconomyGraph, initial_state: EconomyState | None) -> dict[str, Array]:
        if initial_state is not None:
            return {node: np.asarray(initial_state.x[node], dtype=float).copy() for node in graph.nodes}
        return {node: graph.resources[node].copy() for node in graph.nodes}


def fixed_point_map(
    graph: EconomyGraph,
    x: dict[str, Array],
    shares: dict[EdgeId, Array],
) -> tuple[dict[str, Array], dict[str, Array], dict[EdgeId, Array]]:
    y = {node_id: np.asarray(node.production.forward(x[node_id]), dtype=float) for node_id, node in graph.nodes.items()}
    q: dict[EdgeId, Array] = {}
    incoming = {node_id: graph.resources[node_id].copy() for node_id in graph.nodes}
    for edge in graph.edges:
        flow = np.asarray(shares[edge.id], dtype=float) * y[edge.source]
        if edge.allowed_goods is not None:
            flow = np.where(edge.allowed_goods, flow, 0.0)
        if edge.capacity is not None:
            flow = np.minimum(flow, edge.capacity)
        flow = np.maximum(flow, 0.0)
        q[edge.id] = flow
        incoming[edge.target] += flow
    return incoming, y, q


def _flatten(graph: EconomyGraph, values: dict[str, Array]) -> Array:
    if not values:
        return np.array([], dtype=float)
    return np.concatenate([np.asarray(values[node], dtype=float).reshape(-1) for node in graph.nodes])
