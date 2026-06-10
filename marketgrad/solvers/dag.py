from __future__ import annotations

import numpy as np

from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import Array, EdgeId, NodeId
from marketgrad.functions.autodiff import get_backend


def _zero_dict(graph: EconomyGraph) -> dict[NodeId, Array]:
    return {node_id: graph.goods.zeros() for node_id in graph.nodes}


class DagForwardSolver:
    def __init__(self, *, backend=None):
        self.backend = get_backend(backend)

    def solve(self, graph: EconomyGraph, shares: dict[EdgeId, Array], initial_state: EconomyState | None = None) -> EconomyState:
        order = graph.topological_order()
        x = _zero_dict(graph)
        y = _zero_dict(graph)
        q = {edge.id: graph.goods.zeros() for edge in graph.edges}
        for node_id in order:
            incoming = graph.goods.zeros()
            for edge in graph.in_edges(node_id):
                incoming += q[edge.id]
            x[node_id] = graph.resources[node_id].copy() + incoming
            y[node_id] = self.backend.to_numpy(graph.nodes[node_id].production.forward(x[node_id]))
            for edge in graph.out_edges(node_id):
                share = np.asarray(shares[edge.id], dtype=float)
                flow = share * y[node_id]
                if edge.allowed_goods is not None:
                    flow = np.where(edge.allowed_goods, flow, 0.0)
                if edge.capacity is not None:
                    flow = np.minimum(flow, edge.capacity)
                q[edge.id] = np.maximum(flow, 0.0)
        residual = physical_feasibility_residual(graph, y, q)
        return EconomyState(
            x=x,
            y=y,
            q=q,
            shares={edge_id: value.copy() for edge_id, value in shares.items()},
            diagnostics={
                "forward_residual_norm": residual,
                "forward_iterations": 1,
                "converged": True,
                "acyclic": True,
            },
        )


class DagBackwardAdjointSolver:
    def __init__(self, welfare_weights: dict[NodeId, float] | None = None, *, backend=None):
        self.welfare_weights = welfare_weights or {}
        self.backend = get_backend(backend)

    def solve(self, graph: EconomyGraph, state: EconomyState, shares: dict[EdgeId, Array] | None = None) -> EconomyState:
        if shares is None:
            if state.shares is None:
                raise ValueError("shares are required for the DAG backward pass")
            shares = state.shares
        input_values = _zero_dict(graph)
        output_values = _zero_dict(graph)
        for node_id in graph.reverse_topological_order():
            node = graph.nodes[node_id]
            weight = self.welfare_weights.get(node_id, 1.0)
            grad_y = graph.goods.zeros()
            grad_x = graph.goods.zeros()
            if node.utility is not None:
                grad_y += weight * self.backend.to_numpy(node.utility.grad_y(state.x[node_id], state.y[node_id]))
                grad_x += weight * self.backend.to_numpy(node.utility.grad_x(state.x[node_id], state.y[node_id]))
            routed_value = graph.goods.zeros()
            for edge in graph.out_edges(node_id):
                routed_value += np.asarray(shares[edge.id], dtype=float) * input_values[edge.target]
            output_values[node_id] = grad_y + routed_value
            input_values[node_id] = grad_x + self.backend.to_numpy(node.production.vjp(state.x[node_id], output_values[node_id]))
        state.input_values = input_values
        state.output_values = output_values
        state.prices = input_values
        return state


class DagForwardBackwardSolver:
    def __init__(self, welfare_weights: dict[NodeId, float] | None = None, *, backend=None):
        self.forward_solver = DagForwardSolver(backend=backend)
        self.backward_solver = DagBackwardAdjointSolver(welfare_weights=welfare_weights, backend=backend)

    def solve(self, graph: EconomyGraph, shares: dict[EdgeId, Array]) -> EconomyState:
        state = self.forward_solver.solve(graph, shares)
        return self.backward_solver.solve(graph, state, shares)


def physical_feasibility_residual(graph: EconomyGraph, y: dict[NodeId, Array], q: dict[EdgeId, Array]) -> float:
    residuals = []
    for node_id in graph.nodes:
        outgoing_edges = graph.out_edges(node_id)
        if not outgoing_edges:
            continue
        outgoing = graph.goods.zeros()
        for edge in outgoing_edges:
            outgoing += q[edge.id]
        residuals.append(np.linalg.norm(outgoing - y[node_id]))
    if not residuals:
        return 0.0
    return float(np.linalg.norm(residuals))
