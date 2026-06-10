from __future__ import annotations

import numpy as np

from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import Array, EdgeId, NodeId
from marketgrad.functions.autodiff import get_backend
from marketgrad.solvers.linear import solve_linear_system_result


class AdjointSolver:
    def __init__(
        self,
        method: str = "direct",
        *,
        max_iterations: int = 10_000,
        tolerance: float = 1e-10,
        welfare_weights: dict[NodeId, float] | None = None,
        backend=None,
    ):
        self.method = method
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.welfare_weights = welfare_weights or {}
        self.backend = get_backend(backend)

    def solve(
        self,
        graph: EconomyGraph,
        state: EconomyState,
        shares: dict[EdgeId, Array] | None = None,
        output_value_offsets: dict[NodeId, Array] | None = None,
    ) -> EconomyState:
        if shares is None:
            if state.shares is None:
                raise ValueError("shares are required for cyclic adjoints")
            shares = state.shares
        matrix = cyclic_jacobian_f_map(graph, state, shares, backend=self.backend)
        rhs = cyclic_welfare_gradient(
            graph,
            state,
            welfare_weights=self.welfare_weights,
            output_value_offsets=output_value_offsets,
            backend=self.backend,
        )
        system = np.eye(rhs.size) - matrix.T
        if self.method in {"direct", "cg", "gmres", "bicgstab", "implicit_autodiff"}:
            result = solve_linear_system_result(
                system,
                rhs,
                method=self.method,
                max_iterations=self.max_iterations,
                tolerance=self.tolerance,
                backend=self.backend,
            )
            flat_lambda = result.x
            iterations = result.iterations
            converged = result.converged
        elif self.method == "fixed_point":
            flat_lambda, iterations, converged = self._fixed_point_solve(matrix, rhs)
        else:
            raise ValueError(f"unknown adjoint solver method {self.method!r}")
        residual = system @ flat_lambda - rhs
        input_values = unflatten_node_values(graph, flat_lambda)
        output_values = {}
        for node_id, node in graph.nodes.items():
            output_values[node_id] = self.backend.to_numpy(node.utility.grad_y(state.x[node_id], state.y[node_id])) if node.utility is not None else graph.goods.zeros()
            if output_value_offsets is not None:
                output_values[node_id] = output_values[node_id] + np.asarray(output_value_offsets.get(node_id, graph.goods.zeros()), dtype=float)
        state.input_values = input_values
        state.output_values = output_values
        state.prices = input_values
        state.diagnostics.update(
            {
                "adjoint_residual_norm": float(np.linalg.norm(residual)),
                "adjoint_iterations": iterations,
                "condition_estimate": float(np.linalg.cond(system)) if system.size else 0.0,
                "converged": bool(state.diagnostics.get("converged", True) and converged),
                "adjoint_method": self.method,
            }
        )
        return state

    def _fixed_point_solve(self, matrix: Array, rhs: Array) -> tuple[Array, int, bool]:
        lam = np.zeros_like(rhs)
        converged = False
        for iteration in range(1, self.max_iterations + 1):
            new_lam = rhs + matrix.T @ lam
            if np.linalg.norm(new_lam - lam) <= self.tolerance:
                lam = new_lam
                converged = True
                break
            lam = new_lam
        else:
            iteration = self.max_iterations
        return lam, iteration, converged


def cyclic_jacobian_f_map(graph: EconomyGraph, state: EconomyState, shares: dict[EdgeId, Array], *, backend=None) -> Array:
    selected_backend = get_backend(backend)
    n_nodes = len(graph.nodes)
    n_goods = graph.n_goods
    total = n_nodes * n_goods
    node_index = {node_id: i for i, node_id in enumerate(graph.nodes)}
    matrix = np.zeros((total, total), dtype=float)
    for edge in graph.edges:
        source_block = node_index[edge.source] * n_goods
        target_block = node_index[edge.target] * n_goods
        jac = selected_backend.to_numpy(graph.nodes[edge.source].production.jacobian(state.x[edge.source]))
        share = np.diag(np.asarray(shares[edge.id], dtype=float))
        block = share @ jac
        matrix[target_block : target_block + n_goods, source_block : source_block + n_goods] += block
    return matrix


def cyclic_welfare_gradient(
    graph: EconomyGraph,
    state: EconomyState,
    *,
    welfare_weights: dict[NodeId, float] | None = None,
    output_value_offsets: dict[NodeId, Array] | None = None,
    backend=None,
) -> Array:
    selected_backend = get_backend(backend)
    parts = []
    welfare_weights = welfare_weights or {}
    for node_id, node in graph.nodes.items():
        weight = welfare_weights.get(node_id, 1.0)
        grad = graph.goods.zeros()
        if node.utility is not None:
            grad += weight * selected_backend.to_numpy(node.utility.grad_x(state.x[node_id], state.y[node_id]))
            grad_y = weight * selected_backend.to_numpy(node.utility.grad_y(state.x[node_id], state.y[node_id]))
        else:
            grad_y = graph.goods.zeros()
        if output_value_offsets is not None:
            grad_y = grad_y + np.asarray(output_value_offsets.get(node_id, graph.goods.zeros()), dtype=float)
        grad += selected_backend.to_numpy(node.production.vjp(state.x[node_id], grad_y))
        parts.append(grad)
    return np.concatenate(parts) if parts else np.array([], dtype=float)


def unflatten_node_values(graph: EconomyGraph, flat: Array) -> dict[NodeId, Array]:
    n_goods = graph.n_goods
    out = {}
    for index, node_id in enumerate(graph.nodes):
        out[node_id] = np.asarray(flat[index * n_goods : (index + 1) * n_goods], dtype=float)
    return out
