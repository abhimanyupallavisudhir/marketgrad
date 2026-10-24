from __future__ import annotations

import numpy as np

from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import Array, EdgeId
from marketgrad.functions.autodiff import get_backend


class ForwardFixedPointSolver:
    def __init__(
        self,
        method: str = "damped_picard",
        *,
        max_iterations: int = 10_000,
        tolerance: float = 1e-10,
        damping: float = 0.5,
        backend=None,
    ):
        self.method = method
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.damping = damping
        self.backend = get_backend(backend)

    def solve(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        initial_state: EconomyState | None = None,
    ) -> EconomyState:
        x = self._initial_x(graph, initial_state)
        if self.method in {"picard", "damped_picard"}:
            x, iterations, converged, residual_norm = self._picard(graph, shares, x)
        elif self.method == "anderson":
            x, iterations, converged, residual_norm = self._anderson(graph, shares, x)
        elif self.method == "newton":
            x, iterations, converged, residual_norm = self._newton(graph, shares, x)
        elif self.method == "broyden":
            x, iterations, converged, residual_norm = self._broyden(graph, shares, x)
        else:
            raise ValueError(f"unknown fixed-point method {self.method!r}")
        f_x, y, q = fixed_point_map(graph, x, shares, backend=self.backend)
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

    def _picard(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        x: dict[str, Array],
    ) -> tuple[dict[str, Array], int, bool, float]:
        damping = 1.0 if self.method == "picard" else self.damping
        converged = False
        residual_norm = np.inf
        iterations = 0
        for iterations in range(1, self.max_iterations + 1):
            f_x, _, _ = fixed_point_map(graph, x, shares, backend=self.backend)
            residual_norm = _residual_norm(graph, x, f_x)
            if residual_norm <= self.tolerance:
                x = f_x
                converged = True
                break
            x = _blend_nonnegative(graph, x, f_x, damping)
        return x, iterations, converged, residual_norm

    def _anderson(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        x: dict[str, Array],
    ) -> tuple[dict[str, Array], int, bool, float]:
        depth = 5
        g_history: list[Array] = []
        r_history: list[Array] = []
        x_flat = _flatten(graph, x)
        converged = False
        residual_norm = np.inf
        iterations = 0
        for iterations in range(1, self.max_iterations + 1):
            g, _, _ = fixed_point_map(graph, _unflatten(graph, x_flat), shares, backend=self.backend)
            g_flat = _flatten(graph, g)
            residual = g_flat - x_flat
            residual_norm = float(np.linalg.norm(residual))
            if residual_norm <= self.tolerance:
                x_flat = g_flat
                converged = True
                break
            g_history.append(g_flat.copy())
            r_history.append(residual.copy())
            g_history = g_history[-depth:]
            r_history = r_history[-depth:]
            if len(r_history) == 1:
                candidate = x_flat + self.damping * residual
            else:
                residual_matrix = np.column_stack(r_history)
                ones = np.ones((1, residual_matrix.shape[1]), dtype=float)
                augmented = np.vstack([residual_matrix, ones])
                target = np.zeros(residual_matrix.shape[0] + 1, dtype=float)
                target[-1] = 1.0
                weights, *_ = np.linalg.lstsq(augmented, target, rcond=None)
                candidate = np.column_stack(g_history) @ weights
                candidate = (1.0 - self.damping) * x_flat + self.damping * candidate
            x_flat = np.maximum(candidate, 0.0)
        return _unflatten(graph, x_flat), iterations, converged, residual_norm

    def _newton(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        x: dict[str, Array],
    ) -> tuple[dict[str, Array], int, bool, float]:
        x_flat = _flatten(graph, x)
        converged = False
        residual_norm = np.inf
        iterations = 0
        for iterations in range(1, self.max_iterations + 1):
            x_dict = _unflatten(graph, x_flat)
            f_x, y, _ = fixed_point_map(graph, x_dict, shares, backend=self.backend)
            residual = _flatten(graph, f_x) - x_flat
            residual_norm = float(np.linalg.norm(residual))
            if residual_norm <= self.tolerance:
                converged = True
                break
            jacobian = fixed_point_jacobian(graph, x_dict, y, shares, backend=self.backend) - np.eye(x_flat.size)
            try:
                step = self.backend.to_numpy(self.backend.solve(jacobian, -residual))
            except np.linalg.LinAlgError:
                step, *_ = np.linalg.lstsq(jacobian, -residual, rcond=None)
            x_flat, residual_norm = self._line_search(graph, shares, x_flat, step, residual_norm)
        return _unflatten(graph, x_flat), iterations, converged, residual_norm

    def _broyden(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        x: dict[str, Array],
    ) -> tuple[dict[str, Array], int, bool, float]:
        x_flat = _flatten(graph, x)
        residual = _fixed_point_residual_flat(graph, shares, x_flat, backend=self.backend)
        residual_norm = float(np.linalg.norm(residual))
        jacobian = -np.eye(x_flat.size)
        converged = residual_norm <= self.tolerance
        iterations = 0
        for iterations in range(1, self.max_iterations + 1):
            if residual_norm <= self.tolerance:
                converged = True
                break
            try:
                step = self.backend.to_numpy(self.backend.solve(jacobian, -residual))
            except np.linalg.LinAlgError:
                step, *_ = np.linalg.lstsq(jacobian, -residual, rcond=None)
            new_x, new_residual_norm = self._line_search(graph, shares, x_flat, step, residual_norm)
            new_residual = _fixed_point_residual_flat(graph, shares, new_x, backend=self.backend)
            s = new_x - x_flat
            y = new_residual - residual
            denom = float(s @ s)
            if denom > np.finfo(float).eps:
                jacobian = jacobian + np.outer(y - jacobian @ s, s) / denom
            x_flat = new_x
            residual = new_residual
            residual_norm = new_residual_norm
        return _unflatten(graph, x_flat), iterations, converged, residual_norm

    def _line_search(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        x_flat: Array,
        step: Array,
        residual_norm: float,
    ) -> tuple[Array, float]:
        scale = min(1.0, max(self.damping, 1e-3))
        best_x = x_flat
        best_norm = residual_norm
        for _ in range(20):
            candidate = np.maximum(x_flat + scale * step, 0.0)
            candidate_norm = float(np.linalg.norm(_fixed_point_residual_flat(graph, shares, candidate, backend=self.backend)))
            if candidate_norm < best_norm:
                return candidate, candidate_norm
            scale *= 0.5
        return best_x, best_norm


def fixed_point_map(
    graph: EconomyGraph,
    x: dict[str, Array],
    shares: dict[EdgeId, Array],
    *,
    backend=None,
) -> tuple[dict[str, Array], dict[str, Array], dict[EdgeId, Array]]:
    selected_backend = get_backend(backend)
    y = {node_id: selected_backend.to_numpy(node.production.forward(x[node_id])) for node_id, node in graph.nodes.items()}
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


def fixed_point_jacobian(
    graph: EconomyGraph,
    x: dict[str, Array],
    y: dict[str, Array],
    shares: dict[EdgeId, Array],
    *,
    backend=None,
) -> Array:
    selected_backend = get_backend(backend)
    n_nodes = len(graph.nodes)
    n_goods = graph.n_goods
    total = n_nodes * n_goods
    node_index = {node_id: i for i, node_id in enumerate(graph.nodes)}
    matrix = np.zeros((total, total), dtype=float)
    for edge in graph.edges:
        source_block = node_index[edge.source] * n_goods
        target_block = node_index[edge.target] * n_goods
        jac = selected_backend.to_numpy(graph.nodes[edge.source].production.jacobian(x[edge.source]))
        multiplier = np.asarray(shares[edge.id], dtype=float).copy()
        if edge.allowed_goods is not None:
            multiplier = np.where(edge.allowed_goods, multiplier, 0.0)
        if edge.capacity is not None:
            raw_flow = multiplier * y[edge.source]
            multiplier = np.where(raw_flow < edge.capacity, multiplier, 0.0)
        block = np.diag(multiplier) @ jac
        matrix[target_block : target_block + n_goods, source_block : source_block + n_goods] += block
    return matrix


def _residual_norm(graph: EconomyGraph, x: dict[str, Array], f_x: dict[str, Array]) -> float:
    return float(np.linalg.norm(_flatten(graph, {node: f_x[node] - x[node] for node in graph.nodes})))


def _blend_nonnegative(
    graph: EconomyGraph,
    x: dict[str, Array],
    f_x: dict[str, Array],
    damping: float,
) -> dict[str, Array]:
    return {node: np.maximum((1.0 - damping) * x[node] + damping * f_x[node], 0.0) for node in graph.nodes}


def _fixed_point_residual_flat(graph: EconomyGraph, shares: dict[EdgeId, Array], x_flat: Array, *, backend=None) -> Array:
    x = _unflatten(graph, x_flat)
    f_x, _, _ = fixed_point_map(graph, x, shares, backend=backend)
    return _flatten(graph, f_x) - x_flat


def _flatten(graph: EconomyGraph, values: dict[str, Array]) -> Array:
    if not values:
        return np.array([], dtype=float)
    return np.concatenate([np.asarray(values[node], dtype=float).reshape(-1) for node in graph.nodes])


def _unflatten(graph: EconomyGraph, flat: Array) -> dict[str, Array]:
    n_goods = graph.n_goods
    return {
        node: np.asarray(flat[index * n_goods : (index + 1) * n_goods], dtype=float).copy()
        for index, node in enumerate(graph.nodes)
    }
