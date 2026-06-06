from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import Array, NodeId

from .shares import total_welfare


@dataclass
class PrimalDualHistory:
    states: list[EconomyState] = field(default_factory=list)
    welfare: list[float] = field(default_factory=list)
    lagrangian: list[float] = field(default_factory=list)
    production_residuals: list[float] = field(default_factory=list)
    flow_residuals: list[float] = field(default_factory=list)
    input_residuals: list[float] = field(default_factory=list)
    dual_norms: list[float] = field(default_factory=list)
    primal_grad_norms: list[float] = field(default_factory=list)
    dual_grad_norms: list[float] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


class PrimalDualOptimizer:
    def __init__(
        self,
        graph: EconomyGraph,
        *,
        method: str = "augmented_lagrangian",
        enforce_nonnegativity: bool = True,
        allow_constraint_violation: bool = True,
        rho: float = 1.0,
        primal_lr: float = 1e-3,
        dual_lr: float = 1e-2,
        max_steps: int = 1000,
    ):
        self.graph = graph
        self.method = method
        self.enforce_nonnegativity = enforce_nonnegativity
        self.allow_constraint_violation = allow_constraint_violation
        self.rho = rho
        self.primal_lr = primal_lr
        self.dual_lr = dual_lr
        self.max_steps = max_steps

    def optimize(self, initial_state: EconomyState | None = None, *, max_steps: int | None = None) -> PrimalDualHistory:
        state = self._initial_state(initial_state)
        multipliers = {
            "prod": {node: self.graph.goods.zeros() for node in self.graph.nodes},
            "in": {node: self.graph.goods.zeros() for node in self.graph.nodes},
            "out": {node: self.graph.goods.zeros() for node in self.graph.nodes},
        }
        history = PrimalDualHistory()
        max_steps = self.max_steps if max_steps is None else max_steps
        for _ in range(max_steps):
            residuals = compute_primal_dual_residuals(self.graph, state)
            lagrangian_value = augmented_lagrangian(self.graph, state, multipliers, residuals, self.rho)
            grads = self._primal_gradients(state, multipliers, residuals)
            history.states.append(_copy_state_with_multipliers(state, multipliers))
            history.welfare.append(total_welfare(self.graph, state))
            history.lagrangian.append(lagrangian_value)
            history.production_residuals.append(_residual_norm(residuals["prod"]))
            history.flow_residuals.append(_residual_norm(residuals["out"]))
            history.input_residuals.append(_residual_norm(residuals["in"]))
            history.dual_norms.append(_multiplier_norm(multipliers))
            history.primal_grad_norms.append(_residual_norm(grads["x"]) + _residual_norm(grads["y"]) + _residual_norm(grads["q"]))
            history.dual_grad_norms.append(_residual_norm(residuals["prod"]) + _residual_norm(residuals["in"]) + _residual_norm(residuals["out"]))
            state = self._apply_primal_step(state, grads)
            for node in self.graph.nodes:
                multipliers["prod"][node] += self.dual_lr * residuals["prod"][node]
                multipliers["in"][node] += self.dual_lr * residuals["in"][node]
                multipliers["out"][node] += self.dual_lr * residuals["out"][node]
        history.diagnostics.update({"steps": len(history.states), "method": self.method, "rho": self.rho})
        return history

    def _initial_state(self, initial_state: EconomyState | None) -> EconomyState:
        if initial_state is not None:
            return EconomyState(
                x={node: value.copy() for node, value in initial_state.x.items()},
                y={node: value.copy() for node, value in initial_state.y.items()},
                q={edge: value.copy() for edge, value in initial_state.q.items()},
                diagnostics=dict(initial_state.diagnostics),
            )
        x = {node: self.graph.resources[node].copy() for node in self.graph.nodes}
        y = {node: np.asarray(self.graph.nodes[node].production.forward(x[node]), dtype=float) for node in self.graph.nodes}
        q = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        for node in self.graph.nodes:
            out_edges = self.graph.out_edges(node)
            if not out_edges:
                continue
            for edge in out_edges:
                q[edge.id] = y[node] / len(out_edges)
        return EconomyState(x=x, y=y, q=q)

    def _primal_gradients(self, state: EconomyState, multipliers, residuals):
        grad_x = {node: self.graph.goods.zeros() for node in self.graph.nodes}
        grad_y = {node: self.graph.goods.zeros() for node in self.graph.nodes}
        grad_q = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        for node_id, node in self.graph.nodes.items():
            if node.utility is not None:
                grad_x[node_id] += np.asarray(node.utility.grad_x(state.x[node_id], state.y[node_id]), dtype=float)
                grad_y[node_id] += np.asarray(node.utility.grad_y(state.x[node_id], state.y[node_id]), dtype=float)
            grad_y[node_id] += multipliers["prod"][node_id] + multipliers["out"][node_id]
            grad_x[node_id] += multipliers["in"][node_id] - np.asarray(node.production.vjp(state.x[node_id], multipliers["prod"][node_id]), dtype=float)
            grad_y[node_id] -= self.rho * (residuals["prod"][node_id] + residuals["out"][node_id])
            grad_x[node_id] -= self.rho * residuals["in"][node_id]
        for edge in self.graph.edges:
            grad_q[edge.id] += -multipliers["in"][edge.target] - multipliers["out"][edge.source]
            grad_q[edge.id] += self.rho * residuals["in"][edge.target] + self.rho * residuals["out"][edge.source]
        return {"x": grad_x, "y": grad_y, "q": grad_q}

    def _apply_primal_step(self, state: EconomyState, grads) -> EconomyState:
        x = {node: state.x[node] + self.primal_lr * grads["x"][node] for node in self.graph.nodes}
        y = {node: state.y[node] + self.primal_lr * grads["y"][node] for node in self.graph.nodes}
        q = {edge.id: state.q[edge.id] + self.primal_lr * grads["q"][edge.id] for edge in self.graph.edges}
        if self.enforce_nonnegativity:
            x = {node: np.maximum(value, 0.0) for node, value in x.items()}
            y = {node: np.maximum(value, 0.0) for node, value in y.items()}
            q = {edge: np.maximum(value, 0.0) for edge, value in q.items()}
        return EconomyState(x=x, y=y, q=q)


def compute_primal_dual_residuals(graph: EconomyGraph, state: EconomyState) -> dict[str, dict[NodeId, Array]]:
    residual_prod = {}
    residual_in = {}
    residual_out = {}
    for node_id, node in graph.nodes.items():
        incoming = graph.goods.zeros()
        for edge in graph.in_edges(node_id):
            incoming += state.q[edge.id]
        outgoing = graph.goods.zeros()
        for edge in graph.out_edges(node_id):
            outgoing += state.q[edge.id]
        residual_prod[node_id] = state.y[node_id] - np.asarray(node.production.forward(state.x[node_id]), dtype=float)
        residual_in[node_id] = state.x[node_id] - graph.resources[node_id] - incoming
        residual_out[node_id] = state.y[node_id] - outgoing
    return {"prod": residual_prod, "in": residual_in, "out": residual_out}


def augmented_lagrangian(graph: EconomyGraph, state: EconomyState, multipliers, residuals, rho: float) -> float:
    value = total_welfare(graph, state)
    for name in ("prod", "in", "out"):
        for node in graph.nodes:
            value += float(multipliers[name][node] @ residuals[name][node])
            value -= 0.5 * rho * float(residuals[name][node] @ residuals[name][node])
    return float(value)


def _copy_state_with_multipliers(state: EconomyState, multipliers) -> EconomyState:
    return EconomyState(
        x={node: value.copy() for node, value in state.x.items()},
        y={node: value.copy() for node, value in state.y.items()},
        q={edge: value.copy() for edge, value in state.q.items()},
        multipliers={
            name: {node: value.copy() for node, value in by_node.items()}
            for name, by_node in multipliers.items()
        },
    )


def _residual_norm(values) -> float:
    if not values:
        return 0.0
    if isinstance(next(iter(values.values())), dict):
        return sum(_residual_norm(value) for value in values.values())
    return float(np.linalg.norm(np.concatenate([np.asarray(value, dtype=float).reshape(-1) for value in values.values()])))


def _multiplier_norm(multipliers) -> float:
    return sum(_residual_norm(by_node) for by_node in multipliers.values())
