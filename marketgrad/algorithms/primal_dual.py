from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from marketgrad.core.agents import Agent
from marketgrad.core.budget import (
    attach_agent_ownership,
    budget_limits,
    budget_residuals_from_slack,
    budget_slacks,
    budget_spending,
    edge_payment_prices,
)
from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import AgentId, Array, EdgeId, NodeId

from .shares import total_welfare


@dataclass
class PrimalDualHistory:
    states: list[EconomyState] = field(default_factory=list)
    welfare: list[float] = field(default_factory=list)
    lagrangian: list[float] = field(default_factory=list)
    production_residuals: list[float] = field(default_factory=list)
    flow_residuals: list[float] = field(default_factory=list)
    input_residuals: list[float] = field(default_factory=list)
    budget_residuals: list[float] = field(default_factory=list)
    budget_slacks: list[dict[AgentId, float]] = field(default_factory=list)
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
        agents: dict[AgentId, Agent] | list[Agent] | None = None,
        budgets: dict[AgentId, float] | None = None,
        budget_prices: dict[EdgeId, Array | float] | None = None,
        budget_penalty: float | None = None,
        rho: float = 1.0,
        primal_lr: float = 1e-3,
        dual_lr: float = 1e-2,
        max_steps: int = 1000,
    ):
        self.graph = graph
        self.method = method
        self.enforce_nonnegativity = enforce_nonnegativity
        self.allow_constraint_violation = allow_constraint_violation
        self.agents = _normalize_agents(agents)
        attach_agent_ownership(self.graph, self.agents)
        self.budget_limits = budget_limits(self.agents, budgets, use_wealth=True)
        self.budget_prices = budget_prices
        self.budget_penalty = rho if budget_penalty is None else float(budget_penalty)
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
            "budget": {agent: 0.0 for agent in self.budget_limits},
        }
        history = PrimalDualHistory()
        max_steps = self.max_steps if max_steps is None else max_steps
        for _ in range(max_steps):
            residuals = compute_primal_dual_residuals(self.graph, state)
            budget_slack = self._budget_slack(state)
            budget_residual = budget_residuals_from_slack(budget_slack)
            lagrangian_value = augmented_lagrangian(
                self.graph,
                state,
                multipliers,
                residuals,
                self.rho,
                budget_residual=budget_residual,
                budget_penalty=self.budget_penalty,
            )
            grads = self._primal_gradients(state, multipliers, residuals)
            history.states.append(
                _copy_state_with_multipliers(
                    self.graph,
                    state,
                    multipliers,
                    budget_slack,
                    budget_residual,
                    self.budget_prices,
                )
            )
            history.welfare.append(total_welfare(self.graph, state))
            history.lagrangian.append(lagrangian_value)
            history.production_residuals.append(_residual_norm(residuals["prod"]))
            history.flow_residuals.append(_residual_norm(residuals["out"]))
            history.input_residuals.append(_residual_norm(residuals["in"]))
            history.budget_residuals.append(_scalar_residual_norm(budget_residual))
            history.budget_slacks.append(dict(budget_slack))
            history.dual_norms.append(_multiplier_norm(multipliers))
            history.primal_grad_norms.append(_residual_norm(grads["x"]) + _residual_norm(grads["y"]) + _residual_norm(grads["q"]))
            history.dual_grad_norms.append(
                _residual_norm(residuals["prod"])
                + _residual_norm(residuals["in"])
                + _residual_norm(residuals["out"])
                + _scalar_residual_norm(budget_residual)
            )
            state = self._apply_primal_step(state, grads)
            for node in self.graph.nodes:
                multipliers["prod"][node] += self.dual_lr * residuals["prod"][node]
                multipliers["in"][node] += self.dual_lr * residuals["in"][node]
                multipliers["out"][node] += self.dual_lr * residuals["out"][node]
            for agent, residual in budget_residual.items():
                multipliers["budget"][agent] = max(0.0, multipliers["budget"][agent] + self.dual_lr * residual)
        history.diagnostics.update(
            {
                "steps": len(history.states),
                "method": self.method,
                "rho": self.rho,
                "budget_limits": dict(self.budget_limits),
            }
        )
        return history

    def _budget_slack(self, state: EconomyState) -> dict[AgentId, float]:
        if not self.budget_limits:
            return {}
        return budget_slacks(self.graph, state.q, self.budget_limits, edge_prices=self.budget_prices)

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
        self._apply_budget_gradients(state, multipliers, grad_q)
        return {"x": grad_x, "y": grad_y, "q": grad_q}

    def _apply_budget_gradients(self, state: EconomyState, multipliers, grad_q: dict[EdgeId, Array]) -> None:
        if not self.budget_limits:
            return
        slack = self._budget_slack(state)
        residual = budget_residuals_from_slack(slack)
        for edge in self.graph.edges:
            buyer = self.graph.nodes[edge.target].owner or edge.target
            if buyer not in self.budget_limits:
                continue
            pressure = multipliers["budget"].get(buyer, 0.0) + self.budget_penalty * residual.get(buyer, 0.0)
            if pressure <= 0:
                continue
            grad_q[edge.id] -= pressure * edge_payment_prices(self.graph, edge.id, edge_prices=self.budget_prices)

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


def augmented_lagrangian(
    graph: EconomyGraph,
    state: EconomyState,
    multipliers,
    residuals,
    rho: float,
    *,
    budget_residual: dict[AgentId, float] | None = None,
    budget_penalty: float | None = None,
) -> float:
    value = total_welfare(graph, state)
    for name in ("prod", "in", "out"):
        for node in graph.nodes:
            value += float(multipliers[name][node] @ residuals[name][node])
            value -= 0.5 * rho * float(residuals[name][node] @ residuals[name][node])
    if budget_residual:
        penalty = rho if budget_penalty is None else budget_penalty
        for agent, residual in budget_residual.items():
            value -= float(multipliers["budget"].get(agent, 0.0) * residual)
            value -= 0.5 * penalty * float(residual * residual)
    return float(value)


def _copy_state_with_multipliers(
    graph: EconomyGraph,
    state: EconomyState,
    multipliers,
    budget_slack=None,
    budget_residual=None,
    budget_prices=None,
) -> EconomyState:
    return EconomyState(
        x={node: value.copy() for node, value in state.x.items()},
        y={node: value.copy() for node, value in state.y.items()},
        q={edge: value.copy() for edge, value in state.q.items()},
        multipliers={
            name: {
                node: value.copy() if hasattr(value, "copy") else float(value)
                for node, value in by_node.items()
            }
            for name, by_node in multipliers.items()
        },
        diagnostics={
            "budget_slack": dict(budget_slack or {}),
            "budget_residual": dict(budget_residual or {}),
            "budget_spend": budget_spending(graph, state.q, edge_prices=budget_prices) if budget_slack else {},
        },
    )


def _residual_norm(values) -> float:
    if not values:
        return 0.0
    if isinstance(next(iter(values.values())), dict):
        return sum(_residual_norm(value) for value in values.values())
    return float(np.linalg.norm(np.concatenate([np.asarray(value, dtype=float).reshape(-1) for value in values.values()])))


def _scalar_residual_norm(values) -> float:
    if not values:
        return 0.0
    return float(np.linalg.norm(np.array(list(values.values()), dtype=float)))


def _multiplier_norm(multipliers) -> float:
    return sum(_residual_norm(by_node) for by_node in multipliers.values())


def _normalize_agents(agents) -> dict[AgentId, Agent] | None:
    if agents is None:
        return None
    if isinstance(agents, dict):
        out = {}
        for agent_id, agent in agents.items():
            if not isinstance(agent, Agent):
                raise TypeError("agents dict values must be Agent instances")
            if not agent.id:
                agent.id = str(agent_id)
            out[str(agent_id)] = agent
        return out
    out = {}
    for index, agent in enumerate(agents):
        if not isinstance(agent, Agent):
            raise TypeError("agents must be Agent instances")
        if not agent.id:
            agent.id = f"agent_{index}"
        out[agent.id] = agent
    return out
