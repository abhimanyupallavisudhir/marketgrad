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
    edge_payment_prices,
)
from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import AgentId, Array, EdgeId, NodeId
from marketgrad.solvers import AdjointSolver, DagBackwardAdjointSolver, DagForwardSolver, ForwardFixedPointSolver

from .logits import softmax_logits_update
from .mirror import mirror_ascent_update
from .projected import projected_gradient_update


@dataclass
class OptimizationHistory:
    states: list[EconomyState] = field(default_factory=list)
    welfare: list[float] = field(default_factory=list)
    share_grad_norms: list[float] = field(default_factory=list)
    equilibrium_gaps: list[float] = field(default_factory=list)
    constraint_residuals: list[float] = field(default_factory=list)
    budget_slacks: list[dict[AgentId, float]] = field(default_factory=list)
    price_histories: list[dict[NodeId, Array]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


class SharesOptimizer:
    def __init__(
        self,
        graph: EconomyGraph,
        *,
        forward_solver="auto",
        adjoint_solver="auto",
        update_rule: str = "mirror_ascent",
        cyclic_mode: str = "auto",
        learning_rate: float = 0.05,
        entropy_regularization: float = 0.0,
        max_steps: int = 1000,
        tolerance: float = 1e-8,
        min_share: float = 1e-12,
        exploration_mass: float = 0.0,
        projection: str = "simplex",
        optimizer: str = "sgd",
        temperature: float = 1.0,
        forward_iterations_per_step: int = 10,
        adjoint_iterations_per_step: int = 10,
        damping: float = 0.5,
        welfare_weights: dict[NodeId, float] | None = None,
        agents: dict[AgentId, Agent] | list[Agent] | None = None,
        budgets: dict[AgentId, float] | None = None,
        budget_prices: dict[EdgeId, Array | float] | None = None,
        budget_penalty: float = 0.0,
    ):
        self.graph = graph
        self.forward_solver = forward_solver
        self.adjoint_solver = adjoint_solver
        self.update_rule = update_rule
        self.cyclic_mode = cyclic_mode
        self.learning_rate = learning_rate
        self.entropy_regularization = entropy_regularization
        self.max_steps = max_steps
        self.tolerance = tolerance
        self.min_share = min_share
        self.exploration_mass = exploration_mass
        self.projection = projection
        self.optimizer = optimizer
        self.temperature = temperature
        self.forward_iterations_per_step = forward_iterations_per_step
        self.adjoint_iterations_per_step = adjoint_iterations_per_step
        self.damping = damping
        self.welfare_weights = welfare_weights or {}
        self.agents = _normalize_agents(agents)
        attach_agent_ownership(self.graph, self.agents)
        self.budget_limits = budget_limits(self.agents, budgets, use_wealth=True)
        self.budget_prices = budget_prices
        self.budget_penalty = float(budget_penalty)
        self._logits = None
        self._last_state: EconomyState | None = None

    def initialize_shares(self, initial_shares: dict[EdgeId, Array] | None = None) -> dict[EdgeId, Array]:
        shares = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        if initial_shares is not None:
            for edge_id, value in initial_shares.items():
                if edge_id not in shares:
                    raise KeyError(f"shares provided for unknown edge {edge_id!r}")
                shares[edge_id] = np.asarray(value, dtype=float).copy()
        for source in self.graph.nodes:
            out_edges = self.graph.out_edges(source)
            if not out_edges:
                continue
            for good in range(self.graph.n_goods):
                active = [edge for edge in out_edges if edge.allowed_goods is None or bool(edge.allowed_goods[good])]
                if not active:
                    continue
                values = np.array([max(shares[edge.id][good], 0.0) for edge in active], dtype=float)
                if values.sum() <= 0:
                    values = np.full(len(active), 1.0 / len(active))
                else:
                    values = values / values.sum()
                for edge in out_edges:
                    shares[edge.id][good] = 0.0
                for edge, value in zip(active, values):
                    shares[edge.id][good] = value
        return shares

    def resolved_cyclic_mode(self) -> str:
        if self.cyclic_mode == "auto":
            return "acyclic" if self.graph.is_acyclic() else "equilibrium"
        return self.cyclic_mode

    def forward(self, shares: dict[EdgeId, Array], initial_state: EconomyState | None = None) -> EconomyState:
        mode = self.resolved_cyclic_mode()
        if mode == "dynamic":
            raise ValueError("SharesOptimizer cyclic_mode='dynamic' is an economic time dynamic; use DecentralizedMarketSimulator")
        if mode == "acyclic" or (mode == "auto" and self.graph.is_acyclic()):
            return self._dag_forward_solver().solve(self.graph, shares, initial_state=initial_state)
        if mode == "relaxed":
            solver = ForwardFixedPointSolver(
                method="damped_picard",
                max_iterations=self.forward_iterations_per_step,
                tolerance=self.tolerance,
                damping=self.damping,
            )
            return solver.solve(self.graph, shares, initial_state=initial_state)
        return self._fixed_point_solver().solve(self.graph, shares, initial_state=initial_state)

    def backward(self, state: EconomyState) -> EconomyState:
        mode = self.resolved_cyclic_mode()
        if mode == "acyclic":
            return DagBackwardAdjointSolver(welfare_weights=self.welfare_weights).solve(self.graph, state)
        if mode == "relaxed":
            solver = AdjointSolver(
                method="fixed_point",
                max_iterations=self.adjoint_iterations_per_step,
                tolerance=self.tolerance,
                welfare_weights=self.welfare_weights,
            )
            return solver.solve(self.graph, state)
        return self._adjoint_solver().solve(self.graph, state)

    def compute_share_gradients(self, state: EconomyState, adjoints: dict[NodeId, Array] | None = None) -> dict[EdgeId, Array]:
        if adjoints is None:
            if state.input_values is None:
                raise ValueError("state has no input adjoints")
            adjoints = state.input_values
        gradients = {}
        for edge in self.graph.edges:
            gradients[edge.id] = np.asarray(state.y[edge.source], dtype=float) * np.asarray(adjoints[edge.target], dtype=float)
            if edge.allowed_goods is not None:
                gradients[edge.id] = np.where(edge.allowed_goods, gradients[edge.id], 0.0)
        self._apply_budget_penalty_gradients(state, gradients)
        return gradients

    def _apply_budget_penalty_gradients(self, state: EconomyState, gradients: dict[EdgeId, Array]) -> None:
        if not self.budget_limits or self.budget_penalty <= 0:
            return
        slack = self._budget_slack(state)
        residual = budget_residuals_from_slack(slack)
        for edge in self.graph.edges:
            buyer = self.graph.nodes[edge.target].owner or edge.target
            pressure = self.budget_penalty * residual.get(buyer, 0.0)
            if pressure <= 0:
                continue
            gradients[edge.id] -= pressure * edge_payment_prices(self.graph, edge.id, edge_prices=self.budget_prices) * state.y[edge.source]

    def _budget_slack(self, state: EconomyState) -> dict[AgentId, float]:
        if not self.budget_limits:
            return {}
        return budget_slacks(self.graph, state.q, self.budget_limits, edge_prices=self.budget_prices)

    def step(self, shares: dict[EdgeId, Array], gradients: dict[EdgeId, Array]) -> dict[EdgeId, Array]:
        if self.update_rule == "mirror_ascent":
            return mirror_ascent_update(
                self.graph,
                shares,
                gradients,
                learning_rate=self.learning_rate,
                entropy_regularization=self.entropy_regularization,
                min_share=self.min_share,
                exploration_mass=self.exploration_mass,
            )
        if self.update_rule == "projected_gradient":
            if self.projection != "simplex":
                raise ValueError("only simplex projection is implemented")
            return projected_gradient_update(
                self.graph,
                shares,
                gradients,
                learning_rate=self.learning_rate,
                min_share=self.min_share,
            )
        if self.update_rule == "softmax_logits":
            new_shares, self._logits = softmax_logits_update(
                self.graph,
                shares,
                gradients,
                self._logits,
                learning_rate=self.learning_rate,
                temperature=self.temperature,
            )
            return new_shares
        raise ValueError(f"unknown share update rule {self.update_rule!r}")

    def optimize(
        self,
        initial_shares: dict[EdgeId, Array] | None = None,
        *,
        max_steps: int | None = None,
        tolerance: float | None = None,
    ) -> OptimizationHistory:
        shares = self.initialize_shares(initial_shares)
        max_steps = self.max_steps if max_steps is None else max_steps
        tolerance = self.tolerance if tolerance is None else tolerance
        history = OptimizationHistory()
        state_for_warm_start: EconomyState | None = None
        converged = False
        for step_index in range(max_steps):
            state = self.forward(shares, initial_state=state_for_warm_start)
            state = self.backward(state)
            gradients = self.compute_share_gradients(state)
            grad_norm = gradient_norm(gradients)
            welfare = total_welfare(self.graph, state, self.welfare_weights)
            gap = equilibrium_gap(self.graph, shares, state.input_values or {})
            budget_slack = self._budget_slack(state)
            state.diagnostics["budget_slack"] = dict(budget_slack)
            history.states.append(state)
            history.welfare.append(welfare)
            history.share_grad_norms.append(grad_norm)
            history.equilibrium_gaps.append(gap)
            history.constraint_residuals.append(float(state.diagnostics.get("forward_residual_norm", 0.0)))
            history.budget_slacks.append(dict(budget_slack))
            history.price_histories.append({node: value.copy() for node, value in (state.input_values or {}).items()})
            if grad_norm <= tolerance:
                converged = True
                self._last_state = state
                break
            new_shares = self.step(shares, gradients)
            max_change = max((float(np.max(np.abs(new_shares[edge] - shares[edge]))) for edge in shares), default=0.0)
            shares = new_shares
            state_for_warm_start = state
            self._last_state = state
            if max_change <= tolerance and step_index > 0:
                converged = True
                break
        history.diagnostics.update(
            {
                "converged": converged,
                "steps": len(history.states),
                "final_shares": {edge_id: value.copy() for edge_id, value in shares.items()},
                "final_budget_slack": dict(history.budget_slacks[-1]) if history.budget_slacks else {},
                "cyclic_mode": self.resolved_cyclic_mode(),
                "update_rule": self.update_rule,
            }
        )
        return history

    def _dag_forward_solver(self):
        if self.forward_solver != "auto" and isinstance(self.forward_solver, DagForwardSolver):
            return self.forward_solver
        return DagForwardSolver()

    def _fixed_point_solver(self):
        if self.forward_solver != "auto" and hasattr(self.forward_solver, "solve"):
            return self.forward_solver
        method = "damped_picard" if self.forward_solver == "auto" else str(self.forward_solver)
        return ForwardFixedPointSolver(method=method, tolerance=self.tolerance, damping=self.damping)

    def _adjoint_solver(self):
        if self.adjoint_solver != "auto" and hasattr(self.adjoint_solver, "solve"):
            return self.adjoint_solver
        method = "direct" if self.adjoint_solver == "auto" else str(self.adjoint_solver)
        return AdjointSolver(method=method, tolerance=self.tolerance, welfare_weights=self.welfare_weights)


def total_welfare(graph: EconomyGraph, state: EconomyState, welfare_weights: dict[NodeId, float] | None = None) -> float:
    welfare_weights = welfare_weights or {}
    value = 0.0
    for node_id, node in graph.nodes.items():
        if node.utility is not None:
            value += welfare_weights.get(node_id, 1.0) * float(node.utility.value(state.x[node_id], state.y[node_id]))
    return float(value)


def gradient_norm(gradients: dict[EdgeId, Array]) -> float:
    if not gradients:
        return 0.0
    return float(np.linalg.norm(np.concatenate([np.asarray(value, dtype=float).reshape(-1) for value in gradients.values()])))


def equilibrium_gap(graph: EconomyGraph, shares: dict[EdgeId, Array], input_values: dict[NodeId, Array], *, threshold: float = 1e-6) -> float:
    gaps = []
    for source in graph.nodes:
        out_edges = graph.out_edges(source)
        for good in range(graph.n_goods):
            values = [
                float(input_values[edge.target][good])
                for edge in out_edges
                if edge.target in input_values and shares[edge.id][good] > threshold
            ]
            if len(values) > 1:
                gaps.append(max(values) - min(values))
    return float(max(gaps, default=0.0))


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
