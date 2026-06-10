from __future__ import annotations

from collections.abc import Callable, Mapping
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


StepSize = float | Mapping[str, float] | Callable[[int], float]


@dataclass
class PrimalDualHistory:
    states: list[EconomyState] = field(default_factory=list)
    objective: list[float] = field(default_factory=list)
    welfare: list[float] = field(default_factory=list)
    lagrangian: list[float] = field(default_factory=list)
    primal_residuals: list[float] = field(default_factory=list)
    dual_residuals: list[float] = field(default_factory=list)
    production_residuals: list[float] = field(default_factory=list)
    flow_residuals: list[float] = field(default_factory=list)
    input_residuals: list[float] = field(default_factory=list)
    complementarity: list[float] = field(default_factory=list)
    feasibility: list[float] = field(default_factory=list)
    gradient_norms: list[float] = field(default_factory=list)
    budget_residuals: list[float] = field(default_factory=list)
    budget_slacks: list[dict[AgentId, float]] = field(default_factory=list)
    dual_norms: list[float] = field(default_factory=list)
    primal_grad_norms: list[float] = field(default_factory=list)
    dual_grad_norms: list[float] = field(default_factory=list)
    step_sizes: list[dict[str, float]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class _OptimizerState:
    step: int = 0
    first_moment: dict[Any, Array] = field(default_factory=dict)
    second_moment: dict[Any, Array] = field(default_factory=dict)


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
        primal_lr: StepSize = 1e-3,
        dual_lr: StepSize = 1e-2,
        primal_optimizer: str = "sgd",
        dual_optimizer: str = "sgd",
        primal_lr_decay: float = 0.0,
        dual_lr_decay: float = 0.0,
        min_primal_lr: float = 0.0,
        min_dual_lr: float = 0.0,
        max_primal_grad_norm: float | None = 100.0,
        max_dual_grad_norm: float | None = 100.0,
        dual_update: str = "descent",
        project_multipliers: bool = False,
        tolerance: float = 1e-8,
        optimizer_betas: tuple[float, float] = (0.9, 0.999),
        optimizer_epsilon: float = 1e-8,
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
        self.primal_optimizer = primal_optimizer
        self.dual_optimizer = dual_optimizer
        self.primal_lr_decay = primal_lr_decay
        self.dual_lr_decay = dual_lr_decay
        self.min_primal_lr = min_primal_lr
        self.min_dual_lr = min_dual_lr
        self.max_primal_grad_norm = max_primal_grad_norm
        self.max_dual_grad_norm = max_dual_grad_norm
        if dual_update not in {"descent", "ascent"}:
            raise ValueError("dual_update must be 'descent' or 'ascent'")
        self.dual_update = dual_update
        self.project_multipliers = project_multipliers
        self.tolerance = tolerance
        self.optimizer_betas = optimizer_betas
        self.optimizer_epsilon = optimizer_epsilon
        self.max_steps = max_steps

    def optimize(self, initial_state: EconomyState | None = None, *, max_steps: int | None = None) -> PrimalDualHistory:
        state = self._initial_state(initial_state)
        multipliers = self._initial_multipliers(initial_state)
        primal_optimizer_state = {
            "x": _OptimizerState(),
            "y": _OptimizerState(),
            "q": _OptimizerState(),
        }
        dual_optimizer_state = {name: _OptimizerState() for name in ("prod", "in", "out")}
        history = PrimalDualHistory()
        max_steps = self.max_steps if max_steps is None else max_steps
        previous_state: EconomyState | None = None
        previous_residuals = None
        converged = False
        for step_index in range(max_steps):
            residuals = compute_primal_dual_residuals(self.graph, state)
            budget_slack = self._budget_slack(state)
            budget_residual = budget_residuals_from_slack(budget_slack)
            budget_residual_norm = _scalar_residual_norm(budget_residual)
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
            grads, primal_grad_norm = _clip_nested(grads, self.max_primal_grad_norm)
            primal_residual = _combined_norm(residuals.values())
            residual_change = 0.0 if previous_residuals is None else _residual_delta_norm(residuals, previous_residuals)
            state_change = 0.0 if previous_state is None else _state_delta_norm(state, previous_state)
            primal_lr = self._max_primal_step_size(step_index)
            dual_residual = max(residual_change * self.rho, state_change / primal_lr, budget_residual_norm)
            projected_grad_norm = self._projected_gradient_norm(state, grads, step_index)
            complementarity = _bound_complementarity(state, grads)
            feasibility = max(primal_residual, _nonnegativity_violation(state), budget_residual_norm)
            objective = total_welfare(self.graph, state)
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
            history.objective.append(objective)
            history.welfare.append(objective)
            history.lagrangian.append(lagrangian_value)
            history.primal_residuals.append(primal_residual)
            history.dual_residuals.append(dual_residual)
            history.production_residuals.append(_residual_norm(residuals["prod"]))
            history.flow_residuals.append(_residual_norm(residuals["out"]))
            history.input_residuals.append(_residual_norm(residuals["in"]))
            history.complementarity.append(complementarity)
            history.feasibility.append(feasibility)
            history.gradient_norms.append(projected_grad_norm)
            history.budget_residuals.append(budget_residual_norm)
            history.budget_slacks.append(dict(budget_slack))
            history.dual_norms.append(_multiplier_norm(multipliers))
            history.primal_grad_norms.append(primal_grad_norm)
            history.dual_grad_norms.append(primal_residual + budget_residual_norm)
            history.step_sizes.append(
                {
                    "x": self._step_size(self.primal_lr, "x", step_index, self.primal_lr_decay, self.min_primal_lr),
                    "y": self._step_size(self.primal_lr, "y", step_index, self.primal_lr_decay, self.min_primal_lr),
                    "q": self._step_size(self.primal_lr, "q", step_index, self.primal_lr_decay, self.min_primal_lr),
                    "dual": self._step_size(self.dual_lr, "default", step_index, self.dual_lr_decay, self.min_dual_lr),
                    "budget": self._step_size(self.dual_lr, "budget", step_index, self.dual_lr_decay, self.min_dual_lr),
                }
            )
            if step_index > 0 and feasibility <= self.tolerance and dual_residual <= self.tolerance and projected_grad_norm <= self.tolerance:
                converged = True
                break
            previous_state = state
            previous_residuals = residuals
            state = self._apply_primal_step(state, grads, primal_optimizer_state, step_index)
            dual_residuals = compute_primal_dual_residuals(self.graph, state)
            dual_grads = {
                name: {
                    node: (-value if self.dual_update == "descent" else value)
                    for node, value in by_node.items()
                }
                for name, by_node in dual_residuals.items()
            }
            dual_grads, _ = _clip_nested(dual_grads, self.max_dual_grad_norm)
            for name in ("prod", "in", "out"):
                lr = self._step_size(self.dual_lr, name, step_index, self.dual_lr_decay, self.min_dual_lr)
                multipliers[name] = _optimizer_step(
                    multipliers[name],
                    dual_grads[name],
                    dual_optimizer_state[name],
                    optimizer=self.dual_optimizer,
                    learning_rate=lr,
                    betas=self.optimizer_betas,
                    epsilon=self.optimizer_epsilon,
                )
                if self.project_multipliers:
                    multipliers[name] = {node: np.maximum(value, 0.0) for node, value in multipliers[name].items()}
            budget_dual_slack = self._budget_slack(state)
            budget_dual_residual = budget_residuals_from_slack(budget_dual_slack)
            budget_lr = self._step_size(self.dual_lr, "budget", step_index, self.dual_lr_decay, self.min_dual_lr)
            for agent, residual in budget_dual_residual.items():
                multipliers["budget"][agent] = max(0.0, multipliers["budget"].get(agent, 0.0) + budget_lr * residual)
        history.diagnostics.update(
            {
                "converged": converged,
                "steps": len(history.states),
                "method": self.method,
                "rho": self.rho,
                "primal_optimizer": self.primal_optimizer,
                "dual_optimizer": self.dual_optimizer,
                "dual_update": self.dual_update,
                "budget_limits": dict(self.budget_limits),
                "final_budget_slack": dict(history.budget_slacks[-1]) if history.budget_slacks else {},
                "final_budget_residual": history.budget_residuals[-1] if history.budget_residuals else 0.0,
                "final_multipliers": {
                    name: {
                        node: value.copy() if hasattr(value, "copy") else float(value)
                        for node, value in by_node.items()
                    }
                    for name, by_node in multipliers.items()
                },
            }
        )
        return history

    def _budget_slack(self, state: EconomyState) -> dict[AgentId, float]:
        if not self.budget_limits:
            return {}
        return budget_slacks(self.graph, state.q, self.budget_limits, edge_prices=self.budget_prices)

    def _initial_state(self, initial_state: EconomyState | None) -> EconomyState:
        if initial_state is not None:
            state = EconomyState(
                x={node: value.copy() for node, value in initial_state.x.items()},
                y={node: value.copy() for node, value in initial_state.y.items()},
                q={edge: value.copy() for edge, value in initial_state.q.items()},
                diagnostics=dict(initial_state.diagnostics),
            )
            return self._project_state(state)
        x = {node: self.graph.resources[node].copy() for node in self.graph.nodes}
        y = {node: np.asarray(self.graph.nodes[node].production.forward(x[node]), dtype=float) for node in self.graph.nodes}
        q = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        for node in self.graph.nodes:
            out_edges = self.graph.out_edges(node)
            if not out_edges:
                continue
            for edge in out_edges:
                q[edge.id] = y[node] / len(out_edges)
        return self._project_state(EconomyState(x=x, y=y, q=q))

    def _initial_multipliers(self, initial_state: EconomyState | None):
        multipliers = {
            "prod": {node: self.graph.goods.zeros() for node in self.graph.nodes},
            "in": {node: self.graph.goods.zeros() for node in self.graph.nodes},
            "out": {node: self.graph.goods.zeros() for node in self.graph.nodes},
            "budget": {agent: 0.0 for agent in self.budget_limits},
        }
        if initial_state is None or initial_state.multipliers is None:
            return multipliers
        for name in ("prod", "in", "out"):
            for node, value in initial_state.multipliers.get(name, {}).items():
                if node in multipliers[name]:
                    multipliers[name][node] = np.asarray(value, dtype=float).copy()
        for agent, value in initial_state.multipliers.get("budget", {}).items():
            if agent in multipliers["budget"]:
                multipliers["budget"][agent] = float(value)
        return multipliers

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
            grad_x[node_id] += self.rho * np.asarray(node.production.vjp(state.x[node_id], residuals["prod"][node_id]), dtype=float)
            grad_y[node_id] -= self.rho * (residuals["prod"][node_id] + residuals["out"][node_id])
            grad_x[node_id] -= self.rho * residuals["in"][node_id]
        for edge in self.graph.edges:
            grad_q[edge.id] += -multipliers["in"][edge.target] - multipliers["out"][edge.source]
            grad_q[edge.id] += self.rho * residuals["in"][edge.target] + self.rho * residuals["out"][edge.source]
        self._apply_budget_gradients(state, multipliers, grad_q)
        for edge in self.graph.edges:
            if edge.allowed_goods is not None:
                grad_q[edge.id] = np.where(edge.allowed_goods, grad_q[edge.id], 0.0)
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

    def _apply_primal_step(self, state: EconomyState, grads, optimizer_state, step_index: int) -> EconomyState:
        x = _optimizer_step(
            state.x,
            grads["x"],
            optimizer_state["x"],
            optimizer=self.primal_optimizer,
            learning_rate=self._step_size(self.primal_lr, "x", step_index, self.primal_lr_decay, self.min_primal_lr),
            betas=self.optimizer_betas,
            epsilon=self.optimizer_epsilon,
        )
        y = _optimizer_step(
            state.y,
            grads["y"],
            optimizer_state["y"],
            optimizer=self.primal_optimizer,
            learning_rate=self._step_size(self.primal_lr, "y", step_index, self.primal_lr_decay, self.min_primal_lr),
            betas=self.optimizer_betas,
            epsilon=self.optimizer_epsilon,
        )
        q = _optimizer_step(
            state.q,
            grads["q"],
            optimizer_state["q"],
            optimizer=self.primal_optimizer,
            learning_rate=self._step_size(self.primal_lr, "q", step_index, self.primal_lr_decay, self.min_primal_lr),
            betas=self.optimizer_betas,
            epsilon=self.optimizer_epsilon,
        )
        return self._project_state(EconomyState(x=x, y=y, q=q))

    def _project_state(self, state: EconomyState) -> EconomyState:
        x = {node: np.asarray(value, dtype=float).copy() for node, value in state.x.items()}
        y = {node: np.asarray(value, dtype=float).copy() for node, value in state.y.items()}
        q = {edge: np.asarray(value, dtype=float).copy() for edge, value in state.q.items()}
        if self.enforce_nonnegativity:
            x = {node: np.maximum(value, 0.0) for node, value in x.items()}
            y = {node: np.maximum(value, 0.0) for node, value in y.items()}
            q = {edge: np.maximum(value, 0.0) for edge, value in q.items()}
        for edge in self.graph.edges:
            if edge.id not in q:
                q[edge.id] = self.graph.goods.zeros()
            if edge.allowed_goods is not None:
                q[edge.id] = np.where(edge.allowed_goods, q[edge.id], 0.0)
            if edge.capacity is not None:
                q[edge.id] = np.minimum(q[edge.id], edge.capacity)
        return EconomyState(x=x, y=y, q=q)

    def _step_size(self, value: StepSize, block: str, step_index: int, decay: float, minimum: float) -> float:
        if callable(value):
            lr = float(value(step_index))
        elif isinstance(value, Mapping):
            lr = float(value.get(block, value.get("default", 0.0)))
        else:
            lr = float(value)
        if decay > 0.0:
            lr = lr / (1.0 + decay * step_index)
        return max(lr, minimum)

    def _projected_gradient_norm(self, state: EconomyState, grads, step_index: int) -> float:
        trial = self._project_state(
            EconomyState(
                x={
                    node: state.x[node] + self._step_size(self.primal_lr, "x", step_index, self.primal_lr_decay, self.min_primal_lr) * grads["x"][node]
                    for node in self.graph.nodes
                },
                y={
                    node: state.y[node] + self._step_size(self.primal_lr, "y", step_index, self.primal_lr_decay, self.min_primal_lr) * grads["y"][node]
                    for node in self.graph.nodes
                },
                q={
                    edge.id: state.q[edge.id] + self._step_size(self.primal_lr, "q", step_index, self.primal_lr_decay, self.min_primal_lr) * grads["q"][edge.id]
                    for edge in self.graph.edges
                },
            )
        )
        return _state_delta_norm(trial, state) / self._max_primal_step_size(step_index)

    def _max_primal_step_size(self, step_index: int) -> float:
        return max(
            self._step_size(self.primal_lr, "x", step_index, self.primal_lr_decay, self.min_primal_lr),
            self._step_size(self.primal_lr, "y", step_index, self.primal_lr_decay, self.min_primal_lr),
            self._step_size(self.primal_lr, "q", step_index, self.primal_lr_decay, self.min_primal_lr),
            self.optimizer_epsilon,
        )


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
    graph_or_state,
    state_or_multipliers,
    multipliers=None,
    budget_slack=None,
    budget_residual=None,
    budget_prices=None,
) -> EconomyState:
    if multipliers is None and isinstance(graph_or_state, EconomyState):
        graph = None
        state = graph_or_state
        multipliers = state_or_multipliers
    else:
        graph = graph_or_state
        state = state_or_multipliers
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
            "budget_spend": budget_spending(graph, state.q, edge_prices=budget_prices) if graph is not None and budget_slack else {},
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


def _optimizer_step(
    values: dict[Any, Array],
    gradients: dict[Any, Array],
    state: _OptimizerState,
    *,
    optimizer: str,
    learning_rate: float,
    betas: tuple[float, float],
    epsilon: float,
) -> dict[Any, Array]:
    optimizer = optimizer.lower()
    state.step += 1
    beta1, beta2 = betas
    updated = {}
    for key, value in values.items():
        gradient = np.asarray(gradients[key], dtype=float)
        value = np.asarray(value, dtype=float)
        if optimizer in {"sgd", "gradient", "gradient_ascent"}:
            delta = learning_rate * gradient
        elif optimizer == "momentum":
            velocity = state.first_moment.get(key, np.zeros_like(gradient))
            velocity = beta1 * velocity + gradient
            state.first_moment[key] = velocity
            delta = learning_rate * velocity
        elif optimizer == "rmsprop":
            square = state.second_moment.get(key, np.zeros_like(gradient))
            square = beta2 * square + (1.0 - beta2) * gradient * gradient
            state.second_moment[key] = square
            delta = learning_rate * gradient / (np.sqrt(square) + epsilon)
        elif optimizer == "adam":
            first = state.first_moment.get(key, np.zeros_like(gradient))
            second = state.second_moment.get(key, np.zeros_like(gradient))
            first = beta1 * first + (1.0 - beta1) * gradient
            second = beta2 * second + (1.0 - beta2) * gradient * gradient
            state.first_moment[key] = first
            state.second_moment[key] = second
            first_hat = first / (1.0 - beta1**state.step)
            second_hat = second / (1.0 - beta2**state.step)
            delta = learning_rate * first_hat / (np.sqrt(second_hat) + epsilon)
        else:
            raise ValueError(f"unknown optimizer {optimizer!r}")
        updated[key] = value + delta
    return updated


def _clip_nested(values, max_norm: float | None):
    norm = _combined_norm(values.values())
    if max_norm is None or norm <= max_norm or norm == 0.0:
        return values, norm
    scale = max_norm / norm
    return (
        {
            name: {key: np.asarray(value, dtype=float) * scale for key, value in by_key.items()}
            for name, by_key in values.items()
        },
        max_norm,
    )


def _combined_norm(groups) -> float:
    total = 0.0
    for group in groups:
        if isinstance(group, dict):
            total += _combined_norm(group.values()) ** 2
        else:
            arr = np.asarray(group, dtype=float)
            total += float(arr @ arr)
    return float(np.sqrt(total))


def _state_delta_norm(left: EconomyState, right: EconomyState) -> float:
    total = 0.0
    for block in ("x", "y", "q"):
        left_values = getattr(left, block)
        right_values = getattr(right, block)
        for key, value in left_values.items():
            delta = np.asarray(value, dtype=float) - np.asarray(right_values[key], dtype=float)
            total += float(delta @ delta)
    return float(np.sqrt(total))


def _residual_delta_norm(left, right) -> float:
    total = 0.0
    for name, by_node in left.items():
        for node, value in by_node.items():
            delta = np.asarray(value, dtype=float) - np.asarray(right[name][node], dtype=float)
            total += float(delta @ delta)
    return float(np.sqrt(total))


def _nonnegativity_violation(state: EconomyState) -> float:
    total = 0.0
    for values in (state.x, state.y, state.q):
        for value in values.values():
            negative = np.minimum(np.asarray(value, dtype=float), 0.0)
            total += float(negative @ negative)
    return float(np.sqrt(total))


def _bound_complementarity(state: EconomyState, grads) -> float:
    total = 0.0
    for block in ("x", "y", "q"):
        values = getattr(state, block)
        for key, value in values.items():
            multiplier = np.maximum(-np.asarray(grads[block][key], dtype=float), 0.0)
            product = np.asarray(value, dtype=float) * multiplier
            total += float(product @ product)
    return float(np.sqrt(total))
