from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from marketgrad.core.state import EconomyState

from .primal_dual import (
    PrimalDualHistory,
    PrimalDualOptimizer,
    _copy_state_with_multipliers,
    _multiplier_norm,
    _residual_norm,
    augmented_lagrangian,
    compute_primal_dual_residuals,
)
from .shares import total_welfare


class AugmentedLagrangianOptimizer(PrimalDualOptimizer):
    def __init__(
        self,
        graph,
        *,
        rho: float = 1.0,
        primal_optimizer: str = "adam",
        dual_lr: float | None = None,
        enforce_nonnegativity: bool = True,
        allow_constraint_violation: bool = True,
        max_outer_steps: int = 100,
        max_inner_steps: int = 100,
        primal_lr: float = 1e-3,
        rho_schedule: float | Sequence[float] | Callable[[int, float, float], float] | None = None,
        inner_tol: float = 1e-6,
        outer_tol: float = 1e-6,
        min_inner_steps: int = 1,
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_epsilon: float = 1e-8,
    ):
        super().__init__(
            graph,
            method="augmented_lagrangian",
            rho=rho,
            primal_lr=primal_lr,
            dual_lr=rho if dual_lr is None else dual_lr,
            enforce_nonnegativity=enforce_nonnegativity,
            allow_constraint_violation=allow_constraint_violation,
            max_steps=max_outer_steps,
        )
        self.dual_lr = dual_lr
        self.primal_optimizer = primal_optimizer
        self.max_inner_steps = max_inner_steps
        self.rho_schedule = rho_schedule
        self.inner_tol = inner_tol
        self.outer_tol = outer_tol
        self.min_inner_steps = min_inner_steps
        self.adam_beta1 = adam_beta1
        self.adam_beta2 = adam_beta2
        self.adam_epsilon = adam_epsilon

    def optimize(self, initial_state: EconomyState | None = None, *, max_steps: int | None = None) -> PrimalDualHistory:
        state = self._initial_state(initial_state)
        multipliers = {
            "prod": {node: self.graph.goods.zeros() for node in self.graph.nodes},
            "in": {node: self.graph.goods.zeros() for node in self.graph.nodes},
            "out": {node: self.graph.goods.zeros() for node in self.graph.nodes},
        }
        history = PrimalDualHistory()
        max_outer_steps = self.max_steps if max_steps is None else max_steps
        rho = self._initial_rho()
        rho_history: list[float] = []
        inner_steps_history: list[int] = []
        inner_grad_norms: list[float] = []
        outer_residuals: list[float] = []
        stop_reason = "max_outer_steps"

        for outer_step in range(max_outer_steps):
            state, inner_steps, inner_grad_norm = self._run_inner_primal_solve(state, multipliers, rho)
            residuals = compute_primal_dual_residuals(self.graph, state)
            residual_norm = self._constraint_residual_norm(residuals)
            self._update_multipliers(multipliers, residuals, rho)
            residuals_after_update = compute_primal_dual_residuals(self.graph, state)
            lagrangian_value = augmented_lagrangian(self.graph, state, multipliers, residuals_after_update, rho)
            grads = self._augmented_primal_gradients(state, multipliers, residuals_after_update, rho)

            history.states.append(_copy_state_with_multipliers(state, multipliers))
            history.welfare.append(total_welfare(self.graph, state))
            history.lagrangian.append(lagrangian_value)
            history.production_residuals.append(_residual_norm(residuals_after_update["prod"]))
            history.flow_residuals.append(_residual_norm(residuals_after_update["out"]))
            history.input_residuals.append(_residual_norm(residuals_after_update["in"]))
            history.dual_norms.append(_multiplier_norm(multipliers))
            history.primal_grad_norms.append(
                _residual_norm(grads["x"]) + _residual_norm(grads["y"]) + _residual_norm(grads["q"])
            )
            history.dual_grad_norms.append(residual_norm)
            rho_history.append(rho)
            inner_steps_history.append(inner_steps)
            inner_grad_norms.append(inner_grad_norm)
            outer_residuals.append(residual_norm)

            if residual_norm <= self.outer_tol:
                stop_reason = "outer_tol"
                break
            rho = self._next_rho(outer_step, rho, residual_norm)

        self.rho = rho
        history.diagnostics.update(
            {
                "steps": len(history.states),
                "method": self.method,
                "rho": rho,
                "rho_history": rho_history,
                "inner_steps": inner_steps_history,
                "inner_grad_norms": inner_grad_norms,
                "outer_residuals": outer_residuals,
                "outer_tol": self.outer_tol,
                "inner_tol": self.inner_tol,
                "stop_reason": stop_reason,
                "converged": stop_reason == "outer_tol",
            }
        )
        return history

    def _run_inner_primal_solve(self, state, multipliers, rho: float):
        optimizer = self.primal_optimizer.lower()
        if optimizer not in {"adam", "gd", "gradient", "gradient_ascent"}:
            raise ValueError(f"unknown primal_optimizer {self.primal_optimizer!r}")
        moments = _optimizer_moments(self.graph, state) if optimizer == "adam" else None
        inner_steps = 0
        grad_norm = float("inf")
        for inner_step in range(self.max_inner_steps):
            residuals = compute_primal_dual_residuals(self.graph, state)
            grads = self._augmented_primal_gradients(state, multipliers, residuals, rho)
            grad_norm = _residual_norm(grads["x"]) + _residual_norm(grads["y"]) + _residual_norm(grads["q"])
            inner_steps = inner_step + 1
            if inner_steps >= self.min_inner_steps and grad_norm <= self.inner_tol:
                break
            if optimizer == "adam":
                state = self._apply_adam_step(state, grads, moments, inner_steps)
            else:
                state = self._apply_primal_step(state, grads)
        return state, inner_steps, grad_norm

    def _augmented_primal_gradients(self, state: EconomyState, multipliers, residuals, rho: float):
        grad_x = {node: self.graph.goods.zeros() for node in self.graph.nodes}
        grad_y = {node: self.graph.goods.zeros() for node in self.graph.nodes}
        grad_q = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        for node_id, node in self.graph.nodes.items():
            if node.utility is not None:
                grad_x[node_id] += np.asarray(node.utility.grad_x(state.x[node_id], state.y[node_id]), dtype=float)
                grad_y[node_id] += np.asarray(node.utility.grad_y(state.x[node_id], state.y[node_id]), dtype=float)
            grad_y[node_id] += multipliers["prod"][node_id] + multipliers["out"][node_id]
            grad_y[node_id] -= rho * (residuals["prod"][node_id] + residuals["out"][node_id])

            prod_cotangent = multipliers["prod"][node_id] - rho * residuals["prod"][node_id]
            grad_x[node_id] -= np.asarray(node.production.vjp(state.x[node_id], prod_cotangent), dtype=float)
            grad_x[node_id] += multipliers["in"][node_id] - rho * residuals["in"][node_id]
        for edge in self.graph.edges:
            grad_q[edge.id] += -multipliers["in"][edge.target] - multipliers["out"][edge.source]
            grad_q[edge.id] += rho * residuals["in"][edge.target] + rho * residuals["out"][edge.source]
        return {"x": grad_x, "y": grad_y, "q": grad_q}

    def _apply_adam_step(self, state: EconomyState, grads, moments: dict[str, Any], step: int) -> EconomyState:
        updated = {"x": {}, "y": {}, "q": {}}
        for group in ("x", "y", "q"):
            for key, grad in grads[group].items():
                moments["m"][group][key] = self.adam_beta1 * moments["m"][group][key] + (1.0 - self.adam_beta1) * grad
                moments["v"][group][key] = self.adam_beta2 * moments["v"][group][key] + (1.0 - self.adam_beta2) * (grad * grad)
                m_hat = moments["m"][group][key] / (1.0 - self.adam_beta1**step)
                v_hat = moments["v"][group][key] / (1.0 - self.adam_beta2**step)
                current = getattr(state, group)[key]
                updated[group][key] = current + self.primal_lr * m_hat / (np.sqrt(v_hat) + self.adam_epsilon)
        if self.enforce_nonnegativity:
            for group in ("x", "y", "q"):
                updated[group] = {key: np.maximum(value, 0.0) for key, value in updated[group].items()}
        return EconomyState(x=updated["x"], y=updated["y"], q=updated["q"], diagnostics=dict(state.diagnostics))

    def _update_multipliers(self, multipliers, residuals, rho: float) -> None:
        step_size = rho if self.dual_lr is None else self.dual_lr
        for node in self.graph.nodes:
            multipliers["prod"][node] -= step_size * residuals["prod"][node]
            multipliers["in"][node] -= step_size * residuals["in"][node]
            multipliers["out"][node] -= step_size * residuals["out"][node]

    def _next_rho(self, outer_step: int, rho: float, residual_norm: float) -> float:
        schedule = self.rho_schedule
        if schedule is None:
            return rho
        if callable(schedule):
            return float(schedule(outer_step + 1, rho, residual_norm))
        if isinstance(schedule, (int, float)):
            return float(rho * schedule)
        if not isinstance(schedule, Sequence):
            raise TypeError("rho_schedule must be None, a multiplier, a sequence, or a callable")
        if not schedule:
            return rho
        index = min(outer_step + 1, len(schedule) - 1)
        return float(schedule[index])

    def _initial_rho(self) -> float:
        schedule = self.rho_schedule
        if isinstance(schedule, Sequence) and schedule:
            return float(schedule[0])
        return float(self.rho)

    def _constraint_residual_norm(self, residuals) -> float:
        return _residual_norm(residuals["prod"]) + _residual_norm(residuals["in"]) + _residual_norm(residuals["out"])


def _optimizer_moments(graph, state: EconomyState) -> dict[str, Any]:
    return {
        "m": {
            "x": {node: np.zeros_like(state.x[node], dtype=float) for node in graph.nodes},
            "y": {node: np.zeros_like(state.y[node], dtype=float) for node in graph.nodes},
            "q": {edge.id: np.zeros_like(state.q[edge.id], dtype=float) for edge in graph.edges},
        },
        "v": {
            "x": {node: np.zeros_like(state.x[node], dtype=float) for node in graph.nodes},
            "y": {node: np.zeros_like(state.y[node], dtype=float) for node in graph.nodes},
            "q": {edge.id: np.zeros_like(state.q[edge.id], dtype=float) for edge in graph.edges},
        },
    }
