from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import Array, EdgeId, NodeId

from .primal_dual import compute_primal_dual_residuals
from .shares import total_welfare


@dataclass
class ADMMNodeVariables:
    x: Array
    y: Array
    incoming_q: dict[EdgeId, Array] = field(default_factory=dict)
    outgoing_q: dict[EdgeId, Array] = field(default_factory=dict)


@dataclass
class ADMMNodeDualVariables:
    x: Array
    y: Array
    incoming_q: dict[EdgeId, Array] = field(default_factory=dict)
    outgoing_q: dict[EdgeId, Array] = field(default_factory=dict)


@dataclass
class ADMMConsensusVariables:
    node_inputs: dict[NodeId, Array]
    node_outputs: dict[NodeId, Array]
    edge_flows: dict[EdgeId, Array]


@dataclass
class ADMMHistory:
    states: list[EconomyState] = field(default_factory=list)
    welfare: list[float] = field(default_factory=list)
    primal_residuals: list[float] = field(default_factory=list)
    dual_residuals: list[float] = field(default_factory=list)
    consensus_errors: list[float] = field(default_factory=list)
    production_residuals: list[float] = field(default_factory=list)
    flow_residuals: list[float] = field(default_factory=list)
    input_residuals: list[float] = field(default_factory=list)
    local_solve_iterations: list[int] = field(default_factory=list)
    local_variables: list[dict[NodeId, ADMMNodeVariables]] = field(default_factory=list)
    consensus_variables: list[ADMMConsensusVariables] = field(default_factory=list)
    scaled_dual_variables: list[dict[NodeId, ADMMNodeDualVariables]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


class ADMMOptimizer:
    """Consensus ADMM optimizer with node-local subproblems.

    The decomposition gives every node local copies of its input bundle, output
    bundle, incoming edge flows, and outgoing edge flows.  The ADMM consensus
    step averages those local copies into global node and edge variables, while
    scaled dual variables track disagreement between local and consensus copies.
    """

    def __init__(
        self,
        graph: EconomyGraph,
        *,
        rho: float = 1.0,
        local_solver: str = "lbfgs",
        consensus_variables=None,
        max_steps: int = 1000,
        tolerance: float = 1e-8,
        enforce_nonnegativity: bool = True,
        local_objective_weight: float = 1.0,
    ):
        if rho <= 0:
            raise ValueError("rho must be positive")
        self.graph = graph
        self.rho = rho
        self.local_solver = local_solver
        self.consensus_variable_names = tuple(consensus_variables or ["edge_flows", "node_inputs", "node_outputs"])
        unknown = set(self.consensus_variable_names) - {"edge_flows", "node_inputs", "node_outputs"}
        if unknown:
            raise ValueError(f"unknown consensus variables: {sorted(unknown)!r}")
        self.max_steps = max_steps
        self.tolerance = tolerance
        self.enforce_nonnegativity = enforce_nonnegativity
        self.local_objective_weight = local_objective_weight

    def optimize(self, initial_state: EconomyState | None = None, *, max_steps: int | None = None, tolerance: float | None = None) -> ADMMHistory:
        consensus = self._initial_consensus(initial_state)
        local = self._initial_local_variables(consensus)
        dual = self._initial_scaled_duals()
        history = ADMMHistory()
        max_steps = self.max_steps if max_steps is None else max_steps
        tolerance = self.tolerance if tolerance is None else tolerance
        converged = False

        for _ in range(max_steps):
            previous_consensus = _copy_consensus(consensus)
            local, local_iterations = self._solve_local_subproblems(consensus, dual)
            consensus = self._update_consensus(local, dual)
            primal_residual = self._primal_residual(local, consensus)
            dual_residual = self._dual_residual(consensus, previous_consensus)
            dual = self._update_scaled_duals(local, consensus, dual)
            state = self._state_from_consensus(consensus, dual, primal_residual, dual_residual)
            residuals = compute_primal_dual_residuals(self.graph, state)

            history.states.append(state)
            history.welfare.append(total_welfare(self.graph, state))
            history.primal_residuals.append(primal_residual)
            history.dual_residuals.append(dual_residual)
            history.consensus_errors.append(primal_residual)
            history.production_residuals.append(_dict_norm(residuals["prod"]))
            history.flow_residuals.append(_dict_norm(residuals["out"]))
            history.input_residuals.append(_dict_norm(residuals["in"]))
            history.local_solve_iterations.append(local_iterations)
            history.local_variables.append(_copy_local_variables(local))
            history.consensus_variables.append(_copy_consensus(consensus))
            history.scaled_dual_variables.append(_copy_scaled_duals(dual))

            if primal_residual <= tolerance and dual_residual <= tolerance:
                converged = True
                break

        history.diagnostics.update(
            {
                "converged": converged,
                "steps": len(history.states),
                "method": "admm",
                "rho": self.rho,
                "local_solver": self.local_solver,
                "local_solver_backend": "projection",
                "consensus_variables": list(self.consensus_variable_names),
                "primal_residual": history.primal_residuals[-1] if history.primal_residuals else 0.0,
                "dual_residual": history.dual_residuals[-1] if history.dual_residuals else 0.0,
                "consensus_error": history.consensus_errors[-1] if history.consensus_errors else 0.0,
                "local_solve_iterations": history.local_solve_iterations[-1] if history.local_solve_iterations else 0,
                "final_consensus_variables": _copy_consensus(consensus),
                "final_scaled_dual_variables": _copy_scaled_duals(dual),
            }
        )
        return history

    def _initial_consensus(self, initial_state: EconomyState | None) -> ADMMConsensusVariables:
        if initial_state is not None:
            return ADMMConsensusVariables(
                node_inputs={node: np.asarray(initial_state.x[node], dtype=float).copy() for node in self.graph.nodes},
                node_outputs={node: np.asarray(initial_state.y[node], dtype=float).copy() for node in self.graph.nodes},
                edge_flows={edge.id: np.asarray(initial_state.q[edge.id], dtype=float).copy() for edge in self.graph.edges},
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
        return ADMMConsensusVariables(node_inputs=x, node_outputs=y, edge_flows=q)

    def _initial_local_variables(self, consensus: ADMMConsensusVariables) -> dict[NodeId, ADMMNodeVariables]:
        local = {}
        for node in self.graph.nodes:
            local[node] = ADMMNodeVariables(
                x=consensus.node_inputs[node].copy(),
                y=consensus.node_outputs[node].copy(),
                incoming_q={edge.id: consensus.edge_flows[edge.id].copy() for edge in self.graph.in_edges(node)},
                outgoing_q={edge.id: consensus.edge_flows[edge.id].copy() for edge in self.graph.out_edges(node)},
            )
        return local

    def _initial_scaled_duals(self) -> dict[NodeId, ADMMNodeDualVariables]:
        dual = {}
        for node in self.graph.nodes:
            dual[node] = ADMMNodeDualVariables(
                x=self.graph.goods.zeros(),
                y=self.graph.goods.zeros(),
                incoming_q={edge.id: self.graph.goods.zeros() for edge in self.graph.in_edges(node)},
                outgoing_q={edge.id: self.graph.goods.zeros() for edge in self.graph.out_edges(node)},
            )
        return dual

    def _solve_local_subproblems(
        self,
        consensus: ADMMConsensusVariables,
        dual: dict[NodeId, ADMMNodeDualVariables],
    ) -> tuple[dict[NodeId, ADMMNodeVariables], int]:
        local = {}
        iterations = 0
        for node_id in self.graph.nodes:
            local[node_id] = self._solve_node_local(node_id, consensus, dual[node_id])
            iterations += 1
        return local, iterations

    def _solve_node_local(
        self,
        node_id: NodeId,
        consensus: ADMMConsensusVariables,
        dual: ADMMNodeDualVariables,
    ) -> ADMMNodeVariables:
        node = self.graph.nodes[node_id]
        x_target = consensus.node_inputs[node_id] - dual.x
        if node.utility is not None and self.local_objective_weight != 0.0:
            grad_x = np.asarray(node.utility.grad_x(consensus.node_inputs[node_id], consensus.node_outputs[node_id]), dtype=float)
            grad_y = np.asarray(node.utility.grad_y(consensus.node_inputs[node_id], consensus.node_outputs[node_id]), dtype=float)
            x_target = x_target + (self.local_objective_weight / self.rho) * (
                grad_x + np.asarray(node.production.vjp(consensus.node_inputs[node_id], grad_y), dtype=float)
            )
        incoming_targets = {
            edge.id: consensus.edge_flows[edge.id] - dual.incoming_q[edge.id]
            for edge in self.graph.in_edges(node_id)
        }
        outgoing_targets = {
            edge.id: consensus.edge_flows[edge.id] - dual.outgoing_q[edge.id]
            for edge in self.graph.out_edges(node_id)
        }
        x, incoming_q = self._project_input_balance(node_id, x_target, incoming_targets)
        if self.enforce_nonnegativity:
            x = np.maximum(x, 0.0)
        y = np.asarray(node.production.forward(x), dtype=float)
        outgoing_q = self._project_output_balance(node_id, y, outgoing_targets)
        return ADMMNodeVariables(x=x, y=y, incoming_q=incoming_q, outgoing_q=outgoing_q)

    def _project_input_balance(
        self,
        node_id: NodeId,
        x_target: Array,
        incoming_targets: dict[EdgeId, Array],
    ) -> tuple[Array, dict[EdgeId, Array]]:
        if not incoming_targets:
            return self.graph.resources[node_id].copy(), {}
        incoming_sum = sum((value for value in incoming_targets.values()), self.graph.goods.zeros())
        correction = (x_target - self.graph.resources[node_id] - incoming_sum) / (len(incoming_targets) + 1.0)
        incoming = {edge_id: value + correction for edge_id, value in incoming_targets.items()}
        if self.enforce_nonnegativity:
            incoming = {edge_id: np.maximum(value, 0.0) for edge_id, value in incoming.items()}
        x = self.graph.resources[node_id] + sum((value for value in incoming.values()), self.graph.goods.zeros())
        return x, incoming

    def _project_output_balance(
        self,
        node_id: NodeId,
        y: Array,
        outgoing_targets: dict[EdgeId, Array],
    ) -> dict[EdgeId, Array]:
        if not outgoing_targets:
            return {}
        outgoing = {edge_id: self.graph.goods.zeros() for edge_id in outgoing_targets}
        for good in range(self.graph.n_goods):
            active_edges = []
            target_values = []
            for edge in self.graph.out_edges(node_id):
                if edge.id not in outgoing_targets:
                    continue
                if edge.allowed_goods is not None and not bool(edge.allowed_goods[good]):
                    continue
                active_edges.append(edge)
                target_values.append(max(float(outgoing_targets[edge.id][good]), 0.0))
            if not active_edges:
                continue
            total_target = sum(target_values)
            amount = max(float(y[good]), 0.0) if self.enforce_nonnegativity else float(y[good])
            if total_target > 0.0:
                values = [amount * value / total_target for value in target_values]
            else:
                values = [amount / len(active_edges) for _ in active_edges]
            for edge, value in zip(active_edges, values):
                if edge.capacity is not None:
                    value = min(value, float(edge.capacity[good]))
                outgoing[edge.id][good] = value
        return outgoing

    def _update_consensus(
        self,
        local: dict[NodeId, ADMMNodeVariables],
        dual: dict[NodeId, ADMMNodeDualVariables],
    ) -> ADMMConsensusVariables:
        node_inputs = {node: local[node].x + dual[node].x for node in self.graph.nodes}
        node_outputs = {node: local[node].y + dual[node].y for node in self.graph.nodes}
        edge_flows = {}
        for edge in self.graph.edges:
            source_value = local[edge.source].outgoing_q[edge.id] + dual[edge.source].outgoing_q[edge.id]
            target_value = local[edge.target].incoming_q[edge.id] + dual[edge.target].incoming_q[edge.id]
            edge_flows[edge.id] = 0.5 * (source_value + target_value)
        return ADMMConsensusVariables(node_inputs=node_inputs, node_outputs=node_outputs, edge_flows=edge_flows)

    def _update_scaled_duals(
        self,
        local: dict[NodeId, ADMMNodeVariables],
        consensus: ADMMConsensusVariables,
        dual: dict[NodeId, ADMMNodeDualVariables],
    ) -> dict[NodeId, ADMMNodeDualVariables]:
        updated = {}
        for node in self.graph.nodes:
            updated[node] = ADMMNodeDualVariables(
                x=dual[node].x + local[node].x - consensus.node_inputs[node],
                y=dual[node].y + local[node].y - consensus.node_outputs[node],
                incoming_q={
                    edge.id: dual[node].incoming_q[edge.id] + local[node].incoming_q[edge.id] - consensus.edge_flows[edge.id]
                    for edge in self.graph.in_edges(node)
                },
                outgoing_q={
                    edge.id: dual[node].outgoing_q[edge.id] + local[node].outgoing_q[edge.id] - consensus.edge_flows[edge.id]
                    for edge in self.graph.out_edges(node)
                },
            )
        return updated

    def _state_from_consensus(
        self,
        consensus: ADMMConsensusVariables,
        dual: dict[NodeId, ADMMNodeDualVariables],
        primal_residual: float,
        dual_residual: float,
    ) -> EconomyState:
        return EconomyState(
            x={node: value.copy() for node, value in consensus.node_inputs.items()},
            y={node: value.copy() for node, value in consensus.node_outputs.items()},
            q={edge: value.copy() for edge, value in consensus.edge_flows.items()},
            multipliers={"scaled_dual": _copy_scaled_duals(dual)},
            diagnostics={
                "method": "admm",
                "rho": self.rho,
                "primal_residual": primal_residual,
                "dual_residual": dual_residual,
                "consensus_error": primal_residual,
            },
        )

    def _primal_residual(self, local: dict[NodeId, ADMMNodeVariables], consensus: ADMMConsensusVariables) -> float:
        residuals = []
        for node in self.graph.nodes:
            residuals.append(local[node].x - consensus.node_inputs[node])
            residuals.append(local[node].y - consensus.node_outputs[node])
            residuals.extend(value - consensus.edge_flows[edge] for edge, value in local[node].incoming_q.items())
            residuals.extend(value - consensus.edge_flows[edge] for edge, value in local[node].outgoing_q.items())
        return _array_norm(residuals)

    def _dual_residual(self, consensus: ADMMConsensusVariables, previous: ADMMConsensusVariables) -> float:
        residuals = []
        for node in self.graph.nodes:
            residuals.append(consensus.node_inputs[node] - previous.node_inputs[node])
            residuals.append(consensus.node_outputs[node] - previous.node_outputs[node])
        for edge in self.graph.edge_ids:
            residuals.append(consensus.edge_flows[edge] - previous.edge_flows[edge])
        return self.rho * _array_norm(residuals)


def _array_norm(values) -> float:
    arrays = [np.asarray(value, dtype=float).reshape(-1) for value in values]
    if not arrays:
        return 0.0
    return float(np.linalg.norm(np.concatenate(arrays)))


def _dict_norm(values: dict[Any, Array]) -> float:
    return _array_norm(values.values())


def _copy_consensus(consensus: ADMMConsensusVariables) -> ADMMConsensusVariables:
    return ADMMConsensusVariables(
        node_inputs={node: value.copy() for node, value in consensus.node_inputs.items()},
        node_outputs={node: value.copy() for node, value in consensus.node_outputs.items()},
        edge_flows={edge: value.copy() for edge, value in consensus.edge_flows.items()},
    )


def _copy_local_variables(local: dict[NodeId, ADMMNodeVariables]) -> dict[NodeId, ADMMNodeVariables]:
    return {
        node: ADMMNodeVariables(
            x=value.x.copy(),
            y=value.y.copy(),
            incoming_q={edge: flow.copy() for edge, flow in value.incoming_q.items()},
            outgoing_q={edge: flow.copy() for edge, flow in value.outgoing_q.items()},
        )
        for node, value in local.items()
    }


def _copy_scaled_duals(dual: dict[NodeId, ADMMNodeDualVariables]) -> dict[NodeId, ADMMNodeDualVariables]:
    return {
        node: ADMMNodeDualVariables(
            x=value.x.copy(),
            y=value.y.copy(),
            incoming_q={edge: flow.copy() for edge, flow in value.incoming_q.items()},
            outgoing_q={edge: flow.copy() for edge, flow in value.outgoing_q.items()},
        )
        for node, value in dual.items()
    }
