from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import Array, EdgeId, NodeId

from .adjoint import AdjointSolver
from .dag import DagForwardBackwardSolver, physical_feasibility_residual
from .fixed_point import ForwardFixedPointSolver


@dataclass
class ImplicitSCCSolver:
    forward_solver: ForwardFixedPointSolver | None = None
    adjoint_solver: AdjointSolver | None = None
    backend: object | None = None

    def __post_init__(self) -> None:
        self.forward_solver = self.forward_solver or ForwardFixedPointSolver(backend=self.backend)
        self.adjoint_solver = self.adjoint_solver or AdjointSolver(backend=self.backend)

    def solve(self, graph, shares, initial_state=None):
        state = self.forward_solver.solve(graph, shares, initial_state=initial_state)
        return self.adjoint_solver.solve(graph, state, shares)


@dataclass
class HybridGraphSolver:
    dag_solver: DagForwardBackwardSolver | None = None
    cyclic_solver: ImplicitSCCSolver | None = None
    backend: object | None = None

    def __post_init__(self) -> None:
        self.dag_solver = self.dag_solver or DagForwardBackwardSolver(backend=self.backend)
        self.cyclic_solver = self.cyclic_solver or ImplicitSCCSolver(backend=self.backend)

    def solve(self, graph, shares, initial_state=None):
        if graph.is_acyclic():
            return self.dag_solver.solve(graph, shares)
        components = _condensation_components(graph)
        if len(components.components) == 1:
            return self.cyclic_solver.solve(graph, shares, initial_state=initial_state)
        state = self._solve_forward_by_scc(graph, shares, initial_state, components)
        return self._solve_backward_by_scc(graph, shares, state, components)

    def _solve_forward_by_scc(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        initial_state: EconomyState | None,
        components: "_Condensation",
    ) -> EconomyState:
        x = graph.zero_node_dict()
        y = graph.zero_node_dict()
        q = {edge.id: graph.goods.zeros() for edge in graph.edges}
        forward_iterations = 0
        converged = True

        for component_index in components.topological_order:
            nodes = components.components[component_index]
            if _is_cyclic_component(graph, nodes):
                subgraph = _component_subgraph(graph, nodes, q, components.component_by_node)
                subshares = {edge.id: np.asarray(shares[edge.id], dtype=float).copy() for edge in subgraph.edges}
                local_initial_state = _restrict_initial_state(initial_state, subgraph)
                local_state = self.cyclic_solver.forward_solver.solve(subgraph, subshares, initial_state=local_initial_state)
                forward_iterations += int(local_state.diagnostics.get("forward_iterations", 0))
                converged = converged and bool(local_state.diagnostics.get("converged", True))
                for node_id in nodes:
                    x[node_id] = local_state.x[node_id].copy()
                    y[node_id] = local_state.y[node_id].copy()
                for edge in subgraph.edges:
                    q[edge.id] = local_state.q[edge.id].copy()
            else:
                node_id = nodes[0]
                incoming = graph.resources[node_id].copy()
                for edge in graph.in_edges(node_id):
                    incoming += q[edge.id]
                x[node_id] = incoming
                y[node_id] = np.asarray(graph.nodes[node_id].production.forward(x[node_id]), dtype=float)
                forward_iterations += 1

            for node_id in nodes:
                for edge in graph.out_edges(node_id):
                    if components.component_by_node[edge.target] != component_index:
                        q[edge.id] = _edge_flow(edge, shares[edge.id], y[node_id])

        residual = physical_feasibility_residual(graph, y, q)
        return EconomyState(
            x=x,
            y=y,
            q=q,
            shares={edge_id: np.asarray(value, dtype=float).copy() for edge_id, value in shares.items()},
            diagnostics={
                "forward_residual_norm": residual,
                "forward_iterations": forward_iterations,
                "converged": converged,
                "acyclic": False,
                "scc_count": len(components.components),
                "cyclic_scc_count": sum(1 for component in components.components if _is_cyclic_component(graph, component)),
            },
        )

    def _solve_backward_by_scc(
        self,
        graph: EconomyGraph,
        shares: dict[EdgeId, Array],
        state: EconomyState,
        components: "_Condensation",
    ) -> EconomyState:
        input_values = graph.zero_node_dict()
        adjoint_iterations = 0
        converged = bool(state.diagnostics.get("converged", True))
        welfare_weights = _component_welfare_weights(graph, components, self.dag_solver, self.cyclic_solver)

        for component_index in reversed(components.topological_order):
            nodes = components.components[component_index]
            boundary_output_values = _external_output_values(graph, shares, input_values, nodes, components.component_by_node)
            if _is_cyclic_component(graph, nodes):
                subgraph = _component_subgraph(graph, nodes, state.q, components.component_by_node)
                subshares = {edge.id: np.asarray(shares[edge.id], dtype=float).copy() for edge in subgraph.edges}
                local_state = _restrict_state(state, subgraph)
                local_weights = {node_id: welfare_weights.get(node_id, 1.0) for node_id in subgraph.nodes}
                local_state = _solve_local_adjoint(
                    self.cyclic_solver.adjoint_solver,
                    subgraph,
                    local_state,
                    subshares,
                    boundary_output_values,
                    local_weights,
                )
                adjoint_iterations += int(local_state.diagnostics.get("adjoint_iterations", 0))
                converged = converged and bool(local_state.diagnostics.get("converged", True))
                for node_id in nodes:
                    input_values[node_id] = local_state.input_values[node_id].copy()
            else:
                node_id = nodes[0]
                node = graph.nodes[node_id]
                weight = welfare_weights.get(node_id, 1.0)
                grad_y = graph.goods.zeros()
                grad_x = graph.goods.zeros()
                if node.utility is not None:
                    grad_y += weight * np.asarray(node.utility.grad_y(state.x[node_id], state.y[node_id]), dtype=float)
                    grad_x += weight * np.asarray(node.utility.grad_x(state.x[node_id], state.y[node_id]), dtype=float)
                output_value = grad_y + boundary_output_values[node_id]
                input_values[node_id] = grad_x + np.asarray(node.production.vjp(state.x[node_id], output_value), dtype=float)
                adjoint_iterations += 1

        output_values = _all_output_values(graph, shares, state, input_values, welfare_weights)
        state.input_values = input_values
        state.output_values = output_values
        state.prices = input_values
        state.diagnostics.update(
            {
                "adjoint_residual_norm": _adjoint_residual_norm(graph, state, input_values, output_values, welfare_weights),
                "adjoint_iterations": adjoint_iterations,
                "converged": converged,
            }
        )
        return state


@dataclass
class _Condensation:
    components: list[list[NodeId]]
    component_by_node: dict[NodeId, int]
    topological_order: list[int]


def _condensation_components(graph: EconomyGraph) -> _Condensation:
    components = graph.strongly_connected_components()
    component_by_node = {node_id: index for index, component in enumerate(components) for node_id in component}
    successors = {index: set() for index in range(len(components))}
    indegree = {index: 0 for index in range(len(components))}
    for edge in graph.edges:
        source_component = component_by_node[edge.source]
        target_component = component_by_node[edge.target]
        if source_component == target_component or target_component in successors[source_component]:
            continue
        successors[source_component].add(target_component)
        indegree[target_component] += 1
    ready = [index for index in range(len(components)) if indegree[index] == 0]
    order: list[int] = []
    while ready:
        component = ready.pop(0)
        order.append(component)
        for target in sorted(successors[component]):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    return _Condensation(components=components, component_by_node=component_by_node, topological_order=order)


def _is_cyclic_component(graph: EconomyGraph, nodes: list[NodeId]) -> bool:
    if len(nodes) > 1:
        return True
    node_id = nodes[0]
    return any(edge.target == node_id for edge in graph.out_edges(node_id))


def _component_subgraph(
    graph: EconomyGraph,
    nodes: list[NodeId],
    upstream_q: dict[EdgeId, Array],
    component_by_node: dict[NodeId, int],
) -> EconomyGraph:
    node_set = set(nodes)
    component_index = component_by_node[nodes[0]]
    subgraph = EconomyGraph(graph.goods)
    for node_id in nodes:
        resource = graph.resources[node_id].copy()
        for edge in graph.in_edges(node_id):
            if component_by_node[edge.source] != component_index:
                resource += upstream_q[edge.id]
        node = graph.nodes[node_id]
        subgraph.add_node(
            node_id,
            production=node.production,
            utility=node.utility,
            owner=node.owner,
            resource=resource,
            metadata=node.metadata.copy(),
        )
    for edge in graph.edges:
        if edge.source in node_set and edge.target in node_set:
            subgraph.add_edge(
                edge.source,
                edge.target,
                allowed_goods=None if edge.allowed_goods is None else edge.allowed_goods.copy(),
                capacity=None if edge.capacity is None else edge.capacity.copy(),
                transport_cost=None if edge.transport_cost is None else edge.transport_cost.copy(),
                metadata=edge.metadata.copy(),
            )
    return subgraph


def _restrict_initial_state(initial_state: EconomyState | None, graph: EconomyGraph) -> EconomyState | None:
    if initial_state is None:
        return None
    return _restrict_state(initial_state, graph)


def _restrict_state(state: EconomyState, graph: EconomyGraph) -> EconomyState:
    return EconomyState(
        x={node_id: np.asarray(state.x[node_id], dtype=float).copy() for node_id in graph.nodes},
        y={node_id: np.asarray(state.y[node_id], dtype=float).copy() for node_id in graph.nodes},
        q={edge.id: np.asarray(state.q[edge.id], dtype=float).copy() for edge in graph.edges},
        shares=None if state.shares is None else {edge.id: np.asarray(state.shares[edge.id], dtype=float).copy() for edge in graph.edges},
        diagnostics=state.diagnostics.copy(),
    )


def _edge_flow(edge, share: Array, source_output: Array) -> Array:
    flow = np.asarray(share, dtype=float) * np.asarray(source_output, dtype=float)
    if edge.allowed_goods is not None:
        flow = np.where(edge.allowed_goods, flow, 0.0)
    if edge.capacity is not None:
        flow = np.minimum(flow, edge.capacity)
    return np.maximum(flow, 0.0)


def _external_output_values(
    graph: EconomyGraph,
    shares: dict[EdgeId, Array],
    input_values: dict[NodeId, Array],
    nodes: list[NodeId],
    component_by_node: dict[NodeId, int],
) -> dict[NodeId, Array]:
    component_index = component_by_node[nodes[0]]
    values = {node_id: graph.goods.zeros() for node_id in nodes}
    for node_id in nodes:
        for edge in graph.out_edges(node_id):
            if component_by_node[edge.target] != component_index:
                values[node_id] += np.asarray(shares[edge.id], dtype=float) * input_values[edge.target]
    return values


def _all_output_values(
    graph: EconomyGraph,
    shares: dict[EdgeId, Array],
    state: EconomyState,
    input_values: dict[NodeId, Array],
    welfare_weights: dict[NodeId, float],
) -> dict[NodeId, Array]:
    output_values = graph.zero_node_dict()
    for node_id, node in graph.nodes.items():
        weight = welfare_weights.get(node_id, 1.0)
        if node.utility is not None:
            output_values[node_id] += weight * np.asarray(node.utility.grad_y(state.x[node_id], state.y[node_id]), dtype=float)
        for edge in graph.out_edges(node_id):
            output_values[node_id] += np.asarray(shares[edge.id], dtype=float) * input_values[edge.target]
    return output_values


def _adjoint_residual_norm(
    graph: EconomyGraph,
    state: EconomyState,
    input_values: dict[NodeId, Array],
    output_values: dict[NodeId, Array],
    welfare_weights: dict[NodeId, float],
) -> float:
    residuals = []
    for node_id, node in graph.nodes.items():
        weight = welfare_weights.get(node_id, 1.0)
        grad_x = graph.goods.zeros()
        if node.utility is not None:
            grad_x += weight * np.asarray(node.utility.grad_x(state.x[node_id], state.y[node_id]), dtype=float)
        expected = grad_x + np.asarray(node.production.vjp(state.x[node_id], output_values[node_id]), dtype=float)
        residuals.append(input_values[node_id] - expected)
    if not residuals:
        return 0.0
    return float(np.linalg.norm(np.concatenate(residuals)))


def _component_welfare_weights(
    graph: EconomyGraph,
    components: _Condensation,
    dag_solver: DagForwardBackwardSolver,
    cyclic_solver: ImplicitSCCSolver,
) -> dict[NodeId, float]:
    weights = {}
    cyclic_weights = getattr(getattr(cyclic_solver, "adjoint_solver", None), "welfare_weights", {})
    for component in components.components:
        for node_id in component:
            if _is_cyclic_component(graph, component):
                weights[node_id] = cyclic_weights.get(node_id, _welfare_weight(dag_solver, node_id))
            else:
                weights[node_id] = _welfare_weight(dag_solver, node_id)
    return weights


def _solve_local_adjoint(
    adjoint_solver: AdjointSolver,
    graph: EconomyGraph,
    state: EconomyState,
    shares: dict[EdgeId, Array],
    output_value_offsets: dict[NodeId, Array],
    welfare_weights: dict[NodeId, float],
) -> EconomyState:
    if not hasattr(adjoint_solver, "welfare_weights"):
        return adjoint_solver.solve(graph, state, shares, output_value_offsets=output_value_offsets)
    original_weights = adjoint_solver.welfare_weights
    adjoint_solver.welfare_weights = welfare_weights
    try:
        return adjoint_solver.solve(graph, state, shares, output_value_offsets=output_value_offsets)
    finally:
        adjoint_solver.welfare_weights = original_weights


def _welfare_weight(dag_solver: DagForwardBackwardSolver, node_id: NodeId) -> float:
    backward_solver = getattr(dag_solver, "backward_solver", None)
    welfare_weights = getattr(backward_solver, "welfare_weights", {})
    return welfare_weights.get(node_id, 1.0)
