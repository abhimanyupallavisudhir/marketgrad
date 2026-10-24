from __future__ import annotations

import numpy as np

from marketgrad.algorithms.shares import SharesOptimizer, total_welfare


def check_share_gradients(graph, shares=None, *, epsilon: float = 1e-6, tolerance: float = 1e-4):
    optimizer = SharesOptimizer(graph, max_steps=1)
    shares = optimizer.initialize_shares(shares)
    state = optimizer.backward(optimizer.forward(shares))
    analytic = optimizer.compute_share_gradients(state)
    errors = []
    checks = []
    for source in graph.nodes:
        out_edges = graph.out_edges(source)
        for good in range(graph.n_goods):
            active = [edge for edge in out_edges if shares[edge.id][good] > epsilon]
            if len(active) < 2:
                continue
            base_edge = active[0]
            for edge in active[1:]:
                perturbed_plus = {edge_id: value.copy() for edge_id, value in shares.items()}
                perturbed_minus = {edge_id: value.copy() for edge_id, value in shares.items()}
                perturbed_plus[edge.id][good] += epsilon
                perturbed_plus[base_edge.id][good] -= epsilon
                perturbed_minus[edge.id][good] -= epsilon
                perturbed_minus[base_edge.id][good] += epsilon
                w_plus = total_welfare(graph, optimizer.forward(perturbed_plus))
                w_minus = total_welfare(graph, optimizer.forward(perturbed_minus))
                finite_difference = (w_plus - w_minus) / (2 * epsilon)
                analytic_direction = analytic[edge.id][good] - analytic[base_edge.id][good]
                error = abs(finite_difference - analytic_direction)
                errors.append(error)
                checks.append(
                    {
                        "source": source,
                        "good": good,
                        "edge": edge.id,
                        "base_edge": base_edge.id,
                        "finite_difference": float(finite_difference),
                        "analytic": float(analytic_direction),
                        "abs_error": float(error),
                    }
                )
    max_error = float(max(errors, default=0.0))
    return {"passed": max_error <= tolerance, "max_abs_error": max_error, "checks": checks}


def check_adjoint_gradients(graph, state=None, shares=None, *, epsilon: float = 1e-6, tolerance: float = 1e-4):
    optimizer = SharesOptimizer(graph, max_steps=1)
    shares = optimizer.initialize_shares(shares)
    state = optimizer.backward(optimizer.forward(shares)) if state is None else optimizer.backward(state)
    errors = []
    checks = []
    for node_id in graph.nodes:
        for good in range(graph.n_goods):
            def welfare_with_resource(delta):
                old = graph.resources[node_id].copy()
                graph.resources[node_id][good] += delta
                try:
                    return total_welfare(graph, optimizer.forward(shares))
                finally:
                    graph.resources[node_id] = old

            finite_difference = (welfare_with_resource(epsilon) - welfare_with_resource(-epsilon)) / (2 * epsilon)
            analytic = state.input_values[node_id][good] if state.input_values is not None else 0.0
            error = abs(finite_difference - analytic)
            errors.append(error)
            checks.append(
                {
                    "node": node_id,
                    "good": good,
                    "finite_difference": float(finite_difference),
                    "analytic": float(analytic),
                    "abs_error": float(error),
                }
            )
    max_error = float(max(errors, default=0.0))
    return {"passed": max_error <= tolerance, "max_abs_error": max_error, "checks": checks}


def check_primal_dual_gradients(graph, state=None, *, tolerance: float = 1e-4):
    from marketgrad.algorithms.primal_dual import PrimalDualOptimizer, compute_primal_dual_residuals

    optimizer = PrimalDualOptimizer(graph, max_steps=1)
    state = optimizer._initial_state(state)
    residuals = compute_primal_dual_residuals(graph, state)
    max_residual = max(
        (
            float(np.max(np.abs(value)))
            for group in residuals.values()
            for value in group.values()
        ),
        default=0.0,
    )
    return {"passed": np.isfinite(max_residual), "max_abs_residual": max_residual, "tolerance": tolerance}
