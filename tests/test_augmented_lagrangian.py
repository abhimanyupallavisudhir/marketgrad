import numpy as np

import marketgrad as mg


def _coupled_chain_graph():
    graph = mg.EconomyGraph(["ore", "energy"])
    graph.add_node("mine", production=mg.FixedResource([3.0, 1.0]))
    graph.add_node("factory", production=mg.LinearProduction([[0.15, 0.9], [0.8, 0.1]]))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[1.0, 1.0]))
    graph.add_edge("mine", "factory")
    graph.add_edge("factory", "consumer")
    return graph


def _final_constraint_residual(history):
    return history.production_residuals[-1] + history.flow_residuals[-1] + history.input_residuals[-1]


def test_augmented_lagrangian_reduces_coupled_constraint_residuals_more_than_primal_dual():
    graph = _coupled_chain_graph()

    primal_dual_history = mg.PrimalDualOptimizer(
        graph,
        max_steps=8,
        primal_lr=5e-3,
        dual_lr=1e-2,
        rho=1.0,
    ).optimize()
    augmented_history = mg.AugmentedLagrangianOptimizer(
        graph,
        rho=2.0,
        rho_schedule=1.1,
        max_outer_steps=8,
        max_inner_steps=100,
        primal_lr=2e-2,
        inner_tol=1e-8,
        outer_tol=1e-8,
    ).optimize()

    primal_dual_residual = _final_constraint_residual(primal_dual_history)
    augmented_residual = _final_constraint_residual(augmented_history)

    assert augmented_residual < 0.1 * primal_dual_residual
    assert augmented_history.input_residuals[-1] < primal_dual_history.input_residuals[-1]
    assert augmented_history.production_residuals[-1] < primal_dual_history.production_residuals[-1]
    assert augmented_history.flow_residuals[-1] < primal_dual_history.flow_residuals[-1]


def test_augmented_lagrangian_supports_rho_schedule_and_loop_stopping_criteria():
    graph = _coupled_chain_graph()

    scheduled_history = mg.AugmentedLagrangianOptimizer(
        graph,
        rho=1.0,
        rho_schedule=2.0,
        max_outer_steps=3,
        max_inner_steps=10,
        min_inner_steps=2,
        inner_tol=1e9,
        outer_tol=0.0,
    ).optimize()

    assert scheduled_history.diagnostics["rho_history"] == [1.0, 2.0, 4.0]
    assert scheduled_history.diagnostics["inner_steps"] == [2, 2, 2]
    assert scheduled_history.diagnostics["stop_reason"] == "max_outer_steps"
    assert not scheduled_history.diagnostics["converged"]

    early_stop_history = mg.AugmentedLagrangianOptimizer(
        graph,
        max_outer_steps=5,
        max_inner_steps=10,
        min_inner_steps=1,
        inner_tol=1e9,
        outer_tol=np.inf,
    ).optimize()

    assert len(early_stop_history.states) == 1
    assert early_stop_history.diagnostics["stop_reason"] == "outer_tol"
    assert early_stop_history.diagnostics["converged"]
