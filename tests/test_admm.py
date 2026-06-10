import numpy as np

import marketgrad as mg


def _chain_graph():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource([3.0]))
    graph.add_node("mill", production=mg.Identity())
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[1.0]))
    graph.add_edge("farm", "mill")
    graph.add_edge("mill", "consumer")
    return graph


def test_admm_exposes_local_consensus_and_scaled_dual_variables():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource([3.0]))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[1.0]))
    graph.add_edge("farm", "consumer")

    history = mg.ADMMOptimizer(graph, max_steps=3).optimize()

    assert history.local_variables
    assert history.consensus_variables
    assert history.scaled_dual_variables
    assert ("farm", "consumer") in history.local_variables[-1]["farm"].outgoing_q
    assert ("farm", "consumer") in history.local_variables[-1]["consumer"].incoming_q
    assert ("farm", "consumer") in history.consensus_variables[-1].edge_flows
    assert ("farm", "consumer") in history.scaled_dual_variables[-1]["farm"].outgoing_q
    assert history.states[-1].multipliers is not None
    assert "scaled_dual" in history.states[-1].multipliers


def test_admm_consensus_converges_on_decomposable_chain():
    graph = _chain_graph()

    history = mg.ADMMOptimizer(graph, max_steps=300, tolerance=1e-8).optimize()
    state = history.states[-1]

    assert history.diagnostics["converged"]
    assert history.primal_residuals[-1] < 1e-7
    assert history.dual_residuals[-1] < 1e-7
    assert history.consensus_errors[-1] < 1e-7
    assert np.allclose(state.q[("farm", "mill")], [3.0], atol=1e-6)
    assert np.allclose(state.q[("mill", "consumer")], [3.0], atol=1e-6)
    assert np.allclose(state.x["mill"], [3.0], atol=1e-6)
    assert np.allclose(state.x["consumer"], [3.0], atol=1e-6)


def test_admm_logs_residual_diagnostics_for_decomposable_graph():
    graph = _chain_graph()

    history = mg.ADMMOptimizer(graph, max_steps=300, tolerance=1e-8).optimize()

    assert len(history.primal_residuals) == len(history.states)
    assert len(history.dual_residuals) == len(history.states)
    assert len(history.production_residuals) == len(history.states)
    assert len(history.flow_residuals) == len(history.states)
    assert len(history.input_residuals) == len(history.states)
    assert history.production_residuals[-1] < 1e-7
    assert history.flow_residuals[-1] < 1e-7
    assert history.input_residuals[-1] < 1e-7
    assert history.states[-1].diagnostics["primal_residual"] == history.primal_residuals[-1]
    assert history.states[-1].diagnostics["dual_residual"] == history.dual_residuals[-1]
    assert history.diagnostics["rho"] == 1.0
    assert history.diagnostics["local_solve_iterations"] == len(graph.nodes)
