import numpy as np

import marketgrad as mg


def test_primal_dual_optimizer_logs_residuals_and_nonnegative_state():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource([3.0]))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[1.0]))
    graph.add_edge("farm", "consumer")

    history = mg.PrimalDualOptimizer(graph, max_steps=5, primal_lr=1e-3, dual_lr=1e-2).optimize()

    assert len(history.states) == 5
    assert len(history.production_residuals) == 5
    assert len(history.flow_residuals) == 5
    assert len(history.input_residuals) == 5
    for state in history.states:
        for value in state.x.values():
            assert np.all(value >= 0.0)
        for value in state.y.values():
            assert np.all(value >= 0.0)
        for value in state.q.values():
            assert np.all(value >= 0.0)
