import numpy as np
import pytest

import marketgrad as mg


def _chain_graph():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource([3.0]))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[1.0]))
    graph.add_edge("farm", "consumer")
    return graph


def test_primal_dual_optimizer_logs_residuals_and_nonnegative_state():
    graph = _chain_graph()
    history = mg.PrimalDualOptimizer(graph, max_steps=5, primal_lr=1e-3, dual_lr=1e-2).optimize()

    assert len(history.states) == 5
    assert len(history.primal_residuals) == 5
    assert len(history.dual_residuals) == 5
    assert len(history.production_residuals) == 5
    assert len(history.flow_residuals) == 5
    assert len(history.input_residuals) == 5
    assert len(history.complementarity) == 5
    assert len(history.feasibility) == 5
    assert len(history.objective) == 5
    assert len(history.gradient_norms) == 5
    for state in history.states:
        for value in state.x.values():
            assert np.all(value >= 0.0)
        for value in state.y.values():
            assert np.all(value >= 0.0)
        for value in state.q.values():
            assert np.all(value >= 0.0)


def test_primal_dual_optimizer_converges_on_simple_feasible_chain():
    graph = _chain_graph()

    history = mg.PrimalDualOptimizer(
        graph,
        max_steps=2000,
        primal_lr=0.02,
        dual_lr=0.02,
        rho=10.0,
        tolerance=1e-10,
    ).optimize()
    state = history.states[-1]

    assert history.primal_residuals[-1] < 5e-3
    assert history.dual_residuals[-1] < 2e-3
    assert history.feasibility[-1] < 5e-3
    assert history.objective[-1] == pytest.approx(3.0, abs=1e-2)
    assert state.x["consumer"][0] == pytest.approx(3.0, abs=1e-2)
    assert state.y["farm"][0] == pytest.approx(3.0, abs=1e-2)
    assert state.q[("farm", "consumer")][0] == pytest.approx(3.0, abs=1e-2)


def test_primal_dual_optimizer_recovers_from_temporarily_infeasible_state():
    graph = _chain_graph()
    initial_state = mg.EconomyState(
        x={"farm": graph.goods.zeros(), "consumer": graph.goods.bundle([20.0])},
        y={"farm": graph.goods.zeros(), "consumer": graph.goods.zeros()},
        q={("farm", "consumer"): graph.goods.zeros()},
    )

    history = mg.PrimalDualOptimizer(
        graph,
        max_steps=2000,
        primal_lr=0.02,
        dual_lr=0.02,
        rho=10.0,
        tolerance=1e-10,
    ).optimize(initial_state)

    assert history.feasibility[0] > 10.0
    assert history.feasibility[-1] < 5e-3
    assert history.feasibility[-1] < history.feasibility[0] * 1e-3
    assert history.objective[-1] == pytest.approx(3.0, abs=1e-2)
