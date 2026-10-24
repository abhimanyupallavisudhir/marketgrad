import numpy as np

import marketgrad as mg


def build_simple_split():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
    graph.add_node("alice", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 1.0}))
    graph.add_node("bob", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 2.0}))
    graph.add_edge("farm", "alice")
    graph.add_edge("farm", "bob")
    return graph


def test_simple_split_equates_active_marginal_values():
    graph = build_simple_split()
    optimizer = mg.SharesOptimizer(graph, learning_rate=0.05, max_steps=600, tolerance=1e-12)
    history = optimizer.optimize()
    state = history.states[-1]

    alice_q = state.q[("farm", "alice")][0]
    bob_q = state.q[("farm", "bob")][0]

    assert np.isclose(alice_q + bob_q, 10.0)
    assert np.isclose(alice_q / bob_q, 0.5, atol=2e-2)
    assert np.isclose(state.input_values["alice"][0], state.input_values["bob"][0], atol=1e-2)


def test_example_user_api_runs():
    graph = build_simple_split()
    history = mg.SharesOptimizer(graph, update_rule="mirror_ascent", learning_rate=0.05).optimize(max_steps=5)
    assert len(history.states) == 5
    assert history.welfare[-1] > history.welfare[0]
