import numpy as np

import marketgrad as mg

from tests.test_simple_split import build_simple_split


def test_share_feasibility_for_all_optimizer_states():
    graph = build_simple_split()
    history = mg.SharesOptimizer(graph, update_rule="projected_gradient", learning_rate=0.01).optimize(max_steps=20)

    for state in history.states:
        outgoing = state.q[("farm", "alice")] + state.q[("farm", "bob")]
        assert np.allclose(outgoing, state.y["farm"])
        shares = state.shares[("farm", "alice")] + state.shares[("farm", "bob")]
        assert np.allclose(shares, np.ones_like(shares))


def test_softmax_logits_update_remains_on_simplex():
    graph = build_simple_split()
    history = mg.SharesOptimizer(graph, update_rule="softmax_logits", learning_rate=0.1).optimize(max_steps=10)
    final_shares = history.diagnostics["final_shares"]
    assert np.isclose(final_shares[("farm", "alice")][0] + final_shares[("farm", "bob")][0], 1.0)
    assert final_shares[("farm", "alice")][0] >= 0.0
    assert final_shares[("farm", "bob")][0] >= 0.0


def test_share_gradient_check_passes():
    graph = build_simple_split()
    result = mg.check_share_gradients(graph, tolerance=1e-4)
    assert result["passed"], result
