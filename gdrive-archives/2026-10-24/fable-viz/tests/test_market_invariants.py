import numpy as np

import marketgrad as mg

from tests.test_simple_split import build_simple_split


def test_market_simulation_invariants_and_money_conservation():
    graph = build_simple_split()
    agents = {
        "farm_owner": mg.Agent(wealth=0.0, owned_nodes=["farm"]),
        "alice": mg.Agent(wealth=10.0, owned_nodes=["alice"]),
        "bob": mg.Agent(wealth=10.0, owned_nodes=["bob"]),
    }

    history = mg.DecentralizedMarketSimulator(graph, agents=agents, max_ticks=10).run()

    assert history.diagnostics["money_conservation_error"] < 1e-9
    for state in history.states:
        assert not state.diagnostics["constraint_violations"]
        for wealth in state.wealths.values():
            assert wealth >= -1e-12
        supply = state.diagnostics["supply"]
        for edge, flow in state.q.items():
            assert np.all(flow >= -1e-12)
        for source in graph.nodes:
            outgoing = sum((state.q[edge.id] for edge in graph.out_edges(source)), graph.goods.zeros())
            assert np.all(outgoing <= supply[source] + 1e-9)
