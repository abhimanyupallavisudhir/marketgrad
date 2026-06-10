import numpy as np

import marketgrad as mg


def build_chain_market():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("source", production=mg.FixedResource({"grain": 10.0}))
    graph.add_node("processor", production=mg.Identity())
    graph.add_node("consumer", production=mg.Sink())
    graph.add_edge("source", "processor")
    graph.add_edge("processor", "consumer")
    agents = {
        "source": mg.Agent(wealth=0.0, owned_nodes=["source"]),
        "processor": mg.Agent(wealth=4.0, owned_nodes=["processor"]),
        "consumer": mg.Agent(wealth=10.0, owned_nodes=["consumer"]),
    }
    return graph, agents


def run_chain(schedule, **kwargs):
    graph, agents = build_chain_market()
    return mg.DecentralizedMarketSimulator(
        graph,
        agents=agents,
        clearing="market_maker",
        update_schedule=schedule,
        max_ticks=1,
        **kwargs,
    ).run()


def test_simultaneous_uses_jacobi_state_and_sequential_uses_incremental_state():
    simultaneous = run_chain("simultaneous")
    sequential = run_chain("sequential")

    assert np.isclose(simultaneous.trades[0][("source", "processor")][0], 2.0)
    assert np.isclose(simultaneous.trades[0][("processor", "consumer")][0], 5.0)

    assert np.isclose(sequential.trades[0][("source", "processor")][0], 2.0)
    assert np.isclose(sequential.trades[0][("processor", "consumer")][0], 2.0)
    assert sequential.states[0].diagnostics["update_order"] == ["source", "processor", "consumer"]


def test_custom_schedule_controls_incremental_update_order():
    history = run_chain("custom", update_order=["processor", "source"])

    assert history.states[0].diagnostics["update_order"] == ["processor", "source"]
    assert np.isclose(history.trades[0][("processor", "consumer")][0], 5.0)
    assert np.isclose(history.trades[0][("source", "processor")][0], 4.5)


def test_random_async_schedule_is_deterministic_with_fixed_seed():
    graph1, agents1 = build_chain_market()
    graph2, agents2 = build_chain_market()
    first = mg.DecentralizedMarketSimulator(
        graph1,
        agents=agents1,
        clearing="market_maker",
        update_schedule="random_async",
        rng_seed=123,
        max_ticks=4,
    ).run()
    second = mg.DecentralizedMarketSimulator(
        graph2,
        agents=agents2,
        clearing="market_maker",
        update_schedule="random_async",
        rng_seed=123,
        max_ticks=4,
    ).run()

    assert first.diagnostics["update_orders"] == second.diagnostics["update_orders"]
    for first_trades, second_trades in zip(first.trades, second.trades):
        for edge_id in first_trades:
            assert np.allclose(first_trades[edge_id], second_trades[edge_id])
    for first_prices, second_prices in zip(first.prices, second.prices):
        for node_id in first_prices:
            assert np.allclose(first_prices[node_id], second_prices[node_id])
