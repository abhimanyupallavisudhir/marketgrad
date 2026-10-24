import numpy as np

import marketgrad as mg


def build_two_purchase_graph():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm_a", production=mg.FixedResource([10.0]))
    graph.add_node("farm_b", production=mg.FixedResource([10.0]))
    graph.add_node("mill_a", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[1.0]))
    graph.add_node("mill_b", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[1.0]))
    graph.add_edge("farm_a", "mill_a")
    graph.add_edge("farm_b", "mill_b")
    return graph


def test_market_enforces_aggregate_agent_budget_across_trades():
    graph = build_two_purchase_graph()
    agents = {
        "seller_a": mg.Agent(wealth=0.0, owned_nodes=["farm_a"]),
        "seller_b": mg.Agent(wealth=0.0, owned_nodes=["farm_b"]),
        "buyer": mg.Agent(wealth=10.0, budget=5.0, owned_nodes=["mill_a", "mill_b"]),
    }

    history = mg.DecentralizedMarketSimulator(
        graph,
        agents=agents,
        max_ticks=1,
        spending_fraction=1.0,
        clearing="proportional",
    ).run()
    state = history.states[-1]
    payments = state.diagnostics["payments"]

    total_payment = sum(float(np.sum(payment)) for payment in payments.values())
    assert np.isclose(total_payment, 5.0)
    assert np.isclose(state.diagnostics["budget_slack"]["buyer"], 0.0)
    assert not state.diagnostics["constraint_violations"]
    assert all(float(np.sum(payment)) <= 5.0 for payment in payments.values())
    assert all(float(np.sum(payment)) > 0.0 for payment in payments.values())


def test_primal_dual_penalizes_aggregate_budget_violation():
    graph = build_two_purchase_graph()
    agents = {
        "seller_a": mg.Agent(wealth=0.0, owned_nodes=["farm_a"]),
        "seller_b": mg.Agent(wealth=0.0, owned_nodes=["farm_b"]),
        "buyer": mg.Agent(wealth=1.0, budget=1.0, owned_nodes=["mill_a", "mill_b"]),
    }
    initial_state = mg.EconomyState(
        x={node: graph.goods.zeros() for node in graph.nodes},
        y={node: graph.goods.zeros() for node in graph.nodes},
        q={("farm_a", "mill_a"): np.array([0.8]), ("farm_b", "mill_b"): np.array([0.8])},
    )

    history = mg.PrimalDualOptimizer(
        graph,
        agents=agents,
        max_steps=2,
        primal_lr=0.1,
        budget_penalty=10.0,
        rho=0.0,
    ).optimize(initial_state)

    assert np.isclose(history.budget_slacks[0]["buyer"], -0.6)
    assert np.isclose(history.budget_residuals[0], 0.6)
    assert history.states[0].diagnostics["budget_slack"]["buyer"] < 0.0

    initial_spend = sum(float(np.sum(value)) for value in history.states[0].q.values())
    next_spend = sum(float(np.sum(value)) for value in history.states[1].q.values())
    assert next_spend < initial_spend


def test_shares_optimizer_penalizes_aggregate_budget_across_routes():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm_a", production=mg.FixedResource([10.0]))
    graph.add_node("farm_b", production=mg.FixedResource([10.0]))
    graph.add_node("mill_a", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[2.0]))
    graph.add_node("mill_b", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[2.0]))
    graph.add_node("waste_a", production=mg.Sink(), utility=mg.ZeroUtility())
    graph.add_node("waste_b", production=mg.Sink(), utility=mg.ZeroUtility())
    graph.add_edge("farm_a", "mill_a")
    graph.add_edge("farm_a", "waste_a")
    graph.add_edge("farm_b", "mill_b")
    graph.add_edge("farm_b", "waste_b")
    agents = {"buyer": mg.Agent(wealth=5.0, budget=5.0, owned_nodes=["mill_a", "mill_b"])}

    history = mg.SharesOptimizer(
        graph,
        agents=agents,
        max_steps=100,
        learning_rate=0.1,
        budget_penalty=1.0,
    ).optimize()

    assert history.budget_slacks[0]["buyer"] < 0.0
    assert history.budget_slacks[-1]["buyer"] > history.budget_slacks[0]["buyer"]
    assert history.diagnostics["final_budget_slack"]["buyer"] >= 0.0
