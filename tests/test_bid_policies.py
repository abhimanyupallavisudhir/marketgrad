import itertools

import numpy as np

import marketgrad as mg
from marketgrad.market import resolve_bid_policy


POLICIES = [
    "marginal_utility",
    "budget_capped_marginal_value",
    "proportional_spending",
    "softmax",
    "profit_seeking_firm",
    "cobb_douglas_consumer",
]


def build_bid_policy_fixture():
    graph = mg.EconomyGraph(["grain", "tools"])
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0, "tools": 1.0}), owner="farmer")
    graph.add_node("premium_farm", production=mg.FixedResource({"grain": 5.0}), owner="premium_farmer")
    graph.add_node("shop", production=mg.FixedResource({"tools": 8.0}), owner="shopkeeper")
    graph.add_node(
        "household",
        production=mg.Sink(),
        utility=mg.LogUtility(input_weights={"grain": 2.0, "tools": 1.0}),
        owner="consumer",
    )
    graph.add_node(
        "factory",
        production=mg.LinearProduction([[0.0, 0.0], [2.0, 0.0]]),
        owner="firm",
    )

    graph.add_edge("farm", "household", allowed_goods=["grain"])
    graph.add_edge("premium_farm", "household", allowed_goods=["grain"])
    graph.add_edge("shop", "household", allowed_goods=["tools"])
    graph.add_edge("farm", "factory", allowed_goods=["grain"])
    graph.add_edge("premium_farm", "factory", allowed_goods=["grain"])
    graph.add_edge("shop", "factory", allowed_goods=["tools"])

    x = {
        "farm": graph.goods.zeros(),
        "premium_farm": graph.goods.zeros(),
        "shop": graph.goods.zeros(),
        "household": graph.goods.bundle({"grain": 4.0, "tools": 1.0}),
        "factory": graph.goods.bundle({"grain": 1.0, "tools": 1.0}),
    }
    y = {node_id: np.asarray(graph.nodes[node_id].production.forward(value), dtype=float) for node_id, value in x.items()}
    state = mg.EconomyState(
        x=x,
        y=y,
        q={edge.id: graph.goods.zeros() for edge in graph.edges},
    )
    prices = {
        "farm": graph.goods.bundle({"grain": 1.0, "tools": 1.0}),
        "premium_farm": graph.goods.bundle({"grain": 4.0, "tools": 1.0}),
        "shop": graph.goods.bundle({"grain": 1.0, "tools": 3.0}),
        "household": graph.goods.ones(),
        "factory": graph.goods.bundle({"grain": 1.0, "tools": 4.0}),
    }
    wealths = {"consumer": 10.0, "firm": 12.0, "farmer": 0.0, "premium_farmer": 0.0, "shopkeeper": 0.0}
    return graph, state, prices, wealths


def flatten_bids(graph, bids):
    return np.concatenate([bids[edge.id] for edge in graph.edges])


def spend_by_owner(graph, bids):
    spent = {}
    for edge in graph.edges:
        buyer = graph.nodes[edge.target].owner or edge.target
        spent[buyer] = spent.get(buyer, 0.0) + float(np.sum(bids[edge.id]))
    return spent


def test_bid_policies_are_distinct_on_shared_fixture():
    graph, state, prices, wealths = build_bid_policy_fixture()

    vectors = {
        name: flatten_bids(
            graph,
            resolve_bid_policy(name).compute_edge_bids(graph, state, prices, wealths, spending_fraction=0.5),
        )
        for name in POLICIES
    }

    for name, vector in vectors.items():
        assert np.any(vector > 0), name
    for left, right in itertools.combinations(POLICIES, 2):
        assert not np.allclose(vectors[left], vectors[right]), (left, right)


def test_bid_policies_respect_owner_budget_and_spending_fraction():
    graph, state, prices, wealths = build_bid_policy_fixture()
    spending_fraction = 0.2

    for name in POLICIES:
        bids = resolve_bid_policy(name).compute_edge_bids(graph, state, prices, wealths, spending_fraction=spending_fraction)
        spent = spend_by_owner(graph, bids)

        for buyer, wealth in wealths.items():
            assert spent.get(buyer, 0.0) <= spending_fraction * wealth + 1e-9, name
        assert spent.get("household", 0.0) == 0.0
        assert spent.get("factory", 0.0) == 0.0


def test_bid_policies_respect_allowed_goods_and_prices():
    graph, state, prices, wealths = build_bid_policy_fixture()

    for name in POLICIES:
        bids = resolve_bid_policy(name).compute_edge_bids(graph, state, prices, wealths, spending_fraction=0.5)
        for edge in graph.edges:
            assert np.all(bids[edge.id][~edge.allowed_goods] == 0.0), name

        consumer_cheap = bids[("farm", "household")][0]
        consumer_expensive = bids[("premium_farm", "household")][0]
        firm_cheap = bids[("farm", "factory")][0]
        firm_expensive = bids[("premium_farm", "factory")][0]
        if consumer_cheap + consumer_expensive > 0:
            assert consumer_cheap > consumer_expensive, name
        if firm_cheap + firm_expensive > 0:
            assert firm_cheap > firm_expensive, name
        assert consumer_cheap + consumer_expensive + firm_cheap + firm_expensive > 0, name


def test_bid_policies_use_owner_wealth_not_node_id_wealth():
    graph, state, prices, _ = build_bid_policy_fixture()
    node_wealths = {"household": 100.0, "factory": 100.0}

    for name in POLICIES:
        bids = resolve_bid_policy(name).compute_edge_bids(graph, state, prices, node_wealths, spending_fraction=0.5)

        assert np.allclose(flatten_bids(graph, bids), 0.0), name
