import numpy as np

import marketgrad as mg
from marketgrad.market import resolve_clearing


def build_two_buyer_market():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
    graph.add_node("alice", production=mg.Sink())
    graph.add_node("bob", production=mg.Sink())
    graph.add_edge("farm", "alice")
    graph.add_edge("farm", "bob")
    supply = {node: graph.goods.zeros() for node in graph.nodes}
    supply["farm"] = graph.goods.bundle({"grain": 10.0})
    bids = {edge.id: graph.goods.zeros() for edge in graph.edges}
    bids[("farm", "alice")] = graph.goods.bundle({"grain": 6.0})
    bids[("farm", "bob")] = graph.goods.bundle({"grain": 3.0})
    prices = {node: graph.goods.ones() for node in graph.nodes}
    return graph, supply, bids, prices


def test_highest_bid_clearing_awards_supply_to_highest_bidder():
    graph, supply, bids, prices = build_two_buyer_market()

    trades, payments, unmet = resolve_clearing("highest_bid").clear(graph, supply, bids, prices)

    assert np.allclose(trades[("farm", "alice")], [10.0])
    assert np.allclose(trades[("farm", "bob")], [0.0])
    assert np.allclose(payments[("farm", "alice")], [6.0])
    assert np.allclose(unmet["bob"], [3.0])


def test_softmax_clearing_allocates_more_to_higher_bidder():
    graph, supply, bids, prices = build_two_buyer_market()

    trades, _, _ = resolve_clearing("softmax").clear(graph, supply, bids, prices)

    assert trades[("farm", "alice")][0] > trades[("farm", "bob")][0]
    assert np.isclose(trades[("farm", "alice")][0] + trades[("farm", "bob")][0], 10.0)


def test_auction_clearing_uses_second_price_payment():
    graph, supply, bids, prices = build_two_buyer_market()

    trades, payments, _ = resolve_clearing("auction").clear(graph, supply, bids, prices)

    assert np.allclose(trades[("farm", "alice")], [10.0])
    assert np.allclose(payments[("farm", "alice")], [3.0])


def test_market_maker_clearing_fills_price_scaled_demand_in_order():
    graph, supply, bids, prices = build_two_buyer_market()
    prices["farm"] = graph.goods.bundle({"grain": 2.0})

    trades, payments, unmet = resolve_clearing("market_maker").clear(graph, supply, bids, prices)

    assert np.allclose(trades[("farm", "alice")], [3.0])
    assert np.allclose(trades[("farm", "bob")], [1.5])
    assert np.allclose(payments[("farm", "alice")], [6.0])
    assert np.allclose(payments[("farm", "bob")], [3.0])
    assert np.allclose(unmet["alice"] + unmet["bob"], [0.0])
