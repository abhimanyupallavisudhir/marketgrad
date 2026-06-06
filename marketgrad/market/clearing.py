from __future__ import annotations

import numpy as np


class ClearingMechanism:
    def clear(self, graph, supply, bids, prices):
        raise NotImplementedError


class ProportionalClearing(ClearingMechanism):
    def clear(self, graph, supply, bids, prices):
        trades = {edge.id: graph.goods.zeros() for edge in graph.edges}
        payments = {edge.id: graph.goods.zeros() for edge in graph.edges}
        unmet = {node: graph.goods.zeros() for node in graph.nodes}
        for source in graph.nodes:
            out_edges = graph.out_edges(source)
            if not out_edges:
                continue
            total_bids = graph.goods.zeros()
            for edge in out_edges:
                total_bids += bids[edge.id]
            for good in range(graph.n_goods):
                if total_bids[good] <= 0 or supply[source][good] <= 0:
                    for edge in out_edges:
                        unmet[edge.target][good] += max(bids[edge.id][good], 0.0)
                    continue
                for edge in out_edges:
                    share = bids[edge.id][good] / total_bids[good]
                    trades[edge.id][good] = min(supply[source][good] * share, supply[source][good])
                    payments[edge.id][good] = max(bids[edge.id][good], 0.0)
        return trades, payments, unmet


class HighestBidClearing(ProportionalClearing):
    pass


class SoftmaxClearing(ProportionalClearing):
    def __init__(self, beta: float = 1.0):
        self.beta = beta


class AuctionClearing(ProportionalClearing):
    pass


class MarketMakerClearing(ProportionalClearing):
    pass


def resolve_clearing(clearing):
    if isinstance(clearing, ClearingMechanism):
        return clearing
    aliases = {
        "proportional": ProportionalClearing,
        "highest_bid": HighestBidClearing,
        "softmax": SoftmaxClearing,
        "auction": AuctionClearing,
        "market_maker": MarketMakerClearing,
    }
    if clearing in aliases:
        return aliases[clearing]()
    raise ValueError(f"unknown clearing mechanism {clearing!r}")
