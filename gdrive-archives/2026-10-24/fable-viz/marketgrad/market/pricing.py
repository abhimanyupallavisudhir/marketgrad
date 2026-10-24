from __future__ import annotations

import numpy as np


class PriceUpdateRule:
    def update(self, graph, prices, supply, bids, trades):
        raise NotImplementedError


class TatonnementPriceUpdate(PriceUpdateRule):
    def __init__(self, learning_rate: float = 0.05, min_price: float = 1e-9, max_price: float = 1e9):
        self.learning_rate = learning_rate
        self.min_price = min_price
        self.max_price = max_price

    def update(self, graph, prices, supply, bids, trades):
        new_prices = {node: np.asarray(value, dtype=float).copy() for node, value in prices.items()}
        for source in graph.nodes:
            out_edges = graph.out_edges(source)
            total_bid = graph.goods.zeros()
            total_trade = graph.goods.zeros()
            for edge in out_edges:
                total_bid += bids[edge.id]
                total_trade += trades[edge.id]
            excess = total_bid / np.maximum(total_trade + supply[source], 1e-12) - 0.5
            new_prices[source] = np.clip(new_prices[source] * np.exp(self.learning_rate * excess), self.min_price, self.max_price)
        return new_prices


class ExponentialPriceUpdate(TatonnementPriceUpdate):
    pass


class PIDPriceUpdate(TatonnementPriceUpdate):
    pass


class AuctionPriceUpdate(TatonnementPriceUpdate):
    pass


class NoisyAdaptivePriceUpdate(TatonnementPriceUpdate):
    pass


def resolve_price_update(rule):
    if isinstance(rule, PriceUpdateRule):
        return rule
    aliases = {
        "tatonnement": TatonnementPriceUpdate,
        "exponential": ExponentialPriceUpdate,
        "pid": PIDPriceUpdate,
        "auction": AuctionPriceUpdate,
        "noisy_adaptive": NoisyAdaptivePriceUpdate,
    }
    if rule in aliases:
        return aliases[rule]()
    raise ValueError(f"unknown price update rule {rule!r}")
