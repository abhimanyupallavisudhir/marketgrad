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
    def clear(self, graph, supply, bids, prices):
        trades = {edge.id: graph.goods.zeros() for edge in graph.edges}
        payments = {edge.id: graph.goods.zeros() for edge in graph.edges}
        unmet = {node: graph.goods.zeros() for node in graph.nodes}
        for source in graph.nodes:
            out_edges = graph.out_edges(source)
            if not out_edges:
                continue
            for good in range(graph.n_goods):
                positive = [edge for edge in out_edges if bids[edge.id][good] > 0]
                if not positive or supply[source][good] <= 0:
                    for edge in out_edges:
                        unmet[edge.target][good] += max(bids[edge.id][good], 0.0)
                    continue
                best_bid = max(bids[edge.id][good] for edge in positive)
                winners = [edge for edge in positive if np.isclose(bids[edge.id][good], best_bid)]
                for edge in winners:
                    trades[edge.id][good] = supply[source][good] / len(winners)
                    payments[edge.id][good] = max(bids[edge.id][good], 0.0)
                for edge in out_edges:
                    if edge not in winners:
                        unmet[edge.target][good] += max(bids[edge.id][good], 0.0)
        return trades, payments, unmet


class SoftmaxClearing(ProportionalClearing):
    def __init__(self, beta: float = 1.0):
        self.beta = beta

    def clear(self, graph, supply, bids, prices):
        trades = {edge.id: graph.goods.zeros() for edge in graph.edges}
        payments = {edge.id: graph.goods.zeros() for edge in graph.edges}
        unmet = {node: graph.goods.zeros() for node in graph.nodes}
        for source in graph.nodes:
            out_edges = graph.out_edges(source)
            if not out_edges:
                continue
            for good in range(graph.n_goods):
                scores = np.array([max(bids[edge.id][good], 0.0) for edge in out_edges], dtype=float)
                if np.all(scores <= 0) or supply[source][good] <= 0:
                    for edge in out_edges:
                        unmet[edge.target][good] += max(bids[edge.id][good], 0.0)
                    continue
                positive_mask = scores > 0
                logits = np.where(positive_mask, self.beta * scores, -np.inf)
                logits = logits - np.max(logits)
                weights = np.exp(logits)
                weights = weights / np.sum(weights)
                for index, (edge, weight) in enumerate(zip(out_edges, weights)):
                    if scores[index] <= 0:
                        unmet[edge.target][good] += max(bids[edge.id][good], 0.0)
                        continue
                    trades[edge.id][good] = supply[source][good] * weight
                    payments[edge.id][good] = max(bids[edge.id][good], 0.0)
        return trades, payments, unmet


class AuctionClearing(ProportionalClearing):
    def clear(self, graph, supply, bids, prices):
        trades = {edge.id: graph.goods.zeros() for edge in graph.edges}
        payments = {edge.id: graph.goods.zeros() for edge in graph.edges}
        unmet = {node: graph.goods.zeros() for node in graph.nodes}
        for source in graph.nodes:
            out_edges = graph.out_edges(source)
            if not out_edges:
                continue
            for good in range(graph.n_goods):
                ranked = sorted(out_edges, key=lambda edge: bids[edge.id][good], reverse=True)
                if not ranked or bids[ranked[0].id][good] <= 0 or supply[source][good] <= 0:
                    for edge in out_edges:
                        unmet[edge.target][good] += max(bids[edge.id][good], 0.0)
                    continue
                winner = ranked[0]
                second_bid = max(bids[ranked[1].id][good], 0.0) if len(ranked) > 1 else 0.0
                clearing_price = second_bid if second_bid > 0 else max(bids[winner.id][good], 0.0)
                trades[winner.id][good] = supply[source][good]
                payments[winner.id][good] = clearing_price
                for edge in ranked[1:]:
                    unmet[edge.target][good] += max(bids[edge.id][good], 0.0)
        return trades, payments, unmet


class MarketMakerClearing(ProportionalClearing):
    def clear(self, graph, supply, bids, prices):
        trades = {edge.id: graph.goods.zeros() for edge in graph.edges}
        payments = {edge.id: graph.goods.zeros() for edge in graph.edges}
        unmet = {node: graph.goods.zeros() for node in graph.nodes}
        remaining = {node: np.maximum(supply[node].copy(), 0.0) for node in graph.nodes}
        for source in graph.nodes:
            for edge in graph.out_edges(source):
                source_price = np.maximum(prices.get(source, graph.goods.ones()), 1e-12)
                desired = np.maximum(bids[edge.id], 0.0) / source_price
                flow = np.minimum(remaining[source], desired)
                trades[edge.id] = flow
                payments[edge.id] = flow * source_price
                remaining[source] -= flow
                unmet[edge.target] += np.maximum(desired - flow, 0.0)
        return trades, payments, unmet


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
