from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_EPS = 1e-12


@dataclass(frozen=True)
class _BidOpportunity:
    edge: object
    good: int
    buyer: str
    input_price: float


class BidPolicy:
    def compute_bids(self, local_state, prices, wealth):
        raise NotImplementedError

    def compute_edge_bids(self, graph, state, prices, wealths, *, spending_fraction: float = 0.5):
        return BudgetCappedBidPolicy().compute_edge_bids(graph, state, prices, wealths, spending_fraction=spending_fraction)

    def _zero_bids(self, graph):
        bids = {edge.id: graph.goods.zeros() for edge in graph.edges}
        return bids

    def _buyer(self, graph, edge) -> str:
        return graph.nodes[edge.target].owner or edge.target

    def _budget(self, wealths, buyer: str, spending_fraction: float) -> float:
        return max(0.0, float(spending_fraction) * float(wealths.get(buyer, 0.0)))

    def _prices_at(self, graph, prices, node_id):
        return np.maximum(np.asarray(prices.get(node_id, graph.goods.ones()), dtype=float), _EPS)

    def _utility_marginal(self, graph, state, node_id):
        node = graph.nodes[node_id]
        if node.utility is None:
            return graph.goods.ones()
        marginal = np.asarray(node.utility.grad_x(state.x[node_id], state.y[node_id]), dtype=float)
        return np.maximum(marginal, 0.0)

    def _utility_weights(self, graph, state, node_id):
        node = graph.nodes[node_id]
        metadata = node.metadata or {}
        for key in ("cobb_douglas_weights", "spending_shares", "input_weights", "weights"):
            if key in metadata:
                return np.maximum(graph.goods.bundle(metadata[key]), 0.0)
        utility = node.utility
        for attr in ("input_weights", "input_spec"):
            if utility is not None and hasattr(utility, attr):
                value = getattr(utility, attr)
                if value is not None:
                    return np.maximum(graph.goods.bundle(value), 0.0)
        if utility is None:
            return graph.goods.zeros()
        marginal = self._utility_marginal(graph, state, node_id)
        consumption = np.maximum(np.asarray(state.x[node_id], dtype=float), _EPS)
        return np.maximum(marginal * consumption, 0.0)

    def _opportunities_by_buyer(self, graph, prices, wealths, spending_fraction: float):
        opportunities_by_buyer: dict[str, list[_BidOpportunity]] = {}
        for edge in graph.edges:
            buyer = self._buyer(graph, edge)
            if self._budget(wealths, buyer, spending_fraction) <= 0:
                continue
            source_prices = self._prices_at(graph, prices, edge.source)
            for good in range(graph.n_goods):
                if edge.allowed_goods is not None and not edge.allowed_goods[good]:
                    continue
                opportunities_by_buyer.setdefault(buyer, []).append(
                    _BidOpportunity(edge=edge, good=good, buyer=buyer, input_price=float(source_prices[good]))
                )
        return opportunities_by_buyer

    def _score_opportunities(self, graph, state, prices, wealths, spending_fraction: float, score_fn):
        bids = self._zero_bids(graph)
        opportunities_by_buyer = self._opportunities_by_buyer(graph, prices, wealths, spending_fraction)
        for buyer, opportunities in opportunities_by_buyer.items():
            budget = self._budget(wealths, buyer, spending_fraction)
            scores = [max(0.0, float(score_fn(op))) for op in opportunities]
            total_score = sum(scores)
            if budget <= 0 or total_score <= 0:
                continue
            for op, score in zip(opportunities, scores):
                bids[op.edge.id][op.good] += budget * score / total_score
        return bids

    def _cap_raw_bids(self, graph, raw_bids, wealths, spending_fraction: float):
        capped = {edge_id: bid.copy() for edge_id, bid in raw_bids.items()}
        spent_by_buyer: dict[str, float] = {}
        for edge in graph.edges:
            buyer = self._buyer(graph, edge)
            spent_by_buyer[buyer] = spent_by_buyer.get(buyer, 0.0) + float(np.sum(np.maximum(capped[edge.id], 0.0)))
        for edge in graph.edges:
            buyer = self._buyer(graph, edge)
            spent = spent_by_buyer.get(buyer, 0.0)
            budget = self._budget(wealths, buyer, spending_fraction)
            if spent > budget and spent > 0:
                capped[edge.id] *= budget / spent
        return capped


class MarginalUtilityBidPolicy(BidPolicy):
    def compute_edge_bids(self, graph, state, prices, wealths, *, spending_fraction: float = 0.5):
        bids = self._zero_bids(graph)
        for edge in graph.edges:
            buyer = self._buyer(graph, edge)
            if self._budget(wealths, buyer, spending_fraction) <= 0:
                continue
            marginal = self._utility_marginal(graph, state, edge.target)
            source_prices = self._prices_at(graph, prices, edge.source)
            for good in range(graph.n_goods):
                if edge.allowed_goods is not None and not edge.allowed_goods[good]:
                    continue
                bids[edge.id][good] = max(float(marginal[good] / source_prices[good]), 0.0)
        return self._cap_raw_bids(graph, bids, wealths, spending_fraction)


class BudgetCappedBidPolicy(BidPolicy):
    def compute_edge_bids(self, graph, state, prices, wealths, *, spending_fraction: float = 0.5):
        marginal_by_target = {node_id: self._utility_marginal(graph, state, node_id) for node_id in graph.nodes}

        def score(op):
            return marginal_by_target[op.edge.target][op.good] / op.input_price

        return self._score_opportunities(graph, state, prices, wealths, spending_fraction, score)


class ProportionalSpendingPolicy(BidPolicy):
    def compute_edge_bids(self, graph, state, prices, wealths, *, spending_fraction: float = 0.5):
        marginal_by_target = {node_id: self._utility_marginal(graph, state, node_id) for node_id in graph.nodes}

        def score(op):
            if marginal_by_target[op.edge.target][op.good] <= 0:
                return 0.0
            return 1.0 / op.input_price

        return self._score_opportunities(graph, state, prices, wealths, spending_fraction, score)


class SoftmaxBidPolicy(BidPolicy):
    def __init__(self, beta: float = 1.0):
        self.beta = beta

    def compute_edge_bids(self, graph, state, prices, wealths, *, spending_fraction: float = 0.5):
        bids = self._zero_bids(graph)
        opportunities_by_buyer = self._opportunities_by_buyer(graph, prices, wealths, spending_fraction)
        marginal_by_target = {node_id: self._utility_marginal(graph, state, node_id) for node_id in graph.nodes}
        for buyer, opportunities in opportunities_by_buyer.items():
            budget = self._budget(wealths, buyer, spending_fraction)
            scores = np.array(
                [max(float(marginal_by_target[op.edge.target][op.good] / op.input_price), 0.0) for op in opportunities],
                dtype=float,
            )
            positive = scores > 0
            if budget <= 0 or not np.any(positive):
                continue
            logits = np.where(positive, self.beta * scores, -np.inf)
            logits = logits - np.max(logits[positive])
            weights = np.exp(logits)
            weights = weights / np.sum(weights)
            for op, weight in zip(opportunities, weights):
                bids[op.edge.id][op.good] += budget * float(weight)
        return bids


class ProfitSeekingFirmPolicy(BidPolicy):
    def compute_edge_bids(self, graph, state, prices, wealths, *, spending_fraction: float = 0.5):
        output_prices_by_target = {node_id: self._prices_at(graph, prices, node_id) for node_id in graph.nodes}
        marginal_revenue_by_target = {}
        for node_id, node in graph.nodes.items():
            jacobian = np.asarray(node.production.jacobian(state.x[node_id]), dtype=float)
            marginal_revenue_by_target[node_id] = jacobian.T @ output_prices_by_target[node_id]

        def score(op):
            marginal_revenue = marginal_revenue_by_target[op.edge.target][op.good]
            return max(float(marginal_revenue - op.input_price), 0.0) / op.input_price

        return self._score_opportunities(graph, state, prices, wealths, spending_fraction, score)


class CobbDouglasConsumerPolicy(BidPolicy):
    def compute_edge_bids(self, graph, state, prices, wealths, *, spending_fraction: float = 0.5):
        weights_by_target = {node_id: self._utility_weights(graph, state, node_id) for node_id in graph.nodes}

        def score(op):
            return weights_by_target[op.edge.target][op.good] / op.input_price

        return self._score_opportunities(graph, state, prices, wealths, spending_fraction, score)


def resolve_bid_policy(policy):
    if isinstance(policy, BidPolicy):
        return policy
    aliases = {
        "budget_capped_marginal_value": BudgetCappedBidPolicy,
        "marginal_utility": MarginalUtilityBidPolicy,
        "budget_capped": BudgetCappedBidPolicy,
        "proportional_spending": ProportionalSpendingPolicy,
        "softmax": SoftmaxBidPolicy,
        "profit_seeking_firm": ProfitSeekingFirmPolicy,
        "cobb_douglas_consumer": CobbDouglasConsumerPolicy,
    }
    if policy in aliases:
        return aliases[policy]()
    raise ValueError(f"unknown bid policy {policy!r}")
