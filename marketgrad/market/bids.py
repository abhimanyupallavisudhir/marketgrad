from __future__ import annotations

import numpy as np


class BidPolicy:
    def compute_bids(self, local_state, prices, wealth):
        raise NotImplementedError

    def compute_edge_bids(self, graph, state, prices, wealths, *, spending_fraction: float = 0.5):
        bids = {edge.id: graph.goods.zeros() for edge in graph.edges}
        opportunities_by_buyer: dict[str, list[tuple[object, int, float]]] = {}
        for edge in graph.edges:
            buyer = graph.nodes[edge.target].owner or edge.target
            if buyer not in wealths or wealths[buyer] <= 0:
                continue
            utility = graph.nodes[edge.target].utility
            if utility is None:
                marginal = graph.goods.ones()
            else:
                marginal = np.maximum(np.asarray(utility.grad_x(state.x[edge.target], state.y[edge.target]), dtype=float), 0.0)
            price = np.maximum(prices.get(edge.source, graph.goods.ones()), 1e-12)
            desirability = marginal / price
            for good, score in enumerate(desirability):
                if edge.allowed_goods is not None and not edge.allowed_goods[good]:
                    continue
                if score > 0:
                    opportunities_by_buyer.setdefault(buyer, []).append((edge, good, float(score)))
        for buyer, opportunities in opportunities_by_buyer.items():
            budget = max(0.0, spending_fraction * wealths[buyer])
            total_score = sum(score for _, _, score in opportunities)
            if budget <= 0 or total_score <= 0:
                continue
            for edge, good, score in opportunities:
                bids[edge.id][good] += budget * score / total_score
        return bids


class MarginalUtilityBidPolicy(BidPolicy):
    pass


class BudgetCappedBidPolicy(BidPolicy):
    pass


class ProportionalSpendingPolicy(BidPolicy):
    pass


class SoftmaxBidPolicy(BidPolicy):
    def __init__(self, beta: float = 1.0):
        self.beta = beta


class ProfitSeekingFirmPolicy(BidPolicy):
    pass


class CobbDouglasConsumerPolicy(BidPolicy):
    pass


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
