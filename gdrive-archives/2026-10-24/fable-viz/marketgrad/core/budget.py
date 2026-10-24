from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .agents import Agent
from .graph import EconomyGraph
from .types import AgentId, Array, EdgeId


def attach_agent_ownership(graph: EconomyGraph, agents: Mapping[AgentId, Agent] | None) -> None:
    if agents is None:
        return
    for agent_id, agent in agents.items():
        for node_id in agent.owned_nodes:
            if node_id in graph.nodes:
                graph.nodes[node_id].owner = agent_id


def budget_limits(
    agents: Mapping[AgentId, Agent] | None = None,
    budgets: Mapping[AgentId, float] | None = None,
    *,
    use_wealth: bool = True,
) -> dict[AgentId, float]:
    limits: dict[AgentId, float] = {}
    if agents is not None:
        for agent_id, agent in agents.items():
            if agent.budget is not None:
                limits[agent_id] = float(agent.budget)
            elif use_wealth:
                limits[agent_id] = float(agent.wealth)
    if budgets is not None:
        limits.update({agent_id: float(value) for agent_id, value in budgets.items()})
    return limits


def effective_budget_limits(
    base_limits: Mapping[AgentId, float] | None,
    wealths: Mapping[AgentId, float] | None = None,
) -> dict[AgentId, float]:
    limits = dict(base_limits or {})
    if wealths is None:
        return limits
    for agent_id, wealth in wealths.items():
        wealth = float(wealth)
        limits[agent_id] = min(float(limits[agent_id]), wealth) if agent_id in limits else wealth
    return limits


def edge_payment_prices(
    graph: EconomyGraph,
    edge_id: EdgeId,
    *,
    prices: Mapping[str, Array] | None = None,
    edge_prices: Mapping[EdgeId, Array | float] | None = None,
) -> Array:
    if edge_prices is not None and edge_id in edge_prices:
        return _price_vector(graph, edge_prices[edge_id])
    edge = graph.edge(edge_id)
    metadata_price = edge.metadata.get("price", edge.metadata.get("prices"))
    if metadata_price is not None:
        return _price_vector(graph, metadata_price)
    if prices is not None and edge.source in prices:
        return _price_vector(graph, prices[edge.source])
    return graph.goods.ones()


def budget_spending(
    graph: EconomyGraph,
    values: Mapping[EdgeId, Array],
    *,
    prices: Mapping[str, Array] | None = None,
    edge_prices: Mapping[EdgeId, Array | float] | None = None,
    payments_are_values: bool = False,
) -> dict[AgentId, float]:
    spending: dict[AgentId, float] = {}
    for edge_id, value in values.items():
        edge = graph.edge(edge_id)
        buyer = graph.nodes[edge.target].owner or edge.target
        value = np.asarray(value, dtype=float)
        if payments_are_values:
            payment = float(np.sum(value))
        else:
            payment = float(value @ edge_payment_prices(graph, edge_id, prices=prices, edge_prices=edge_prices))
        spending[buyer] = spending.get(buyer, 0.0) + payment
    return spending


def budget_slacks(
    graph: EconomyGraph,
    values: Mapping[EdgeId, Array],
    limits: Mapping[AgentId, float],
    *,
    prices: Mapping[str, Array] | None = None,
    edge_prices: Mapping[EdgeId, Array | float] | None = None,
    payments_are_values: bool = False,
) -> dict[AgentId, float]:
    spending = budget_spending(
        graph,
        values,
        prices=prices,
        edge_prices=edge_prices,
        payments_are_values=payments_are_values,
    )
    return {agent_id: float(limit) - spending.get(agent_id, 0.0) for agent_id, limit in limits.items()}


def budget_residuals_from_slack(slacks: Mapping[AgentId, float]) -> dict[AgentId, float]:
    return {agent_id: max(-float(slack), 0.0) for agent_id, slack in slacks.items()}


def budget_constraint_violations(slacks: Mapping[AgentId, float], *, tolerance: float = 1e-9) -> list[str]:
    return [f"budget exceeded for {agent_id}" for agent_id, slack in slacks.items() if slack < -tolerance]


def _price_vector(graph: EconomyGraph, value: Array | float) -> Array:
    if np.isscalar(value):
        return np.full(graph.n_goods, float(value), dtype=float)
    return graph.goods.bundle(value)
