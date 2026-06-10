from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from marketgrad.core.agents import Agent
from marketgrad.core.budget import (
    attach_agent_ownership,
    budget_constraint_violations,
    budget_limits,
    budget_slacks,
    budget_spending,
    effective_budget_limits,
)
from marketgrad.core.graph import EconomyGraph
from marketgrad.core.state import EconomyState
from marketgrad.core.types import AgentId, Array, EdgeId, NodeId
from marketgrad.market import resolve_bid_policy, resolve_clearing, resolve_price_update, zero_inventories
from marketgrad.solvers.dag import DagForwardSolver
from marketgrad.solvers.fixed_point import ForwardFixedPointSolver

from .shares import total_welfare


@dataclass
class MarketHistory:
    states: list[EconomyState] = field(default_factory=list)
    welfare: list[float] = field(default_factory=list)
    wealths: list[dict[AgentId, float]] = field(default_factory=list)
    prices: list[dict[NodeId, Array]] = field(default_factory=list)
    bids: list[dict[EdgeId, Array]] = field(default_factory=list)
    trades: list[dict[EdgeId, Array]] = field(default_factory=list)
    inventories: list[dict[AgentId, Array]] = field(default_factory=list)
    profits: list[dict[AgentId, float]] = field(default_factory=list)
    unmet_demands: list[dict[NodeId, Array]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


class DecentralizedMarketSimulator:
    def __init__(
        self,
        graph: EconomyGraph,
        agents,
        *,
        bid_policy="budget_capped_marginal_value",
        clearing="proportional",
        price_update="tatonnement",
        production_timing: str = "same_tick",
        update_schedule: str = "simultaneous",
        initial_prices=None,
        initial_wealths=None,
        initial_budgets=None,
        max_ticks: int = 1000,
        spending_fraction: float = 0.5,
        cyclic_mode: str = "dynamic",
        allocation_update: str = "proportional_bidding",
    ):
        self.graph = graph
        self.agents = normalize_agents(agents)
        self.bid_policy = resolve_bid_policy(bid_policy)
        self.clearing = resolve_clearing(clearing)
        self.price_update = resolve_price_update(price_update)
        self.production_timing = production_timing
        self.update_schedule = update_schedule
        self.max_ticks = max_ticks
        self.spending_fraction = spending_fraction
        self.cyclic_mode = cyclic_mode
        self.allocation_update = allocation_update
        self.prices = normalize_node_vectors(graph, initial_prices, default=1.0)
        self.wealths = {agent_id: float(agent.wealth) for agent_id, agent in self.agents.items()}
        if initial_wealths is not None:
            self.wealths.update({agent_id: float(value) for agent_id, value in initial_wealths.items()})
        self.budget_limits = budget_limits(self.agents, initial_budgets, use_wealth=False)
        self.inventories = {
            agent_id: (graph.goods.zeros() if agent.inventory is None else np.asarray(agent.inventory, dtype=float).copy())
            for agent_id, agent in self.agents.items()
        }
        self._attach_agent_ownership()

    def run(self, *, max_ticks: int | None = None) -> MarketHistory:
        max_ticks = self.max_ticks if max_ticks is None else max_ticks
        history = MarketHistory()
        state = self._initial_state()
        initial_money = sum(self.wealths.values())
        for _ in range(max_ticks):
            supply = {node: np.maximum(state.y[node].copy(), 0.0) for node in self.graph.nodes}
            bids = self.bid_policy.compute_edge_bids(
                self.graph,
                state,
                self.prices,
                self.wealths,
                spending_fraction=self.spending_fraction,
            )
            bids = self._cap_bids_by_wealth(bids)
            trades, payments, unmet = self.clearing.clear(self.graph, supply, bids, self.prices)
            effective_limits = effective_budget_limits(self.budget_limits, self.wealths)
            trades, payments = self._cap_trades_and_payments_by_budget(trades, payments, effective_limits)
            slack = budget_slacks(self.graph, payments, effective_limits, payments_are_values=True)
            spend = budget_spending(self.graph, payments, payments_are_values=True)
            profits = self._apply_payments(payments)
            next_state = self._state_from_trades(trades)
            self.prices = self.price_update.update(self.graph, self.prices, supply, bids, trades)
            next_state.prices = {node: value.copy() for node, value in self.prices.items()}
            next_state.wealths = self.wealths.copy()
            next_state.inventories = {agent: inv.copy() for agent, inv in self.inventories.items()}
            next_state.bids = bids
            next_state.diagnostics.update(
                {
                    "supply": {node: value.copy() for node, value in supply.items()},
                    "payments": payments,
                    "budget_spend": spend,
                    "budget_slack": slack,
                    "constraint_violations": market_constraint_violations(
                        self.graph,
                        trades,
                        supply,
                        self.wealths,
                        payments=payments,
                        budget_limits=effective_limits,
                    ),
                    "trade_volume": float(sum(np.sum(flow) for flow in trades.values())),
                    "unmet_demand_norm": float(np.linalg.norm(np.concatenate([value for value in unmet.values()])) if unmet else 0.0),
                }
            )
            history.states.append(next_state)
            history.welfare.append(total_welfare(self.graph, next_state))
            history.wealths.append(self.wealths.copy())
            history.prices.append({node: value.copy() for node, value in self.prices.items()})
            history.bids.append({edge: value.copy() for edge, value in bids.items()})
            history.trades.append({edge: value.copy() for edge, value in trades.items()})
            history.inventories.append({agent: inv.copy() for agent, inv in self.inventories.items()})
            history.profits.append(profits)
            history.unmet_demands.append(unmet)
            state = next_state
        history.diagnostics.update(
            {
                "ticks": len(history.states),
                "money_conservation_error": abs(sum(self.wealths.values()) - initial_money),
                "update_schedule": self.update_schedule,
                "cyclic_mode": self.cyclic_mode,
            }
        )
        return history

    def _initial_state(self) -> EconomyState:
        shares = self._uniform_shares()
        if self.graph.is_acyclic():
            state = DagForwardSolver().solve(self.graph, shares)
        else:
            state = ForwardFixedPointSolver(max_iterations=1000, damping=0.5).solve(self.graph, shares)
        state.prices = {node: value.copy() for node, value in self.prices.items()}
        state.wealths = self.wealths.copy()
        state.inventories = {agent: inv.copy() for agent, inv in self.inventories.items()}
        return state

    def _state_from_trades(self, trades) -> EconomyState:
        x = {node: self.graph.resources[node].copy() for node in self.graph.nodes}
        for edge in self.graph.edges:
            x[edge.target] += trades[edge.id]
        y = {node: np.asarray(self.graph.nodes[node].production.forward(x[node]), dtype=float) for node in self.graph.nodes}
        return EconomyState(x=x, y=y, q={edge: value.copy() for edge, value in trades.items()})

    def _uniform_shares(self):
        shares = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        for source in self.graph.nodes:
            out_edges = self.graph.out_edges(source)
            for good in range(self.graph.n_goods):
                active = [edge for edge in out_edges if edge.allowed_goods is None or edge.allowed_goods[good]]
                if active:
                    for edge in active:
                        shares[edge.id][good] = 1.0 / len(active)
        return shares

    def _cap_bids_by_wealth(self, bids):
        capped = {edge: value.copy() for edge, value in bids.items()}
        limits = effective_budget_limits(self.budget_limits, self.wealths)
        spending = budget_spending(self.graph, capped, payments_are_values=True)
        for buyer, total in spending.items():
            limit = limits.get(buyer, self.wealths.get(buyer, 0.0))
            if total <= limit or total <= 0:
                continue
            scale = max(float(limit), 0.0) / total
            for edge in self.graph.edges:
                edge_buyer = self.graph.nodes[edge.target].owner or edge.target
                if edge_buyer == buyer:
                    capped[edge.id] = capped[edge.id] * scale
        return capped

    def _cap_trades_and_payments_by_budget(self, trades, payments, limits):
        capped_trades = {edge: value.copy() for edge, value in trades.items()}
        capped_payments = {edge: value.copy() for edge, value in payments.items()}
        spending = budget_spending(self.graph, capped_payments, payments_are_values=True)
        for buyer, total in spending.items():
            limit = limits.get(buyer)
            if limit is None or total <= limit or total <= 0:
                continue
            scale = max(float(limit), 0.0) / total
            for edge in self.graph.edges:
                edge_buyer = self.graph.nodes[edge.target].owner or edge.target
                if edge_buyer == buyer:
                    capped_trades[edge.id] = capped_trades[edge.id] * scale
                    capped_payments[edge.id] = capped_payments[edge.id] * scale
        return capped_trades, capped_payments

    def _apply_payments(self, payments):
        profits = {agent: 0.0 for agent in self.agents}
        for edge_id, payment_vec in payments.items():
            payment = float(np.sum(payment_vec))
            if payment <= 0:
                continue
            buyer = self.graph.nodes[edge_id[1]].owner or edge_id[1]
            seller = self.graph.nodes[edge_id[0]].owner or edge_id[0]
            payment = min(payment, self.wealths.get(buyer, 0.0))
            self.wealths[buyer] = max(self.wealths.get(buyer, 0.0) - payment, 0.0)
            self.wealths[seller] = self.wealths.get(seller, 0.0) + payment
            profits[seller] = profits.get(seller, 0.0) + payment
        return profits

    def _attach_agent_ownership(self) -> None:
        attach_agent_ownership(self.graph, self.agents)


def normalize_agents(agents) -> dict[str, Agent]:
    if isinstance(agents, dict):
        out = {}
        for agent_id, agent in agents.items():
            if not isinstance(agent, Agent):
                raise TypeError("agents dict values must be Agent instances")
            if not agent.id:
                agent.id = str(agent_id)
            out[str(agent_id)] = agent
        return out
    out = {}
    for index, agent in enumerate(agents):
        if not isinstance(agent, Agent):
            raise TypeError("agents must be Agent instances")
        if not agent.id:
            agent.id = f"agent_{index}"
        out[agent.id] = agent
    return out


def normalize_node_vectors(graph: EconomyGraph, values, *, default: float):
    if values is None:
        return {node: np.full(graph.n_goods, default, dtype=float) for node in graph.nodes}
    out = {node: np.full(graph.n_goods, default, dtype=float) for node in graph.nodes}
    for node, value in values.items():
        out[node] = graph.goods.bundle(value)
    return out


def market_constraint_violations(graph, trades, supply, wealths, *, payments=None, budget_limits=None) -> list[str]:
    violations = []
    for edge in graph.edges:
        flow = trades[edge.id]
        if np.any(flow < -1e-12):
            violations.append(f"negative flow on {edge.id}")
    for source in graph.nodes:
        outgoing = graph.goods.zeros()
        for edge in graph.out_edges(source):
            outgoing += trades[edge.id]
        if np.any(outgoing - supply[source] > 1e-9):
            violations.append(f"oversold supply at {source}")
    for agent, wealth in wealths.items():
        if wealth < -1e-9:
            violations.append(f"negative wealth for {agent}")
    if payments is not None and budget_limits:
        violations.extend(
            budget_constraint_violations(
                budget_slacks(graph, payments, budget_limits, payments_are_values=True)
            )
        )
    return violations
