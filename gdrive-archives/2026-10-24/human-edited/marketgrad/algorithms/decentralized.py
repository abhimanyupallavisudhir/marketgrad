from __future__ import annotations

from collections.abc import Callable, Sequence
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
        update_order: (
            Sequence[NodeId] | Callable[[int, EconomyGraph, np.random.Generator], Sequence[NodeId]] | None
        ) = None,
        rng_seed: int | None = None,
        rng: np.random.Generator | None = None,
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
        self.update_order = update_order
        if rng is not None and rng_seed is not None:
            raise ValueError("pass either rng or rng_seed, not both")
        self.rng = rng if rng is not None else np.random.default_rng(rng_seed)
        self.rng_seed = rng_seed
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
        self._validate_update_schedule()

    def run(self, *, max_ticks: int | None = None) -> MarketHistory:
        max_ticks = self.max_ticks if max_ticks is None else max_ticks
        history = MarketHistory()
        state = self._initial_state()
        initial_money = sum(self.wealths.values())
        update_orders = []
        for tick in range(max_ticks):
            if self.update_schedule == "simultaneous":
                next_state, supply, bids, trades, payments, profits, unmet, order = self._simultaneous_tick(state)
            else:
                next_state, supply, bids, trades, payments, profits, unmet, order = self._scheduled_tick(state, tick)
            update_orders.append(order)
            self._record_tick(history, next_state, supply, bids, trades, payments, profits, unmet, order)
            state = next_state
        history.diagnostics.update(
            {
                "ticks": len(history.states),
                "money_conservation_error": abs(sum(self.wealths.values()) - initial_money),
                "update_schedule": self.update_schedule,
                "update_orders": update_orders,
                "cyclic_mode": self.cyclic_mode,
            }
        )
        return history

    def _simultaneous_tick(self, state: EconomyState):
        start_wealths = self.wealths.copy()
        supply = {node: np.maximum(state.y[node].copy(), 0.0) for node in self.graph.nodes}
        bids = self.bid_policy.compute_edge_bids(
            self.graph,
            state,
            self.prices,
            self.wealths,
            spending_fraction=self.spending_fraction,
        )
        effective_limits = self._remaining_budget_limits(wealths=start_wealths)
        bids = self._cap_bids_by_wealth(bids, limits=effective_limits)
        trades, payments, unmet = self.clearing.clear(self.graph, supply, bids, self.prices)
        trades, payments = self._cap_trades_and_payments_by_budget(trades, payments, limits=effective_limits)
        spend = budget_spending(self.graph, payments, payments_are_values=True)
        slack = budget_slacks(self.graph, payments, effective_limits, payments_are_values=True)
        profits = self._apply_payments(payments)
        next_state = self._state_from_trades(trades)
        self.prices = self.price_update.update(self.graph, self.prices, supply, bids, trades)
        next_state.diagnostics.update(
            {
                "budget_effective_limits": dict(effective_limits),
                "budget_spend": spend,
                "budget_slack": slack,
            }
        )
        return next_state, supply, bids, trades, payments, profits, unmet, list(self.graph.nodes)

    def _scheduled_tick(self, state: EconomyState, tick: int):
        order = self._order_for_tick(tick)
        spent = {agent_id: 0.0 for agent_id in self.budget_limits}
        working = self._copy_state(state)
        trades = {edge.id: working.q[edge.id].copy() for edge in self.graph.edges}
        bids = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        payments = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        unmet = {node: self.graph.goods.zeros() for node in self.graph.nodes}
        supply = {node: np.maximum(working.y[node].copy(), 0.0) for node in self.graph.nodes}
        profits = {agent: 0.0 for agent in self.agents}

        for source in order:
            current_supply = {node: np.maximum(working.y[node].copy(), 0.0) for node in self.graph.nodes}
            step_bids = self.bid_policy.compute_edge_bids(
                self.graph,
                working,
                self.prices,
                self.wealths,
                spending_fraction=self.spending_fraction,
            )
            step_limits = self._remaining_budget_limits(spent=spent)
            step_bids = self._cap_bids_by_wealth(self._bids_for_source(source, step_bids), limits=step_limits)
            step_trades, step_payments, step_unmet = self.clearing.clear(self.graph, current_supply, step_bids, self.prices)
            step_trades, step_payments = self._cap_trades_and_payments_by_budget(step_trades, step_payments, limits=step_limits)
            step_spend = budget_spending(self.graph, step_payments, payments_are_values=True)
            for buyer, amount in step_spend.items():
                if buyer in spent:
                    spent[buyer] = spent.get(buyer, 0.0) + amount
            step_profits = self._apply_payments(step_payments)

            for agent, profit in step_profits.items():
                profits[agent] = profits.get(agent, 0.0) + profit
            for node, value in step_unmet.items():
                unmet[node] += value
            for edge in self.graph.out_edges(source):
                edge_id = edge.id
                bids[edge_id] = step_bids[edge_id].copy()
                trades[edge_id] = step_trades[edge_id].copy()
                payments[edge_id] += step_payments[edge_id]
                working.q[edge_id] = trades[edge_id].copy()
            for target in {edge.target for edge in self.graph.out_edges(source)}:
                self._refresh_node_from_trades(working, target, trades)

            new_prices = self.price_update.update(self.graph, self.prices, current_supply, step_bids, step_trades)
            self.prices[source] = new_prices[source].copy()
            supply[source] = current_supply[source].copy()

        payments_spend = budget_spending(self.graph, payments, payments_are_values=True)
        effective_limits = self._remaining_budget_limits(spent=spent)
        budget_slack = budget_slacks(self.graph, payments, effective_limits, payments_are_values=True)
        working.diagnostics.update(
            {
                "budget_effective_limits": dict(effective_limits),
                "budget_spend": payments_spend,
                "budget_slack": budget_slack,
            }
        )
        return working, supply, bids, trades, payments, profits, unmet, order

    def _record_tick(self, history, next_state, supply, bids, trades, payments, profits, unmet, order) -> None:
        next_state.prices = {node: value.copy() for node, value in self.prices.items()}
        next_state.wealths = self.wealths.copy()
        next_state.inventories = {agent: inv.copy() for agent, inv in self.inventories.items()}
        next_state.bids = {edge: value.copy() for edge, value in bids.items()}
        budget_limits = next_state.diagnostics.get("budget_effective_limits")
        next_state.diagnostics.update(
            {
                "supply": {node: value.copy() for node, value in supply.items()},
                "payments": {edge: value.copy() for edge, value in payments.items()},
                "constraint_violations": market_constraint_violations(
                    self.graph,
                    trades,
                    supply,
                    self.wealths,
                    payments=payments,
                    budget_limits=budget_limits,
                ),
                "trade_volume": float(sum(np.sum(flow) for flow in trades.values())),
                "unmet_demand_norm": float(np.linalg.norm(np.concatenate([value for value in unmet.values()])) if unmet else 0.0),
                "update_order": list(order),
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

    def _copy_state(self, state: EconomyState) -> EconomyState:
        return EconomyState(
            x={node: value.copy() for node, value in state.x.items()},
            y={node: value.copy() for node, value in state.y.items()},
            q={edge: value.copy() for edge, value in state.q.items()},
            shares=None if state.shares is None else {edge: value.copy() for edge, value in state.shares.items()},
            input_values=None if state.input_values is None else {node: value.copy() for node, value in state.input_values.items()},
            output_values=None if state.output_values is None else {node: value.copy() for node, value in state.output_values.items()},
        )

    def _refresh_node_from_trades(self, state: EconomyState, node: NodeId, trades) -> None:
        x = self.graph.resources[node].copy()
        for edge in self.graph.in_edges(node):
            x += trades[edge.id]
        state.x[node] = x
        state.y[node] = np.asarray(self.graph.nodes[node].production.forward(x), dtype=float)

    def _bids_for_source(self, source: NodeId, bids):
        local = {edge.id: self.graph.goods.zeros() for edge in self.graph.edges}
        for edge in self.graph.out_edges(source):
            local[edge.id] = bids[edge.id].copy()
        return local

    def _remaining_budget_limits(self, *, wealths: dict[AgentId, float] | None = None, spent=None) -> dict[AgentId, float]:
        wealths = self.wealths if wealths is None else wealths
        spent = spent or {}
        limits = effective_budget_limits(self.budget_limits, wealths)
        for agent_id, wealth in wealths.items():
            if agent_id not in self.budget_limits:
                limits[agent_id] = float(wealth)
                continue
            remaining = max(float(limits.get(agent_id, wealth)) - float(spent.get(agent_id, 0.0)), 0.0)
            limits[agent_id] = remaining
        return limits

    def _order_for_tick(self, tick: int) -> list[NodeId]:
        if self.update_schedule == "sequential":
            return list(self.graph.nodes)
        if self.update_schedule == "random_async":
            return [str(node) for node in self.rng.permutation(list(self.graph.nodes))]
        if self.update_schedule == "custom":
            if self.update_order is None:
                raise ValueError("update_order is required when update_schedule='custom'")
            order = self.update_order(tick, self.graph, self.rng) if callable(self.update_order) else self.update_order
            return self._validate_update_order(order)
        raise ValueError(f"unknown update_schedule {self.update_schedule!r}")

    def _validate_update_schedule(self) -> None:
        valid = {"simultaneous", "sequential", "random_async", "custom"}
        if self.update_schedule not in valid:
            raise ValueError(f"unknown update_schedule {self.update_schedule!r}")
        if self.update_schedule == "custom" and self.update_order is None:
            raise ValueError("update_order is required when update_schedule='custom'")
        if self.update_order is not None and not callable(self.update_order):
            self._validate_update_order(self.update_order)

    def _validate_update_order(self, order) -> list[NodeId]:
        if isinstance(order, str):
            raise TypeError("update_order must be a sequence of node ids, not a string")
        out = [str(node) for node in order]
        unknown = [node for node in out if node not in self.graph.nodes]
        if unknown:
            raise ValueError(f"update_order contains unknown nodes: {unknown!r}")
        return out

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

    def _cap_bids_by_wealth(self, bids, *, limits=None):
        capped = {edge: value.copy() for edge, value in bids.items()}
        limits = self._remaining_budget_limits() if limits is None else limits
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

    def _cap_trades_and_payments_by_budget(self, trades, payments, *, limits=None):
        capped_trades = {edge: value.copy() for edge, value in trades.items()}
        capped_payments = {edge: value.copy() for edge, value in payments.items()}
        limits = self._remaining_budget_limits() if limits is None else limits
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
