from __future__ import annotations

import numpy as np


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    return plt


def _line(values, *, ax=None, ylabel=None, label=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    ax.plot(list(values), label=label)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_xlabel("step")
    if label:
        ax.legend()
    return ax


def plot_welfare(history, *, ax=None):
    return _line(history.welfare, ax=ax, ylabel="welfare")


def plot_gradient_norms(history, *, ax=None):
    return _line(getattr(history, "share_grad_norms", []), ax=ax, ylabel="gradient norm")


def plot_constraint_residuals(history, *, ax=None):
    return _line(getattr(history, "constraint_residuals", getattr(history, "production_residuals", [])), ax=ax, ylabel="constraint residual")


def plot_flow_over_time(history, edge, good=0, *, ax=None):
    values = [state.q[edge][good] for state in history.states if edge in state.q]
    return _line(values, ax=ax, ylabel=f"flow {edge} good {good}")


def plot_node_input_output(history, node, good=0, *, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    ax.plot([state.x[node][good] for state in history.states], label="input")
    ax.plot([state.y[node][good] for state in history.states], label="output")
    ax.set_xlabel("step")
    ax.legend()
    return ax


def plot_adjoint_over_time(history, node, good=0, *, ax=None):
    values = [prices[node][good] for prices in getattr(history, "price_histories", []) if node in prices]
    return _line(values, ax=ax, ylabel=f"adjoint {node} good {good}")


def plot_share_entropy(history, *, ax=None):
    entropies = []
    for state in history.states:
        if not state.shares:
            entropies.append(0.0)
            continue
        entropy = 0.0
        for share in state.shares.values():
            s = np.maximum(share, 1e-300)
            entropy -= float(np.sum(s * np.log(s)))
        entropies.append(entropy)
    return _line(entropies, ax=ax, ylabel="share entropy")


def plot_shares_over_time(history, source, good=0, *, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    labels = set()
    for state in history.states:
        if not state.shares:
            continue
        for edge in state.shares:
            if edge[0] == source:
                labels.add(edge)
    for edge in sorted(labels):
        ax.plot([state.shares[edge][good] for state in history.states if state.shares and edge in state.shares], label=str(edge))
    ax.set_xlabel("step")
    ax.set_ylabel("share")
    ax.legend()
    return ax


def plot_marginal_values(history, good=0, *, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    labels = set()
    for prices in getattr(history, "price_histories", []):
        labels.update(prices)
    for node in sorted(labels):
        ax.plot([prices[node][good] for prices in history.price_histories if node in prices], label=node)
    ax.set_xlabel("step")
    ax.set_ylabel("marginal value")
    ax.legend()
    return ax


def plot_active_edges(history, threshold=1e-6, *, ax=None):
    values = []
    for state in history.states:
        values.append(0 if not state.shares else sum(int((share > threshold).any()) for share in state.shares.values()))
    return _line(values, ax=ax, ylabel="active edges")


def plot_equilibrium_gap(history, *, ax=None):
    return _line(getattr(history, "equilibrium_gaps", []), ax=ax, ylabel="equilibrium gap")


def plot_wealths(history, *, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    agents = sorted({agent for snapshot in history.wealths for agent in snapshot})
    for agent in agents:
        ax.plot([snapshot.get(agent, 0.0) for snapshot in history.wealths], label=agent)
    ax.set_xlabel("tick")
    ax.set_ylabel("wealth")
    ax.legend()
    return ax


def plot_wealth_distribution(history, *, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    wealths = list(history.wealths[-1].values()) if history.wealths else []
    ax.hist(wealths)
    ax.set_xlabel("wealth")
    return ax


def plot_wealth_gini(history, *, ax=None):
    from marketgrad.diagnostics import wealth_gini

    return _line([wealth_gini(snapshot) for snapshot in history.wealths], ax=ax, ylabel="wealth gini")


def plot_prices(history, *, node=None, good=0, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    nodes = [node] if node is not None else sorted({n for snapshot in history.prices for n in snapshot})
    for node_id in nodes:
        ax.plot([snapshot[node_id][good] for snapshot in history.prices if node_id in snapshot], label=node_id)
    ax.set_xlabel("tick")
    ax.set_ylabel("price")
    ax.legend()
    return ax


def plot_bids(history, edge=None, good=0, *, ax=None):
    values = []
    if edge is not None:
        values = [snapshot[edge][good] for snapshot in history.bids if edge in snapshot]
    else:
        values = [sum(float(np.sum(value)) for value in snapshot.values()) for snapshot in history.bids]
    return _line(values, ax=ax, ylabel="bids")


def plot_trade_volume(history, *, ax=None):
    values = [sum(float(np.sum(value)) for value in snapshot.values()) for snapshot in history.trades]
    return _line(values, ax=ax, ylabel="trade volume")


def plot_agent_utility(history, *, ax=None):
    return plot_welfare(history, ax=ax)


def plot_profit_by_node(history, *, ax=None):
    return _line([sum(snapshot.values()) for snapshot in history.profits], ax=ax, ylabel="profit")


def plot_budget_exhaustion(history, *, ax=None):
    values = [sum(float(np.sum(value)) for value in snapshot.values()) for snapshot in history.bids]
    return _line(values, ax=ax, ylabel="budget spent")


def plot_unmet_demand(history, *, ax=None):
    values = [sum(float(np.sum(value)) for value in snapshot.values()) for snapshot in history.unmet_demands]
    return _line(values, ax=ax, ylabel="unmet demand")


def plot_inventory_levels(history, *, ax=None):
    values = [sum(float(np.sum(value)) for value in snapshot.values()) for snapshot in history.inventories]
    return _line(values, ax=ax, ylabel="inventory")
