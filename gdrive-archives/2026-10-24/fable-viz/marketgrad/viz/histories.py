from __future__ import annotations

import numpy as np


LINE_COLORS = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#0891b2", "#be123c", "#4b5563")
TEXT_COLOR = "#1f2937"
GRID_COLOR = "#e5e7eb"


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    return plt


def _axis(ax=None, *, figsize=(7, 4)):
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.set_facecolor("#ffffff")
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#4b5563")
    return ax


def _fmt(value: float) -> str:
    value = float(value)
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _set_labels(ax, *, title, xlabel="step", ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    ax.set_xlabel(xlabel, color="#374151")
    if ylabel:
        ax.set_ylabel(ylabel, color="#374151")


def _annotate_last(ax, values, *, color="#2563eb"):
    values = list(values)
    if not values:
        return
    ax.scatter([len(values) - 1], [values[-1]], s=28, color=color, zorder=3)
    ax.annotate(
        _fmt(values[-1]),
        xy=(len(values) - 1, values[-1]),
        xytext=(6, 4),
        textcoords="offset points",
        fontsize=8,
        color=color,
    )


def _line(values, *, ax=None, ylabel=None, label=None, title=None, xlabel="step", log_if_positive=False, color=None):
    ax = _axis(ax)
    values = [float(value) for value in values]
    color = color or LINE_COLORS[0]
    if values:
        ax.plot(range(len(values)), values, label=label, color=color, linewidth=2)
        _annotate_last(ax, values, color=color)
    else:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", color="#6b7280", transform=ax.transAxes)
    if log_if_positive and values and all(value > 0 for value in values):
        ax.set_yscale("log")
    _set_labels(ax, title=title or ylabel or "series", xlabel=xlabel, ylabel=ylabel)
    if label:
        ax.legend(frameon=False)
    return ax


def _line_many(series, *, ax=None, title, ylabel=None, xlabel="step", log_if_positive=False):
    ax = _axis(ax)
    plotted = False
    for index, (label, values) in enumerate(series):
        values = [float(value) for value in values]
        if not values:
            continue
        color = LINE_COLORS[index % len(LINE_COLORS)]
        ax.plot(range(len(values)), values, label=str(label), linewidth=2, color=color)
        _annotate_last(ax, values, color=color)
        plotted = True
    if not plotted:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", color="#6b7280", transform=ax.transAxes)
    if log_if_positive:
        all_values = [value for _, values in series for value in values]
        if all_values and all(float(value) > 0 for value in all_values):
            ax.set_yscale("log")
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    if plotted:
        ax.legend(frameon=False, fontsize=8)
    return ax


def _sum_vectors(snapshot) -> float:
    return float(sum(float(np.sum(value)) for value in snapshot.values()))


def _history_len(history) -> int:
    return max(
        len(getattr(history, "states", [])),
        len(getattr(history, "welfare", [])),
        len(getattr(history, "prices", [])),
        len(getattr(history, "wealths", [])),
    )


def plot_welfare(history, *, ax=None):
    return _line(history.welfare, ax=ax, ylabel="welfare", title="Welfare trajectory")


def plot_gradient_norms(history, *, ax=None):
    return _line(
        getattr(history, "share_grad_norms", getattr(history, "primal_grad_norms", [])),
        ax=ax,
        ylabel="gradient norm",
        title="Optimization gradient norm",
        log_if_positive=True,
    )


def plot_constraint_residuals(history, *, ax=None):
    series = []
    for name in ("constraint_residuals", "production_residuals", "flow_residuals", "input_residuals"):
        values = getattr(history, name, None)
        if values is not None:
            series.append((name.replace("_", " "), values))
    if not series:
        series.append(("residual", []))
    return _line_many(series, ax=ax, title="Constraint residuals", ylabel="residual norm", log_if_positive=True)


def plot_flow_over_time(history, edge, good=0, *, ax=None):
    values = [state.q[edge][good] for state in history.states if edge in state.q]
    return _line(values, ax=ax, ylabel="flow", title=f"Flow {edge} good {good}")


def plot_node_input_output(history, node, good=0, *, ax=None):
    series = [
        ("input", [state.x[node][good] for state in history.states if node in state.x]),
        ("output", [state.y[node][good] for state in history.states if node in state.y]),
    ]
    return _line_many(series, ax=ax, title=f"{node} input and output", ylabel=f"good {good}")


def plot_adjoint_over_time(history, node, good=0, *, ax=None):
    values = [prices[node][good] for prices in getattr(history, "price_histories", []) if node in prices]
    return _line(values, ax=ax, ylabel="adjoint", title=f"{node} adjoint good {good}")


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
    return _line(entropies, ax=ax, ylabel="entropy", title="Routing share entropy")


def plot_shares_over_time(history, source, good=0, *, ax=None):
    labels = set()
    for state in history.states:
        if not state.shares:
            continue
        for edge in state.shares:
            if edge[0] == source:
                labels.add(edge)
    series = []
    for edge in sorted(labels):
        series.append((f"{edge[0]} -> {edge[1]}", [state.shares[edge][good] for state in history.states if state.shares and edge in state.shares]))
    return _line_many(series, ax=ax, title=f"{source} routing shares", ylabel="share")


def plot_marginal_values(history, good=0, *, ax=None):
    labels = set()
    for prices in getattr(history, "price_histories", []):
        labels.update(prices)
    series = []
    for node in sorted(labels):
        series.append((node, [prices[node][good] for prices in history.price_histories if node in prices]))
    return _line_many(series, ax=ax, title=f"Marginal values for good {good}", ylabel="marginal value")


def plot_active_edges(history, threshold=1e-6, *, ax=None):
    values = []
    for state in history.states:
        values.append(0 if not state.shares else sum(int((share > threshold).any()) for share in state.shares.values()))
    return _line(values, ax=ax, ylabel="active edges", title="Active routing edges")


def plot_equilibrium_gap(history, *, ax=None):
    return _line(
        getattr(history, "equilibrium_gaps", []),
        ax=ax,
        ylabel="gap",
        title="Equilibrium value gap",
        log_if_positive=True,
    )


def plot_wealths(history, *, ax=None):
    agents = sorted({agent for snapshot in history.wealths for agent in snapshot})
    series = [(agent, [snapshot.get(agent, 0.0) for snapshot in history.wealths]) for agent in agents]
    return _line_many(series, ax=ax, title="Agent wealth", ylabel="wealth", xlabel="tick")


def plot_wealth_distribution(history, *, ax=None):
    ax = _axis(ax)
    wealths = list(history.wealths[-1].values()) if history.wealths else []
    if wealths:
        ax.hist(wealths, bins=min(12, max(3, len(wealths))), color="#2563eb", edgecolor="#ffffff")
        ax.axvline(float(np.mean(wealths)), color="#dc2626", linewidth=2, label="mean")
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", color="#6b7280", transform=ax.transAxes)
    _set_labels(ax, title="Final wealth distribution", xlabel="wealth", ylabel="agents")
    return ax


def plot_wealth_gini(history, *, ax=None):
    from marketgrad.diagnostics import wealth_gini

    return _line([wealth_gini(snapshot) for snapshot in history.wealths], ax=ax, ylabel="gini", title="Wealth inequality", xlabel="tick")


def plot_prices(history, *, node=None, good=0, ax=None):
    snapshots = getattr(history, "prices", getattr(history, "price_histories", []))
    nodes = [node] if node is not None else sorted({n for snapshot in snapshots for n in snapshot})
    series = [(node_id, [snapshot[node_id][good] for snapshot in snapshots if node_id in snapshot]) for node_id in nodes]
    return _line_many(series, ax=ax, title=f"Market prices for good {good}", ylabel="price", xlabel="tick")


def plot_bids(history, edge=None, good=0, *, ax=None):
    if edge is not None:
        values = [snapshot[edge][good] for snapshot in history.bids if edge in snapshot]
        title = f"Bid on {edge} good {good}"
    else:
        values = [_sum_vectors(snapshot) for snapshot in history.bids]
        title = "Aggregate bids"
    return _line(values, ax=ax, ylabel="bid value", title=title, xlabel="tick")


def plot_trade_volume(history, *, ax=None):
    values = [_sum_vectors(snapshot) for snapshot in history.trades]
    return _line(values, ax=ax, ylabel="trade volume", title="Trade volume", xlabel="tick")


def plot_agent_utility(history, *, ax=None):
    return _line(history.welfare, ax=ax, ylabel="utility proxy", title="Market utility proxy", xlabel="tick")


def plot_profit_by_node(history, *, ax=None):
    agents = sorted({agent for snapshot in history.profits for agent in snapshot})
    series = [(agent, [snapshot.get(agent, 0.0) for snapshot in history.profits]) for agent in agents]
    return _line_many(series, ax=ax, title="Agent profit by tick", ylabel="profit", xlabel="tick")


def plot_budget_exhaustion(history, *, ax=None):
    bids = [_sum_vectors(snapshot) for snapshot in history.bids]
    wealth = [sum(snapshot.values()) for snapshot in history.wealths]
    ratio = [bid / total if total > 0 else 0.0 for bid, total in zip(bids, wealth)]
    return _line(ratio, ax=ax, ylabel="bid / wealth", title="Budget pressure", xlabel="tick")


def plot_unmet_demand(history, *, ax=None):
    values = [_sum_vectors(snapshot) for snapshot in history.unmet_demands]
    return _line(values, ax=ax, ylabel="unmet demand", title="Unmet demand", xlabel="tick", log_if_positive=True)


def plot_inventory_levels(history, *, ax=None):
    agents = sorted({agent for snapshot in history.inventories for agent in snapshot})
    series = [(agent, [float(np.sum(snapshot.get(agent, 0.0))) for snapshot in history.inventories]) for agent in agents]
    return _line_many(series, ax=ax, title="Inventory levels", ylabel="inventory", xlabel="tick")


def plot_planner_dashboard(graph, history, *, good=0):
    """Create a compact dashboard for shares-based planner optimization."""
    plt = _pyplot()
    from marketgrad.viz.graph import plot_adjoint_graph, plot_goods_flow, plot_utility_graph

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    state = history.states[-1]
    plot_goods_flow(graph, state, good=good, ax=axes[0, 0])
    plot_adjoint_graph(graph, state, good=good, ax=axes[0, 1])
    plot_utility_graph(graph, state, ax=axes[0, 2])
    plot_welfare(history, ax=axes[1, 0])
    plot_gradient_norms(history, ax=axes[1, 1])
    plot_equilibrium_gap(history, ax=axes[1, 2])
    fig.suptitle("Planner optimization", fontsize=14, fontweight="bold", color=TEXT_COLOR)
    return fig


def plot_market_dashboard(graph, history, *, good=0):
    """Create a compact dashboard for decentralized market dynamics."""
    plt = _pyplot()
    from marketgrad.viz.graph import plot_goods_flow, plot_price_graph

    good_index = graph.goods.index(good)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    state = history.states[-1]
    plot_goods_flow(graph, state, good=good, ax=axes[0, 0])
    plot_price_graph(graph, state, good=good, ax=axes[0, 1])
    plot_wealths(history, ax=axes[0, 2])
    plot_prices(history, good=good_index, ax=axes[1, 0])
    plot_trade_volume(history, ax=axes[1, 1])
    plot_unmet_demand(history, ax=axes[1, 2])
    fig.suptitle("Decentralized market dynamics", fontsize=14, fontweight="bold", color=TEXT_COLOR)
    return fig
