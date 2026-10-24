from __future__ import annotations

import numpy as np


LINE_COLORS = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#0891b2")
TEXT_COLOR = "#1f2937"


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
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _fmt(value: float) -> str:
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.3f}".rstrip("0").rstrip(".")


def compare_welfare(histories, *, labels=None, ax=None):
    ax = _axis(ax)
    labels = labels or [f"history {index}" for index in range(len(histories))]
    for index, (history, label) in enumerate(zip(histories, labels)):
        values = [float(value) for value in history.welfare]
        if not values:
            continue
        color = LINE_COLORS[index % len(LINE_COLORS)]
        ax.plot(values, label=label, linewidth=2, color=color)
        ax.scatter([len(values) - 1], [values[-1]], s=26, color=color, zorder=3)
        ax.annotate(_fmt(values[-1]), (len(values) - 1, values[-1]), xytext=(5, 4), textcoords="offset points", fontsize=8, color=color)
    ax.set_title("Welfare comparison", loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    ax.set_xlabel("step")
    ax.set_ylabel("welfare")
    ax.legend(frameon=False)
    return ax


def compare_allocations(history_a, history_b):
    from marketgrad.diagnostics import allocation_distance

    return allocation_distance(history_a.states[-1], history_b.states[-1])


def compare_prices_to_adjoints(market_history, shares_history):
    from marketgrad.diagnostics import price_adjoint_correlation

    if not market_history.prices or not shares_history.price_histories:
        return 0.0
    return price_adjoint_correlation(market_history.prices[-1], shares_history.price_histories[-1])


def compare_constraint_residuals(histories, *, labels=None, ax=None):
    ax = _axis(ax)
    labels = labels or [f"history {index}" for index in range(len(histories))]
    all_values = []
    for index, (history, label) in enumerate(zip(histories, labels)):
        values = getattr(history, "constraint_residuals", getattr(history, "production_residuals", []))
        values = [float(value) for value in values]
        if not values:
            continue
        all_values.extend(values)
        color = LINE_COLORS[index % len(LINE_COLORS)]
        ax.plot(values, label=label, linewidth=2, color=color)
    if all_values and all(value > 0 for value in all_values):
        ax.set_yscale("log")
    ax.set_title("Constraint residual comparison", loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    ax.set_xlabel("step")
    ax.set_ylabel("residual norm")
    ax.legend(frameon=False)
    return ax


def compare_wealth_vs_utility(market_history, *, ax=None):
    ax = _axis(ax)
    wealth = list(market_history.wealths[-1].values()) if market_history.wealths else []
    utility = market_history.welfare[-len(wealth) :] if wealth else []
    if wealth and utility:
        sizes = 80 + 180 * (np.asarray(wealth, dtype=float) / (max(wealth) or 1.0))
        ax.scatter(wealth, utility[: len(wealth)], s=sizes, color="#2563eb", alpha=0.78, edgecolor="#ffffff", linewidth=1)
        for index, (x, y) in enumerate(zip(wealth, utility[: len(wealth)])):
            ax.annotate(str(index), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8, color="#374151")
    else:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", color="#6b7280", transform=ax.transAxes)
    ax.set_title("Wealth versus utility proxy", loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    ax.set_xlabel("wealth")
    ax.set_ylabel("utility proxy")
    return ax


def plot_planner_market_comparison(planner_history, market_history):
    """Create a dashboard comparing centralized and decentralized runs."""
    plt = _pyplot()
    from marketgrad.viz.histories import plot_prices, plot_trade_volume, plot_wealths

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    compare_welfare([planner_history, market_history], labels=["planner", "market"], ax=axes[0, 0])
    plot_prices(market_history, ax=axes[0, 1])
    plot_wealths(market_history, ax=axes[1, 0])
    plot_trade_volume(market_history, ax=axes[1, 1])
    fig.suptitle("Planner versus market", fontsize=14, fontweight="bold", color=TEXT_COLOR)
    return fig
