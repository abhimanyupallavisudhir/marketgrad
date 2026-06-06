from __future__ import annotations


def compare_welfare(histories, *, ax=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    ax = ax or plt.subplots()[1]
    for index, history in enumerate(histories):
        ax.plot(history.welfare, label=f"history {index}")
    ax.set_xlabel("step")
    ax.set_ylabel("welfare")
    ax.legend()
    return ax


def compare_allocations(history_a, history_b):
    from marketgrad.diagnostics import allocation_distance

    return allocation_distance(history_a.states[-1], history_b.states[-1])


def compare_prices_to_adjoints(market_history, shares_history):
    from marketgrad.diagnostics import price_adjoint_correlation

    if not market_history.prices or not shares_history.price_histories:
        return 0.0
    return price_adjoint_correlation(market_history.prices[-1], shares_history.price_histories[-1])


def compare_constraint_residuals(histories, *, ax=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    ax = ax or plt.subplots()[1]
    for index, history in enumerate(histories):
        values = getattr(history, "constraint_residuals", getattr(history, "production_residuals", []))
        ax.plot(values, label=f"history {index}")
    ax.set_xlabel("step")
    ax.set_ylabel("constraint residual")
    ax.legend()
    return ax


def compare_wealth_vs_utility(market_history, *, ax=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    ax = ax or plt.subplots()[1]
    wealth = list(market_history.wealths[-1].values()) if market_history.wealths else []
    utility = market_history.welfare[-len(wealth) :] if wealth else []
    ax.scatter(wealth, utility[: len(wealth)])
    ax.set_xlabel("wealth")
    ax.set_ylabel("utility proxy")
    return ax
