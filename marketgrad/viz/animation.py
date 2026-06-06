from __future__ import annotations


def animate_market_flows(history, *, interval=200):
    return _animate_states(history, interval=interval)


def animate_price_changes(history, *, interval=200):
    return _animate_states(history, interval=interval)


def animate_wealth_changes(history, *, interval=200):
    return _animate_states(history, interval=interval)


def animate_goods_movement(history, *, interval=200):
    return _animate_states(history, interval=interval)


def _animate_states(history, *, interval=200):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use animations") from exc
    fig, ax = plt.subplots()

    def update(frame):
        ax.clear()
        ax.text(0.5, 0.5, f"step {frame}", ha="center", va="center")
        ax.set_axis_off()

    return FuncAnimation(fig, update, frames=len(history.states), interval=interval)
