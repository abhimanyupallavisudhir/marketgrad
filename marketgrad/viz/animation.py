from __future__ import annotations

import numpy as np


def _animation_imports():
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use animations") from exc
    return plt, FuncAnimation


def animate_market_flows(history, *, interval=200, good=0):
    return _animate_snapshots(
        _edge_snapshots([state.q for state in history.states], good=good),
        title="Market flows",
        xlabel="flow",
        interval=interval,
    )


def animate_price_changes(history, *, interval=200, good=0):
    snapshots = getattr(history, "prices", getattr(history, "price_histories", []))
    return _animate_snapshots(
        _node_snapshots(snapshots, good=good),
        title="Price changes",
        xlabel="price",
        interval=interval,
    )


def animate_wealth_changes(history, *, interval=200):
    snapshots = [{agent: np.asarray([wealth], dtype=float) for agent, wealth in snapshot.items()} for snapshot in getattr(history, "wealths", [])]
    return _animate_snapshots(
        _node_snapshots(snapshots, good=0),
        title="Wealth changes",
        xlabel="wealth",
        interval=interval,
    )


def animate_goods_movement(history, *, interval=200, good=0):
    return animate_market_flows(history, interval=interval, good=good)


def _edge_snapshots(snapshots, *, good):
    labels = sorted({edge for snapshot in snapshots for edge in snapshot})
    return [
        {f"{edge[0]} -> {edge[1]}": float(snapshot.get(edge, np.zeros(good + 1))[good]) for edge in labels}
        for snapshot in snapshots
    ]


def _node_snapshots(snapshots, *, good):
    labels = sorted({node for snapshot in snapshots for node in snapshot})
    return [
        {str(node): float(np.asarray(snapshot.get(node, np.zeros(good + 1)), dtype=float)[good]) for node in labels}
        for snapshot in snapshots
    ]


def _animate_snapshots(frames, *, title, xlabel, interval):
    plt, FuncAnimation = _animation_imports()
    if not frames:
        frames = [{}]
    labels = sorted({label for frame in frames for label in frame})
    if not labels:
        labels = ["no data"]
        frames = [{"no data": 0.0}]
    max_value = max((abs(value) for frame in frames for value in frame.values()), default=1.0) or 1.0

    fig, ax = plt.subplots(figsize=(7, max(3, 0.38 * len(labels) + 1)), constrained_layout=True)

    def update(frame_index):
        ax.clear()
        frame = frames[frame_index]
        values = [frame.get(label, 0.0) for label in labels]
        colors = ["#2563eb" if value >= 0 else "#dc2626" for value in values]
        ax.barh(labels, values, color=colors, alpha=0.82)
        ax.axvline(0.0, color="#111827", linewidth=0.8)
        ax.set_xlim(-1.1 * max_value if any(value < 0 for value in values) else 0.0, 1.1 * max_value)
        ax.set_title(f"{title} - frame {frame_index}", loc="left", fontsize=11, fontweight="bold", color="#1f2937")
        ax.set_xlabel(xlabel)
        ax.grid(True, axis="x", color="#e5e7eb")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    return FuncAnimation(fig, update, frames=len(frames), interval=interval)
