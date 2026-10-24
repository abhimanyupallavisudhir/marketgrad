from __future__ import annotations

import numpy as np


def _animation_imports():
    try:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use animations") from exc
    return plt, FuncAnimation


def _subsample(items, max_frames):
    if len(items) <= max_frames:
        return list(range(len(items)))
    return sorted(set(np.linspace(0, len(items) - 1, max_frames).round().astype(int)))


def animate_flows(graph, history, *, good=0, interval=250, max_frames=24):
    """Animate routed goods on the network: edge width and color track flow.

    Each frame is one optimization step (subsampled to ``max_frames``); edges
    thicken and darken as more of ``good`` is routed along them.
    """
    plt, FuncAnimation = _animation_imports()
    from .graph import _draw_edge, _edge_midpoint, _fmt, _good_index, _good_name, _layout, _set_bounds

    states = list(history.states)
    if not states:
        raise ValueError("history has no states to animate")
    frame_steps = _subsample(states, max_frames)
    pos = _layout(graph)
    idx = _good_index(graph, good)
    welfare = list(getattr(history, "welfare", []))

    def flow(state, edge):
        return float(np.asarray(state.q.get(edge.id, graph.goods.zeros()))[idx])

    vmax = max((flow(states[k], edge) for k in frame_steps for edge in graph.edges), default=0.0) or 1.0
    cmap = plt.cm.YlGnBu
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)

    def update(frame_index):
        step = frame_steps[frame_index]
        state = states[step]
        ax.clear()
        ax.set_axis_off()
        ax.set_facecolor("#fbfcfd")
        for edge in graph.edges:
            value = flow(state, edge)
            scaled = max(value, 0.0) / vmax
            _draw_edge(
                ax,
                pos[edge.source],
                pos[edge.target],
                width=0.8 + 6.5 * scaled,
                color=cmap(0.25 + 0.75 * scaled),
                alpha=0.9,
            )
            mx, my = _edge_midpoint(pos[edge.source], pos[edge.target], offset=0.07)
            ax.text(
                mx,
                my,
                _fmt(value),
                fontsize=8,
                ha="center",
                va="center",
                color="#1f2937",
                bbox={"boxstyle": "round,pad=0.18", "fc": "#ffffff", "ec": "#dbeafe", "alpha": 0.92},
                zorder=4,
            )
        for node, (x, y) in pos.items():
            ax.scatter([x], [y], s=880, color="#dbeafe", edgecolor="#1d4ed8", linewidth=1.4, zorder=3)
            ax.text(x, y, node, ha="center", va="center", fontsize=9, color="#1f2937", zorder=4)
        title = f"{_good_name(graph, good)} flows - step {step}"
        if step < len(welfare):
            title += f"  ·  welfare {welfare[step]:.3f}"
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color="#1f2937")
        _set_bounds(ax, pos)

    return FuncAnimation(fig, update, frames=len(frame_steps), interval=interval)


def animate_prices(graph, history, *, good=0, interval=250, max_frames=24):
    """Animate shadow prices / adjoints on the network: node color tracks value."""
    plt, FuncAnimation = _animation_imports()
    from .graph import _draw_edge, _fmt, _good_index, _good_name, _layout, _normalizer, _set_bounds, _contrast_text_color

    states = list(history.states)
    price_histories = list(getattr(history, "price_histories", []))
    snapshots = []
    for step, state in enumerate(states):
        values = state.input_values or state.prices
        if values is None and step < len(price_histories):
            values = price_histories[step]
        snapshots.append(values or {})
    if not snapshots:
        raise ValueError("history has no states to animate")
    frame_steps = _subsample(snapshots, max_frames)
    pos = _layout(graph)
    idx = _good_index(graph, good)

    def value_of(snapshot, node):
        return float(np.asarray(snapshot.get(node, graph.goods.zeros()), dtype=float)[idx])

    all_values = [value_of(snapshots[k], node) for k in frame_steps for node in graph.nodes]
    norm = _normalizer(all_values, center_zero=True)
    cmap = plt.cm.viridis
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(f"{_good_name(graph, good)} price / adjoint", color="#1f2937")

    def update(frame_index):
        step = frame_steps[frame_index]
        snapshot = snapshots[step]
        ax.clear()
        ax.set_axis_off()
        ax.set_facecolor("#fbfcfd")
        for edge in graph.edges:
            _draw_edge(ax, pos[edge.source], pos[edge.target], width=1.1, color="#94a3b8", alpha=0.45)
        for node, (x, y) in pos.items():
            value = value_of(snapshot, node)
            color = cmap(norm(value))
            ax.scatter([x], [y], s=880, color=color, edgecolor="#111827", linewidth=1.2, zorder=3)
            ax.text(
                x,
                y,
                f"{node}\n{_fmt(value)}",
                ha="center",
                va="center",
                fontsize=8.5,
                color=_contrast_text_color(color),
                zorder=4,
            )
        ax.set_title(
            f"{_good_name(graph, good)} prices - step {step}",
            loc="left",
            fontsize=12,
            fontweight="bold",
            color="#1f2937",
        )
        _set_bounds(ax, pos)

    return FuncAnimation(fig, update, frames=len(frame_steps), interval=interval)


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
