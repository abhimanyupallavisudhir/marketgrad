from __future__ import annotations

import math

import numpy as np


EDGE_COLOR = "#52616b"
GRID_COLOR = "#e5e7eb"
TEXT_COLOR = "#1f2937"


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    return plt


def _layout(graph):
    try:
        import networkx as nx
    except ImportError:
        nodes = list(graph.nodes)
        if not nodes:
            return {}
        angles = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
        return {node: (float(np.cos(angle)), float(np.sin(angle))) for node, angle in zip(nodes, angles)}
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(graph.nodes)
    nx_graph.add_edges_from(graph.edge_ids)
    if len(graph.nodes) <= 2:
        return nx.circular_layout(nx_graph)
    return nx.spring_layout(nx_graph, seed=7, k=1.2 / math.sqrt(max(len(graph.nodes), 1)))


def _axis(ax=None, *, figsize=(8, 5)):
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.set_facecolor("#fbfcfd")
    ax.set_axis_off()
    return ax


def _good_index(graph, good):
    return graph.goods.index(good)


def _good_name(graph, good) -> str:
    return graph.goods.names[_good_index(graph, good)]


def _fmt(value: float) -> str:
    value = float(value)
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _node_totals(values: dict, graph, good) -> list[float]:
    idx = _good_index(graph, good)
    return [float(np.asarray(values.get(node, graph.goods.zeros()), dtype=float)[idx]) for node in graph.nodes]


def _normalizer(values, *, center_zero=False):
    try:
        from matplotlib import colors as mcolors
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    values = [float(v) for v in values]
    if not values:
        return mcolors.Normalize(0.0, 1.0)
    lo = min(values)
    hi = max(values)
    if lo == hi:
        pad = max(abs(lo) * 0.1, 1.0)
        lo -= pad
        hi += pad
    if center_zero and lo < 0 < hi:
        return mcolors.TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)
    return mcolors.Normalize(vmin=lo, vmax=hi)


def _draw_edge(ax, start, end, *, width=1.4, color=EDGE_COLOR, alpha=0.7, rad=0.0):
    x0, y0 = start
    x1, y1 = end
    if np.allclose(start, end):
        ax.annotate(
            "",
            xy=(x0 + 0.13, y0 + 0.03),
            xytext=(x0 + 0.22, y0 + 0.19),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": width,
                "alpha": alpha,
                "color": color,
                "connectionstyle": "arc3,rad=0.75",
                "shrinkA": 12,
                "shrinkB": 12,
            },
            zorder=1,
        )
        return
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>",
            "lw": width,
            "alpha": alpha,
            "color": color,
            "connectionstyle": f"arc3,rad={rad}",
            "shrinkA": 24,
            "shrinkB": 24,
            "mutation_scale": 13,
        },
        zorder=1,
    )


def _edge_midpoint(start, end, *, offset=0.0):
    x0, y0 = start
    x1, y1 = end
    if np.allclose(start, end):
        return x0 + 0.25, y0 + 0.18
    mx = (x0 + x1) / 2
    my = (y0 + y1) / 2
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy) or 1.0
    return mx - dy / length * offset, my + dx / length * offset


def _set_bounds(ax, pos):
    if not pos:
        return
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    span_x = max(xs) - min(xs) or 1.0
    span_y = max(ys) - min(ys) or 1.0
    ax.set_xlim(min(xs) - 0.35 * span_x - 0.25, max(xs) + 0.35 * span_x + 0.25)
    ax.set_ylim(min(ys) - 0.35 * span_y - 0.25, max(ys) + 0.35 * span_y + 0.25)


def _add_colorbar(ax, cmap, norm, label):
    plt = _pyplot()
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = ax.figure.colorbar(mappable, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(label, color=TEXT_COLOR)
    cbar.outline.set_edgecolor("#d1d5db")


def _contrast_text_color(rgba) -> str:
    r, g, b = rgba[:3]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#ffffff" if luminance < 0.48 else "#111827"


def plot_graph(graph, *, ax=None):
    """Plot the production network with typed node and edge annotations."""
    ax = _axis(ax)
    pos = _layout(graph)
    resource_nodes = {
        node for node, resource in graph.resources.items() if float(np.sum(np.maximum(resource, 0.0))) > 0
    }
    utility_nodes = {node for node, obj in graph.nodes.items() if obj.utility is not None}

    for index, edge in enumerate(graph.edges):
        _draw_edge(ax, pos[edge.source], pos[edge.target], rad=0.12 if index % 2 else -0.08)
        mx, my = _edge_midpoint(pos[edge.source], pos[edge.target], offset=0.06)
        allowed = "all" if edge.allowed_goods is None else ", ".join(
            name for name, ok in zip(graph.goods.names, edge.allowed_goods) if ok
        )
        ax.text(
            mx,
            my,
            allowed,
            fontsize=8,
            color="#4b5563",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.2", "fc": "#ffffff", "ec": "#e5e7eb", "alpha": 0.9},
            zorder=4,
        )

    for node, (x, y) in pos.items():
        face = "#fef3c7" if node in resource_nodes else "#dbeafe" if node in utility_nodes else "#f8fafc"
        edge_color = "#92400e" if node in resource_nodes else "#1d4ed8" if node in utility_nodes else "#334155"
        ax.scatter([x], [y], s=900, color=face, edgecolor=edge_color, linewidth=1.6, zorder=3)
        owner = graph.nodes[node].owner
        label = f"{node}\n{owner}" if owner else node
        ax.text(x, y, label, ha="center", va="center", fontsize=9, color=TEXT_COLOR, zorder=4)

    ax.set_title("Production network", loc="left", fontsize=12, fontweight="bold", color=TEXT_COLOR)
    _set_bounds(ax, pos)
    return ax


def plot_goods_flow(graph, state, *, good=0, ax=None):
    """Plot routed goods as weighted, labeled network flows."""
    plt = _pyplot()
    ax = _axis(ax)
    pos = _layout(graph)
    idx = _good_index(graph, good)
    values = [float(np.asarray(state.q.get(edge.id, graph.goods.zeros()))[idx]) for edge in graph.edges]
    vmax = max(values, default=0.0) or 1.0
    norm = _normalizer([0.0, vmax])
    cmap = plt.cm.YlGnBu

    for edge, value in zip(graph.edges, values):
        scaled = max(value, 0.0) / vmax
        width = 1.0 + 6.0 * scaled
        color = cmap(norm(value))
        _draw_edge(ax, pos[edge.source], pos[edge.target], width=width, color=color, alpha=0.85)
        mx, my = _edge_midpoint(pos[edge.source], pos[edge.target], offset=0.07)
        ax.text(
            mx,
            my,
            _fmt(value),
            fontsize=8,
            ha="center",
            va="center",
            color=TEXT_COLOR,
            bbox={"boxstyle": "round,pad=0.18", "fc": "#ffffff", "ec": "#dbeafe", "alpha": 0.95},
            zorder=4,
        )

    throughputs = [
        float(np.asarray(state.x.get(node, graph.goods.zeros()))[idx] + np.asarray(state.y.get(node, graph.goods.zeros()))[idx])
        for node in graph.nodes
    ]
    node_norm = _normalizer(throughputs)
    for node, throughput in zip(graph.nodes, throughputs):
        x, y = pos[node]
        size = 650 + 350 * (throughput / (max(throughputs, default=0.0) or 1.0))
        node_color = plt.cm.Blues(node_norm(throughput))
        ax.scatter([x], [y], s=size, color=node_color, edgecolor="#0f172a", linewidth=1.3, zorder=3)
        xin = float(np.asarray(state.x.get(node, graph.goods.zeros()))[idx])
        yout = float(np.asarray(state.y.get(node, graph.goods.zeros()))[idx])
        ax.text(
            x,
            y,
            f"{node}\nin {_fmt(xin)}\nout {_fmt(yout)}",
            ha="center",
            va="center",
            fontsize=7.5,
            color=_contrast_text_color(node_color),
            zorder=4,
        )

    good_name = _good_name(graph, good)
    ax.set_title(f"{good_name} flow and node throughput", loc="left", fontsize=12, fontweight="bold", color=TEXT_COLOR)
    _add_colorbar(ax, cmap, norm, f"{good_name} flow")
    _set_bounds(ax, pos)
    return ax


def plot_price_graph(graph, state, *, good=0, ax=None):
    """Plot node prices or shadow values on the graph."""
    values = state.prices or state.input_values or {}
    return _plot_value_graph(
        graph,
        values,
        good=good,
        ax=ax,
        title=f"{_good_name(graph, good)} prices / shadow values",
        colorbar_label=f"{_good_name(graph, good)} value",
        cmap_name="viridis",
    )


def plot_adjoint_graph(graph, state, *, good=0, ax=None):
    """Plot input adjoints, falling back to prices when adjoints are absent."""
    values = state.input_values or state.prices or {}
    return _plot_value_graph(
        graph,
        values,
        good=good,
        ax=ax,
        title=f"{_good_name(graph, good)} adjoints",
        colorbar_label=f"{_good_name(graph, good)} adjoint",
        cmap_name="magma",
    )


def _plot_value_graph(graph, values, *, good=0, ax=None, title, colorbar_label, cmap_name):
    plt = _pyplot()
    ax = _axis(ax)
    pos = _layout(graph)
    idx = _good_index(graph, good)
    node_values = _node_totals(values, graph, idx)
    norm = _normalizer(node_values, center_zero=True)
    cmap = getattr(plt.cm, cmap_name)

    for edge in graph.edges:
        _draw_edge(ax, pos[edge.source], pos[edge.target], width=1.2, color="#94a3b8", alpha=0.45)
    for node, value in zip(graph.nodes, node_values):
        x, y = pos[node]
        node_color = cmap(norm(value))
        ax.scatter([x], [y], s=820, color=node_color, edgecolor="#111827", linewidth=1.2, zorder=3)
        ax.text(x, y, f"{node}\n{_fmt(value)}", ha="center", va="center", fontsize=9, color=_contrast_text_color(node_color), zorder=4)

    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT_COLOR)
    _add_colorbar(ax, cmap, norm, colorbar_label)
    _set_bounds(ax, pos)
    return ax


def plot_utility_graph(graph, state, *, ax=None):
    """Plot per-node utility contribution with diverging color and size."""
    plt = _pyplot()
    ax = _axis(ax)
    pos = _layout(graph)
    utilities = []
    for node_id, node in graph.nodes.items():
        utilities.append(0.0 if node.utility is None else float(node.utility.value(state.x[node_id], state.y[node_id])))
    norm = _normalizer(utilities, center_zero=True)
    max_abs = max((abs(value) for value in utilities), default=0.0) or 1.0
    cmap = plt.cm.RdYlGn

    for edge in graph.edges:
        _draw_edge(ax, pos[edge.source], pos[edge.target], width=1.1, color="#94a3b8", alpha=0.4)
    for node, value in zip(graph.nodes, utilities):
        x, y = pos[node]
        node_color = cmap(norm(value))
        ax.scatter(
            [x],
            [y],
            s=620 + 460 * abs(value) / max_abs,
            color=node_color,
            edgecolor="#111827",
            linewidth=1.2,
            zorder=3,
        )
        ax.text(x, y, f"{node}\nU={_fmt(value)}", ha="center", va="center", fontsize=9, color=_contrast_text_color(node_color), zorder=4)

    ax.set_title("Node utility contribution", loc="left", fontsize=12, fontweight="bold", color=TEXT_COLOR)
    _add_colorbar(ax, cmap, norm, "utility")
    _set_bounds(ax, pos)
    return ax
