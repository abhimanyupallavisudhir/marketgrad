from __future__ import annotations

import numpy as np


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
        angles = np.linspace(0, 2 * np.pi, len(nodes), endpoint=False)
        return {node: (np.cos(angle), np.sin(angle)) for node, angle in zip(nodes, angles)}
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(graph.nodes)
    nx_graph.add_edges_from(graph.edge_ids)
    return nx.spring_layout(nx_graph, seed=0)


def plot_graph(graph, *, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    pos = _layout(graph)
    for source, target in graph.edge_ids:
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "alpha": 0.6})
    for node, (x, y) in pos.items():
        ax.scatter([x], [y], s=600, color="#f3f4f6", edgecolor="#111827", zorder=3)
        ax.text(x, y, node, ha="center", va="center", fontsize=9, zorder=4)
    ax.set_axis_off()
    return ax


def plot_goods_flow(graph, state, *, good=0, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    pos = _layout(graph)
    max_flow = max((float(flow[good]) for flow in state.q.values()), default=1.0) or 1.0
    for edge in graph.edges:
        x0, y0 = pos[edge.source]
        x1, y1 = pos[edge.target]
        width = 0.5 + 4.0 * float(state.q[edge.id][good]) / max_flow
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "lw": width, "alpha": 0.7})
    for node, (x, y) in pos.items():
        ax.scatter([x], [y], s=500, color="#ffffff", edgecolor="#111827", zorder=3)
        ax.text(x, y, node, ha="center", va="center", fontsize=9, zorder=4)
    ax.set_axis_off()
    return ax


def plot_price_graph(graph, state, *, good=0, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    values = state.prices or state.input_values or {}
    pos = _layout(graph)
    for edge in graph.edges:
        x0, y0 = pos[edge.source]
        x1, y1 = pos[edge.target]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "alpha": 0.4})
    node_values = [float(values.get(node, np.zeros(graph.n_goods))[good]) for node in graph.nodes]
    vmax = max(node_values, default=1.0) or 1.0
    for node, value in zip(graph.nodes, node_values):
        x, y = pos[node]
        ax.scatter([x], [y], s=500, color=plt.cm.viridis(value / vmax), edgecolor="#111827", zorder=3)
        ax.text(x, y, node, ha="center", va="center", fontsize=9, zorder=4)
    ax.set_axis_off()
    return ax


def plot_adjoint_graph(graph, state, *, good=0, ax=None):
    return plot_price_graph(graph, state, good=good, ax=ax)


def plot_utility_graph(graph, state, *, ax=None):
    plt = _pyplot()
    ax = ax or plt.subplots()[1]
    pos = _layout(graph)
    utilities = []
    for node_id, node in graph.nodes.items():
        utilities.append(0.0 if node.utility is None else float(node.utility.value(state.x[node_id], state.y[node_id])))
    scale = max(abs(value) for value in utilities) if utilities else 1.0
    scale = scale or 1.0
    for edge in graph.edges:
        x0, y0 = pos[edge.source]
        x1, y1 = pos[edge.target]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "alpha": 0.3})
    for node, value in zip(graph.nodes, utilities):
        x, y = pos[node]
        ax.scatter([x], [y], s=400 + 400 * abs(value) / scale, color="#e5e7eb", edgecolor="#111827")
        ax.text(x, y, node, ha="center", va="center", fontsize=9)
    ax.set_axis_off()
    return ax
