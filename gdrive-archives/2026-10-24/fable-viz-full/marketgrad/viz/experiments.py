"""Visualization primitives for dynamical-systems experiments on economies.

These helpers are deliberately generic: they take plain functions and arrays
(a step map ``(u, v) -> (u', v')``, a 1-D map, a grid of values) rather than
graphs and histories, so notebooks can compose them with
:func:`marketgrad.solvers.fixed_point_map` or any hand-rolled dynamics.
``fixed_point_iterate`` is the graph-aware convenience that produces
trajectories for them.
"""

from __future__ import annotations

import numpy as np

from marketgrad.solvers import fixed_point_map

EDGE_COLOR = "#52616b"
GRID_COLOR = "#e5e7eb"
TEXT_COLOR = "#1f2937"
LINE_COLORS = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#0891b2")
BASIN_COLORS = ("#dbeafe", "#fee2e2", "#d1fae5", "#ede9fe", "#ffedd5", "#cffafe")


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    return plt


def _axis(ax=None, *, figsize=(6.5, 5)):
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _set_labels(ax, *, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def fixed_point_iterate(graph, shares, initial_x, *, steps=200, damping=0.5):
    """Iterate the damped economy map ``x <- (1-a) x + a (r + S^T f(x))``.

    Returns the trajectory as a list of ``{node: input bundle}`` dicts of
    length ``steps + 1`` (including the initial point). This is the
    dynamic-mode view of the cyclic feasibility equation: each iteration is
    one production round, not merely a numerical solver step.
    """
    x = {node: np.asarray(initial_x[node], dtype=float).copy() for node in graph.nodes}
    trajectory = [{node: value.copy() for node, value in x.items()}]
    for _ in range(steps):
        f_x, _, _ = fixed_point_map(graph, x, shares)
        x = {node: np.maximum((1.0 - damping) * x[node] + damping * f_x[node], 0.0) for node in x}
        trajectory.append({node: value.copy() for node, value in x.items()})
    return trajectory


def plot_phase_portrait(
    step,
    xlim,
    ylim,
    *,
    density=24,
    trajectories=None,
    fixed_points=None,
    stream=True,
    ax=None,
    title="Phase portrait",
    xlabel="u",
    ylabel="v",
):
    """Plot the displacement field of a 2-D map ``step(u, v) -> (u', v')``.

    Arrows show one application of the map (the economy's next production
    round). ``trajectories`` is an iterable of ``(n, 2)`` arrays;
    ``fixed_points`` an iterable of ``(u, v, stable)`` triples.
    """
    ax = _axis(ax)
    u = np.linspace(xlim[0], xlim[1], density)
    v = np.linspace(ylim[0], ylim[1], density)
    U, V = np.meshgrid(u, v)
    DU, DV = np.zeros_like(U), np.zeros_like(V)
    for i in range(U.shape[0]):
        for j in range(U.shape[1]):
            nu, nv = step(U[i, j], V[i, j])
            DU[i, j] = nu - U[i, j]
            DV[i, j] = nv - V[i, j]
    speed = np.hypot(DU, DV)
    if stream:
        ax.streamplot(U, V, DU, DV, color=speed, cmap="Blues", density=1.2, linewidth=1.0, arrowsize=1.1)
    else:
        ax.quiver(U, V, DU, DV, speed, cmap="Blues", angles="xy")
    for index, trajectory in enumerate(trajectories or []):
        points = np.asarray(trajectory, dtype=float)
        color = LINE_COLORS[index % len(LINE_COLORS)]
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=1.8, alpha=0.9)
        ax.scatter([points[0, 0]], [points[0, 1]], color=color, s=28, zorder=4, marker="o")
    for point in fixed_points or []:
        u0, v0, stable = (point[0], point[1], bool(point[2])) if len(point) > 2 else (point[0], point[1], True)
        ax.scatter(
            [u0],
            [v0],
            s=110,
            zorder=5,
            marker="o" if stable else "X",
            facecolor="#111827" if stable else "white",
            edgecolor="#111827",
            linewidth=1.6,
        )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_basin_of_attraction(
    step,
    xlim,
    ylim,
    attractors,
    *,
    resolution=80,
    steps=120,
    tolerance=0.5,
    ax=None,
    title="Basin of attraction",
    xlabel="u",
    ylabel="v",
    labels=None,
):
    """Color initial conditions of a 2-D map by the attractor they reach.

    ``attractors`` is a sequence of ``(u, v)`` points; each grid cell is
    assigned to the nearest attractor within ``tolerance`` after ``steps``
    iterations (-1, drawn white, when none is reached). Returns ``(ax, basin)``
    where ``basin`` is the ``(resolution, resolution)`` integer grid.
    """
    plt = _pyplot()
    ax = _axis(ax)
    attractor_points = np.asarray(attractors, dtype=float)
    u = np.linspace(xlim[0], xlim[1], resolution)
    v = np.linspace(ylim[0], ylim[1], resolution)
    basin = np.full((resolution, resolution), -1, dtype=int)
    for i, v0 in enumerate(v):
        for j, u0 in enumerate(u):
            cu, cv = u0, v0
            for _ in range(steps):
                cu, cv = step(cu, cv)
            distances = np.hypot(attractor_points[:, 0] - cu, attractor_points[:, 1] - cv)
            nearest = int(np.argmin(distances))
            if distances[nearest] <= tolerance:
                basin[i, j] = nearest
    from matplotlib.colors import ListedColormap

    colors = ["white"] + [BASIN_COLORS[k % len(BASIN_COLORS)] for k in range(len(attractor_points))]
    ax.imshow(
        basin,
        origin="lower",
        extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
        cmap=ListedColormap(colors),
        vmin=-1,
        vmax=len(attractor_points) - 1,
        aspect="auto",
        interpolation="nearest",
    )
    for k, (u0, v0) in enumerate(attractor_points):
        ax.scatter([u0], [v0], s=110, zorder=5, marker="o", facecolor="#111827", edgecolor="white", linewidth=1.2)
        if labels:
            ax.annotate(labels[k], (u0, v0), xytext=(8, 6), textcoords="offset points", fontsize=9, color=TEXT_COLOR)
    plt.setp(ax, xlim=xlim, ylim=ylim)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax, basin


def plot_cobweb(map_fn, x0, *, steps=40, xmax=None, ax=None, title="Cobweb diagram", xlabel="x_t", ylabel="x_{t+1}"):
    """Cobweb (staircase) diagram of a 1-D map from initial point ``x0``."""
    ax = _axis(ax)
    if xmax is None:
        probe = [float(x0)]
        for _ in range(steps):
            probe.append(float(map_fn(probe[-1])))
        xmax = 1.25 * max(max(probe), 1e-9)
    grid = np.linspace(0.0, xmax, 400)
    ax.plot(grid, [map_fn(value) for value in grid], color=LINE_COLORS[0], linewidth=2, label="map")
    ax.plot(grid, grid, color=EDGE_COLOR, linewidth=1, linestyle="--", label="identity")
    x = float(x0)
    for _ in range(steps):
        y = float(map_fn(x))
        ax.plot([x, x], [x, y], color="#dc2626", linewidth=1.0, alpha=0.85)
        ax.plot([x, y], [y, y], color="#dc2626", linewidth=1.0, alpha=0.85)
        x = y
    ax.scatter([float(x0)], [float(x0)], color="#dc2626", s=30, zorder=5)
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(0.0, xmax)
    ax.legend(frameon=False, fontsize=9)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_bifurcation_diagram(
    branches,
    *,
    ax=None,
    title="Bifurcation diagram",
    xlabel="parameter",
    ylabel="equilibrium",
    arrows=None,
):
    """Plot equilibrium branches as ``(parameter, value, stable)`` triples.

    Stable points are drawn as filled dots, unstable as open dots. ``arrows``
    is an optional list of ``((x0, y0), (x1, y1))`` annotation arrows for
    marking hysteresis jumps.
    """
    ax = _axis(ax)
    points = [(float(p), float(v), bool(s)) for p, v, s in branches]
    stable = np.array([(p, v) for p, v, s in points if s])
    unstable = np.array([(p, v) for p, v, s in points if not s])
    if stable.size:
        ax.scatter(stable[:, 0], stable[:, 1], s=10, color=LINE_COLORS[0], label="stable")
    if unstable.size:
        ax.scatter(unstable[:, 0], unstable[:, 1], s=14, facecolor="white", edgecolor="#dc2626", linewidth=1.0, label="unstable")
    for (x0, y0), (x1, y1) in arrows or []:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "-|>", "color": TEXT_COLOR, "linewidth": 1.4},
        )
    ax.legend(frameon=False, fontsize=9)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_spectral_radius_heatmap(
    values,
    x_values,
    y_values,
    *,
    ax=None,
    title="Spectral radius of the economy map",
    xlabel="parameter 1",
    ylabel="parameter 2",
):
    """Heatmap of spectral radii with the stability boundary ``rho = 1``."""
    plt = _pyplot()
    ax = _axis(ax)
    values = np.asarray(values, dtype=float)
    mesh = ax.pcolormesh(x_values, y_values, values, cmap="RdBu_r", vmin=0.0, vmax=2.0, shading="auto")
    if np.nanmin(values) < 1.0 < np.nanmax(values):
        contour = ax.contour(x_values, y_values, values, levels=[1.0], colors="#111827", linewidths=1.6)
        ax.clabel(contour, fmt={1.0: "rho = 1"}, fontsize=8)
    plt.colorbar(mesh, ax=ax, label="spectral radius")
    ax.grid(False)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_welfare_landscape(
    welfare,
    x_values,
    y_values,
    *,
    paths=None,
    path_labels=None,
    levels=24,
    ax=None,
    title="Welfare landscape",
    xlabel="parameter 1",
    ylabel="parameter 2",
):
    """Filled contours of a welfare grid with optional optimizer paths.

    ``welfare[i, j]`` corresponds to ``(x_values[j], y_values[i])``; ``paths``
    is an iterable of ``(n, 2)`` arrays in the same coordinates.
    """
    plt = _pyplot()
    ax = _axis(ax)
    welfare = np.asarray(welfare, dtype=float)
    contours = ax.contourf(x_values, y_values, welfare, levels=levels, cmap="viridis")
    plt.colorbar(contours, ax=ax, label="welfare")
    for index, path in enumerate(paths or []):
        points = np.asarray(path, dtype=float)
        color = LINE_COLORS[(index + 1) % len(LINE_COLORS)]
        label = path_labels[index] if path_labels else None
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=2, label=label, alpha=0.95)
        ax.scatter([points[0, 0]], [points[0, 1]], color=color, s=30, zorder=5, marker="o")
        ax.scatter([points[-1, 0]], [points[-1, 1]], color=color, s=70, zorder=5, marker="*")
    if path_labels:
        ax.legend(frameon=False, fontsize=9, loc="best")
    ax.grid(False)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_shock_response(
    series,
    shock_steps,
    *,
    shock_labels=None,
    ax=None,
    title="Shock response",
    xlabel="step",
    ylabel=None,
):
    """Plot named time series with vertical markers at shock steps.

    ``series`` maps label -> sequence; ``shock_steps`` is a step index or a
    list of step indices.
    """
    ax = _axis(ax, figsize=(7.5, 4))
    for index, (label, values) in enumerate(series.items()):
        color = LINE_COLORS[index % len(LINE_COLORS)]
        ax.plot([float(value) for value in values], label=label, color=color, linewidth=2)
    if np.isscalar(shock_steps):
        shock_steps = [shock_steps]
    for k, step in enumerate(shock_steps):
        ax.axvline(step, color="#dc2626", linewidth=1.2, linestyle="--", alpha=0.9)
        label = shock_labels[k] if shock_labels else "shock"
        ax.annotate(
            label,
            (step, ax.get_ylim()[1]),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=8,
            color="#dc2626",
        )
    ax.legend(frameon=False, fontsize=9)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_share_heatmap(history, source, *, good=0, ax=None, title=None):
    """Heatmap of a source node's routing shares over optimization steps.

    Rows are optimization steps, columns the outgoing edges of ``source`` —
    the economy's "attention map" sharpening as it learns where output is
    most valuable.
    """
    plt = _pyplot()
    ax = _axis(ax, figsize=(6.5, 4))
    steps = [state for state in history.states if state.shares]
    if not steps:
        raise ValueError("history contains no share snapshots")
    edges = sorted(edge_id for edge_id in steps[0].shares if edge_id[0] == source)
    if not edges:
        raise ValueError(f"node {source!r} has no outgoing edges with shares")
    matrix = np.array([[float(state.shares[edge][good]) for edge in edges] for state in steps])
    mesh = ax.pcolormesh(np.arange(len(edges) + 1), np.arange(len(steps) + 1), matrix, cmap="magma", vmin=0.0, vmax=1.0, shading="auto")
    plt.colorbar(mesh, ax=ax, label="share")
    ax.set_xticks(np.arange(len(edges)) + 0.5)
    ax.set_xticklabels([f"→ {target}" for _, target in edges], rotation=30, ha="right", fontsize=8)
    ax.grid(False)
    _set_labels(ax, title=title or f"Routing shares from {source!r}", xlabel="destination", ylabel="optimization step")
    return ax


def plot_simplex_trajectories(
    trajectories,
    *,
    corner_labels=("A", "B", "C"),
    values=None,
    resolution=140,
    levels=18,
    ax=None,
    title="Share trajectories on the simplex",
):
    """Plot 3-way share trajectories inside the 2-simplex (a triangle).

    ``trajectories`` is an iterable of ``(n, 3)`` arrays of shares summing to
    one. ``values`` is an optional function ``(s0, s1, s2) -> float`` (e.g.
    welfare) drawn as filled contours inside the triangle.
    """
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.8), constrained_layout=True)
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]])

    def to_xy(shares):
        shares = np.asarray(shares, dtype=float)
        return shares @ corners

    if values is not None:
        s0 = np.linspace(0.0, 1.0, resolution)
        s1 = np.linspace(0.0, 1.0, resolution)
        S0, S1 = np.meshgrid(s0, s1)
        S2 = 1.0 - S0 - S1
        mask = S2 >= -1e-9
        Z = np.full_like(S0, np.nan)
        for i in range(resolution):
            for j in range(resolution):
                if mask[i, j]:
                    Z[i, j] = values(S0[i, j], S1[i, j], max(S2[i, j], 0.0))
        xy = np.stack([S0, S1, np.maximum(S2, 0.0)], axis=-1) @ corners
        contours = ax.contourf(xy[..., 0], xy[..., 1], Z, levels=levels, cmap="viridis")
        plt.colorbar(contours, ax=ax, label="welfare", shrink=0.85)
    triangle = np.vstack([corners, corners[0]])
    ax.plot(triangle[:, 0], triangle[:, 1], color=TEXT_COLOR, linewidth=1.4)
    offsets = [(-10, -12), (10, -12), (0, 10)]
    for corner, label, offset in zip(corners, corner_labels, offsets):
        ax.annotate(label, corner, xytext=offset, textcoords="offset points", fontsize=10, fontweight="bold", ha="center", color=TEXT_COLOR)
    for index, trajectory in enumerate(trajectories or []):
        points = to_xy(trajectory)
        color = LINE_COLORS[index % len(LINE_COLORS)]
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=1.6, alpha=0.9)
        ax.scatter([points[0, 0]], [points[0, 1]], color=color, s=24, zorder=5)
        ax.scatter([points[-1, 0]], [points[-1, 1]], color=color, s=70, zorder=5, marker="*")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    return ax


def compare_to_neural_backprop(
    adjoint_matrix,
    gradient_matrix,
    *,
    row_labels=None,
    col_labels=None,
    titles=("economy adjoints (shadow prices)", "neural-net gradients (autograd)"),
    axes=None,
):
    """Side-by-side heatmaps of planner adjoints and autograd gradients.

    Both arguments are ``(rows, cols)`` arrays aligned so equal entries mean
    the analogy is exact; the figure title reports the max absolute
    difference. Returns the figure.
    """
    plt = _pyplot()
    adjoints = np.asarray(adjoint_matrix, dtype=float)
    gradients = np.asarray(gradient_matrix, dtype=float)
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 0.6 * adjoints.shape[0] + 2.4), constrained_layout=True)
    else:
        fig = axes[0].figure
    limit = max(np.abs(adjoints).max(), np.abs(gradients).max(), 1e-12)
    for ax, matrix, title in zip(axes, (adjoints, gradients), titles):
        mesh = ax.pcolormesh(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, shading="auto")
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=TEXT_COLOR)
        if row_labels is not None:
            ax.set_yticks(np.arange(len(row_labels)) + 0.5)
            ax.set_yticklabels(row_labels, fontsize=8)
        if col_labels is not None:
            ax.set_xticks(np.arange(len(col_labels)) + 0.5)
            ax.set_xticklabels(col_labels, fontsize=8, rotation=30, ha="right")
        ax.invert_yaxis()
        fig.colorbar(mesh, ax=ax, shrink=0.85)
    difference = float(np.max(np.abs(adjoints - gradients)))
    fig.suptitle(f"max |adjoint - gradient| = {difference:.2e}", fontsize=10, color=TEXT_COLOR)
    return fig
