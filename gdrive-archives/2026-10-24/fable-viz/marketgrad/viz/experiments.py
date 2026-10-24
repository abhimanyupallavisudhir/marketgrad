"""Dynamical-systems style visualization primitives for market experiments.

These helpers cover the exploration plots that recur across the visual
notebooks: phase portraits and basins of attraction for cyclic economies,
bifurcation diagrams, welfare landscapes with optimizer trajectories, shock
impulse responses, and the side-by-side neural-network backprop analogy.

The dynamical helpers work on a plain ``step_map`` callable ``x -> F(x)`` over
2-vectors, so they apply equally to raw fixed-point maps and to maps built
from marketgrad solvers.
"""

from __future__ import annotations

import numpy as np


TEXT_COLOR = "#1f2937"
GRID_COLOR = "#e5e7eb"
LINE_COLORS = ("#2563eb", "#dc2626", "#059669", "#7c3aed", "#ea580c", "#0891b2", "#be123c", "#4b5563")


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install marketgrad[viz] to use plotting helpers") from exc
    return plt


def _axis(ax=None, *, figsize=(7, 5)):
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#4b5563")
    return ax


def _set_labels(ax, *, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT_COLOR)
    if xlabel:
        ax.set_xlabel(xlabel, color="#374151")
    if ylabel:
        ax.set_ylabel(ylabel, color="#374151")


def fixed_point_iterate(step_map, x0, *, steps=400, tol=1e-11, damping=1.0):
    """Iterate ``x <- (1-damping) x + damping F(x)`` until convergence.

    Returns ``(x, converged, iterations)``.
    """
    x = np.asarray(x0, dtype=float).copy()
    for iteration in range(1, steps + 1):
        nx = (1.0 - damping) * x + damping * np.asarray(step_map(x), dtype=float)
        if np.linalg.norm(nx - x) < tol:
            return nx, True, iteration
        x = nx
    return x, False, steps


def map_trajectory(step_map, x0, *, steps=60, damping=1.0):
    """Return the ``(steps+1, n)`` trajectory of the (damped) iteration."""
    x = np.asarray(x0, dtype=float).copy()
    path = [x.copy()]
    for _ in range(steps):
        x = (1.0 - damping) * x + damping * np.asarray(step_map(x), dtype=float)
        path.append(x.copy())
    return np.array(path)


def plot_phase_portrait(
    step_map,
    *,
    xlim,
    ylim,
    quiver_grid=16,
    trajectories=(),
    damping=1.0,
    trajectory_steps=60,
    fixed_points=(),
    xlabel="x",
    ylabel="y",
    title="Phase portrait: update field F(x) - x",
    ax=None,
):
    """Quiver plot of the update field ``F(x) - x`` with overlaid trajectories.

    ``trajectories`` is an iterable of initial 2-vectors; each is iterated with
    ``damping`` and drawn on top of the field. ``fixed_points`` are marked with
    crosses.
    """
    ax = _axis(ax)
    gx = np.linspace(xlim[0] or 1e-2, xlim[1], quiver_grid)
    gy = np.linspace(ylim[0] or 1e-2, ylim[1], quiver_grid)
    QX, QY = np.meshgrid(gx, gy)
    U = np.zeros_like(QX)
    V = np.zeros_like(QY)
    for i in range(QX.shape[0]):
        for j in range(QX.shape[1]):
            point = np.array([QX[i, j], QY[i, j]])
            delta = np.asarray(step_map(point), dtype=float) - point
            U[i, j], V[i, j] = delta[0], delta[1]
    ax.quiver(QX, QY, U, V, color="#94a3b8", alpha=0.9, zorder=1)
    for index, x0 in enumerate(trajectories):
        path = map_trajectory(step_map, x0, steps=trajectory_steps, damping=damping)
        color = LINE_COLORS[index % len(LINE_COLORS)]
        ax.plot(path[:, 0], path[:, 1], ".-", lw=1.2, ms=3, color=color, zorder=3)
        ax.plot(path[0, 0], path[0, 1], "o", ms=6, color=color, mec="white", zorder=4)
    for index, point in enumerate(fixed_points):
        ax.plot(point[0], point[1], "kx", ms=11, mew=2.5, zorder=5, label="fixed point" if index == 0 else None)
    if len(fixed_points):
        ax.legend(loc="upper right", fontsize=9, frameon=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_basin_of_attraction(
    step_map,
    *,
    xlim,
    ylim,
    resolution=60,
    steps=400,
    tol=1e-10,
    damping=1.0,
    observable=None,
    classify=None,
    class_labels=None,
    class_colors=None,
    cmap="coolwarm",
    colorbar_label="final value",
    xlabel="initial x",
    ylabel="initial y",
    title="Basin of attraction",
    ax=None,
):
    """Color each initial condition by the equilibrium the iteration reaches.

    By default cells are colored by ``observable(x*)`` (first coordinate when
    ``observable`` is ``None``). Passing ``classify`` (equilibrium -> integer
    label) switches to a discrete rendering with one color per label; supply
    ``class_labels`` for the legend.
    """
    ax = _axis(ax)
    observable = observable or (lambda x: float(x[0]))
    span_x = np.linspace(xlim[0], xlim[1], resolution)
    span_y = np.linspace(ylim[0], ylim[1], resolution)
    SX, SY = np.meshgrid(span_x, span_y)
    values = np.zeros_like(SX)
    for i in range(SX.shape[0]):
        for j in range(SX.shape[1]):
            equilibrium, _, _ = fixed_point_iterate(
                step_map, [SX[i, j], SY[i, j]], steps=steps, tol=tol, damping=damping
            )
            values[i, j] = classify(equilibrium) if classify is not None else observable(equilibrium)
    if classify is not None:
        from matplotlib import colors as mcolors
        from matplotlib import patches as mpatches

        labels = sorted({int(v) for v in values.ravel()})
        palette = list(class_colors) if class_colors is not None else [
            LINE_COLORS[k % len(LINE_COLORS)] for k in range(len(labels))
        ]
        cmap_obj = mcolors.ListedColormap(palette[: len(labels)])
        bounds = [label - 0.5 for label in labels] + [labels[-1] + 0.5]
        norm = mcolors.BoundaryNorm(bounds, cmap_obj.N)
        ax.pcolormesh(SX, SY, values, cmap=cmap_obj, norm=norm, shading="auto")
        names = class_labels or [str(label) for label in labels]
        handles = [
            mpatches.Patch(color=palette[k], label=names[label] if label < len(names) else str(label))
            for k, label in enumerate(labels)
        ]
        ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.9)
    else:
        mesh = ax.pcolormesh(SX, SY, values, cmap=cmap, shading="auto")
        ax.figure.colorbar(mesh, ax=ax, fraction=0.046, label=colorbar_label)
    ax.grid(False)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_phase_diagram(
    step_map,
    *,
    xlim,
    ylim,
    trajectories=(),
    fixed_points=(),
    damping=1.0,
    quiver_grid=16,
    resolution=60,
    steps=400,
    tol=1e-10,
    observable=None,
    classify=None,
    class_labels=None,
    class_colors=None,
    colorbar_label="final value",
    xlabel="x",
    ylabel="y",
    suptitle=None,
):
    """Phase portrait and basin-of-attraction diagram side by side.

    This is the headline "phase diagram" primitive: the left panel shows the
    update field with trajectories, the right panel colors initial conditions
    by the equilibrium they reach.
    """
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    plot_phase_portrait(
        step_map,
        xlim=xlim,
        ylim=ylim,
        quiver_grid=quiver_grid,
        trajectories=trajectories,
        damping=damping,
        fixed_points=fixed_points,
        xlabel=xlabel,
        ylabel=ylabel,
        ax=axes[0],
    )
    plot_basin_of_attraction(
        step_map,
        xlim=xlim,
        ylim=ylim,
        resolution=resolution,
        steps=steps,
        tol=tol,
        damping=damping,
        observable=observable,
        classify=classify,
        class_labels=class_labels,
        class_colors=class_colors,
        colorbar_label=colorbar_label,
        xlabel=f"initial {xlabel}",
        ylabel=f"initial {ylabel}",
        title="Equilibrium reached vs initial condition",
        ax=axes[1],
    )
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, fontweight="bold", color=TEXT_COLOR)
    return fig


def plot_bifurcation_diagram(
    equilibrium_fn,
    params,
    inits,
    *,
    observable=None,
    labels=None,
    colors=None,
    xlabel="parameter",
    ylabel="equilibrium",
    title="Bifurcation diagram",
    ax=None,
):
    """Sweep a parameter and plot the equilibria reached from several starts.

    ``equilibrium_fn(param, x0)`` must return the equilibrium state reached
    from initial condition ``x0`` at parameter value ``param``. One dotted
    branch is drawn per initial condition; branches that separate reveal
    bistability.
    """
    ax = _axis(ax)
    observable = observable or (lambda x: float(np.asarray(x).ravel()[0]))
    params = list(params)
    for index, x0 in enumerate(inits):
        color = (colors or LINE_COLORS)[index % len(colors or LINE_COLORS)]
        label = labels[index] if labels else f"start {index}"
        values = [observable(equilibrium_fn(param, x0)) for param in params]
        ax.plot(params, values, "o", ms=3, color=color, label=label)
    ax.legend(fontsize=9, frameon=False)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_welfare_landscape(
    welfare_fn,
    *,
    xlim=(0.02, 0.98),
    ylim=(0.02, 0.98),
    resolution=40,
    paths=(),
    path_labels=None,
    path_colors=None,
    marks=(),
    levels=25,
    cmap="viridis",
    xlabel="$s_1$",
    ylabel="$s_2$",
    title="Welfare landscape",
    colorbar=True,
    ax=None,
):
    """Contour plot of ``W(s1, s2)`` with optional optimizer trajectories.

    ``paths`` is an iterable of ``(n, 2)`` arrays in the same coordinates;
    ``marks`` are points (e.g. initializations or optima) drawn as white dots.
    """
    ax = _axis(ax, figsize=(8, 6.5))
    grid_x = np.linspace(xlim[0], xlim[1], resolution)
    grid_y = np.linspace(ylim[0], ylim[1], resolution)
    G1, G2 = np.meshgrid(grid_x, grid_y)
    surface = np.zeros_like(G1)
    for i in range(G1.shape[0]):
        for j in range(G1.shape[1]):
            surface[i, j] = float(welfare_fn(G1[i, j], G2[i, j]))
    contours = ax.contourf(G1, G2, surface, levels=levels, cmap=cmap)
    if colorbar:
        ax.figure.colorbar(contours, ax=ax, fraction=0.046, label="welfare")
    for index, path in enumerate(paths):
        path = np.asarray(path, dtype=float)
        color = (path_colors or LINE_COLORS)[index % len(path_colors or LINE_COLORS)]
        label = path_labels[index] if path_labels else None
        ax.plot(path[:, 0], path[:, 1], ".-", lw=1.4, ms=3.5, color=color, label=label)
    for mark in marks:
        ax.plot(mark[0], mark[1], "o", color="white", ms=8, mec="black", zorder=5)
    if path_labels:
        ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(False)
    _set_labels(ax, title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def plot_shock_response(
    baseline,
    recovery,
    *,
    instant=None,
    shock_label="shock",
    baseline_steps=15,
    ylabel="welfare",
    title="Shock and recovery",
    ax=None,
):
    """Timeline of a shock: pre-shock level, instantaneous drop, reoptimization.

    ``baseline`` is a scalar (drawn flat for ``baseline_steps``) or a sequence;
    ``instant`` is the value immediately after the shock at the *old*
    allocation (instantaneous revaluation); ``recovery`` is the welfare series
    while the optimizer adapts to the new equilibrium.
    """
    ax = _axis(ax)
    base = [float(v) for v in (baseline if np.iterable(baseline) else [baseline] * baseline_steps)]
    rec = [float(v) for v in recovery]
    t_shock = len(base)
    ax.plot(range(t_shock), base, color="#111827", lw=2.2, label="before shock")
    ax.plot(range(t_shock, t_shock + len(rec)), rec, color="#2563eb", lw=2.2, label="reoptimization")
    if instant is not None:
        ax.plot([t_shock - 1, t_shock], [base[-1], float(instant)], ls=":", color="#dc2626", lw=1.5)
        ax.scatter([t_shock], [float(instant)], s=42, color="#dc2626", zorder=4, label="instant revaluation")
        if rec:
            ax.plot([t_shock, t_shock], [float(instant), rec[0]], ls=":", color="#2563eb", lw=1.2)
    ax.axvline(t_shock - 0.5, color="#dc2626", ls="--", lw=1.2)
    top = max(base + rec + ([float(instant)] if instant is not None else []))
    ax.text(t_shock, top, f" {shock_label}", color="#dc2626", fontsize=9, va="top")
    ax.legend(fontsize=9, frameon=False)
    _set_labels(ax, title=title, xlabel="time", ylabel=ylabel)
    return ax


def compare_to_neural_backprop(nn, econ, *, figsize=(13, 6.5)):
    """Side-by-side chains: forward activations/quantities, backward grads/prices.

    ``nn`` and ``econ`` are mappings with keys ``title``, ``names`` (chain node
    labels), ``forward`` (per-node forward values) and ``backward`` (per-node
    backward values; use ``None`` to skip a node). Forward values are annotated
    above the chain in blue, backward values below in red, with arrows showing
    the direction each pass travels.
    """
    plt = _pyplot()
    fig, axes = plt.subplots(2, 1, figsize=figsize, constrained_layout=True)
    for ax, spec, accent in zip(axes, (nn, econ), ("#1d4ed8", "#047857")):
        names = list(spec["names"])
        forward = list(spec.get("forward", []))
        backward = list(spec.get("backward", []))
        xs = np.arange(len(names))
        ax.scatter(xs, np.zeros_like(xs, dtype=float), s=1700, color=accent, alpha=0.16, zorder=2)
        for xi, name in zip(xs, names):
            ax.text(xi, 0, name, ha="center", va="center", fontsize=11, color=TEXT_COLOR, zorder=3)
        for xi in xs[:-1]:
            ax.annotate(
                "",
                xy=(xi + 0.80, 0.16),
                xytext=(xi + 0.20, 0.16),
                arrowprops={"arrowstyle": "-|>", "color": "#2563eb", "lw": 2},
            )
            ax.annotate(
                "",
                xy=(xi + 0.20, -0.16),
                xytext=(xi + 0.80, -0.16),
                arrowprops={"arrowstyle": "-|>", "color": "#dc2626", "lw": 2},
            )
        for xi, value in zip(xs, forward):
            if value is not None:
                ax.text(xi, 0.34, f"{float(value):g}", ha="center", fontsize=10, color="#2563eb")
        for xi, value in zip(xs, backward):
            if value is not None:
                ax.text(xi, -0.38, f"{float(value):g}", ha="center", fontsize=10, color="#dc2626")
        ax.text(xs[-1] + 0.4, 0.16, "forward", color="#2563eb", fontsize=9, va="center")
        ax.text(xs[-1] + 0.4, -0.16, "backward", color="#dc2626", fontsize=9, va="center")
        ax.set_title(spec.get("title", ""), loc="left", fontweight="bold", color=TEXT_COLOR)
        ax.set_xlim(-0.6, len(names) - 0.1 + 0.8)
        ax.set_ylim(-0.62, 0.62)
        ax.set_axis_off()
    return fig
