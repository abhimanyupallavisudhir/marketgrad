# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 12 — Tipping points: two shocks, opposite fates
#
# Notebook 11 shocked a *convex* economy: prices spiked, shares adapted, life
# went on. This notebook shocks a **bistable** economy — the steel⇄coal loop
# with saturating (Hill) technology — where the equilibrium you get depends on
# where you start. Here a temporary shock can have **permanent** consequences:
#
# * a moderate shock stays inside the basin of the ignited equilibrium →
#   full recovery;
# * a slightly larger shock crosses the separatrix → the economy spirals into
#   the dead equilibrium **and never comes back**, even though nothing about
#   the technology changed.
#
# The steel⇄coal loop (validated in notebooks 05–07):
# $\mathrm{hill}(z) = 16\,z^4/(6^4 + z^4)$, damping $\tfrac12$, no stimulus.
# Fixed points at coal input $c^* \in \{0,\ 4.885,\ 15.663\}$
# (dead / tipping point / ignited); ignition fold at stimulus $S \approx 3.5$.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz
from marketgrad.solvers import fixed_point_map

plt.rcParams["figure.dpi"] = 110

A, K, N = 16.0, 6.0, 4.0
C_DEAD, C_TIP, C_IGNITED = 0.0, 4.885, 15.663
DAMPING = 0.5


def hill(z):
    zn = np.maximum(z, 0.0) ** N
    return A * zn / (K**N + zn)


def hill_prime(z):
    z = np.maximum(z, 1e-12)
    return A * N * K**N * z ** (N - 1) / (K**N + z**N) ** 2


def build_loop():
    graph = mg.EconomyGraph(["steel", "coal"])
    mill = mg.UserProduction(
        lambda x: np.array([hill(x[1]), 0.0]),
        jacobian=lambda x: np.array([[0.0, hill_prime(x[1])], [0.0, 0.0]]),
    )
    mine = mg.UserProduction(
        lambda x: np.array([0.0, hill(x[0])]),
        jacobian=lambda x: np.array([[0.0, 0.0], [hill_prime(x[0]), 0.0]]),
    )
    graph.add_node("mill", production=mill)
    graph.add_node("mine", production=mine)
    graph.add_edge("mill", "mine")
    graph.add_edge("mine", "mill")
    return graph


graph = build_loop()
SHARES = {edge.id: np.ones(2) for edge in graph.edges}

# %% [markdown]
# ## The experiment: destroy a fraction of the stocks in transit
#
# We run the *dynamic* economy (each round is a production period, damping ½).
# Once it sits at the ignited equilibrium, a one-round disaster destroys a
# fraction $d$ of all goods in transit — inputs at both nodes are scaled by
# $1-d$ — and the economy is left alone to sort itself out.

# %%
def run_with_destruction(d, *, t_shock=30, horizon=130, stimulus_window=None):
    """Simulate the damped dynamic economy; at t_shock destroy fraction d of stocks.

    stimulus_window=(t_on, t_off, S) optionally injects coal stimulus at the mill.
    Returns (coal_series, trajectory) where trajectory is (t, 2): (coal at mill, steel at mine).
    """
    x = {"mill": np.array([0.0, C_IGNITED]), "mine": np.array([C_IGNITED, 0.0])}
    coal, points = [], []
    for t in range(horizon):
        graph.resources["mill"] = np.zeros(2)
        if stimulus_window is not None:
            t_on, t_off, stimulus = stimulus_window
            if t_on <= t < t_off:
                graph.resources["mill"] = np.array([0.0, stimulus])
        if t == t_shock:
            x = {node: (1.0 - d) * value for node, value in x.items()}
        coal.append(float(x["mill"][1]))
        points.append((float(x["mill"][1]), float(x["mine"][0])))
        f_x, _, _ = fixed_point_map(graph, x, SHARES)
        x = {node: (1 - DAMPING) * x[node] + DAMPING * f_x[node] for node in x}
    graph.resources["mill"] = np.zeros(2)
    return np.array(coal), np.array(points)


T_SHOCK = 30
coal_mild, path_mild = run_with_destruction(0.50, t_shock=T_SHOCK)
coal_severe, path_severe = run_with_destruction(0.75, t_shock=T_SHOCK)

ax = viz.plot_shock_response(
    {
        "d = 0.50 — recovers": coal_mild,
        "d = 0.75 — collapses forever": coal_severe,
    },
    T_SHOCK,
    shock_labels=["stocks destroyed"],
    title="Same economy, same kind of shock, opposite fates",
    ylabel="coal input at the mill",
)
for level, name in ((C_IGNITED, "ignited"), (C_TIP, "tipping point"), (C_DEAD, "dead")):
    ax.axhline(level, color="#9ca3af", linewidth=1, linestyle=":")
    ax.annotate(name, (len(coal_mild) * 0.99, level), fontsize=8, color="#6b7280", ha="right", va="bottom")

# %% [markdown]
# The 50% shock knocks the economy to $c = 7.8$ — bruised but still above the
# tipping point at $4.885$ — and the loop's own feedback rebuilds it. The 75%
# shock lands at $c = 3.9$, *below* the tipping point: output can no longer
# sustain input, and the economy grinds down to zero. **The technology, the
# resources, and the routing are identical in both runs.** Only the state
# differs — and the state remembers.
#
# ## The money shot: both trajectories on the basin map
#
# Plotting the two trajectories in the $(c, s)$ phase plane over the basins of
# attraction shows exactly what happened: the mild shock stays in the ignited
# basin (blue); the severe one is thrown across the separatrix into the dead
# basin (red) and rides the flow to the origin.

# %%
def damped_step(c, s):
    return (1 - DAMPING) * c + DAMPING * hill(s), (1 - DAMPING) * s + DAMPING * hill(c)


ax, basin = viz.plot_basin_of_attraction(
    damped_step,
    (0.0, 20.0),
    (0.0, 20.0),
    attractors=[(C_DEAD, C_DEAD), (C_IGNITED, C_IGNITED)],
    labels=["dead", "ignited"],
    resolution=120,
    steps=60,
    tolerance=1.5,
    xlabel="coal input at mill",
    ylabel="steel input at mine",
    title="Two shocks on the basin map: one stays, one crosses the separatrix",
)
ax.plot(path_mild[:, 0], path_mild[:, 1], color="#2563eb", linewidth=2, label="d = 0.50 (recovers)")
ax.plot(path_severe[:, 0], path_severe[:, 1], color="#dc2626", linewidth=2, label="d = 0.75 (collapses)")
for path, color in ((path_mild, "#2563eb"), (path_severe, "#dc2626")):
    ax.scatter([path[T_SHOCK, 0]], [path[T_SHOCK, 1]], color=color, s=60, zorder=6, marker="v")
    ax.scatter([path[T_SHOCK + 1, 0]], [path[T_SHOCK + 1, 1]], color=color, s=60, zorder=6, marker="^")
ax.scatter([C_TIP], [C_TIP], s=110, marker="X", facecolor="white", edgecolor="#111827", linewidth=1.6, zorder=6)
ax.legend(frameon=False, fontsize=9, loc="upper left")

# %% [markdown]
# ## How sharp is the cliff? A severity sweep
#
# Sweep the destruction fraction $d$ and record where the economy ends up 100
# rounds later. There is no gradual degradation — recovery is all-or-nothing,
# with a razor-thin threshold where the shock lands near the separatrix.

# %%
severities = np.linspace(0.0, 0.9, 37)
final_coal = []
for d in severities:
    coal, _ = run_with_destruction(float(d), t_shock=T_SHOCK, horizon=130)
    final_coal.append(coal[-1])
final_coal = np.array(final_coal)

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
ax.plot(severities, final_coal, "o-", color="#2563eb", linewidth=2, markersize=4)
ax.axhline(C_TIP, color="#9ca3af", linewidth=1, linestyle=":")
threshold = 1.0 - C_TIP / C_IGNITED
ax.axvline(threshold, color="#dc2626", linewidth=1.2, linestyle="--")
ax.annotate(f"predicted threshold d = 1 - {C_TIP:.3f}/{C_IGNITED:.3f} = {threshold:.3f}",
            (threshold, C_IGNITED * 0.55), xytext=(8, 0), textcoords="offset points", fontsize=8, color="#dc2626")
ax.set_xlabel("fraction of stocks destroyed d")
ax.set_ylabel("coal input 100 rounds later")
ax.set_title("Recovery is all-or-nothing", loc="left", fontsize=11, fontweight="bold")
ax.grid(True, color="#e5e7eb", linewidth=0.8)

# %% [markdown]
# The prediction is exact: the shock scales the state radially, so it crosses
# the (symmetric) separatrix precisely when $(1-d)\,c^*_{\text{ignited}}$
# falls below $c^*_{\text{tip}}$.
#
# ## The big push: buying the economy back
#
# Collapse is not thermodynamic death — it's just the wrong basin. A
# **temporary stimulus** larger than the ignition fold ($S \approx 3.5$,
# notebook 07) moves the dead equilibrium itself, carries the state across the
# separatrix, and can then be switched off: the loop keeps burning on its own.
# This is the classic development-economics "big push" argument, here as an
# actual phase-space maneuver.

# %%
coal_rescue, path_rescue = run_with_destruction(
    0.75, t_shock=T_SHOCK, horizon=220, stimulus_window=(120, 160, 4.0)
)
ax = viz.plot_shock_response(
    {"coal input at mill": coal_rescue},
    [T_SHOCK, 120, 160],
    shock_labels=["stocks destroyed", "stimulus S=4 on", "stimulus off"],
    title="Collapse, then re-ignition by temporary stimulus",
    ylabel="coal input at the mill",
)
for level in (C_IGNITED, C_TIP):
    ax.axhline(level, color="#9ca3af", linewidth=1, linestyle=":")
print(f"final coal input: {coal_rescue[-1]:.3f} (ignited fixed point: {C_IGNITED})")

# %% [markdown]
# ## Takeaways
#
# * In a **multi-equilibrium** economy, shocks are not absorbed linearly:
#   the basin boundary — not the shock size per se — decides survival.
# * **Temporary shocks can be permanent**: crossing the separatrix is
#   irreversible without outside help. This is hysteresis in its most
#   consequential form (compare notebook 07's fold diagram).
# * **Policy is basin engineering**: a stimulus above the fold re-ignites the
#   loop and can be withdrawn afterwards. Timing and magnitude, not duration,
#   are what matter.
# * ML mirror: a training run knocked out of a good basin of attraction by a
#   perturbation (bad batch, LR spike) may never recover on its own — and a
#   temporary learning-rate/curriculum intervention is the optimizer's big
#   push.
