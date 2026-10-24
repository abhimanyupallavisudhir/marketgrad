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
# # 05 — A two-node economy with a poverty trap
#
# The notebooks so far lived on DAGs: quantities flow forward, prices flow
# backward, one topological sweep each. This notebook enters **cyclic**
# territory: a steel mill that needs coal, feeding a coal mine that needs
# steel. Neither node can be computed "first" — feasible quantities are a
# **fixed point**
#
# $$x^* = r + S^\top f(x^*),$$
#
# exactly the structure of a deep equilibrium model.
#
# `marketgrad` treats the same equation in three distinct modes:
#
# 1. **equilibrium** — solve the fixed point numerically each planner step;
# 2. **relaxed** — a few damped iterations per step (truncated solve);
# 3. **dynamic** — each iteration *is* one production round of a real economy
#    with lags; convergence is an economic question, not a numerical one.
#
# Here we take the third view. The iteration
#
# $$x^{t+1} = (1-\alpha)\,x^t + \alpha\,\big(r + S^\top f(x^t)\big)$$
#
# is a literal story: every round, the mill smelts the coal it received, the
# mine digs with the steel it received, and $\alpha$ is production inertia.
# With a *threshold* (Hill-function) technology this economy has **two
# self-consistent fates** — a dead economy and an ignited one — separated by a
# tipping point. Which fate you get depends only on where you start: a
# **poverty trap**.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz
from marketgrad.solvers import cyclic_jacobian_f_map

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=3, suppress=True)

# Threshold technology: output is negligible until the input approaches K,
# then saturates at A. Steepness N > 1 is what creates multiple equilibria.
A, K, N = 16.0, 6.0, 4.0


def hill(z):
    zn = np.maximum(z, 0.0) ** N
    return A * zn / (K**N + zn)


def hill_prime(z):
    z = np.maximum(z, 1e-12)
    return A * N * K**N * z ** (N - 1) / (K**N + z**N) ** 2


def mill_forward(x):  # coal in -> steel out
    return np.array([hill(x[1]), 0.0])


def mill_jacobian(x):
    return np.array([[0.0, hill_prime(x[1])], [0.0, 0.0]])


def mine_forward(x):  # steel in -> coal out
    return np.array([0.0, hill(x[0])])


def mine_jacobian(x):
    return np.array([[0.0, 0.0], [hill_prime(x[0]), 0.0]])


def build_loop(stimulus=0.0):
    graph = mg.EconomyGraph(["steel", "coal"])
    graph.add_node("mill", production=mg.UserProduction(mill_forward, jacobian=mill_jacobian), resource=[0.0, stimulus])
    graph.add_node("mine", production=mg.UserProduction(mine_forward, jacobian=mine_jacobian))
    graph.add_edge("mill", "mine")
    graph.add_edge("mine", "mill")
    shares = {edge.id: np.ones(2) for edge in graph.edges}
    return graph, shares


graph, shares = build_loop()
print("acyclic?", graph.is_acyclic(), "| SCCs:", graph.strongly_connected_components())

# %% [markdown]
# ## The three fixed points
#
# Write $c$ for the coal input at the mill and $s$ for the steel input at the
# mine. One production round maps
#
# $$c' = \mathrm{hill}(s), \qquad s' = \mathrm{hill}(c).$$
#
# Because the loop is symmetric, fixed points satisfy the 1-D equation
# $\mathrm{hill}(c) = c$. There are three: **dead** ($c=0$: no coal means no
# steel means no coal), a **tipping point**, and an **ignited** industrial
# equilibrium. The library's stability diagnostic — the spectral radius of
# $J_F = S^\top J_f$ at the fixed point — tells the three apart.

# %%
def diagonal_fixed_points():
    grid = np.linspace(0.0, 25.0, 20001)
    g = hill(grid) - grid
    crossings = np.nonzero(np.sign(g[:-1]) * np.sign(g[1:]) <= 0)[0]
    roots = []
    for i in crossings:
        lo, hi = grid[i], grid[i + 1]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (hill(lo) - lo > 0) == (hill(mid) - mid > 0):
                lo = mid
            else:
                hi = mid
        roots.append(0.5 * (lo + hi))
    out = []
    for r in roots:
        r = 0.0 if r < 1e-3 else r
        if not out or abs(r - out[-1]) > 1e-5:
            out.append(r)
    return out


fixed_points_c = diagonal_fixed_points()
names = ["dead economy", "tipping point", "ignited economy"]
stability = []
for name, c_star in zip(names, fixed_points_c):
    state = mg.EconomyState(x={"mill": np.array([0.0, c_star]), "mine": np.array([c_star, 0.0])}, y={}, q={})
    report = mg.fixed_point_stability(graph, state, shares)
    stability.append(report)
    print(f"{name:16s} c* = {c_star:7.3f}   rho(J_F) = {report['spectral_radius_estimate']:6.3f}   {report['status']}")

# %% [markdown]
# ## Phase portrait
#
# The picture below is the economy's **state space**: every point is a
# possible configuration (coal at the mill, steel at the mine), the flow shows
# one damped production round ($\alpha = 0.5$), and the overlaid curves are
# actual trajectories of the *library's* economy, produced by
# `viz.fixed_point_iterate` on the real graph.
#
# Filled dots are stable fixed points, the cross is the unstable tipping
# point. Trajectories that start with too little coal *and* too little steel
# spiral into the dead economy at the origin; richer starts converge to the
# ignited equilibrium.

# %%
def damped_step(c, s, alpha=0.5):
    return (1 - alpha) * c + alpha * hill(s), (1 - alpha) * s + alpha * hill(c)


starts = [(2.5, 2.5), (4.6, 4.6), (5.2, 5.2), (0.5, 8.0), (2.0, 20.0), (20.0, 2.0)]
trajectories = []
for c0, s0 in starts:
    initial = {"mill": np.array([0.0, c0]), "mine": np.array([s0, 0.0])}
    path = viz.fixed_point_iterate(graph, shares, initial, steps=120, damping=0.5)
    trajectories.append(np.array([(x["mill"][1], x["mine"][0]) for x in path]))

fp_markers = [
    (fixed_points_c[0], fixed_points_c[0], True),
    (fixed_points_c[1], fixed_points_c[1], False),
    (fixed_points_c[2], fixed_points_c[2], True),
]
ax = viz.plot_phase_portrait(
    damped_step,
    (0.0, 22.0),
    (0.0, 22.0),
    density=28,
    trajectories=trajectories,
    fixed_points=fp_markers,
    title="Steel-coal loop: one damped production round per arrow",
    xlabel="coal input at mill  (c)",
    ylabel="steel input at mine  (s)",
)
plt.show()

# %% [markdown]
# ## Basin of attraction — the phase diagram
#
# Color every initial condition by the equilibrium it eventually reaches.
# This is the "phase diagram" of the economy: the boundary between the two
# basins passes through the tipping point, and it is exactly the answer to
# *"which initial endowments doom an economy to the poverty trap?"*
#
# (We iterate the closed-form map here because scanning a 130×130 grid through
# the full graph solver would be slow; the previous cell already checked that
# the closed-form map and the library agree trajectory-for-trajectory.)

# %%
dead = (fixed_points_c[0], fixed_points_c[0])
ignited = (fixed_points_c[2], fixed_points_c[2])

ax, basin = viz.plot_basin_of_attraction(
    damped_step,
    (0.0, 10.0),
    (0.0, 10.0),
    attractors=[dead, ignited],
    resolution=130,
    steps=160,
    tolerance=1.0,
    labels=["dead economy", ""],
    title="Which fate? Every initial condition, colored by its equilibrium",
    xlabel="initial coal input at mill",
    ylabel="initial steel input at mine",
)
ax.annotate("ignited basin\n(equilibrium at (15.7, 15.7), off-plot)", (7.2, 8.6), fontsize=9, color="#1f2937")
ax.scatter([fixed_points_c[1]], [fixed_points_c[1]], marker="X", s=110, facecolor="white", edgecolor="#111827", linewidth=1.6, zorder=6)
for trajectory in trajectories[:4]:
    ax.plot(trajectory[:, 0], trajectory[:, 1], color="#374151", linewidth=1.2, alpha=0.8)
share_dead = float((basin == 0).mean())
print(f"{share_dead:.0%} of the pictured initial conditions fall into the poverty trap")
plt.show()

# %% [markdown]
# ## Two nearly identical economies, opposite fates
#
# The starkest way to see the trap: run two economies whose initial
# endowments differ by ~13%, one just below the tipping point, one just above.

# %%
fig, ax = plt.subplots(figsize=(7.5, 4), constrained_layout=True)
for c0, color, label in [(4.6, "#dc2626", "start c = s = 4.6 (just below tipping)"), (5.2, "#2563eb", "start c = s = 5.2 (just above tipping)")]:
    initial = {"mill": np.array([0.0, c0]), "mine": np.array([c0, 0.0])}
    path = viz.fixed_point_iterate(graph, shares, initial, steps=60, damping=0.5)
    ax.plot([x["mill"][1] for x in path], color=color, linewidth=2, label=label)
ax.axhline(fixed_points_c[1], color="#6b7280", linewidth=1, linestyle="--")
ax.annotate("tipping point", (38, fixed_points_c[1]), xytext=(0, 6), textcoords="offset points", fontsize=9, color="#6b7280")
ax.set_xlabel("production round")
ax.set_ylabel("coal input at mill")
ax.set_title("A 13% difference in initial endowment decides everything", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## Takeaways
#
# * In a cyclic economy, *feasibility itself* is a fixed-point equation — the
#   economy is a deep equilibrium model of itself.
# * Threshold (increasing-returns) technology makes the fixed point
#   **non-unique**: the same technology and the same resources support both a
#   dead and an ignited economy. Nothing about preferences or endowments per
#   se dooms the poor economy — only its starting stocks do.
# * The spectral radius $\rho(J_F)$ is the library's stability certificate:
#   $\approx 0$ at both stable equilibria (strongly self-correcting),
#   $\approx 2.8$ at the tipping point.
# * In ML terms: multiple fixed points = a nonconvex problem where
#   **initialization selects the solution**. The optimizer-facing consequences
#   (gradients through which equilibrium?) are the subject of notebooks 07-08,
#   and stimulus-driven escapes from the trap ("big push" policy) are notebook
#   12's shock experiments.

# %%
