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
# # 07 — Jump-starting an economy: fold bifurcation and hysteresis
#
# Notebook 05 showed the steel⇄coal economy has two stable fates. This
# notebook adds a **policy lever**: a coal stimulus $S$ injected into the mill
# every round (`resource=[0, S]` — think subsidized fuel imports). The
# dynamics become
#
# $$c' = S + \mathrm{hill}(\mathrm{hill}(c)),$$
#
# and the question becomes: *how much stimulus does it take to escape the
# poverty trap — and what happens when you withdraw it?*
#
# The answers are a **fold bifurcation** (the trap does not shrink gracefully;
# it vanishes all at once at a critical $S^*$) and **hysteresis** (the economy
# ignited by a temporary stimulus stays ignited after the stimulus is gone).
# This is the "big push" argument of development economics, drawn as a phase
# diagram.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=3, suppress=True)

A, K, N = 16.0, 6.0, 4.0


def hill(z):
    zn = np.maximum(z, 0.0) ** N
    return A * zn / (K**N + zn)


def hill_prime(z):
    z = np.maximum(z, 1e-12)
    return A * N * K**N * z ** (N - 1) / (K**N + z**N) ** 2


def reduced_map(c, S):
    return S + hill(hill(c))


def mill_forward(x):
    return np.array([hill(x[1]), 0.0])


def mill_jacobian(x):
    return np.array([[0.0, hill_prime(x[1])], [0.0, 0.0]])


def mine_forward(x):
    return np.array([0.0, hill(x[0])])


def mine_jacobian(x):
    return np.array([[0.0, 0.0], [hill_prime(x[0]), 0.0]])


def build_loop(stimulus=0.0):
    graph = mg.EconomyGraph(["steel", "coal"])
    graph.add_node(
        "mill",
        production=mg.UserProduction(mill_forward, jacobian=mill_jacobian),
        utility=mg.LogUtility(input_weights={"coal": 1.0}, epsilon=0.01),
        resource=[0.0, stimulus],
    )
    graph.add_node(
        "mine",
        production=mg.UserProduction(mine_forward, jacobian=mine_jacobian),
        utility=mg.LogUtility(input_weights={"steel": 1.0}, epsilon=0.01),
    )
    graph.add_edge("mill", "mine")
    graph.add_edge("mine", "mill")
    shares = {edge.id: np.ones(2) for edge in graph.edges}
    return graph, shares


# %% [markdown]
# ## The bifurcation diagram
#
# For each stimulus level we root-find *all* fixed points of the reduced map
# and classify each by the slope $|g'(c^*)|$: filled dots are stable
# equilibria, open dots unstable. Reading left to right: at low $S$ three
# equilibria coexist (trap, tipping point, industrial); as $S$ grows the trap
# and the tipping point drift toward each other, collide, and **annihilate**
# at the fold $S^*$. Beyond it, ignition is the only possible fate.

# %%
def fixed_points_of(S, c_max=30.0, resolution=6001):
    grid = np.linspace(0.0, c_max, resolution)
    g = reduced_map(grid, S) - grid
    crossings = np.nonzero(np.sign(g[:-1]) * np.sign(g[1:]) <= 0)[0]
    roots = []
    for i in crossings:
        lo, hi = grid[i], grid[i + 1]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if (reduced_map(lo, S) - lo > 0) == (reduced_map(mid, S) - mid > 0):
                lo = mid
            else:
                hi = mid
        root = 0.5 * (lo + hi)
        if not roots or abs(root - roots[-1]) > 1e-4:
            roots.append(root)
    return roots


def slope_at(c, S, h=1e-5):
    return (reduced_map(c + h, S) - reduced_map(c - h, S)) / (2 * h)


branches = []
stimulus_grid = np.linspace(0.0, 6.0, 301)
for S in stimulus_grid:
    for root in fixed_points_of(S):
        branches.append((S, root, abs(slope_at(root, S)) < 1.0))

fold_S = max(S for S in stimulus_grid if len(fixed_points_of(S)) == 3)
roots_at_fold = fixed_points_of(fold_S)
high_at_fold = max(fixed_points_of(min(fold_S + 0.05, 6.0)))
print(f"fold at S* ≈ {fold_S:.2f}; equilibria just below the fold: {[round(r, 2) for r in roots_at_fold]}")

ax = viz.plot_bifurcation_diagram(
    branches,
    arrows=[((fold_S, roots_at_fold[0]), (fold_S, high_at_fold - 0.6))],
    title="Fold bifurcation: the poverty trap vanishes all at once",
    xlabel="coal stimulus S",
    ylabel="equilibrium coal input c*",
)
ax.annotate(
    f"ignition!\n(fold at S* ≈ {fold_S:.2f})",
    (fold_S, 8.0),
    xytext=(12, 0),
    textcoords="offset points",
    fontsize=9,
    color="#1f2937",
)
plt.show()

# %% [markdown]
# ## Hysteresis, in the real economy
#
# The diagram above is analytic. Now the same experiment with the actual
# marketgrad economy: **sweep the stimulus up** from 0 to 5 and back down,
# at each step mutating `graph.resources["mill"]` and re-solving the
# equilibrium with the library's fixed-point solver, **warm-started from the
# previous equilibrium** — exactly how a real economy carries its state from
# one policy regime to the next.
#
# Up-sweep and down-sweep disagree: the ramp-up jumps to the industrial
# branch at $S^*$, the ramp-down keeps the economy ignited *all the way back
# to zero stimulus*. The stimulus needs to be paid only once.

# %%
graph, shares = build_loop(0.0)
solver = mg.ForwardFixedPointSolver(method="damped_picard", damping=0.5, max_iterations=4000, tolerance=1e-10)

sweep_up = np.linspace(0.0, 5.0, 51)
sweep_down = sweep_up[::-1]
state = None
up_c, up_states, down_c, down_states = [], [], [], []
for S in sweep_up:
    graph.resources["mill"] = np.array([0.0, S])
    state = solver.solve(graph, shares, initial_state=state)
    up_c.append(state.x["mill"][1])
    up_states.append(state)
for S in sweep_down:
    graph.resources["mill"] = np.array([0.0, S])
    state = solver.solve(graph, shares, initial_state=state)
    down_c.append(state.x["mill"][1])
    down_states.append(state)

fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
stable_pts = np.array([(p, v) for p, v, s in branches if s])
ax.scatter(stable_pts[:, 0], stable_pts[:, 1], s=6, color="#d1d5db", label="stable equilibria (analytic)")
ax.plot(sweep_up, up_c, color="#2563eb", linewidth=2.2, label="stimulus ramped up 0 → 5")
ax.plot(sweep_down, down_c, color="#dc2626", linewidth=2.2, label="stimulus ramped down 5 → 0")
ax.annotate("", xy=(fold_S + 0.25, 12.5), xytext=(fold_S - 0.35, 4.2), arrowprops={"arrowstyle": "-|>", "color": "#2563eb", "linewidth": 1.6})
ax.annotate("", xy=(1.4, 15.9), xytext=(2.6, 16.25), arrowprops={"arrowstyle": "-|>", "color": "#dc2626", "linewidth": 1.6})
ax.annotate("ignition", (fold_S + 0.3, 12.6), fontsize=9, color="#2563eb")
ax.annotate("stays ignited", (1.0, 14.4), fontsize=9, color="#dc2626")
ax.set_xlabel("coal stimulus S")
ax.set_ylabel("equilibrium coal input c*")
ax.set_title("Hysteresis: the up and down sweeps are different economies", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9, loc="center right")
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## What was the stimulus worth?
#
# Both nodes value their inputs logarithmically, so welfare
# $W = \log(c + 0.01) + \log(s + 0.01)$ measures how well-fed the loop is.
# Along the up-sweep the economy sits in the trap: welfare is catastrophic and
# *flat* — marginal stimulus below the fold is almost pure waste, because it
# feeds a mill whose output evaporates in the dead loop. At the fold, welfare
# jumps discontinuously. On the way down, the economy keeps the high branch:
# **a temporary big push buys a permanent welfare gain.**

# %%
up_welfare = [mg.total_welfare(graph, s) for s in up_states]
down_welfare = [mg.total_welfare(graph, s) for s in down_states]

fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
ax.plot(sweep_up, up_welfare, color="#2563eb", linewidth=2.2, label="ramp up (starts in the trap)")
ax.plot(sweep_down, down_welfare, color="#dc2626", linewidth=2.2, label="ramp down (starts ignited)")
ax.axvline(fold_S, color="#6b7280", linewidth=1, linestyle="--")
ax.annotate(f"fold S* ≈ {fold_S:.2f}", (fold_S, 0.6 * max(up_welfare)), xytext=(6, 0), textcoords="offset points", fontsize=9, color="#6b7280")
ax.set_xlabel("coal stimulus S")
ax.set_ylabel("welfare  log(c+0.01) + log(s+0.01)")
ax.set_title("A temporary big push buys a permanent welfare gain", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9, loc="center right")
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

gain = down_welfare[-1] - up_welfare[0]
print(f"welfare at S=0 before the push: {up_welfare[0]:.2f}   after the push: {down_welfare[-1]:.2f}   permanent gain: {gain:.2f}")

# %% [markdown]
# ## Takeaways
#
# * **Folds, not fades**: with threshold technology the poverty trap doesn't
#   shrink smoothly as stimulus rises — it annihilates with the tipping point
#   at a critical $S^*$. Just below $S^*$, stimulus looks useless; just above,
#   transformative. Cost-benefit analysis that extrapolates locally gets this
#   catastrophically wrong.
# * **Hysteresis = policy irreversibility in the good direction**: withdrawal
#   of the stimulus does not undo ignition, because the ignited equilibrium is
#   self-sustaining ($\rho(J_F) \approx 0.08 \ll 1$ there).
# * In ML terms, $S$ is a continuation/homotopy parameter: sweeping it moves
#   the fixed point smoothly until the branch it lives on ceases to exist, and
#   the solver's warm start is what selects *which* branch you track — the
#   same equilibrium-selection sensitivity that notebook 08 shows infecting
#   the planner's own gradient ascent.

# %%
