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
# # 11 · Welfare landscapes & optimizer paths
#
# For an economy with **two** scalar share parameters we can draw the entire
# objective — the welfare surface $W(s_1, s_2)$ — and watch optimizers walk on
# it. Three landscapes:
#
# 1. a **concave** economy (two farms, four consumers): every optimizer from
#    every initialization reaches the same peak;
# 2. the same landscape **after a demand shock**: the peak moves, and
#    re-optimization is just a walk downhill-to-uphill on the new surface;
# 3. a **nonconvex cyclic** economy with an ignition threshold: two local
#    optima, and *initialization decides which one you get*.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz
from marketgrad.algorithms.shares import total_welfare

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1 · A concave landscape: two farms, four consumers
#
# `farm1` splits grain between consumers A (α=1) and B (α=3); `farm2` between
# C (α=2) and D (α=1). The two free parameters are $s_1$ = share farm1→A and
# $s_2$ = share farm2→C, with analytic optimum $(1/4,\ 2/3)$.

# %%
def build_two_farms(weights):
    graph = mg.EconomyGraph(mg.Goods(["grain"]))
    for farm in ("farm1", "farm2"):
        graph.add_node(farm, production=mg.FixedResource({"grain": 10.0}))
    for name, (weight, farm) in weights.items():
        graph.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": weight}))
        graph.add_edge(farm, name)
    return graph


base_weights = {"A": (1.0, "farm1"), "B": (3.0, "farm1"), "C": (2.0, "farm2"), "D": (1.0, "farm2")}
graph = build_two_farms(base_weights)
probe = mg.SharesOptimizer(graph)


def shares_from_params(s1, s2):
    return {("farm1", "A"): np.array([s1]), ("farm1", "B"): np.array([1 - s1]),
            ("farm2", "C"): np.array([s2]), ("farm2", "D"): np.array([1 - s2])}


def welfare_surface(builder):
    g = builder
    opt = mg.SharesOptimizer(g)
    return lambda s1, s2: total_welfare(g, opt.forward(shares_from_params(s1, s2)))


def optimizer_path(g, rule, lr, init, steps=120):
    history = mg.SharesOptimizer(g, update_rule=rule, learning_rate=lr).optimize(
        initial_shares=shares_from_params(*init), max_steps=steps)
    return np.array([[float(s.shares[("farm1", "A")][0]), float(s.shares[("farm2", "C")][0])]
                     for s in history.states])


rules = [("mirror_ascent", 0.05, "mirror ascent", "#2563eb"),
         ("softmax_logits", 0.05, "softmax logits", "#059669"),
         ("projected_gradient", 0.01, "projected gradient", "#dc2626")]
inits = [(0.12, 0.90), (0.90, 0.12), (0.55, 0.40)]

paths, labels, colors = [], [], []
for rule, lr, label, color in rules:
    for k, init in enumerate(inits):
        paths.append(optimizer_path(graph, rule, lr, init))
        labels.append(label if k == 0 else None)
        colors.append(color)

ax = viz.plot_welfare_landscape(
    welfare_surface(graph),
    resolution=40,
    paths=paths,
    path_labels=labels,
    path_colors=colors,
    marks=list(inits) + [(0.25, 2 / 3)],
    xlabel="$s_1$ = share farm1→A",
    ylabel="$s_2$ = share farm2→C",
    title="concave landscape: all geometries, all starts, one peak (white dot = analytic optimum)",
)
plt.show()

for path in paths:
    assert np.linalg.norm(path[-1] - np.array([0.25, 2 / 3])) < 0.02
print("✓ every optimizer from every initialization reached (1/4, 2/3)")

# %% [markdown]
# Each geometry traces a different curve — mirror ascent bends smoothly in the
# interior, projected gradient moves in straighter Euclidean segments — but on
# a concave surface all roads lead to the same summit.
#
# ## 2 · After a demand shock: the peak moves
#
# Double consumer A's weight and shift C's down (A: 1→4, C: 2→1). The old
# optimum is now just a *starting point* on a new surface; the impulse
# response of notebook 09, seen from above, is this single trajectory.

# %%
shock_weights = {"A": (4.0, "farm1"), "B": (3.0, "farm1"), "C": (1.0, "farm2"), "D": (1.0, "farm2")}
graph_shock = build_two_farms(shock_weights)
new_optimum = (4 / 7, 1 / 2)
path_after_shock = optimizer_path(graph_shock, "mirror_ascent", 0.05, (0.25, 2 / 3), steps=200)

ax = viz.plot_welfare_landscape(
    welfare_surface(graph_shock),
    resolution=40,
    paths=[path_after_shock],
    path_labels=["mirror ascent from old optimum"],
    path_colors=["#dc2626"],
    marks=[(0.25, 2 / 3), new_optimum],
    xlabel="$s_1$ = share farm1→A",
    ylabel="$s_2$ = share farm2→C",
    title="demand shock: the landscape shifts, the optimizer walks to the new peak",
)
ax.annotate("old optimum", (0.25, 2 / 3), xytext=(8, 8), textcoords="offset points", color="white", fontsize=9)
ax.annotate("new optimum", new_optimum, xytext=(8, -12), textcoords="offset points", color="white", fontsize=9)
plt.show()

assert np.linalg.norm(path_after_shock[-1] - np.array(new_optimum)) < 0.02
print("✓ re-optimization walked from the old peak to the new one")

# %% [markdown]
# ## 3 · A nonconvex landscape: the ignition economy
#
# Now the two parameters control **feedback in a cyclic economy** (the Hill
# loop of [notebook 07](07_nonlinear_cycle_basins.ipynb)). A deposit injects 3
# units of coal into a smelter; the refinery can send a share $s_2$ of its
# coal back to the smelter, and the smelter a share $s_1$ of its steel to the
# refinery; the household consumes the rest of both goods (linear utility):
#
# $$\text{steel} = \mathrm{hill}(s_2\,\text{coal} + 3),\qquad
#   \text{coal} = \mathrm{hill}(s_1\,\text{steel}),\qquad
#   W = (1{-}s_1)\,\text{steel} + (1{-}s_2)\,\text{coal}.$$
#
# Reinvestment only pays if it pushes the loop past its ignition threshold —
# so the surface has **two hills**: a low plateau near zero feedback ("consume
# the deposit's trickle") and a high ridge where the loop runs at capacity.
# The high ridge peaks *right at the lip of the ignition cliff*: keep just
# enough feedback to hold the loop alive, consume everything else. One step
# too far and the loop dies — so the ascent uses backtracking line search,
# which is exactly what protects it from walking off the cliff.

# %%
K_hill, n_hill, a_hill, SEED = 12.0, 4.0, 4.0, 3.0


def hill(c):
    c = max(float(c), 0.0)
    return K_hill * c**n_hill / (a_hill**n_hill + c**n_hill)


def cyclic_welfare(s1, s2):
    step = lambda x: np.array([hill(s2 * x[1] + SEED), hill(s1 * x[0])])
    equilibrium, _, _ = viz.fixed_point_iterate(step, [0.0, 0.0], damping=0.5, steps=300, tol=1e-9)
    return (1 - s1) * equilibrium[0] + (1 - s2) * equilibrium[1]


def ascent_with_backtracking(welfare_fn, init, *, lr=0.05, steps=80, eps=1e-3, min_step=1e-4):
    """Normalized-gradient ascent; a step is only accepted if welfare improves."""
    s = np.asarray(init, dtype=float)
    value = welfare_fn(*s)
    path = [s.copy()]
    for _ in range(steps):
        grad = np.zeros(2)
        for k in range(2):
            up, down = s.copy(), s.copy()
            up[k] += eps
            down[k] -= eps
            grad[k] = (welfare_fn(*up) - welfare_fn(*down)) / (2 * eps)
        norm = np.linalg.norm(grad)
        if norm < 1e-7:
            break
        step = lr
        while step > min_step:
            candidate = np.clip(s + step * grad / norm, 0.01, 0.99)
            candidate_value = welfare_fn(*candidate)
            if candidate_value > value:
                break
            step /= 2
        else:
            break
        s, value = candidate, candidate_value
        path.append(s.copy())
    return np.array(path)


cold_path = ascent_with_backtracking(cyclic_welfare, (0.20, 0.20))
hot_path = ascent_with_backtracking(cyclic_welfare, (0.65, 0.65))

ax = viz.plot_welfare_landscape(
    cyclic_welfare,
    resolution=45,
    paths=[cold_path, hot_path],
    path_labels=["start below ignition (0.20, 0.20)", "start above ignition (0.65, 0.65)"],
    path_colors=["#93c5fd", "#dc2626"],
    marks=[(0.20, 0.20), (0.65, 0.65)],
    xlabel="$s_1$ = steel reinvested in refinery",
    ylabel="$s_2$ = coal fed back to smelter",
    title="nonconvex cyclic economy: two local optima — initialization decides",
)
plt.show()

w_cold, w_hot = cyclic_welfare(*cold_path[-1]), cyclic_welfare(*hot_path[-1])
print(f"cold start settles at s = {cold_path[-1].round(3)}, welfare {w_cold:.3f}  (zero-feedback plateau)")
print(f"hot  start settles at s = {hot_path[-1].round(3)}, welfare {w_hot:.3f}  (lip of the ignition cliff)")
assert w_hot > w_cold + 3.0, "the two initializations should reach different local optima"

# %% [markdown]
# ---
# ### Takeaway
#
# The welfare surface is the economy's loss landscape. Concave economies are
# the "nice deep-learning story": geometry changes the path, not the
# destination, and shocks just relocate the peak. Nonconvex economies break
# that story exactly the way nonconvex losses do — gradient methods are local,
# and being born on the wrong side of an ignition threshold means converging,
# efficiently and confidently, to the worse equilibrium.
#
# **Next:** [12 · bifurcation & hysteresis](12_bifurcation_and_hysteresis.ipynb)
# sweeps a policy parameter across that threshold and shows why *how much*
# intervention matters more than *whether* there is one.
