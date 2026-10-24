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
# # 02 · Watching an allocation being learned
#
# With three consumers, the farm's routing shares live on a **2-simplex** — a
# triangle we can draw. Welfare is a function on that triangle, and the
# optimizer traces a visible path across it. This is the picture that makes
# "markets do gradient ascent" literal: an optimization trajectory on a loss
# surface, except the loss surface is welfare and the parameters are *who gets
# what*.
#
# Part 2 reads the same dynamics as **attention**: mirror ascent on a simplex
# is the exponentiated-gradient / softmax-style update
# $s^{new} \propto s\,e^{\eta\cdot\text{value}}$, so the share vector behaves
# like an attention distribution sharpening over training.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## Part 1 — trajectories on the welfare landscape
#
# Farm (12 grain) → Alice, Bob, Carol with log-utility weights $1, 2, 3$.
# Welfare as a function of the share vector $s$ is
# $W(s) = \sum_i w_i \log(12\, s_i)$, maximized at shares proportional to
# weights: $s^\* = (\tfrac16, \tfrac26, \tfrac36)$.
#
# We start eight optimizers at random points of the simplex and record the
# share path each one takes.

# %%
NAMES = ["alice", "bob", "carol"]
WEIGHTS = (1.0, 2.0, 3.0)
TOTAL = 12.0


def build_three_way():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource({"grain": TOTAL}))
    for name, weight in zip(NAMES, WEIGHTS):
        graph.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": weight}))
        graph.add_edge("farm", name)
    return graph


rng = np.random.default_rng(7)
trajectories = []
for _ in range(8):
    start = rng.dirichlet(np.ones(3) * 3.0)
    init = {("farm", name): np.array([start[i]]) for i, name in enumerate(NAMES)}
    h = mg.SharesOptimizer(build_three_way(), update_rule="mirror_ascent",
                           learning_rate=0.08, max_steps=200, tolerance=1e-12).optimize(initial_shares=init)
    trajectories.append(np.array([[state.shares[("farm", name)][0] for name in NAMES] for state in h.states]))

s_star = np.array(WEIGHTS) / sum(WEIGHTS)
print("analytic optimum:", s_star)
print("every run's final shares:", np.round(np.vstack([t[-1] for t in trajectories]), 4)[0], "(all identical)")


# %% [markdown]
# Every dot below is an initial allocation; every star is where the optimizer
# stopped. All eight paths flow uphill on the welfare contours and meet at the
# analytic optimum (white marker) — allocations are *learned*, and the
# landscape view shows there is nothing else they could have done: the
# landscape is concave with a single peak.

# %%
def welfare(sa, sb, sc, eps=1e-9):
    return (WEIGHTS[0] * np.log(TOTAL * sa + eps)
            + WEIGHTS[1] * np.log(TOTAL * sb + eps)
            + WEIGHTS[2] * np.log(TOTAL * sc + eps))


ax = viz.plot_simplex_trajectories(
    trajectories,
    corner_labels=[f"{n} (w={w:g})" for n, w in zip(NAMES, WEIGHTS)],
    values=welfare,
    title="Eight optimizers on the welfare landscape",
)
corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]])
optimum_xy = s_star @ corners
ax.scatter(*optimum_xy, s=160, marker="o", facecolor="white", edgecolor="#111827", linewidth=1.8, zorder=6)
plt.show()

# %% [markdown]
# ## Part 2 — allocation as attention
#
# Scale up to eight consumers with a spread of utility weights. The farm's
# share vector is now an 8-way distribution — an attention map over consumers.
# Mirror ascent *is* the multiplicative-weights update, so we can watch the
# distribution sharpen from uniform toward the weight profile, while its
# entropy falls.

# %%
weights8 = np.linspace(0.5, 4.0, 8)
names8 = [f"c{i}" for i in range(8)]

graph8 = mg.EconomyGraph(["grain"])
graph8.add_node("farm", production=mg.FixedResource({"grain": TOTAL}))
for name, weight in zip(names8, weights8):
    graph8.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": float(weight)}))
    graph8.add_edge("farm", name)

history8 = mg.SharesOptimizer(graph8, update_rule="mirror_ascent",
                              learning_rate=0.1, max_steps=150, tolerance=1e-12).optimize()
print(f"steps: {len(history8.states)}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
viz.plot_share_heatmap(history8, "farm", good=0, ax=axes[0], title="The farm's attention over consumers")
viz.plot_share_entropy(history8, ax=axes[1])
plt.show()

# %% [markdown]
# The final row of the heatmap should be the weight profile itself — for log
# utilities the optimum is exactly "attend to each consumer in proportion to
# how much they care":

# %%
final_shares = np.array([history8.states[-1].shares[("farm", name)][0] for name in names8])
fig, ax = plt.subplots(figsize=(7, 3.6))
positions = np.arange(8)
ax.bar(positions - 0.18, final_shares, width=0.36, color="#2563eb", label="learned share")
ax.bar(positions + 0.18, weights8 / weights8.sum(), width=0.36, color="#9ca3af", label="w / Σw (analytic)")
ax.set_xticks(positions)
ax.set_xticklabels([f"{name}\nw={w:.1f}" for name, w in zip(names8, weights8)], fontsize=8)
ax.set_ylabel("share of grain")
ax.set_title("Learned allocation = normalized utility weights", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## Takeaway
#
# * On the simplex, the market's state *is* a probability distribution and
#   its update rule *is* exponentiated gradient — the same mathematics as a
#   softmax attention head being trained.
# * The welfare surface over allocations plays the role of the (negative)
#   loss surface; the equilibrium is its argmax; trajectories are visibly
#   gradient-flow-like.
# * With concave utilities the triangle has one peak. Notebook 08 shows what
#   trajectories look like when it doesn't.
