# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Visual explorations: markets as optimization — merged suite
#
# All thirteen notebooks of the suite concatenated into one document, in order.
# Each section below is one original notebook (the jupytext pairs in this
# directory remain the editable sources).
#
# The central dictionary, made precise as you go:
#
# ```text
# forward pass  = production          backward pass = price propagation
# activations   = goods bundles       adjoints      = shadow prices
# loss          = negative welfare    gradient step = reallocation
# fixed point   = cyclic equilibrium  implicit diff = mutually consistent prices
# ```
#
# **Contents**
#
# 1. Section 1 — Prices converge, allocations are learned: notebooks 01–04
# 2. Section 2 — Cycles, initial conditions, phase diagrams: notebooks 05–08
# 3. Section 3 — The exact neural-network analogy: notebooks 09–10
# 4. Section 4 — Shocks: notebooks 11–13
#

# %% [markdown]
# # 01 · The law of one price: the simplest market learns an allocation
#
# A single farm produces 10 units of grain and must split it between two
# consumers. That is the entire economy — and it is already enough to watch a
# market **learn**.
#
# | market concept | optimization concept |
# |---|---|
# | routing shares $s_{ij}$ | parameters (points on a simplex) |
# | marginal utility of grain at a consumer | gradient signal / adjoint $a_j$ |
# | reallocating supply toward higher-value uses | gradient ascent on welfare |
# | *law of one price* (equal marginal value across active buyers) | first-order optimality condition |
#
# The `SharesOptimizer` with `update_rule="mirror_ascent"` implements
# $s^{new}_{ij} \propto s_{ij}\,e^{\eta\, a_j}$: shift supply
# multiplicatively toward destinations with higher marginal value. We will see
# prices (marginal values) converge to a single number — equilibrium — and the
# allocation converge to the welfare optimum.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=4, suppress=True)


# %% [markdown]
# ## The economy
#
# Alice values grain with log utility weight $w_a = 1$, Bob with $w_b = 2$:
# $\;W(x_a, x_b) = 1\cdot\log x_a + 2\cdot\log x_b$ subject to $x_a + x_b = 10$.
#
# Setting marginal utilities equal, $\frac{1}{x_a} = \frac{2}{x_b} = \lambda$,
# gives $x_a^\* = \tfrac{10}{3}$, $x_b^\* = \tfrac{20}{3}$: **shares proportional
# to weights** $(\tfrac13, \tfrac23)$, a common marginal value
# $\lambda = \tfrac{3}{10} = 0.3$ (the equilibrium *price* of grain in welfare
# units), and $W^\* = \log\tfrac{10}{3} + 2\log\tfrac{20}{3} \approx 4.9982$.


# %%
def build_farm_economy():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
    graph.add_node("alice", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 1.0}))
    graph.add_node("bob", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 2.0}))
    graph.add_edge("farm", "alice")
    graph.add_edge("farm", "bob")
    return graph


graph = build_farm_economy()
optimizer = mg.SharesOptimizer(graph, update_rule="mirror_ascent", learning_rate=0.03, max_steps=400, tolerance=1e-12)
history = optimizer.optimize()

final = history.states[-1]
print(f"steps run:        {len(history.states)}")
print(f"final shares:     alice {final.shares[('farm', 'alice')][0]:.4f}, bob {final.shares[('farm', 'bob')][0]:.4f}")
print(f"final allocation: alice {final.x['alice'][0]:.4f}, bob {final.x['bob'][0]:.4f}")
print(f"final welfare:    {history.welfare[-1]:.6f}  (analytic optimum {np.log(10/3) + 2*np.log(20/3):.6f})")

# %% [markdown]
# ## Prices equalize
#
# Watch the two consumers' marginal values (the adjoints $a_j = w_j / x_j$,
# i.e. the *shadow price* of grain at each consumer): they start apart —
# grain is scarcer for Bob than for Alice, relative to how much each values
# it — and collapse onto the single equilibrium price $0.3$. (The farm's flat
# line at zero is its own input adjoint; a `FixedResource` doesn't consume
# anything, so extra input is worthless to it.)

# %%
ax = viz.plot_marginal_values(history, good=0)
ax.axhline(0.3, color="#9ca3af", linestyle="--", linewidth=1)
ax.annotate("analytic price λ = 0.3", (len(history.states) * 0.55, 0.3), xytext=(0, 6),
            textcoords="offset points", fontsize=9, color="#6b7280")
plt.show()

# %% [markdown]
# ## The allocation is learned
#
# The routing shares move from the uniform initialization $(\tfrac12,\tfrac12)$
# to the optimum $(\tfrac13,\tfrac23)$ (dashed lines), and welfare climbs to
# its analytic maximum.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
viz.plot_shares_over_time(history, "farm", ax=axes[0])
axes[0].axhline(1 / 3, color="#9ca3af", linestyle="--", linewidth=1)
axes[0].axhline(2 / 3, color="#9ca3af", linestyle="--", linewidth=1)
viz.plot_welfare(history, ax=axes[1])
axes[1].axhline(np.log(10 / 3) + 2 * np.log(20 / 3), color="#9ca3af", linestyle="--", linewidth=1)
plt.show()

# %% [markdown]
# ## Convergence is geometric
#
# The *equilibrium gap* — the spread between the highest and lowest marginal
# value among active recipients — is exactly the violation of the law of one
# price. On a log scale it decays along a straight line: mirror ascent closes
# the arbitrage geometrically, like gradient descent on a smooth objective.

# %%
ax = viz.plot_equilibrium_gap(history)
plt.show()

# %% [markdown]
# ## The flow picture, before and after

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
viz.plot_goods_flow(graph, history.states[0], good="grain", ax=axes[0])
axes[0].set_title("initial: uniform routing", loc="left", fontsize=11, fontweight="bold")
viz.plot_goods_flow(graph, history.states[-1], good="grain", ax=axes[1])
axes[1].set_title("converged: 1/3 vs 2/3", loc="left", fontsize=11, fontweight="bold")
plt.show()

# %% [markdown]
# ## Equilibrium does not depend on where you start
#
# Runs from four very different initial splits (Alice getting 99%, 95%, 50%,
# or 5% of the grain) all converge to the *same* pair of marginal values —
# solid lines are Alice, dashed are Bob, one color per run. The equilibrium of
# this convex little economy is a global attractor. (Later notebooks build
# cyclic economies where this comfortable picture breaks.)

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.5))
colors = ("#2563eb", "#dc2626", "#059669", "#7c3aed")
for color, share_alice in zip(colors, (0.99, 0.95, 0.5, 0.05)):
    init = {("farm", "alice"): np.array([share_alice]), ("farm", "bob"): np.array([1 - share_alice])}
    h = mg.SharesOptimizer(build_farm_economy(), update_rule="mirror_ascent",
                           learning_rate=0.03, max_steps=400, tolerance=1e-12).optimize(initial_shares=init)
    ax.plot([p["alice"][0] for p in h.price_histories], color=color, linewidth=1.6,
            label=f"start: alice {share_alice:.0%}")
    ax.plot([p["bob"][0] for p in h.price_histories], color=color, linewidth=1.6, linestyle="--")
ax.axhline(0.3, color="#111827", linewidth=1)
ax.set_ylim(0, 1.5)
ax.set_xlabel("step")
ax.set_ylabel("marginal value of grain")
ax.set_title("All initializations reach the same price", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## Takeaway
#
# * The optimizer never sees the analytic solution — it only follows local
#   price signals ($s \mapsto s\,e^{\eta a}$) — yet it finds it.
# * "Prices converge to equilibrium" and "gradient ascent converges to the
#   optimum" are *the same plot*.
# * The equilibrium gap is the market's loss curve.

# %% [markdown]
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

# %% [markdown]
# ---

# %% [markdown]
# # 03 · Same market, three optimization geometries
#
# The routing shares are the *parameterization*; how you move on the simplex
# is the *optimizer*. `marketgrad` implements three update geometries for the
# identical share-gradient $G_{ij} = y_i\, a_j$ (supply × marginal value):
#
# | rule | update | character |
# |---|---|---|
# | `mirror_ascent` | $s \propto s\, e^{\eta G}$ | multiplicative, market-like: reallocate *proportionally* toward value |
# | `projected_gradient` | $s \leftarrow \Pi_\Delta(s + \eta G)$ | Euclidean step, then snap back to the simplex |
# | `softmax_logits` | SGD on logits $\theta$, $s = \mathrm{softmax}(\theta)$ | the deep-learning reflex: reparameterize and run SGD |
#
# Same economy, same gradients, same learning rate — different geometry.
# The differences below are *purely* about geometry.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=4, suppress=True)

NAMES = ["alice", "bob", "dave"]
WEIGHTS = (1.0, 2.0, 4.0)
TOTAL = 12.0
S_STAR = np.array(WEIGHTS) / sum(WEIGHTS)


def build(utility="log"):
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource({"grain": TOTAL}))
    for name, weight in zip(NAMES, WEIGHTS):
        if utility == "log":
            u = mg.LogUtility(input_weights={"grain": weight})
        else:
            u = mg.LinearUtility(input_weights={"grain": weight})
        graph.add_node(name, production=mg.Sink(), utility=u)
        graph.add_edge("farm", name)
    return graph


def share_path(history):
    return np.array([[state.shares[("farm", name)][0] for name in NAMES] for state in history.states])


def run(rule, lr, *, utility="log", initial_shares=None, max_steps=300):
    optimizer = mg.SharesOptimizer(build(utility), update_rule=rule, learning_rate=lr,
                                   max_steps=max_steps, tolerance=0.0)
    init = None if initial_shares is None else {("farm", name): np.array([s]) for name, s in zip(NAMES, initial_shares)}
    return optimizer.optimize(initial_shares=init)


# %% [markdown]
# ## Race 1 — from a uniform start (log utilities, optimum $s^\*=(\frac17,\frac27,\frac47)$)
#
# All three rules get learning rate $0.2$. Watch the welfare curves and the
# distance to the analytic optimum:

# %%
histories = {
    "mirror ascent (lr=0.2)": run("mirror_ascent", 0.2),
    "projected gradient (lr=0.2)": run("projected_gradient", 0.2),
    "softmax logits (lr=0.2)": run("softmax_logits", 0.2),
    "projected gradient (lr=0.02)": run("projected_gradient", 0.02),
}

ax = viz.compare_welfare(list(histories.values()), labels=list(histories.keys()))
ax.set_ylim(3.0, None)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for (label, history), color in zip(histories.items(), ("#2563eb", "#dc2626", "#059669", "#f59e0b")):
    distances = np.linalg.norm(share_path(history) - S_STAR, axis=1)
    ax.semilogy(np.maximum(distances, 1e-16), label=label, color=color, linewidth=1.8)
ax.set_xlabel("step")
ax.set_ylabel("‖shares − s*‖")
ax.set_title("Distance to the optimal allocation", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

for label, history in histories.items():
    distances = np.linalg.norm(share_path(history) - S_STAR, axis=1)
    print(f"{label:32s} steps={len(distances):3d}  final distance={distances[-1]:.2e}")

# %% [markdown]
# What actually happens at lr = 0.2:
#
# * **Mirror ascent** converges to machine precision in a few dozen steps.
#   The multiplicative update is scale-tolerant: it normalizes the gradient
#   internally, so a large step just means faster reallocation.
# * **Softmax-logit SGD** also gets there, more slowly — same softmax
#   parameterization as mirror ascent but a *different* update (SGD on
#   $\theta$ is not mirror ascent; the extra factor $s\,(G - s\!\cdot\!G)$
#   damps it).
# * **Projected gradient** at the same lr *never converges* — log-utility
#   gradients are large ($G = y\,w/x \approx 10$), so the Euclidean step
#   overshoots the simplex every iteration and projection slams it into a
#   face; it rattles around the boundary. Retuned to lr = 0.02 it is
#   perfectly competitive. Euclidean geometry works, but its usable step
#   size is set by the *raw gradient scale*, while mirror ascent's is set by
#   gradient *differences*.

# %% [markdown]
# ## Race 2 — escaping a near-corner start (vanishing gradients at the boundary)
#
# Now the interesting failure mode. Linear utilities (weights $1, 2, 4$) make
# the true optimum a *corner*: all grain to Dave. Start almost everything on
# the wrong consumer: $s_0 = (0.998, 0.001, 0.001)$, learning rate $0.05$ for
# everyone. SPEC §5.3 predicts the softmax-logit gradient
# $\partial W/\partial\theta_j = s_j\,(G_j - s\!\cdot\!G)$ **vanishes as
# $s_j \to 0$** — exactly where the poor consumer needs it most.

# %%
stall_histories = {
    "mirror ascent": run("mirror_ascent", 0.05, utility="linear", initial_shares=(0.998, 0.001, 0.001), max_steps=400),
    "projected gradient": run("projected_gradient", 0.05, utility="linear", initial_shares=(0.998, 0.001, 0.001), max_steps=400),
    "softmax logits": run("softmax_logits", 0.05, utility="linear", initial_shares=(0.998, 0.001, 0.001), max_steps=400),
}

fig, ax = plt.subplots(figsize=(7.5, 4.2))
for (label, history), color in zip(stall_histories.items(), ("#2563eb", "#059669", "#dc2626")):
    dave = share_path(history)[:, 2]
    ax.plot(dave, label=label, color=color, linewidth=1.8)
    first = int(np.argmax(dave > 0.9)) if (dave > 0.9).any() else None
    if first:
        ax.annotate(f"{first} steps to 90%", (first, 0.9), xytext=(6, -14),
                    textcoords="offset points", fontsize=8, color=color)
ax.set_xlabel("step")
ax.set_ylabel("share routed to dave (the right answer)")
ax.set_title("Escaping the wrong corner", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9, loc="center right")
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# * **Projected gradient escapes in one step** — the Euclidean gradient
#   doesn't care how small $s_{dave}$ is, and projection can move mass to a
#   face instantly. Its ability to *set and leave* exact zeros is a feature
#   here.
# * **Mirror ascent** needs a handful of steps: multiplicative growth from
#   $0.001$ is a geometric race, $\sim e^{\eta \Delta G}$ per step — fast,
#   but it can never *create* mass it doesn't have (exact zeros are
#   absorbing).
# * **Softmax-logit SGD crawls**: hundreds of steps, and it still hasn't
#   fully committed by step 400. The $s_j$ factor in its gradient is the
#   vanishing-gradient problem of saturated softmax units, transplanted into
#   an economy.

# %% [markdown]
# ## Coda — when gradients explode instead of vanishing
#
# With *log* utilities the marginal value $w/x$ blows up as an allocation
# approaches zero. Restart the near-corner experiment with log utilities and
# mirror ascent at lr = 0.05: the starved consumers' enormous marginal values
# (clipped internally) catapult the shares corner to corner — the economy
# *thrashes* instead of converging, and can permanently starve a consumer
# whose share hits exact zero.

# %%
chaos = run("mirror_ascent", 0.05, utility="log", initial_shares=(0.998, 0.001, 0.001), max_steps=120)
path = share_path(chaos)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for i, (name, color) in enumerate(zip(NAMES, ("#2563eb", "#059669", "#dc2626"))):
    ax.plot(path[:, i], label=f"share → {name}", color=color, linewidth=1.6)
ax.set_xlabel("step")
ax.set_ylabel("share")
ax.set_title("Log utilities + big multiplicative steps = corner-to-corner thrashing",
             loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# The cure is the usual one — a smaller step near pathological curvature
# (notebook 01 used lr = 0.03 for exactly this reason) — plus the library's
# `min_share` / `exploration_mass` options, which keep dead edges faintly
# alive so they can be revived by price signals.
#
# ## Takeaway
#
# * One economy, one gradient, three geometries, three behaviors: geometry is
#   a real modeling choice, not an implementation detail.
# * Mirror ascent is the "market-natural" geometry — proportional
#   reallocation toward value — and is the most forgiving about step size,
#   but zeros are absorbing.
# * Softmax-logit SGD inherits softmax saturation: near simplex corners it
#   stalls. Projected gradient is corner-friendly but scale-sensitive.

# %% [markdown]
# ---

# %% [markdown]
# # 04 · Prices backpropagate through a supply chain
#
# A production chain is a composition of functions; valuing its inputs is the
# chain rule. This notebook builds
#
# ```
# mine ──ore──▶ smelter ──metal──▶ factory ──tools──▶ consumer
#                 (×3)               (×2)              (worth 5/tool)
# ```
#
# and shows that the planner's *adjoints* — the marginal welfare value of one
# more unit delivered to each node — are literally the backpropagated
# gradients:
#
# $$a_{\text{consumer}} = 5, \qquad a_{\text{factory}} = 2\cdot 5 = 10, \qquad a_{\text{smelter}} = 3 \cdot 10 = 30 .$$
#
# One extra unit of ore at the smelter becomes 3 metal, becomes 6 tools, is
# worth 30 — *value-added pricing is reverse-mode differentiation.*

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=4, suppress=True)

GOODS = ["ore", "metal", "tools"]


def build_chain(consumer_utility=None, export_utility=None):
    graph = mg.EconomyGraph(GOODS)
    smelt = np.zeros((3, 3)); smelt[1, 0] = 3.0   # ore -> 3 metal
    tool = np.zeros((3, 3)); tool[2, 1] = 2.0     # metal -> 2 tools
    graph.add_node("mine", production=mg.FixedResource({"ore": 2.0}))
    graph.add_node("smelter", production=mg.LinearProduction(smelt))
    graph.add_node("factory", production=mg.LinearProduction(tool))
    graph.add_node("consumer", production=mg.Sink(),
                   utility=consumer_utility or mg.LinearUtility(input_weights={"tools": 5.0}))
    graph.add_edge("mine", "smelter")
    graph.add_edge("smelter", "factory")
    graph.add_edge("factory", "consumer")
    if export_utility is not None:
        graph.add_node("export", production=mg.Sink(), utility=export_utility)
        graph.add_edge("factory", "export")
    return graph


graph = build_chain()
history = mg.SharesOptimizer(graph, max_steps=30, tolerance=0.0).optimize()
state = history.states[-1]

for node in ("smelter", "factory", "consumer"):
    print(f"{node:9s} input adjoint = {state.input_values[node]}   input bundle = {state.x[node]}")

# %% [markdown]
# The forward pass moved goods down the chain (2 ore → 6 metal → 12 tools);
# the backward pass moved *value* up the chain (5 → 10 → 30). The bar chart
# reads off each node's shadow price for the good it actually consumes, and
# the graph view paints the adjoints onto the network:

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
nodes = ["smelter", "factory", "consumer"]
keyed = [("ore", 0), ("metal", 1), ("tools", 2)]
values = [state.input_values[n][i] for n, (_, i) in zip(nodes, keyed)]
bars = axes[0].bar(range(3), values, color=("#2563eb", "#059669", "#dc2626"))
axes[0].set_xticks(range(3))
axes[0].set_xticklabels([f"{n}\n(per {g})" for n, (g, _) in zip(nodes, keyed)], fontsize=9)
for bar, value, expected in zip(bars, values, (30, 10, 5)):
    axes[0].annotate(f"{value:.0f}  (= {expected} analytic)", (bar.get_x() + bar.get_width() / 2, value),
                     ha="center", xytext=(0, 4), textcoords="offset points", fontsize=9)
axes[0].set_ylabel("shadow price (welfare per unit)")
axes[0].set_title("Chain-rule pricing: 5 → 2·5 → 3·2·5", loc="left", fontsize=11, fontweight="bold")
axes[0].grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
viz.plot_adjoint_graph(graph, state, good="ore", ax=axes[1])
plt.show()

# %% [markdown]
# The identity we just verified numerically, in backprop notation: with node
# outputs $y_i = f_i(x_i)$ and welfare $W$,
# $$a_i \;=\; J_{f_i}(x_i)^\top \, b_i, \qquad b_i \;=\; \nabla_{y_i} U_i + \textstyle\sum_j s_{ij} \odot a_j$$
# is exactly reverse-mode accumulation — with $a_i$ read as "the price node
# $i$ should pay for inputs" and $b_i$ as "the value of node $i$'s output".
#
# ## Competition for the factory's output
#
# So far the chain had no *choices* — every good had one place to go, so the
# shares were pinned and only the pricing was interesting. Add a second buyer
# of tools, an export market that values tools at 4 (the domestic consumer
# values them at 5), and the factory must learn a split.
#
# With **linear** utilities the marginal values never move (5 vs 4 forever),
# so there is no price the two buyers can equalize at: the optimizer starves
# the lower-value buyer entirely. Corner solutions are the law of one price's
# fine print — *active* buyers share one price; inactive buyers sit strictly
# below it.

# %%
graph_lin = build_chain(export_utility=mg.LinearUtility(input_weights={"tools": 4.0}))
history_lin = mg.SharesOptimizer(graph_lin, learning_rate=0.3, max_steps=150, tolerance=0.0).optimize()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
viz.plot_shares_over_time(history_lin, "factory", good=2, ax=axes[0])
axes[0].set_title("Linear utilities: winner takes all", loc="left", fontsize=11, fontweight="bold")
series = {"consumer (w=5)": [p["consumer"][2] for p in history_lin.price_histories],
          "export (w=4)": [p["export"][2] for p in history_lin.price_histories]}
for label, values in series.items():
    axes[1].plot(values, linewidth=1.8, label=label)
axes[1].set_ylim(0, 6)
axes[1].set_xlabel("step"); axes[1].set_ylabel("marginal value of tools")
axes[1].set_title("Prices never equalize (5 ≠ 4)", loc="left", fontsize=11, fontweight="bold")
axes[1].legend(frameon=False, fontsize=9); axes[1].grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# With **log** utilities ($5\log x$ vs $4\log x$) marginal values *do* respond
# to quantity, so the split is interior: the optimum gives the export market
# $\tfrac{4}{9}$ of the tools, and both buyers converge to one price — the law
# of one price restored by diminishing returns.

# %%
graph_log = build_chain(consumer_utility=mg.LogUtility(input_weights={"tools": 5.0}),
                        export_utility=mg.LogUtility(input_weights={"tools": 4.0}))
history_log = mg.SharesOptimizer(graph_log, learning_rate=0.1, max_steps=250, tolerance=1e-12).optimize()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
viz.plot_shares_over_time(history_log, "factory", good=2, ax=axes[0])
axes[0].axhline(5 / 9, color="#9ca3af", linestyle="--", linewidth=1)
axes[0].axhline(4 / 9, color="#9ca3af", linestyle="--", linewidth=1)
axes[0].set_title("Log utilities: interior split 5/9 vs 4/9", loc="left", fontsize=11, fontweight="bold")
series = {"consumer (w=5)": [p["consumer"][2] for p in history_log.price_histories],
          "export (w=4)": [p["export"][2] for p in history_log.price_histories]}
for label, values in series.items():
    axes[1].plot(values, linewidth=1.8, label=label)
axes[1].set_xlabel("step"); axes[1].set_ylabel("marginal value of tools")
axes[1].set_title("One price again", loc="left", fontsize=11, fontweight="bold")
axes[1].legend(frameon=False, fontsize=9); axes[1].grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

final_split = history_log.states[-1].shares[("factory", "export")][2]
print(f"export share of tools: {final_split:.4f}  (analytic 4/9 = {4/9:.4f})")

# %% [markdown]
# ## The whole run at a glance

# %%
fig = viz.plot_planner_dashboard(graph_log, history_log, good="tools")
plt.show()

# %% [markdown]
# ## The dictionary so far
#
# | neural network | production economy |
# |---|---|
# | forward pass through layers | goods flow down the chain (topological order) |
# | activations | input/output bundles $x_i, y_i$ |
# | loss | (negative) welfare |
# | backprop / reverse-mode AD | price propagation: $a_i = J_{f_i}^\top b_i$ |
# | gradient at a layer's input | shadow price of a node's input bundle |
# | chain rule | value-added pricing (×2, ×3 compound to ×6) |
# | softmax attention weights | routing shares on the simplex |
# | vanishing gradient at saturated softmax | starved buyers stop receiving price signals (nb 03) |
#
# Notebook 09 makes the left column literal — same computation implemented as
# a torch network and as an economy, gradients equal to machine precision.

# %% [markdown]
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

# %% [markdown]
# ---

# %% [markdown]
# # 06 — Cobwebs, hog cycles, and when iteration converges
#
# Notebook 05 met the fixed-point equation of a cyclic economy,
# $x^* = r + S^\top f(x^*)$. This notebook is about the **iteration** that is
# supposed to reach it:
#
# $$x^{t+1} = (1-\alpha)\,x^t + \alpha\big(r + S^\top f(x^t)\big).$$
#
# The same update has two readings, and `marketgrad` keeps them separate:
#
# * a **numerical solver** (damped Picard) hunting for $x^*$, where $\alpha$
#   is a tuning knob;
# * a **literal economic dynamic** with production lags, where $\alpha$ is
#   inertia and convergence is a *prediction about the world*.
#
# One number decides both fates: the spectral radius $\rho(J_F)$ of the
# economy map's Jacobian at the fixed point. $\rho < 1$: self-correcting.
# $\rho > 1$: self-amplifying — and *no amount of patience* fixes it, though
# damping sometimes can. We use 1-D **cobweb diagrams** — the classic tool of
# economic dynamics — to watch all of this happen.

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


def composite(c):  # one full trip around the steel-coal loop of notebook 05
    return float(hill(hill(c)))


# %% [markdown]
# ## Cobwebbing the poverty trap
#
# The two-node steel⇄coal loop of notebook 05 reduces to the 1-D map
# $c' = \mathrm{hill}(\mathrm{hill}(c))$: coal this round determines coal two
# production steps later. A cobweb diagram bounces between the map and the
# 45° line — each staircase step is one trip around the loop. Three starts,
# three verdicts: die, ignite, stay ignited.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
for ax, (c0, verdict) in zip(
    axes,
    [(2.0, "below the threshold: spirals into the trap"), (5.2, "just above: ignites"), (15.0, "already industrial: stays")],
):
    viz.plot_cobweb(composite, c0, steps=30, xmax=20.0, ax=ax, title=f"start c = {c0:g} — {verdict}", xlabel="coal this round", ylabel="coal next round")
plt.show()

# %% [markdown]
# ## Damping changes speed, not destiny (here)
#
# The damped map $g_\alpha(c) = (1-\alpha)c + \alpha\,g(c)$ has *the same*
# fixed points for every $\alpha$. Near a fixed point the error shrinks by the
# factor $|1 - \alpha + \alpha\,g'(c^*)|$ per round. The ignited equilibrium
# is strongly contractive ($g'(c^*) \approx 0.007$), so full-speed iteration
# ($\alpha = 1$) converges almost instantly — and damping only *slows it
# down*: an economy with more inertia takes longer to reach the same
# equilibrium.

# %%
c_star = 15.663
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
for alpha, color in [(1.0, "#2563eb"), (0.5, "#dc2626"), (0.2, "#059669")]:
    c, errors = 8.0, []
    for _ in range(40):
        errors.append(abs(c - c_star))
        c = (1 - alpha) * c + alpha * composite(c)
    axes[0].semilogy(errors, color=color, linewidth=2, label=f"damping α = {alpha:g}")
    axes[0].set_xlabel("production round")
    axes[0].set_ylabel("|c − c*|  (distance to ignited equilibrium)")

def damped(c, alpha=0.2):
    return (1 - alpha) * c + alpha * composite(c)

viz.plot_cobweb(damped, 8.0, steps=40, xmax=20.0, ax=axes[1], title="α = 0.2: same staircase, smaller steps", xlabel="coal this round", ylabel="coal next round")
axes[0].set_title("Convergence speed vs inertia", loc="left", fontsize=11, fontweight="bold")
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## The hog cycle: an economy that oscillates forever
#
# So far feedback was *positive* (more coal → more steel → more coal). Classic
# market instability comes from **negative feedback with a lag** — the cobweb
# theorem of agricultural economics. When hog prices are high, everyone
# breeds hogs; next season the market is flooded; prices crash; nobody breeds;
# scarcity returns...
#
# We build the minimal marketgrad version: a single self-loop node whose
# production *decreases* in its input, $f(x) = \max(b - a\,x,\ 0)$ — a
# congestion/glut technology (`LinearProduction` with a negative coefficient
# and a positive bias). The slope at the fixed point is $-a$, so
# $\rho(J_F) = a$: for $a > 1$ the naive economy can never settle.

# %%
def build_hogs(a=1.5, b=10.0, r=1.0):
    graph = mg.EconomyGraph(["hogs"])
    graph.add_node("farm", production=mg.LinearProduction(np.array([[-a]]), bias=[b]), resource=[r])
    graph.add_edge("farm", "farm")
    shares = {("farm", "farm"): np.ones(1)}
    return graph, shares


graph, shares = build_hogs(a=1.5)
x_star = (1.0 + 10.0) / (1.0 + 1.5)  # r + b = (1 + a) x*
state = mg.EconomyState(x={"farm": np.array([x_star])}, y={}, q={})
print("fixed point x* =", round(x_star, 3), "|", mg.fixed_point_stability(graph, state, shares))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
for alpha, color, label in [(1.0, "#dc2626", "no damping (α = 1): permanent hog cycle"), (0.5, "#2563eb", "damping α = 0.5: converges")]:
    path = viz.fixed_point_iterate(graph, shares, {"farm": np.array([1.0])}, steps=30, damping=alpha)
    axes[0].plot([x["farm"][0] for x in path], color=color, linewidth=2, marker="o", markersize=3, label=label)
axes[0].axhline(x_star, color="#6b7280", linewidth=1, linestyle="--")
axes[0].set_xlabel("season")
axes[0].set_ylabel("hogs on the market")
axes[0].set_title("The same economy, with and without inertia", loc="left", fontsize=11, fontweight="bold")
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(True, color="#e5e7eb", linewidth=0.8)

viz.plot_cobweb(lambda x: 1.0 + max(10.0 - 1.5 * x, 0.0), 1.0, steps=24, xmax=12.0, ax=axes[1], title="Cobweb of the hog map: the rectangle never shrinks", xlabel="hogs this season", ylabel="hogs next season")
plt.show()

# %% [markdown]
# The undamped market bounces between glut and scarcity **forever** — a
# period-2 cycle, the textbook cobweb. With inertia $\alpha = 0.5$ (producers
# only partially adjust toward the naive best response), the *same* economy
# converges smoothly. Damping rescues oscillatory instability; notebook 05's
# tipping point (a *positive* unstable eigenvalue) it could not have rescued.

# %% [markdown]
# ## The stability map
#
# For the hog economy, the damped round multiplies errors by
# $|1 - \alpha(1 + a)|$. The heatmap below sweeps glut sensitivity $a$ against
# inertia $\alpha$; the black curve is the stability boundary
# $\rho = 1 \iff \alpha = 2/(1+a)$. Everything left of $a = 1$ is stable even
# undamped; to the right, only sufficiently damped economies settle. We then
# spot-check three cells against the *actual* library solver and report its
# `converged` diagnostic.

# %%
a_grid = np.linspace(0.0, 3.0, 121)
alpha_grid = np.linspace(0.02, 1.0, 99)
multiplier = np.abs(1.0 - alpha_grid[:, None] * (1.0 + a_grid[None, :]))
ax = viz.plot_spectral_radius_heatmap(
    multiplier,
    a_grid,
    alpha_grid,
    title="Damped hog economy: error multiplier per season",
    xlabel="glut sensitivity a   (rho of the undamped economy)",
    ylabel="damping α  (1 = naive best response)",
)

checks = [(1.5, 1.0), (1.5, 0.5), (0.5, 1.0)]
for a, alpha in checks:
    g, s = build_hogs(a=a)
    method = "picard" if alpha == 1.0 else "damped_picard"
    solver = mg.ForwardFixedPointSolver(method=method, damping=alpha, max_iterations=400, tolerance=1e-9)
    solved = solver.solve(g, s)
    predicted = abs(1.0 - alpha * (1.0 + a))
    print(
        f"a={a:3.1f} α={alpha:3.1f}  predicted multiplier {predicted:4.2f}  ->  "
        f"solver converged={solved.diagnostics['converged']} in {solved.diagnostics['forward_iterations']} iterations"
    )
    ax.scatter([a], [alpha], marker="s", s=70, facecolor="none", edgecolor="#111827", linewidth=1.6)
plt.show()

# %% [markdown]
# ## Takeaways
#
# * **One number rules them all**: the spectral radius of the economy map's
#   Jacobian. The library computes it (`fixed_point_stability`) and its three
#   statuses — contractive / near-critical / unstable — are exactly the three
#   behaviors seen here.
# * **Damping ≠ magic**: it divides the eigenvalue story in two. Oscillatory
#   instability (negative feedback, hog cycles) is tamed by inertia
#   ($\alpha < 2/(1+a)$); explosive instability (positive feedback past a
#   tipping point) is not.
# * The ML mirror: damped Picard on the economy is exactly the fixed-point
#   iteration inside a deep equilibrium model, and $\rho(J_F) < 1$ is the same
#   contraction condition DEQs need for their forward pass — and, as notebook
#   10 shows, for their implicit backward pass too.

# %%

# %% [markdown]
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

# %% [markdown]
# ---

# %% [markdown]
# # 08 — The welfare landscape and the cliff
#
# The last three notebooks studied the steel⇄coal loop as a *dynamical
# system*. Now a **planner** enters. We attach a consumer to the mill and let
# the planner choose a routing share $\theta$: the fraction of the mill's
# steel sold to the consumer, versus reinvested in the coal mine that keeps
# the loop alive.
#
# ```
#   mill ──(1-θ steel)──▶ mine ──(coal)──▶ mill        the engine
#   mill ──(  θ steel)──▶ consumer                      the dividend
# ```
#
# The tension: the consumer *is* welfare (log utility on steel), but steel
# sold is steel not reinvested. Sell too much and the loop drops below its
# ignition threshold and dies — taking all future consumption with it. The
# welfare landscape over $\theta$ therefore rises... and then falls off a
# **cliff**. This notebook maps the landscape, then watches the shares
# optimizer walk it — including what happens when it steps off the edge.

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


def mill_forward(x):
    return np.array([hill(x[1]), 0.0])


def mill_jacobian(x):
    return np.array([[0.0, hill_prime(x[1])], [0.0, 0.0]])


def mine_forward(x):
    return np.array([0.0, hill(x[0])])


def mine_jacobian(x):
    return np.array([[0.0, 0.0], [hill_prime(x[0]), 0.0]])


def build_economy():
    graph = mg.EconomyGraph(["steel", "coal"])
    graph.add_node(
        "mill",
        production=mg.UserProduction(mill_forward, jacobian=mill_jacobian),
        utility=mg.LogUtility(input_weights={"coal": 0.5}, epsilon=0.01),
    )
    graph.add_node("mine", production=mg.UserProduction(mine_forward, jacobian=mine_jacobian))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LogUtility(input_weights={"steel": 2.0}, epsilon=0.01))
    graph.add_edge("mill", "mine")
    graph.add_edge("mill", "consumer", allowed_goods=["steel"])
    graph.add_edge("mine", "mill")
    return graph


def shares_for(theta):
    return {
        ("mill", "mine"): np.array([1.0 - theta, 1.0]),
        ("mill", "consumer"): np.array([theta, 0.0]),
        ("mine", "mill"): np.array([1.0, 1.0]),
    }


# %% [markdown]
# ## The welfare curve — and its hysteresis
#
# With consumption share $\theta$, the loop's coal input obeys
# $c' = \mathrm{hill}\big((1-\theta)\,\mathrm{hill}(c)\big)$ and welfare is
# $W(\theta) = 2\log(\theta\,\mathrm{hill}(c^*) + 0.01) + \tfrac12\log(c^* + 0.01)$.
#
# But *which* $c^*$? The equilibrium depends on where the economy starts. We
# sweep $\theta$ twice — solving from an **ignited** initial state and from a
# **cold** one — and the two curves disagree everywhere the loop is bistable.
# The cold economy is dead at every $\theta$ (with no stimulus, nothing
# ever bootstraps it), so the entire upper curve is accessible only to an
# economy that is *already running*. Warm-started equilibrium tracking is not
# a numerical shortcut here; it is the economics.
#
# We verify three points of the reduced-map sweep against the full library
# solver — they agree to solver tolerance.

# %%
def solve_c(theta, c0, iters=600, alpha=0.6):
    c = np.asarray(c0, dtype=float)
    for _ in range(iters):
        c = (1 - alpha) * c + alpha * hill((1.0 - np.asarray(theta)) * hill(c))
    return c


def welfare_of(theta, c):
    return 2.0 * np.log(theta * hill(c) + 0.01) + 0.5 * np.log(c + 0.01)


thetas = np.linspace(0.0, 0.9, 271)
c_hot = solve_c(thetas, c0=np.full_like(thetas, 16.0))
c_cold = solve_c(thetas, c0=np.zeros_like(thetas))
w_hot = welfare_of(thetas, c_hot)
w_cold = welfare_of(thetas, c_cold)

ignited = c_hot > 2.0
theta_cliff = thetas[np.nonzero(ignited)[0][-1]]
theta_opt = thetas[np.argmax(w_hot)]
print(f"cliff at θ* ≈ {theta_cliff:.3f}; welfare optimum at θ ≈ {theta_opt:.3f} (W = {w_hot.max():.3f}) — the lip of the cliff")

graph = build_economy()
solver = mg.ForwardFixedPointSolver(method="damped_picard", damping=0.5, max_iterations=6000, tolerance=1e-10)
for theta in [0.2, 0.45, 0.6]:
    hot_state = mg.EconomyState(
        x={"mill": np.array([0.0, 16.0]), "mine": np.array([16.0, 0.0]), "consumer": np.zeros(2)},
        y={},
        q={},
    )
    state = solver.solve(graph, shares_for(theta), initial_state=hot_state)
    print(
        f"  check θ={theta}: library c*={state.x['mill'][1]:8.4f}  reduced map c*={float(solve_c(theta, 16.0)):8.4f}  "
        f"library W={mg.total_welfare(graph, state):7.3f}  reduced W={float(welfare_of(theta, solve_c(theta, 16.0))):7.3f}"
    )

fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
ax.plot(thetas, w_hot, color="#2563eb", linewidth=2.2, label="equilibrium tracked from an ignited economy")
ax.plot(thetas, w_cold, color="#9ca3af", linewidth=2.2, linestyle="--", label="equilibrium from a cold start (dead loop)")
ax.axvline(theta_cliff, color="#dc2626", linewidth=1.2, linestyle=":")
ax.scatter([theta_opt], [w_hot.max()], marker="*", s=160, color="#dc2626", zorder=5)
ax.annotate("the optimum sits on the lip", (theta_opt, w_hot.max()), xytext=(-140, 6), textcoords="offset points", fontsize=9, color="#dc2626")
ax.annotate(f"cliff θ* ≈ {theta_cliff:.2f}", (theta_cliff, -14), xytext=(6, 0), textcoords="offset points", fontsize=9, color="#dc2626")
ax.set_xlabel("θ — share of steel sold to the consumer")
ax.set_ylabel("welfare")
ax.set_title("Sell more, get more — until the loop starves", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9, loc="lower left")
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## The (θ, S) landscape — cliff edge and bistable wedge
#
# Add back notebook 07's coal stimulus $S$ as a second axis. For each
# $(\theta, S)$ we compute the ignited-start welfare (left) and, right, the
# **phase diagram**: where hot and cold starts disagree, the economy's fate —
# and the planner's objective — depends on initial conditions. Stimulus
# widens the survivable range of $\theta$: subsidized fuel lets the planner
# sell more steel without killing the loop.

# %%
theta_grid = np.linspace(0.0, 0.9, 121)
S_grid = np.linspace(0.0, 4.0, 81)
TH, SS = np.meshgrid(theta_grid, S_grid)


def solve_c_stimulus(theta, S, c0, iters=500, alpha=0.6):
    c = np.asarray(c0, dtype=float).copy()
    for _ in range(iters):
        c = (1 - alpha) * c + alpha * (S + hill((1.0 - theta) * hill(c)))
    return c


c_hot2 = solve_c_stimulus(TH, SS, np.full_like(TH, 16.0))
c_cold2 = solve_c_stimulus(TH, SS, np.zeros_like(TH))
w_hot2 = welfare_of(TH, c_hot2)
bistable = np.abs(c_hot2 - c_cold2) > 1.0

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), constrained_layout=True)
viz.plot_welfare_landscape(
    w_hot2,
    theta_grid,
    S_grid,
    ax=axes[0],
    title="Welfare (ignited start): the cliff edge in (θ, S)",
    xlabel="θ — consumption share",
    ylabel="S — coal stimulus",
)
axes[0].contour(theta_grid, S_grid, c_hot2, levels=[2.0], colors="#dc2626", linewidths=2)
axes[0].annotate("cliff edge", (0.62, 1.9), fontsize=9, color="#dc2626", rotation=52)

axes[1].pcolormesh(theta_grid, S_grid, bistable.astype(float), cmap="Purples", vmin=0, vmax=1.6, shading="auto")
axes[1].contour(theta_grid, S_grid, c_cold2, levels=[2.0], colors="#111827", linewidths=1.4, linestyles="--")
axes[1].set_xlabel("θ — consumption share")
axes[1].set_ylabel("S — coal stimulus")
axes[1].set_title("Phase diagram: purple = fate depends on initial conditions", loc="left", fontsize=11, fontweight="bold")
axes[1].annotate("bistable wedge:\nignited if warm,\ndead if cold", (0.08, 1.5), fontsize=9, color="#4c1d95")
axes[1].annotate("self-igniting\n(big push)", (0.12, 3.6), fontsize=9, color="#111827")
axes[1].annotate("dead regardless", (0.62, 0.35), fontsize=9, color="#111827")
plt.show()

# %% [markdown]
# ## The planner walks the lip
#
# Now the actual `SharesOptimizer` (mirror ascent, `cyclic_mode="equilibrium"`,
# warm-started equilibrium tracking): each step solves the loop's fixed point,
# solves the implicit adjoint system for shadow prices, and shifts $\theta$
# toward whichever destination has the higher marginal value of steel.
#
# Four runs, one landscape:
#
# * **lr = 0.02 from θ = 0.05 and θ = 0.45** — both climb to the lip and
#   *stop themselves there*: as the loop nears collapse, the shadow price of
#   reinvested steel diverges, and the price system balances exactly at the
#   optimum. The cliff never has to be seen to be respected.
# * **lr = 0.3 from θ = 0.45** — the greedy planner overshoots, the loop dies,
#   welfare collapses by ~17 log-points, and *no gradient signal remains* to
#   climb back: a dead mill produces no steel, so every share gradient
#   $y \cdot \lambda$ is zero. Falling off this cliff is irreversible.
# * **lr = 0.02 from θ = 0.75** — born past the cliff: the dead economy is a
#   gradient desert; the planner never moves at all.

# %%
def planner_run(theta0, lr, steps=60):
    graph = build_economy()
    optimizer = mg.SharesOptimizer(
        graph,
        cyclic_mode="equilibrium",
        update_rule="mirror_ascent",
        learning_rate=lr,
        damping=0.5,
        tolerance=1e-9,
    )
    shares = optimizer.initialize_shares(shares_for(theta0))
    c_init = float(solve_c(theta0, 16.0))
    state = mg.EconomyState(
        x={
            "mill": np.array([0.0, c_init]),
            "mine": np.array([(1 - theta0) * hill(c_init), 0.0]),
            "consumer": np.array([theta0 * hill(c_init), 0.0]),
        },
        y={},
        q={},
    )
    theta_t, welfare_t, price_consumer, price_mine = [], [], [], []
    for _ in range(steps):
        state = optimizer.forward(shares, initial_state=state)
        state = optimizer.backward(state)
        gradients = optimizer.compute_share_gradients(state)
        theta_t.append(float(shares[("mill", "consumer")][0]))
        welfare_t.append(mg.total_welfare(graph, state))
        price_consumer.append(float(state.input_values["consumer"][0]))
        price_mine.append(float(state.input_values["mine"][0]))
        shares = optimizer.step(shares, gradients)
    return tuple(np.array(series) for series in (theta_t, welfare_t, price_consumer, price_mine))


runs = {
    "lr=0.02 from θ=0.05": planner_run(0.05, 0.02),
    "lr=0.02 from θ=0.45": planner_run(0.45, 0.02),
    "lr=0.30 from θ=0.45 (greedy)": planner_run(0.45, 0.30),
    "lr=0.02 from θ=0.75 (born dead)": planner_run(0.75, 0.02),
}

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), constrained_layout=True)
axes[0].plot(thetas, w_hot, color="#111827", linewidth=1.6, alpha=0.6, label="welfare landscape (ignited branch)")
axes[0].plot(thetas, w_cold, color="#9ca3af", linewidth=1.4, linestyle="--", alpha=0.7)
colors = ["#2563eb", "#059669", "#dc2626", "#7c3aed"]
for (label, (theta_t, welfare_t, _, _)), color in zip(runs.items(), colors):
    axes[0].plot(theta_t, welfare_t, color=color, linewidth=2, marker="o", markersize=3, label=label)
    axes[0].scatter([theta_t[-1]], [welfare_t[-1]], marker="*", s=140, color=color, zorder=5)
axes[0].set_xlabel("θ — consumption share")
axes[0].set_ylabel("welfare")
axes[0].set_title("Optimizer trajectories on the landscape", loc="left", fontsize=11, fontweight="bold")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
axes[0].grid(True, color="#e5e7eb", linewidth=0.8)

for (label, (theta_t, _, _, _)), color in zip(runs.items(), colors):
    axes[1].plot(theta_t, color=color, linewidth=2, label=label)
axes[1].axhline(theta_cliff, color="#dc2626", linewidth=1.2, linestyle=":")
axes[1].annotate("cliff θ*", (1, theta_cliff), xytext=(0, 5), textcoords="offset points", fontsize=9, color="#dc2626")
axes[1].set_xlabel("planner step")
axes[1].set_ylabel("θ")
axes[1].set_title("Path dependence of the optimizer itself", loc="left", fontsize=11, fontweight="bold")
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
axes[1].grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## Prices see the cliff before the planner does
#
# Why does careful mirror ascent stop *at* the lip instead of stepping over?
# Watch the two shadow prices of steel during the climb: the consumer's
# marginal utility falls as it consumes more, while the **mine's adjoint** —
# the marginal welfare of one more unit of steel reinvested in the loop —
# rises steeply as the loop weakens. The optimizer halts where they cross:
# the equilibrium condition $a_{\text{consumer}} = a_{\text{mine}}$ *is* the
# cliff-lip optimum. (The greedy run below jumps past the crossing in one
# multiplicative step and never gets a second chance.)

# %%
fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
theta_t, _, price_consumer, price_mine = runs["lr=0.02 from θ=0.05"]
ax.plot(theta_t, price_consumer, color="#2563eb", linewidth=2, label="shadow price of steel at the consumer  $a_{consumer}$")
ax.plot(theta_t, price_mine, color="#dc2626", linewidth=2, label="shadow price of steel at the mine  $a_{mine}$")
ax.set_xlabel("θ during the climb (lr=0.02 run)")
ax.set_ylabel("adjoint value of one more unit of steel")
ax.set_title("The loop's shadow price diverges as θ nears the cliff", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## Takeaways
#
# * The planner's objective over routing shares is **nonconvex with a
#   discontinuity**: equilibrium multiplicity in the economy shows up as a
#   cliff in the welfare landscape, and warm-started equilibrium tracking
#   makes the landscape itself path-dependent (hot vs cold curves).
# * **The optimum lives on the lip** — log-loving consumers push consumption
#   right up against the ignition constraint. Adjoint prices internalize the
#   danger: the diverging shadow value of reinvested steel is the price
#   system's cliff-warning, and careful mirror ascent respects it.
# * **Step size is safety-critical**: multiplicative mirror ascent with a
#   large learning rate can jump the warning zone entirely. And past the
#   cliff there is no way back — a dead economy emits zero gradients
#   ($\partial W/\partial s = y \cdot \lambda$ with $y = 0$), the market
#   equivalent of a dead ReLU.
# * In ML terms: optimizing through a fixed point whose existence depends on
#   your parameters is optimization on a landscape with a **fold-induced
#   discontinuity** — line search / trust regions (here: small multiplicative
#   steps) are not a luxury but the difference between the optimum and ruin.

# %%

# %% [markdown]
# ---

# %% [markdown]
# # 09 — The exact neural-network analogy
#
# The slogan of `marketgrad` is
#
# > **backprop adjoints ≈ shadow prices ≈ Lagrange multipliers.**
#
# This notebook removes the "≈": we build **one computation twice** — once as an
# economy, once as a PyTorch network — and show the numbers are **identical to
# machine precision**.
#
# | neural network | economy |
# |---|---|
# | forward pass | production sweep (topological order) |
# | activation $h_\ell$ | input bundle $x_i$ delivered to a node |
# | layer function $\sigma(W h)$ | production function $f_i$ |
# | loss $\mathcal L$ | negative welfare $-W$ |
# | $\partial \mathcal L/\partial h_\ell$ (autograd) | shadow price $a_i = \partial W/\partial x_i$ (adjoint) |
# | chain rule | value-added pricing through the supply chain |
# | gating / attention weights | routing shares $s_{ij}$ |
# | learning rate | speed of reallocation |
#
# The economy's "hidden units" are **goods**: we use a 4-dimensional goods space
# `u0..u3`, so each node's input bundle is literally a hidden activation vector.

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=6, suppress=True)
torch.manual_seed(0)

# %% [markdown]
# ## Build the network as an economy
#
# A chain `source → layer1 → layer2 → head`:
#
# * `source` is a `FixedResource` emitting the input vector $h_0$,
# * `layer1`, `layer2` are production nodes computing $\mathrm{softplus}(W_\ell\,x)$
#   via `UserProduction(..., backend="torch")` — **torch autograd supplies the
#   Jacobian-transpose products** the price solver needs,
# * `head` is a consumer whose utility is the **negative MSE loss**
#   $U(x) = -\lVert x - t\rVert^2$.
#
# Maximizing welfare = minimizing the loss.

# %%
GOODS = ["u0", "u1", "u2", "u3"]
W1 = (0.8 * torch.randn(4, 4, dtype=torch.float64)).detach()
W2 = (0.8 * torch.randn(4, 4, dtype=torch.float64)).detach()
h0_value = np.array([1.0, 2.0, 0.5, 1.5])
target = torch.tensor([2.0, 1.0, 3.0, 0.5], dtype=torch.float64)


def build_economy():
    graph = mg.EconomyGraph(GOODS)
    graph.add_node("source", production=mg.FixedResource(h0_value))
    graph.add_node("layer1", production=mg.UserProduction(lambda x: F.softplus(W1 @ x), backend="torch"))
    graph.add_node("layer2", production=mg.UserProduction(lambda x: F.softplus(W2 @ x), backend="torch"))
    graph.add_node(
        "head",
        production=mg.Sink(),
        # utility ignores y (the Sink produces nothing), so give autograd the
        # zero y-gradient explicitly instead of asking it to differentiate a
        # graph y never entered
        utility=mg.UserUtility(
            lambda x, y: -((x - target) ** 2).sum(),
            grad_y=lambda x, y: torch.zeros_like(y),
            backend="torch",
        ),
    )
    graph.add_edge("source", "layer1")
    graph.add_edge("layer1", "layer2")
    graph.add_edge("layer2", "head")
    return graph


graph = build_economy()
optimizer = mg.SharesOptimizer(graph, max_steps=1)  # chain shares are trivially 1; one solve suffices
state = optimizer.backward(optimizer.forward(optimizer.initialize_shares()))
print("welfare (= -loss):", mg.total_welfare(graph, state))
print("head input (network output):", state.x["head"])

# %% [markdown]
# ## The same computation in raw PyTorch
#
# Identical weights, identical input; `retain_grad()` lets us read
# $\partial\mathcal L/\partial h_\ell$ for the *intermediate activations* —
# the quantities a deep-learning framework normally keeps to itself.

# %%
h0 = torch.tensor(h0_value, dtype=torch.float64, requires_grad=True)
h1 = F.softplus(W1 @ h0)
h1.retain_grad()
h2 = F.softplus(W2 @ h1)
h2.retain_grad()
loss = ((h2 - target) ** 2).sum()
loss.backward()
print("loss:", loss.detach().item())

# %% [markdown]
# ## Adjoints == autograd gradients
#
# The economy's adjoint at a node is $a_i = \partial W/\partial x_i$. Since
# welfare is minus the loss and node inputs are activations
# ($x_{\texttt{layer1}} = h_0$, $x_{\texttt{layer2}} = h_1$,
# $x_{\texttt{head}} = h_2$):
#
# $$a_i \;=\; -\,\partial \mathcal L/\partial h_\ell.$$
#
# Every entry of the two heatmaps below must agree. The adjoint of the economy
# — computed by *price propagation in reverse topological order* — **is** the
# backprop gradient.

# %%
node_rows = ["layer1", "layer2", "head"]
adjoint_matrix = np.stack([state.input_values[node] for node in node_rows])
gradient_matrix = np.stack([-h.grad.numpy() for h in (h0, h1, h2)])

assert np.allclose(adjoint_matrix, gradient_matrix, atol=1e-6), "the analogy failed?!"
print("max |adjoint - (-grad)| =", np.abs(adjoint_matrix - gradient_matrix).max())

fig = viz.compare_to_neural_backprop(
    adjoint_matrix,
    gradient_matrix,
    row_labels=[f"{n}  (x = h{i})" for i, n in enumerate(node_rows)],
    col_labels=GOODS,
)

# %% [markdown]
# The maximum discrepancy is at floating-point noise level: **shadow prices are
# backprop gradients**, entry for entry. Nothing in the economy solver calls
# `loss.backward()` — it propagates *marginal values of goods* through
# production Jacobians, which is the same linear algebra.
#
# ## Part 2 — gating is routing: share gradients are attention gradients
#
# Neural networks route information with **gates** (mixture-of-experts,
# attention weights); economies route goods with **shares**. We now split
# `layer2`'s output between two "heads" with different linear read-outs and
# compare
#
# * the economy's share gradient $\partial W/\partial s = y_i \odot a_j$
#   (output × marginal value — a purely *local market signal*), against
# * torch autograd through an explicit gating scalar $g$.

# %%
wa = np.array([3.0, -1.0, 2.0, 0.5])
wb = np.array([1.0, 2.0, -0.5, 1.5])
g0 = 0.3  # initial gate value / routing share


def build_gated_economy():
    graph = mg.EconomyGraph(GOODS)
    graph.add_node("source", production=mg.FixedResource(h0_value))
    graph.add_node("layer1", production=mg.UserProduction(lambda x: F.softplus(W1 @ x), backend="torch"))
    graph.add_node("layer2", production=mg.UserProduction(lambda x: F.softplus(W2 @ x), backend="torch"))
    graph.add_node("head_a", production=mg.Sink(), utility=mg.LinearUtility(input_weights=wa))
    graph.add_node("head_b", production=mg.Sink(), utility=mg.LinearUtility(input_weights=wb))
    graph.add_edge("source", "layer1")
    graph.add_edge("layer1", "layer2")
    graph.add_edge("layer2", "head_a")
    graph.add_edge("layer2", "head_b")
    return graph


gated = build_gated_economy()
gated_optimizer = mg.SharesOptimizer(gated)
shares = gated_optimizer.initialize_shares(
    {("layer2", "head_a"): np.full(4, g0), ("layer2", "head_b"): np.full(4, 1.0 - g0)}
)
gated_state = gated_optimizer.backward(gated_optimizer.forward(shares))
share_gradients = gated_optimizer.compute_share_gradients(gated_state)

# moving share mass from head_b to head_a changes welfare at rate G_a - G_b
economy_gate_gradient = float((share_gradients[("layer2", "head_a")] - share_gradients[("layer2", "head_b")]).sum())

# %%
g = torch.tensor(g0, dtype=torch.float64, requires_grad=True)
h1_t = F.softplus(W1 @ torch.tensor(h0_value, dtype=torch.float64))
h2_t = F.softplus(W2 @ h1_t)
welfare_t = g * (h2_t @ torch.tensor(wa)) + (1.0 - g) * (h2_t @ torch.tensor(wb))
welfare_t.backward()
torch_gate_gradient = float(g.grad)

print(f"economy share gradient  dW/dg = {economy_gate_gradient:.12f}")
print(f"torch autograd gradient dW/dg = {torch_gate_gradient:.12f}")
assert np.isclose(economy_gate_gradient, torch_gate_gradient, atol=1e-9)

# %% [markdown]
# **Attention/gating gradients are exactly the market's marginal-value signals
# $y_i \cdot \lambda_j$.** The economy computes them without any global
# autodiff tape: each source just multiplies *what it shipped* by *what the
# destination's marginal value turned out to be*. That is why mirror ascent on
# shares ("send more to whoever values it most") is literally gradient ascent
# on the network's gates.
#
# ### Where the analogy carries further
#
# * A **cyclic** economy is a *deep equilibrium model* — notebook 10.
# * Mirror ascent on the simplex is *exponentiated-gradient* training of an
#   attention row — notebook 02 shows shares sharpening like attention maps.
# * A shocked economy is a *distribution shift* the market re-learns — notebook 11.

# %% [markdown]
# ---

# %% [markdown]
# # 10 — A cyclic economy is a deep equilibrium model
#
# In an acyclic economy, quantities are computed by a forward sweep and prices
# by a backward sweep (notebook 09). In a **cyclic** economy — steel needs coal,
# coal needs steel — there is no sweep order. Quantities solve a **fixed-point
# equation** and prices solve an **implicit adjoint equation**:
#
# $$x^* = r + S^\top f(x^*), \qquad (I - J_F(x^*)^\top)\,\lambda = \nabla_x W .$$
#
# This is *exactly* the mathematics of a **deep equilibrium model (DEQ)**:
#
# | DEQ | cyclic economy |
# |---|---|
# | equilibrium layer $z^* = f_\theta(z^*, x)$ | cyclic feasibility $x^* = r + S^\top f(x^*)$ |
# | fixed-point solver (inference) | production settling into steady state |
# | implicit function theorem (backward) | mutually consistent shadow prices |
# | truncated backprop-through-solver | a few rounds of price renegotiation |
# | contraction rate $\rho(J)$ | how tightly the supply loop is coupled |
#
# We make each row of that table a picture.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz
from marketgrad.solvers import cyclic_jacobian_f_map, fixed_point_map

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=6, suppress=True)

# %% [markdown]
# ## The economy: a steel⇄coal loop with a consumer tap
#
# `mill` turns coal into steel through a saturating (Hill) technology,
# `mine` turns steel into coal, and a consumer taps a fraction
# $\theta = 0.15$ of the mill's steel. The share $\theta$ is the interesting
# control: raise it and you consume more today but starve the loop.

# %%
A, K, N = 16.0, 6.0, 4.0


def hill(z):
    zn = np.maximum(z, 0.0) ** N
    return A * zn / (K**N + zn)


def hill_prime(z):
    z = np.maximum(z, 1e-12)
    return A * N * K**N * z ** (N - 1) / (K**N + z**N) ** 2


def build_loop_economy():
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
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LogUtility(input_weights={"steel": 2.0}))
    graph.add_edge("mill", "mine")
    graph.add_edge("mill", "consumer")
    graph.add_edge("mine", "mill")
    return graph


THETA = 0.15
graph = build_loop_economy()
shares = {
    ("mill", "mine"): np.array([1.0 - THETA, 1.0]),  # steel share, coal share (mill makes no coal)
    ("mill", "consumer"): np.array([THETA, 0.0]),
    ("mine", "mill"): np.array([1.0, 1.0]),
}
# the loop is bistable: start warm so we settle on the *ignited* equilibrium
warm_start = mg.EconomyState(
    x={"mill": np.array([0.0, 12.0]), "mine": np.array([12.0, 0.0]), "consumer": np.zeros(2)},
    y={},
    q={},
)

# %% [markdown]
# ## 1. Forward solve = DEQ inference
#
# Solving $x^* = r + S^\top f(x)$ is what a DEQ does at inference time. The
# library offers the same menu a DEQ library would: plain iteration
# (`picard`), damped iteration, Anderson acceleration, Newton. We trace the
# residual of damped Picard by iterating the map by hand, and annotate the
# iteration counts the packaged solvers report. This loop is *loosely
# coupled* ($\rho \approx 0.14$), so undamped Picard already converges
# geometrically and the fancier solvers can't beat it — acceleration earns
# its keep near criticality, which part 2 makes painfully visible.

# %%
methods = ["picard", "damped_picard", "anderson", "newton"]
solver_iterations = {}
for method in methods:
    solver = mg.ForwardFixedPointSolver(method=method, tolerance=1e-12, damping=0.5)
    solved = solver.solve(graph, shares, initial_state=warm_start)
    solver_iterations[method] = solved.diagnostics["forward_iterations"]

state = mg.ForwardFixedPointSolver(method="damped_picard", tolerance=1e-14, damping=0.5).solve(
    graph, shares, initial_state=warm_start
)
print("equilibrium coal at mill:", state.x["mill"][1], " steel at mine:", state.x["mine"][0])
print("consumer steel intake:", state.x["consumer"][0])
print("solver iterations to 1e-12:", solver_iterations)

# residual trace of damped Picard, by hand
x = {node: warm_start.x[node].copy() for node in graph.nodes}
residuals = []
for _ in range(40):
    f_x, _, _ = fixed_point_map(graph, x, shares)
    residuals.append(float(np.sqrt(sum(np.sum((f_x[n] - x[n]) ** 2) for n in graph.nodes))))
    x = {node: 0.5 * x[node] + 0.5 * f_x[node] for node in x}

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
ax.semilogy(residuals, linewidth=2, color="#2563eb", label="damped Picard residual (by hand)")
for i, (method, count) in enumerate(solver_iterations.items()):
    ax.axvline(min(count, 39), color="#9ca3af", linewidth=0.9, linestyle=":")
    ax.annotate(f"{method}: {count} its", (min(count, 39), 10 ** (-1 - 2.4 * i)), fontsize=8, color="#374151")
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\|x - F(x)\|$")
ax.set_title("DEQ inference: settling into the production fixed point", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)

# %% [markdown]
# ## 2. Backward solve = implicit differentiation
#
# A DEQ does not backprop through its solver iterations; it solves the
# *adjoint* linear system at the fixed point. The economy's version: prices
# must be **mutually consistent around the loop** — steel is valuable because
# it makes coal, which is valuable because it makes steel, which the consumer
# actually enjoys.
#
# The cheap alternative — run only $k$ rounds of price propagation
# $\lambda \leftarrow \nabla_x W + J_F^\top \lambda$ — is precisely
# **truncated backprop through the loop** (`SharesOptimizer(cyclic_mode="relaxed")`
# uses it). Its error decays geometrically at the loop's contraction rate
# $\rho(J_F)$.

# %%
exact = mg.AdjointSolver(method="direct").solve(graph, state)
opt = mg.SharesOptimizer(graph)  # only used for its gradient formula dW/ds = y * lambda
exact_gradients = opt.compute_share_gradients(exact)
grad_exact = float(exact_gradients[("mill", "consumer")][0])

rho = mg.spectral_radius_estimate(cyclic_jacobian_f_map(graph, state, shares))
print(f"exact dW/ds on the mill->consumer steel share = {grad_exact:.10f}")
print(f"loop contraction rho = {rho:.4f}")

ks = np.arange(1, 31)
errors = []
for k in ks:
    truncated = mg.AdjointSolver(method="fixed_point", max_iterations=int(k), tolerance=0.0).solve(graph, state)
    grad_k = float(opt.compute_share_gradients(truncated)[("mill", "consumer")][0])
    errors.append(abs(grad_k - grad_exact))
errors = np.array(errors)

# %% [markdown]
# For contrast, the same experiment on a **near-critical** loop — a linear
# plant that recycles 97% of its own output ($\rho \approx 0.97$). Tightly
# coupled loops make *both* inference and implicit gradients slow: criticality
# is expensive in economics for the same reason it is in DEQs.

# %%
def build_near_critical():
    graph2 = mg.EconomyGraph(["stuff"])
    graph2.add_node("plant", production=mg.LinearProduction(np.array([[0.99]])), resource=[1.0])
    graph2.add_node("user", production=mg.Sink(), utility=mg.LogUtility(input_weights=[1.0]))
    graph2.add_edge("plant", "plant")
    graph2.add_edge("plant", "user")
    return graph2


graph2 = build_near_critical()
shares2 = {("plant", "plant"): np.array([0.98]), ("plant", "user"): np.array([0.02])}
state2 = mg.ForwardFixedPointSolver(method="anderson", tolerance=1e-13).solve(graph2, shares2)
exact2 = mg.AdjointSolver(method="direct").solve(graph2, state2)
opt2 = mg.SharesOptimizer(graph2)
grad_exact2 = float(opt2.compute_share_gradients(exact2)[("plant", "user")][0])
rho2 = mg.spectral_radius_estimate(cyclic_jacobian_f_map(graph2, state2, shares2))

ks2 = np.arange(1, 201, 4)
errors2 = []
for k in ks2:
    truncated = mg.AdjointSolver(method="fixed_point", max_iterations=int(k), tolerance=0.0).solve(graph2, state2)
    grad_k = float(opt2.compute_share_gradients(truncated)[("plant", "user")][0])
    errors2.append(abs(grad_k - grad_exact2))
errors2 = np.array(errors2)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for ax, kk, err, r, label in (
    (axes[0], ks, errors, rho, f"Hill loop  (rho = {rho:.3f})"),
    (axes[1], ks2, errors2, rho2, f"near-critical linear loop  (rho = {rho2:.3f})"),
):
    positive = err > 0
    ax.semilogy(kk[positive], err[positive], "o-", markersize=3.5, linewidth=1.6, color="#2563eb", label="|truncated - exact|")
    anchor = err[0] if err[0] > 0 else 1e-16
    ax.semilogy(kk, anchor * r ** (kk - kk[0]), "--", color="#dc2626", linewidth=1.4, label=r"predicted $\rho^k$")
    ax.set_xlabel("price-propagation rounds k")
    ax.set_title(label, loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
axes[0].set_ylabel("share-gradient error")
fig.suptitle("Truncated backprop-through-the-loop converges at the loop's contraction rate", fontsize=11)

# %% [markdown]
# ## 3. Trust but verify: implicit gradient vs finite differences
#
# The implicit adjoint claims to be $\mathrm dW/\mathrm d\theta$ *through the
# equilibrium* — the total effect of tapping more steel, including the loop
# shrinking in response. Central finite differences on the fully re-solved
# equilibrium confirm it. (Moving share mass to the consumer means taking it
# from the mine, so the FD derivative corresponds to $G_{consumer} - G_{mine}$.)

# %%
def welfare_at(theta):
    trial_shares = {
        ("mill", "mine"): np.array([1.0 - theta, 1.0]),
        ("mill", "consumer"): np.array([theta, 0.0]),
        ("mine", "mill"): np.array([1.0, 1.0]),
    }
    solved = mg.ForwardFixedPointSolver(method="damped_picard", tolerance=1e-13, damping=0.5).solve(
        graph, trial_shares, initial_state=state
    )
    return mg.total_welfare(graph, solved)


h = 1e-6
fd = (welfare_at(THETA + h) - welfare_at(THETA - h)) / (2 * h)
implicit = float(exact_gradients[("mill", "consumer")][0] - exact_gradients[("mill", "mine")][0])
trunc5 = mg.AdjointSolver(method="fixed_point", max_iterations=5, tolerance=0.0).solve(graph, state)
g5 = opt.compute_share_gradients(trunc5)
truncated5 = float(g5[("mill", "consumer")][0] - g5[("mill", "mine")][0])

print(f"{'finite differences':>28}: {fd:.8f}")
print(f"{'implicit adjoint (exact)':>28}: {implicit:.8f}")
print(f"{'truncated adjoint (k=5)':>28}: {truncated5:.8f}")
assert abs(fd - implicit) < 1e-5

# %% [markdown]
# ## Takeaways
#
# * **Inference = production settling.** Picard/Anderson/Newton are
#   interchangeable numerics for the same economic fixed point; on a loose
#   loop plain iteration wins, and acceleration matters as $\rho \to 1$.
# * **Implicit differentiation = consistent prices.** No unrolling: one linear
#   solve at equilibrium prices the whole loop.
# * **Truncated backprop = partial renegotiation.** $k$ rounds of price
#   propagation leave a $\rho^k$ error — cheap and fine for loose loops
#   ($\rho \approx 0.14$ here), painful near criticality ($\rho \to 1$),
#   where the fully implicit solve is the only practical option.
# * The gradient the prices deliver is the *true* equilibrium-to-equilibrium
#   derivative — finite differences agree to 6+ digits.

# %% [markdown]
# ---

# %% [markdown]
# # 11 — Shocks: prices spike, then the market re-learns
#
# A shock to an economy is a **distribution shift** to a learner. This notebook
# hits a converged economy with two classic shocks and watches the optimizer
# re-learn the allocation:
#
# 1. **Scarcity shock** — half the wheat harvest is lost. The shadow price of
#    wheat spikes, then decays as routing shares adapt; the least urgent user
#    (linear-utility "industry") is priced out of the market.
# 2. **Embargo** — the efficient trade route is closed. Flows re-route through
#    the lossy alternative; the shadow price of the delivered good reveals the
#    embargo's welfare cost.
#
# Throughout, the *price* is the gradient signal that drives re-learning.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## A wheat-and-rice economy with three unequal consumers
#
# * `subsistence` — log utility, weight 2 on wheat: *urgent, saturating* demand,
# * `industry` — **linear** utility 0.5 on wheat: happy to absorb any surplus,
#   but never desperate,
# * `household` — log utility, mostly rice.
#
# Log/Cobb-Douglas consumers alone would make optimal *shares* scale-invariant
# (halving the harvest changes prices but not routing). Mixing in a linear
# consumer makes the allocation genuinely non-homothetic, so the shock forces
# **real reallocation**: someone must be squeezed out.
#
# Theory says: with 10 wheat, marginal values equalize at the industry anchor
# $p = 0.5$ (subsistence gets $2/0.5 = 4$, household $0.8/0.5 = 1.6$, industry
# the remaining $4.4$). With 5 wheat there is no surplus: industry is priced
# out and $p$ rises to $2.8/5 = 0.56$.

# %%
def build_economy(wheat=10.0):
    graph = mg.EconomyGraph(["wheat", "rice"])
    graph.add_node("wheat_farm", production=mg.FixedResource({"wheat": wheat}))
    graph.add_node("rice_farm", production=mg.FixedResource({"rice": 10.0}))
    graph.add_node(
        "subsistence", production=mg.Sink(), utility=mg.LogUtility(input_weights={"wheat": 2.0, "rice": 0.6})
    )
    graph.add_node("industry", production=mg.Sink(), utility=mg.LinearUtility(input_weights={"wheat": 0.5}))
    graph.add_node(
        "household", production=mg.Sink(), utility=mg.LogUtility(input_weights={"wheat": 0.8, "rice": 1.2})
    )
    for farm in ("wheat_farm", "rice_farm"):
        for consumer in ("subsistence", "industry", "household"):
            graph.add_edge(farm, consumer)
    return graph


CONSUMERS = ("subsistence", "industry", "household")
LR = 0.25
graph = build_economy()
phase1 = mg.SharesOptimizer(graph, learning_rate=LR, max_steps=300, tolerance=1e-10).optimize()
before = phase1.states[-1]
print(f"converged in {len(phase1.states)} steps; welfare {phase1.welfare[-1]:.4f}")
print("wheat allocation:", {c: round(float(before.x[c][0]), 2) for c in CONSUMERS})
print("wheat shadow prices:", {c: round(float(before.input_values[c][0]), 3) for c in CONSUMERS})

# %% [markdown]
# ## The shock: half the harvest is lost
#
# We mutate the farm's technology in place (its `FixedResource` bundle) and
# **continue optimizing from the converged shares** — the market wakes up in a
# world where its learned policy is suddenly wrong.

# %%
T_SHOCK = len(phase1.states)
graph.nodes["wheat_farm"].production.bundle = graph.goods.bundle({"wheat": 5.0})
phase2 = mg.SharesOptimizer(graph, learning_rate=LR, max_steps=300, tolerance=1e-10).optimize(
    initial_shares=phase1.diagnostics["final_shares"]
)
after = phase2.states[-1]
print(f"re-converged in {len(phase2.states)} steps; welfare {phase2.welfare[-1]:.4f}")
print("wheat allocation:", {c: round(float(after.x[c][0]), 2) for c in CONSUMERS})
print("wheat shadow prices:", {c: round(float(after.input_values[c][0]), 3) for c in ("subsistence", "household")})

# %% [markdown]
# ### The price spike
#
# At the instant of the shock every consumer's wheat intake halves (shares are
# still the old ones), so the *subsistence* marginal value jumps from 0.5 to
# 1.0 — a 2× price spike. Mirror ascent then shifts shares toward the urgent
# users and the price relaxes to its new equilibrium 0.56, **above** the old
# level: wheat is permanently scarcer, and the linear consumer no longer
# anchors the price because it gets (asymptotically) nothing.

# %%
wheat_price = {
    c: [float(p[c][0]) for p in phase1.price_histories] + [float(p[c][0]) for p in phase2.price_histories]
    for c in CONSUMERS
}
ax = viz.plot_shock_response(
    {
        "subsistence (log, w=2)": wheat_price["subsistence"],
        "household (log, w=0.8)": wheat_price["household"],
        "industry (linear, w=0.5)": wheat_price["industry"],
    },
    T_SHOCK,
    shock_labels=["harvest halved"],
    title="Shadow price of wheat at each consumer",
    ylabel="marginal value of wheat",
)
ax.axhline(0.5, color="#9ca3af", linewidth=1, linestyle=":")
ax.axhline(0.56, color="#9ca3af", linewidth=1, linestyle=":")
ax.annotate("old price 0.50", (len(wheat_price["industry"]) * 0.98, 0.5), fontsize=8, color="#6b7280", ha="right", va="top")
ax.annotate("new price 0.56", (len(wheat_price["industry"]) * 0.98, 0.565), fontsize=8, color="#6b7280", ha="right", va="bottom")

# %% [markdown]
# ### The reallocation
#
# Quantities tell the other half of the story: subsistence and household give
# up a little, industry is squeezed from 4.4 units to zero. The market
# implements *triage by marginal value* — exactly what gradient ascent on
# welfare must do.

# %%
wheat_intake = {
    c: [float(s.x[c][0]) for s in phase1.states] + [float(s.x[c][0]) for s in phase2.states] for c in CONSUMERS
}
ax = viz.plot_shock_response(
    {f"{c} wheat intake": wheat_intake[c] for c in CONSUMERS},
    T_SHOCK,
    shock_labels=["harvest halved"],
    title="Wheat allocation re-learned after the shock",
    ylabel="wheat received",
)

welfare_series = list(phase1.welfare) + list(phase2.welfare)
ax = viz.plot_shock_response(
    {"welfare": welfare_series},
    T_SHOCK,
    shock_labels=["harvest halved"],
    title="Welfare: instant loss, partial recovery through reallocation",
    ylabel="welfare",
)
recovered = welfare_series[T_SHOCK] if len(welfare_series) > T_SHOCK else welfare_series[-1]
print(f"welfare just after shock: {recovered:.4f} -> re-optimized: {welfare_series[-1]:.4f}")

# %% [markdown]
# ## Market flexibility: recovery speed vs learning rate
#
# How fast the economy re-learns is set by the mirror-ascent learning rate —
# the economy's "reallocation speed". We repeat the same shock at several
# learning rates and measure the **half-life** of the allocation error
# $|x_{\text{subsistence}} - x^*_{\text{subsistence}}|$.

# %%
target_subsistence = 2.0 / (2.8 / 5.0)  # = 3.571…, the post-shock optimum


def shocked_run(lr):
    g = build_economy()
    p1 = mg.SharesOptimizer(g, learning_rate=lr, max_steps=400, tolerance=1e-10).optimize()
    g.nodes["wheat_farm"].production.bundle = g.goods.bundle({"wheat": 5.0})
    p2 = mg.SharesOptimizer(g, learning_rate=lr, max_steps=400, tolerance=1e-12).optimize(
        initial_shares=p1.diagnostics["final_shares"]
    )
    return p2


learning_rates = [0.05, 0.1, 0.2, 0.4]
half_lives = []
for lr in learning_rates:
    p2 = shocked_run(lr)
    gap = np.array([abs(float(s.x["subsistence"][0]) - target_subsistence) for s in p2.states])
    below = np.nonzero(gap <= 0.5 * gap[0])[0]
    half_lives.append(int(below[0]) if below.size else len(gap))

fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
ax.plot(learning_rates, half_lives, "o-", color="#2563eb", linewidth=2)
for lr, hl in zip(learning_rates, half_lives):
    ax.annotate(f"{hl}", (lr, hl), xytext=(5, 5), textcoords="offset points", fontsize=9)
ax.set_xlabel("mirror-ascent learning rate (reallocation speed)")
ax.set_ylabel("half-life of allocation error (steps)")
ax.set_title("Market flexibility: faster learners absorb shocks sooner", loc="left", fontsize=11, fontweight="bold")
ax.grid(True, color="#e5e7eb", linewidth=0.8)

# %% [markdown]
# ## Embargo: closing the good route
#
# A farm ships grain to a city over two routes: an efficient one (`route_a`,
# lossless) and a lossy one (`route_b`, 30% spoilage). The optimizer learns to
# use the efficient route. Then we **embargo route_a** — impose zero share and
# resume. (Under multiplicative mirror ascent an exact zero share stays zero:
# an embargo, once absorbed, is self-sustaining — the market cannot *learn* its
# way back through a forbidden route.)

# %%
def build_trade():
    g = mg.EconomyGraph(["grain"])
    g.add_node("farm", production=mg.FixedResource([10.0]))
    g.add_node("route_a", production=mg.Identity())
    g.add_node("route_b", production=mg.LinearProduction(np.array([[0.7]])))
    g.add_node("city", production=mg.Sink(), utility=mg.LogUtility(input_weights=[1.0]))
    g.add_edge("farm", "route_a")
    g.add_edge("farm", "route_b")
    g.add_edge("route_a", "city")
    g.add_edge("route_b", "city")
    return g


trade = build_trade()
t1 = mg.SharesOptimizer(trade, learning_rate=0.4, max_steps=250, tolerance=1e-12).optimize()
open_state = t1.states[-1]
print("shares before embargo:", {e: round(float(s[0]), 4) for e, s in t1.diagnostics["final_shares"].items() if e[0] == "farm"})

embargo_shares = trade.copy_shares(t1.diagnostics["final_shares"])
embargo_shares[("farm", "route_a")][:] = 0.0
embargo_shares[("farm", "route_b")][:] = 1.0
t2 = mg.SharesOptimizer(trade, learning_rate=0.4, max_steps=120, tolerance=1e-12).optimize(initial_shares=embargo_shares)
closed_state = t2.states[-1]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
viz.plot_goods_flow(trade, open_state, good="grain", ax=axes[0])
axes[0].set_title("before: everything on the efficient route", loc="left", fontsize=10, fontweight="bold")
viz.plot_goods_flow(trade, closed_state, good="grain", ax=axes[1])
axes[1].set_title("after embargo: rerouted through 30% spoilage", loc="left", fontsize=10, fontweight="bold")

city_price = [float(s.input_values["city"][0]) for s in t1.states] + [float(s.input_values["city"][0]) for s in t2.states]
ax = viz.plot_shock_response(
    {"city shadow price of grain": city_price},
    len(t1.states),
    shock_labels=["embargo"],
    title="The embargo's cost shows up as a permanently higher shadow price",
    ylabel="marginal value of grain at the city",
)
print(f"city receives {float(open_state.x['city'][0]):.2f} -> {float(closed_state.x['city'][0]):.2f} grain;"
      f" price {1/float(open_state.x['city'][0]):.3f} -> {1/float(closed_state.x['city'][0]):.3f};"
      f" welfare {t1.welfare[-1]:.3f} -> {t2.welfare[-1]:.3f}")

# %% [markdown]
# ## Takeaways
#
# * A shock invalidates the learned routing policy; **adjoint prices jump
#   instantly** (they are gradients, recomputed each round), while **shares
#   adapt gradually** (they are the learned parameters).
# * Who absorbs a scarcity shock is decided by *utility curvature*: saturating
#   (log) consumers defend their allocation, linear consumers are the shock
#   absorbers.
# * Recovery speed is the learning rate — "market flexibility" is literally a
#   step-size parameter.
# * Embargoes reroute flows and leave a **permanent price premium** equal to
#   the technology gap between routes; with multiplicative updates the closed
#   route cannot revive without explicit exploration mass
#   (`SharesOptimizer(exploration_mass=...)`).

# %% [markdown]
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

# %% [markdown]
# ---

# %% [markdown]
# # 13 — Lagrange multipliers as live scarcity prices
#
# The third face of the price trinity (SPEC §11):
#
# > **backprop adjoints ≈ shadow prices ≈ Lagrange multipliers.**
#
# The `SharesOptimizer` never violates physics — quantities are feasible by
# construction and prices are *adjoints*. The **primal-dual** world works the
# other way around: quantities `q, x, y` and multipliers `λ` are all free
# variables; production and flow-conservation are *constraints* that may be
# temporarily violated, and the multipliers on those constraints converge to…
# the same prices. Temporary infeasibility is disequilibrium trade; the dual
# update is price adjustment.
#
# We verify the equivalence on a small supply chain, then **shock the
# constraint** and watch the multiplier climb to the new scarcity price.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## A one-good supply chain
#
# `source` (endowment 4) → `refinery` (doubles its input) → `consumer`
# (log utility, weight 3). Ground truth from the shares/adjoint world:
# consumer receives $x = 8$, so its shadow price is $3/8 = 0.375$; one unit of
# refinery *input* becomes 2 units of consumer good, so refinery input is worth
# $2 \times 0.375 = 0.75$.

# %%
def build_chain(endowment=4.0):
    graph = mg.EconomyGraph(["stuff"])
    graph.add_node("source", production=mg.FixedResource([endowment]))
    graph.add_node("refinery", production=mg.LinearProduction(np.array([[2.0]])))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LogUtility(input_weights=[3.0]))
    graph.add_edge("source", "refinery")
    graph.add_edge("refinery", "consumer")
    return graph


graph = build_chain()
planner_state = mg.SharesOptimizer(graph, max_steps=3).optimize().states[-1]
adjoints = {node: float(planner_state.input_values[node][0]) for node in graph.nodes}
print("planner adjoints (shadow prices):", adjoints)

# %% [markdown]
# ## The augmented-Lagrangian optimizer discovers the same prices
#
# `AugmentedLagrangianOptimizer` starts from a *feasible-ish* guess with zero
# multipliers and alternates: minimize the augmented Lagrangian in the primal
# variables, then update multipliers with the constraint residuals
# ($\lambda \mathrel{+}= \rho\, r$ — literally "raise the price where the
# constraint binds").
#
# Sign convention: the library writes constraints as
# $x - r - \sum q_{\to} = 0$ with $+\lambda^{in}\cdot(\cdot)$ in the
# Lagrangian, so at the optimum $\lambda^{in} = -\,a$ (minus the adjoint). We
# plot $-\lambda^{in}$ and call it what it is: the price of delivering one
# more unit.

# %%
al = mg.AugmentedLagrangianOptimizer(
    graph, rho=2.0, primal_lr=5e-2, max_outer_steps=60, max_inner_steps=200
)
phase1 = al.optimize()

price_refinery_1 = [-float(s.multipliers["in"]["refinery"][0]) for s in phase1.states]
price_consumer_1 = [-float(s.multipliers["in"]["consumer"][0]) for s in phase1.states]
print(f"AL final prices: refinery {price_refinery_1[-1]:.4f} (adjoint {adjoints['refinery']}),"
      f" consumer {price_consumer_1[-1]:.4f} (adjoint {adjoints['consumer']})")
print(f"AL welfare {phase1.welfare[-1]:.4f} vs planner optimum {3*np.log(8):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
axes[0].plot(price_refinery_1, color="#2563eb", linewidth=2, label=r"$-\lambda^{in}$ refinery")
axes[0].plot(price_consumer_1, color="#059669", linewidth=2, label=r"$-\lambda^{in}$ consumer")
axes[0].axhline(adjoints["refinery"], color="#2563eb", linewidth=1, linestyle=":")
axes[0].axhline(adjoints["consumer"], color="#059669", linewidth=1, linestyle=":")
axes[0].set_title("multipliers converge to the planner's adjoints", loc="left", fontsize=10, fontweight="bold")
axes[0].set_xlabel("outer step")
axes[0].set_ylabel("scarcity price")
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(True, color="#e5e7eb", linewidth=0.8)
axes[1].semilogy(phase1.production_residuals, color="#dc2626", linewidth=2, label="production residual")
axes[1].semilogy(phase1.input_residuals, color="#7c3aed", linewidth=2, label="input-flow residual")
axes[1].set_title("constraint violations -> 0 (feasibility is *earned*)", loc="left", fontsize=10, fontweight="bold")
axes[1].set_xlabel("outer step")
axes[1].legend(frameon=False, fontsize=9)
axes[1].grid(True, color="#e5e7eb", linewidth=0.8)

# %% [markdown]
# Unlike the shares optimizer — feasible at every step — the primal-dual
# economy trades *while the books don't balance*, and the dual updates keep
# raising the price wherever promises exceed deliveries until the plan is
# consistent. Same fixed point, different route to it.
#
# ## The constraint shock
#
# Now halve the endowment (4 → 2) and restart the optimizer **warm from the
# converged primal state**. One honest caveat: `AugmentedLagrangianOptimizer`
# re-initializes multipliers to zero on each `optimize()` call (the base
# `PrimalDualOptimizer` would carry them over from
# `initial_state.multipliers`), so what we watch is the dual variables
# *re-discovering* the price of the tighter constraint — and settling exactly
# 2× higher, as log utility demands ($p \propto 1/x$).

# %%
graph.nodes["source"].production.bundle = graph.goods.bundle([2.0])
planner_after = mg.SharesOptimizer(graph, max_steps=3).optimize().states[-1]
adjoints_after = {node: float(planner_after.input_values[node][0]) for node in graph.nodes}

al2 = mg.AugmentedLagrangianOptimizer(
    graph, rho=2.0, primal_lr=5e-2, max_outer_steps=60, max_inner_steps=200
)
phase2 = al2.optimize(initial_state=phase1.states[-1])

T_SHOCK = len(phase1.states)
price_refinery = price_refinery_1 + [-float(s.multipliers["in"]["refinery"][0]) for s in phase2.states]
price_consumer = price_consumer_1 + [-float(s.multipliers["in"]["consumer"][0]) for s in phase2.states]

ax = viz.plot_shock_response(
    {
        "refinery input price  -λ_in": price_refinery,
        "consumer input price  -λ_in": price_consumer,
    },
    T_SHOCK,
    shock_labels=["endowment halved"],
    title="The multiplier climbs to the new scarcity price",
    ylabel="scarcity price",
)
for value, color in ((adjoints_after["refinery"], "#2563eb"), (adjoints_after["consumer"], "#059669")):
    ax.axhline(value, color=color, linewidth=1, linestyle=":")
print("post-shock planner adjoints:", adjoints_after)
print(f"post-shock AL prices: refinery {price_refinery[-1]:.4f}, consumer {price_consumer[-1]:.4f}")

residuals = list(phase1.input_residuals) + list(phase2.input_residuals)
ax = viz.plot_shock_response(
    {"input-flow residual": residuals},
    T_SHOCK,
    shock_labels=["endowment halved"],
    title="The shock re-opens the constraint gap; dual ascent closes it again",
    ylabel="residual norm",
)
ax.set_yscale("log")

welfare = list(phase1.welfare) + list(phase2.welfare)
ax = viz.plot_shock_response(
    {"welfare": welfare},
    T_SHOCK,
    shock_labels=["endowment halved"],
    title="Welfare across the shock",
    ylabel="welfare",
)
ax.axhline(3 * np.log(4), color="#9ca3af", linewidth=1, linestyle=":")

# %% [markdown]
# ### Price table
#
# | quantity | before | after | ratio |
# |---|---|---|---|
# | consumer intake $x$ | 8 | 4 | ×½ |
# | consumer price ($3/x$) | 0.375 | 0.75 | ×2 |
# | refinery input price | 0.75 | 1.5 | ×2 |
#
# Halving supply exactly doubles every price down the chain — the multiplier
# system rediscovers the whole structure from residuals alone.
#
# ## Takeaways
#
# * **Three algorithm families, one price vector.** DAG backprop (nb 09),
#   implicit adjoints (nb 10), and dual ascent on constraint residuals all
#   converge to the same marginal values.
# * **Multipliers are *earned* prices**: they start at zero and rise while
#   promises are broken (residuals ≠ 0) — the most literal implementation of
#   "prices emerge from disequilibrium" in the library.
# * A constraint shock is a *dual* shock: the primal allocation was still
#   feasible-ish, but its price was wrong; dual ascent repriced it.
# * The primal-dual route permits **temporary infeasibility** — useful when
#   constraints couple many trades (budgets, capacities) and no cheap
#   projection exists (SPEC §11.2).
