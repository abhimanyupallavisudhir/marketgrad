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
