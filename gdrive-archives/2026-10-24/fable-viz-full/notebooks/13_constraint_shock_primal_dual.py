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
