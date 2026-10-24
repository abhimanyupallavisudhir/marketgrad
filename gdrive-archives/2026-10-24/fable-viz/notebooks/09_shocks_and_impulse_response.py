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
# # 09 · Shocks — *impulse response, revaluation vs adaptation*
#
# Train the branching economy of
# [notebook 04](04_branching_network_competing_uses.ipynb) to its optimum,
# then hit it with shocks. For every shock we separate two responses:
#
# * **instantaneous revaluation** — recompute prices/adjoints at the *old*
#   allocation. This shows *where the shock hurts*: which nodes' marginal
#   values spike or crater before anyone has moved a single ton of steel.
# * **reoptimized response** — let the planner re-route shares to a new
#   equilibrium. This shows *how the economy adapts*.
#
# The gap between the two is the value of being able to reallocate.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz
from marketgrad.algorithms.shares import total_welfare

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)


def build_branching(sector_weights, *, iron=8.0, coal=8.0, sectors=("cars", "tools", "buildings")):
    graph = mg.EconomyGraph(["iron", "coal", "steel"])
    graph.add_node("iron_mine", production=mg.FixedResource({"iron": iron}))
    graph.add_node("coal_mine", production=mg.FixedResource({"coal": coal}))
    matrix = np.zeros((3, 3))
    matrix[2, 0] = 0.5
    matrix[2, 1] = 0.5
    graph.add_node("mill", production=mg.LinearProduction(matrix))
    for sector in sectors:
        graph.add_node(sector, production=mg.Sink(),
                       utility=mg.LogUtility(input_weights={"steel": sector_weights[sector]}))
        graph.add_edge("mill", sector, allowed_goods=["steel"])
    graph.add_edge("iron_mine", "mill", allowed_goods=["iron"])
    graph.add_edge("coal_mine", "mill", allowed_goods=["coal"])
    return graph


# %% [markdown]
# ## Baseline: train to equilibrium

# %%
base_weights = {"cars": 3.0, "tools": 2.0, "buildings": 1.0}
sectors = list(base_weights)

graph0 = build_branching(base_weights)
history0 = mg.SharesOptimizer(graph0, learning_rate=0.2).optimize(max_steps=250)
state0 = history0.states[-1]
shares0 = history0.diagnostics["final_shares"]
steel = graph0.goods.index("steel")
welfare0 = total_welfare(graph0, state0)
prices0 = {s: float(state0.input_values[s][steel]) for s in sectors}
print(f"baseline welfare {welfare0:.4f}, steel prices {prices0}")

# %% [markdown]
# ## Shock 1 — resource: coal endowment −30%
#
# Scarcity with unchanged preferences. Because log utilities keep relative
# marginal values fixed at the old proportions, the *old shares are still
# optimal*: revaluation shows a real welfare loss, and reoptimization cannot
# undo scarcity — the recovery curve is flat. A pure "where it hurts" shock.

# %%
graph_res = build_branching(base_weights, coal=8.0 * 0.7)
opt_res = mg.SharesOptimizer(graph_res, learning_rate=0.2)
state_res_instant = opt_res.backward(opt_res.forward(shares0))
welfare_res_instant = total_welfare(graph_res, state_res_instant)
history_res = opt_res.optimize(initial_shares=graph_res.copy_shares(shares0), max_steps=120)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
viz.plot_shock_response(
    welfare0, history_res.welfare, instant=welfare_res_instant,
    shock_label="coal −30%", title="resource shock: pure scarcity, no reallocation possible", ax=axes[0],
)
prices_res = {s: float(state_res_instant.input_values[s][steel]) for s in sectors}
positions = np.arange(len(sectors))
axes[1].bar(positions - 0.2, [prices0[s] for s in sectors], 0.4, label="before", color="#9ca3af")
axes[1].bar(positions + 0.2, [prices_res[s] for s in sectors], 0.4, label="after (instant)", color="#dc2626")
axes[1].set_xticks(positions, sectors)
axes[1].set(title="steel marginal values: everyone hurts equally", ylabel="price of steel")
axes[1].legend()
axes[1].grid(True, axis="y", color="#e5e7eb")
plt.show()
print(f"resource shock: welfare {welfare0:.3f} → instant {welfare_res_instant:.3f} "
      f"→ reoptimized {history_res.welfare[-1]:.3f}  (reopt ≈ instant: split was already optimal)")

# %% [markdown]
# ## Shock 2 — demand: cars become far more valued (weight 3 → 7)
#
# Preferences change, so the old allocation is now *wrong*. Instant
# revaluation: the cars sector's marginal value spikes far above the others —
# steel is suddenly misallocated. Reoptimization re-routes steel toward cars
# until all three sectors share one price again.

# %%
shock_weights = {"cars": 7.0, "tools": 2.0, "buildings": 1.0}
graph_dem = build_branching(shock_weights)
opt_dem = mg.SharesOptimizer(graph_dem, learning_rate=0.02)
state_dem_instant = opt_dem.backward(opt_dem.forward(shares0))
welfare_dem_instant = total_welfare(graph_dem, state_dem_instant)
history_dem = opt_dem.optimize(initial_shares=graph_dem.copy_shares(shares0), max_steps=600)
state_dem = history_dem.states[-1]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
viz.plot_shock_response(
    welfare0, history_dem.welfare, instant=welfare_dem_instant,
    shock_label="cars 3→7", title="demand shock: reoptimization recovers value", ax=axes[0],
)
axes[0].text(0.30, 0.45, "note: the shock changes the welfare scale itself\n(cars' weight is larger); the recovery slope is the story",
             transform=axes[0].transAxes, fontsize=8, color="#6b7280")

old_alloc = [float(state0.x[s][steel]) for s in sectors]
new_alloc = [float(state_dem.x[s][steel]) for s in sectors]
axes[1].bar(positions - 0.2, old_alloc, 0.4, label="old allocation", color="#2563eb")
axes[1].bar(positions + 0.2, new_alloc, 0.4, label="reoptimized", color="#059669")
axes[1].set_xticks(positions, sectors)
axes[1].set(title="steel is re-routed toward cars", ylabel="steel")
axes[1].legend()
axes[1].grid(True, axis="y", color="#e5e7eb")

price_instant = [float(state_dem_instant.input_values[s][steel]) for s in sectors]
price_reopt = [float(state_dem.input_values[s][steel]) for s in sectors]
axes[2].bar(positions - 0.2, price_instant, 0.4, label="instant revaluation", color="#ea580c")
axes[2].bar(positions + 0.2, price_reopt, 0.4, label="after reoptimization", color="#7c3aed")
axes[2].set_xticks(positions, sectors)
axes[2].set(title="cars' price spikes, then re-equalizes", ylabel="price of steel")
axes[2].legend()
axes[2].grid(True, axis="y", color="#e5e7eb")
plt.show()

# %% [markdown]
# ### Price impulse response
#
# The full backprop-through-time picture: each sector's marginal value of
# steel over the reoptimization, starting from the revaluation spike. This is
# the market analogue of watching gradients relax after a distribution shift.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for sector, color in zip(sectors, ["#2563eb", "#059669", "#ea580c"]):
    series = [price_instant[sectors.index(sector)]] + [float(p[sector][steel]) for p in history_dem.price_histories]
    axes[0].plot(series, lw=2, color=color, label=sector)
axes[0].set(title="impulse response: marginal value of steel", xlabel="reoptimization step", ylabel="price")
axes[0].legend()
axes[0].grid(True, color="#e5e7eb")

for sector, color in zip(sectors, ["#2563eb", "#059669", "#ea580c"]):
    series = [old_alloc[sectors.index(sector)]] + [float(s.x[sector][steel]) for s in history_dem.states]
    axes[1].plot(series, lw=2, color=color, label=sector)
axes[1].set(title="impulse response: steel allocation", xlabel="reoptimization step", ylabel="steel")
axes[1].legend()
axes[1].grid(True, color="#e5e7eb")
plt.show()

# %% [markdown]
# ### Where did the shock land? Most-affected nodes
#
# The instantaneous jump in each node's steel valuation, |Δprice|, ranks who
# feels the demand shock before any adaptation happens.

# %%
all_nodes = list(graph_dem.nodes)
delta = {
    n: abs(float(state_dem_instant.input_values[n][steel]) - float(state0.input_values[n][steel]))
    for n in all_nodes
}
ranked = sorted(delta, key=delta.get, reverse=True)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
bars = ax.barh([n for n in ranked[::-1]], [delta[n] for n in ranked[::-1]], color="#dc2626", alpha=0.85)
ax.bar_label(bars, fmt="%.2f", fontsize=8)
ax.set(title="most affected nodes: |Δ marginal value of steel| at impact", xlabel="|Δ price|")
ax.grid(True, axis="x", color="#e5e7eb")
plt.show()

# %% [markdown]
# ## Shock 3 — edge: a trade route disappears
#
# Remove the mill→buildings route entirely (embargo, broken rail). The
# planner renormalizes the surviving shares and re-equalizes prices across the
# two remaining uses. An edge shock *redistributes* rather than destroys: the
# steel that used to serve buildings is absorbed by cars and tools, whose
# welfare **rises** — while buildings loses everything. Whether "total
# welfare" falls depends entirely on whether the cut-off sector still counts
# in your ledger.

# %%
graph_edge = build_branching(base_weights, sectors=("cars", "tools"))
surviving = {edge_id: shares0[edge_id] for edge_id in graph_edge.edge_ids if edge_id in shares0}
opt_edge = mg.SharesOptimizer(graph_edge, learning_rate=0.2)
history_edge = opt_edge.optimize(initial_shares=graph_edge.copy_shares(surviving), max_steps=120)
state_edge = history_edge.states[-1]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
viz.plot_goods_flow(graph0, state0, good="steel", ax=axes[0])
axes[0].set_title("before: three routes", loc="left")
viz.plot_goods_flow(graph_edge, state_edge, good="steel", ax=axes[1])
axes[1].set_title("after: mill→buildings removed, flows re-balance", loc="left")
plt.show()

survivors_before = sum(base_weights[s] * np.log(float(state0.x[s][steel])) for s in ("cars", "tools"))
buildings_before = base_weights["buildings"] * np.log(float(state0.x["buildings"][steel]))
print(f"cars+tools welfare : {survivors_before:.3f} before → {history_edge.welfare[-1]:.3f} after "
      "(survivors gain by absorbing the stranded steel)")
print(f"buildings welfare  : {buildings_before:.3f} before → -∞ after (its consumption is cut to zero)")
print("steel allocation after:", {s: round(float(state_edge.x[s][steel]), 3) for s in ("cars", "tools")})

# %% [markdown]
# ---
# ### Takeaway
#
# Prices answer two different questions about a shock. Recomputed at the old
# allocation they are a *damage report* — the gradient of welfare at the point
# where the disturbance landed. Recomputed at the new optimum they are a
# *forecast* of the adapted economy. Watching the impulse response between the
# two is watching the optimizer descend after a distribution shift — and for
# shocks that only change scarcity (not preferences), there may be nothing to
# adapt at all.
#
# **A warning for what's ahead:** all these recoveries were smooth because the
# branching economy is *convex*. [Notebook 12](12_bifurcation_and_hysteresis.ipynb)
# shows a shock knocking a **cyclic** economy out of its basin — where
# removing the shock does *not* bring the economy back.
#
# **Next:** [10 · neural-network analogy](10_neural_network_exact_analogy.ipynb)
# makes the backprop correspondence exact, number by number.
