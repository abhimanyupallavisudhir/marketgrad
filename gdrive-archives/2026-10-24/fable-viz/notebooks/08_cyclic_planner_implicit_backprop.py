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
# # 08 · Cyclic planner optimization — *inner equilibrium, outer learning*
#
# Now put **decisions inside a cycle**. A coal deposit feeds a smelter that
# turns coal into steel; a refinery turns steel back into coal — a genuine
# `steel ⇄ coal` loop. A household values both goods. Two share vectors are
# learned:
#
# * the **smelter** splits its steel between the refinery (feedback) and the
#   household (consumption);
# * the **refinery** splits its coal between the smelter (feedback) and the
#   household.
#
# Each *outer* step now contains an *inner* solve:
#
# ```
# shares s ──▶ cyclic fixed point x*(s) ──▶ implicit adjoint prices λ(s) ──▶ mirror update
# ```
#
# The prices come from solving $(I - J^\top)\lambda = \nabla U$ — the adjoint
# (implicit differentiation) equation of the equilibrium map. In ML terms this
# is a planner backpropagating through an *implicit layer* (deep-equilibrium
# model); in economics it is valuing goods consistently around a production
# loop.

# %%
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import HTML

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)


def show_animation(anim):
    html = anim.to_jshtml(default_mode="loop")
    plt.close("all")
    return HTML(html)


# %% [markdown]
# ## The looped economy

# %%
graph = mg.EconomyGraph(["steel", "coal"])
graph.add_node("deposit", production=mg.FixedResource({"coal": 5.0}))
graph.add_node("smelter", production=mg.LinearProduction(np.array([[0.0, 0.9], [0.0, 0.0]])))  # steel = 0.9 coal
graph.add_node("refinery", production=mg.LinearProduction(np.array([[0.0, 0.0], [0.8, 0.0]])))  # coal = 0.8 steel
graph.add_node("household", production=mg.Sink(), utility=mg.LogUtility(input_weights={"steel": 1.0, "coal": 1.0}))
graph.add_edge("deposit", "smelter", allowed_goods=["coal"])
graph.add_edge("refinery", "smelter", allowed_goods=["coal"])  # coal feedback into the loop
graph.add_edge("smelter", "refinery", allowed_goods=["steel"])
graph.add_edge("smelter", "household", allowed_goods=["steel"])
graph.add_edge("refinery", "household", allowed_goods=["coal"])
print("acyclic?", graph.is_acyclic())

viz.plot_graph(graph)
plt.show()

# %%
optimizer = mg.SharesOptimizer(graph, cyclic_mode="equilibrium", learning_rate=0.08)
history = optimizer.optimize(max_steps=200)
state = history.states[-1]
steel, coal = graph.goods.index("steel"), graph.goods.index("coal")

print("steps:", len(history.states))
print("smelter steel split :", {f"->{t}": round(float(history.diagnostics['final_shares'][(s, t)][steel]), 3)
                                for (s, t) in graph.edge_ids if s == "smelter"})
print("refinery coal split :", {f"->{t}": round(float(history.diagnostics['final_shares'][(s, t)][coal]), 3)
                                for (s, t) in graph.edge_ids if s == "refinery"})
print("household bundle    :", {graph.goods.names[k]: round(float(state.x["household"][k]), 3) for k in (steel, coal)})

# %% [markdown]
# ## Outer learning wrapped around inner equilibration
#
# Left: outer welfare per share update. Middle: the *inner* fixed-point
# residual after each outer step's forward solve — the sawtooth is the
# warm-started iterative solver being re-run to tolerance after every share
# change. Right: the adjoint-equation residual; the price system is solved
# *directly*, so its residual sits at machine precision (~1e-17) — a noise
# floor, plotted as dots. The planner is only as good as its inner solvers —
# these two panels are the health check.

# %%
forward_residuals = [float(s.diagnostics.get("forward_residual_norm", np.nan)) for s in history.states]
adjoint_residuals = [float(s.diagnostics.get("adjoint_residual_norm", np.nan)) for s in history.states]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
viz.plot_welfare(history, ax=axes[0])
axes[0].set_title("outer welfare per share update", loc="left")
axes[1].semilogy(np.array(forward_residuals) + 1e-18, color="#ea580c", lw=2)
axes[1].set(title="inner fixed-point residual per outer step", xlabel="outer step")
axes[1].grid(True, color="#e5e7eb")
axes[2].semilogy(np.array(adjoint_residuals) + 1e-18, ".", ms=4, color="#7c3aed", alpha=0.7)
axes[2].set(title="adjoint residual: machine precision (direct solve)", xlabel="outer step")
axes[2].grid(True, color="#e5e7eb")
plt.show()

# %% [markdown]
# ## Learned shares and equilibrium quantities
#
# The round-trip gain of the loop is $0.9 \times 0.8 = 0.72 < 1$: a unit of
# coal sent around the cycle comes back as 0.72 units. The implicit prices
# discover this — the refinery→smelter *feedback* share is driven to zero,
# while the smelter→refinery edge survives as a one-way **conversion** chain
# (steel → coal) because the household wants both goods. The planner learns
# not just how to route, but *which parts of the cycle deserve to exist*.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
viz.plot_shares_over_time(history, "smelter", good=steel, ax=axes[0])
axes[0].set_title("smelter steel: feedback vs household", loc="left")
viz.plot_shares_over_time(history, "refinery", good=coal, ax=axes[1])
axes[1].set_title("refinery coal: feedback vs household", loc="left")
household_steel = [float(s.x["household"][steel]) for s in history.states]
household_coal = [float(s.x["household"][coal]) for s in history.states]
loop_steel = [float(s.x["refinery"][steel]) for s in history.states]
axes[2].plot(household_steel, lw=2, color="#2563eb", label="household steel")
axes[2].plot(household_coal, lw=2, color="#dc2626", label="household coal")
axes[2].plot(loop_steel, lw=2, color="#9ca3af", ls="--", label="steel converted to coal")
axes[2].set(title="equilibrium quantities per outer step", xlabel="outer step", ylabel="quantity")
axes[2].legend()
axes[2].grid(True, color="#e5e7eb")
plt.show()

# %% [markdown]
# ## Prices on the graph and through time
#
# Left pair: equilibrium shadow prices of steel and coal at every node — the
# implicit-adjoint solution laid over the loop. Right: the full price history
# as a heatmap (node × step) for steel; prices move most early, while the
# planner is still re-routing.

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
viz.plot_price_graph(graph, state, good="steel", ax=axes[0])
axes[0].set_title("equilibrium steel prices", loc="left")
viz.plot_price_graph(graph, state, good="coal", ax=axes[1])
axes[1].set_title("equilibrium coal prices", loc="left")

nodes = list(graph.nodes)
steel_price_history = np.array([[float(p[n][steel]) for n in nodes] for p in history.price_histories])
im = axes[2].imshow(steel_price_history.T, aspect="auto", cmap="magma", origin="lower")
axes[2].set_xticks([])
axes[2].set_yticks(range(len(nodes)), nodes)
axes[2].set(title="steel price by node over outer steps", xlabel="outer step")
fig.colorbar(im, ax=axes[2], fraction=0.046, label="price")
plt.show()

# %% [markdown]
# ## Animation: goods circulating while the planner learns
#
# Watch both flows at once: steel circulating forward around the loop, and the
# household's deliveries growing as the shares converge.

# %%
show_animation(viz.animate_flows(graph, history, good="steel", max_frames=16))

# %%
show_animation(viz.animate_flows(graph, history, good="coal", max_frames=16))

# %% [markdown]
# ---
# ### Takeaway
#
# With cycles, "forward pass" means *solve the economy to equilibrium* and
# "backward pass" means *solve the adjoint equation through that equilibrium*
# — exactly the structure of implicit differentiation / deep-equilibrium
# layers. The outer mirror ascent neither knows nor cares: it just follows
# prices, and the residual plots certify that those prices were computed
# consistently around the loop.
#
# **Next:** [09 · shocks](09_shocks_and_impulse_response.ipynb) hits trained
# economies with disturbances and separates *where it hurts* (revaluation)
# from *how it adapts* (reoptimization).
