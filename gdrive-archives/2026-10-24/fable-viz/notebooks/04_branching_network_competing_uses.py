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
# # 04 · Branching production network — *"competing uses of intermediate goods"*
#
# ```
# iron_mine ──iron──▶ ┌──────┐        ┌ cars       (α = 3)
#                     │ mill │──steel─┼ tools      (α = 2)
# coal_mine ──coal──▶ └──────┘        └ buildings  (α = 1)
# ```
#
# The mill turns iron and coal into steel; three downstream sectors with
# diminishing (log) returns and different utility weights compete for it. The
# optimality condition is the classic market one: **every active use of a
# scarce good earns the same marginal value.** If cars valued steel more than
# tools at the margin, moving a ton from tools to cars would raise welfare —
# so at the optimum the *equilibrium gap*
#
# $$\max_{j:\,q_j>0} a_j \;-\; \min_{j:\,q_j>0} a_j$$
#
# must vanish. This is the cleanest "markets as constrained backprop" demo:
# gradients (prices) flow back through the mill, and the share update enforces
# the equal-marginal-value constraint.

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
# ## Build and optimize the network

# %%
def build_branching(sector_weights, *, iron=8.0, coal=8.0):
    graph = mg.EconomyGraph(["iron", "coal", "steel"])
    graph.add_node("iron_mine", production=mg.FixedResource({"iron": iron}))
    graph.add_node("coal_mine", production=mg.FixedResource({"coal": coal}))
    matrix = np.zeros((3, 3))
    matrix[2, 0] = 0.5  # steel from iron
    matrix[2, 1] = 0.5  # steel from coal
    graph.add_node("mill", production=mg.LinearProduction(matrix))
    for sector, weight in sector_weights.items():
        graph.add_node(sector, production=mg.Sink(), utility=mg.LogUtility(input_weights={"steel": weight}))
        graph.add_edge("mill", sector, allowed_goods=["steel"])
    graph.add_edge("iron_mine", "mill", allowed_goods=["iron"])
    graph.add_edge("coal_mine", "mill", allowed_goods=["coal"])
    return graph


sectors = {"cars": 3.0, "tools": 2.0, "buildings": 1.0}
graph = build_branching(sectors)
viz.plot_graph(graph)
plt.show()

# %%
history = mg.SharesOptimizer(graph, learning_rate=0.2).optimize(max_steps=250)
state = history.states[-1]
steel = graph.goods.index("steel")

steel_prices = {s: float(state.input_values[s][steel]) for s in sectors}
steel_alloc = {s: float(state.x[s][steel]) for s in sectors}
print("steel allocation           :", steel_alloc)
print("marginal value of steel    :", steel_prices)
print("equilibrium gap (max - min):", max(steel_prices.values()) - min(steel_prices.values()))

# %% [markdown]
# ## Shares, equilibrium gap, and the marginal-value heatmap
#
# Left: the mill's steel split converges to the 3:2:1 utility-weight ratio.
# Middle: the equilibrium gap — the spread of marginal values across *active*
# uses — collapses toward zero. Right: the full node × good price matrix; note
# every sector shows the *same* steel value in the final state.

# %%
share_series = {
    s: [float(st.shares[("mill", s)][steel]) for st in history.states] for s in sectors
}
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
axes[0].stackplot(
    range(len(history.states)),
    [share_series[s] for s in sectors],
    labels=list(sectors),
    colors=["#2563eb", "#059669", "#ea580c"],
    alpha=0.85,
)
axes[0].set(title="mill steel shares (stacked)", xlabel="step", ylabel="share", ylim=(0, 1))
axes[0].legend(loc="upper right")

viz.plot_equilibrium_gap(history, ax=axes[1])
axes[1].set_title("equilibrium gap → 0 (active uses equalize)", loc="left")

nodes = list(graph.nodes)
price_matrix = np.array([[float(state.input_values[n][g]) for g in range(graph.n_goods)] for n in nodes])
im = axes[2].imshow(price_matrix, aspect="auto", cmap="viridis")
axes[2].set_xticks(range(graph.n_goods), graph.goods.names)
axes[2].set_yticks(range(len(nodes)), nodes)
axes[2].set_title("marginal-value heatmap (node × good)")
fig.colorbar(im, ax=axes[2], fraction=0.046)
plt.show()

# %% [markdown]
# ## Marginal values converging, sector by sector
#
# The three sectors start with wildly different steel valuations (cars is
# starved relative to its weight, buildings over-served). Reallocation drives
# all three onto one curve — the *price of steel*.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
for sector, color in zip(sectors, ["#2563eb", "#059669", "#ea580c"]):
    series = [float(p[sector][steel]) for p in history.price_histories]
    ax.plot(series, lw=2, color=color, label=sector)
ax.set(title="marginal value of steel by sector", xlabel="step", ylabel="price of steel")
ax.legend()
ax.grid(True, color="#e5e7eb")
plt.show()

gap = max(steel_prices.values()) - min(steel_prices.values())
assert gap < 1e-2, f"active uses should equalize, gap={gap}"

# %% [markdown]
# ## Animation: steel flows re-routing across competing uses

# %%
show_animation(viz.animate_flows(graph, history, good="steel", max_frames=18))

# %% [markdown]
# ## Animation: sector prices converging on the graph

# %%
show_animation(viz.animate_prices(graph, history, good="steel", max_frames=18))

# %% [markdown]
# ---
# ### Takeaway
#
# With branching, the market problem stops being a chain rule exercise and
# becomes *constrained* backprop: prices still flow backward through
# production, but the share simplex at each branching point enforces scarcity,
# and its optimality condition — equal marginal value across active uses — is
# what "the market clears" means in gradient language.
#
# **Next:** [05 · update geometries](05_update_geometry_comparison.ipynb)
# holds the economy fixed and swaps the optimizer: mirror descent vs projected
# gradient vs softmax logits.
