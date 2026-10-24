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
