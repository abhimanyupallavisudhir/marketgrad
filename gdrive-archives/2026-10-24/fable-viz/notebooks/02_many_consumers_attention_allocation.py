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
# # 02 · One resource, many consumers — *"allocation as soft attention"*
#
# Same economy as [notebook 01](01_split_market_prices_equalize.ipynb), but now
# **30 consumers** with random log-utility weights compete for one resource.
#
# Mirror ascent's multiplicative update
#
# $$s_j^{\text{new}} \propto s_j\,\exp(\eta\,a_j)$$
#
# is **exactly softmax attention over destinations**: $a_j$ (the marginal value
# reported by consumer $j$) plays the role of an attention logit, high-value
# consumers attract flow, and low-value consumers fade out. The analytic
# optimum for log utilities is proportional allocation, $s_j^\* = \alpha_j /
# \sum_k \alpha_k$.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)


# %% [markdown]
# ## 30 consumers with lognormal utility weights

# %%
def build_split(weights, *, total=12.0, good="grain", source="farm"):
    """One resource node feeding many Sink consumers with log utilities."""
    graph = mg.EconomyGraph(mg.Goods([good]))
    graph.add_node(source, production=mg.FixedResource({good: total}))
    for name, weight in weights.items():
        graph.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={good: float(weight)}))
        graph.add_edge(source, name)
    return graph


rng = np.random.default_rng(1)
weights = {f"c{j:02d}": float(w) for j, w in enumerate(rng.lognormal(0.0, 1.8, size=30))}
graph = build_split(weights, total=20.0)

# The mirror step acts on the raw marginal value y_source * a_j; with a large
# resource (y=20) a small learning rate keeps the multiplicative update stable
# and lets us watch the attention distribution sharpen gradually.
optimizer = mg.SharesOptimizer(graph, update_rule="mirror_ascent", learning_rate=0.006, tolerance=1e-13)
history = optimizer.optimize(max_steps=250)

edges = list(graph.edge_ids)
share_matrix = np.array([[float(state.shares[e][0]) for e in edges] for state in history.states])
alphas = np.array([weights[t] for _, t in edges])
optimal_share = alphas / alphas.sum()
order = np.argsort(-share_matrix[-1])
print(f"consumers: {len(edges)}, steps: {len(history.states)}")

# %% [markdown]
# ## The attention map
#
# Each row is one consumer, each column one optimization step, color the share
# of the resource routed there. The distribution starts uniform (everyone gets
# 1/30) and *sharpens* onto high-weight consumers — the same picture you get
# when visualizing an attention head learning where to look.

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
im = axes[0, 0].imshow(
    share_matrix[:, order].T, aspect="auto", origin="lower", cmap="magma",
    extent=(0, len(share_matrix), 0, len(edges)),
)
axes[0, 0].set(title="share of each consumer over time (attention map)",
               xlabel="step", ylabel="consumer (sorted by final share)")
fig.colorbar(im, ax=axes[0, 0], fraction=0.046, label="share")

viz.plot_share_entropy(history, ax=axes[0, 1])
axes[0, 1].set_title("routing entropy falls as attention sharpens", loc="left")

first_prices = np.array([float(history.price_histories[0][t][0]) for _, t in edges])
final_prices = np.array([float(history.states[-1].prices[t][0]) for _, t in edges])
bins = np.geomspace(min(final_prices.min(), first_prices.min()) * 0.5, first_prices.max() * 1.5, 24)
axes[1, 0].hist(first_prices, bins=bins, color="#9ca3af", alpha=0.75, label="step 0 (uniform split)")
axes[1, 0].hist(final_prices, bins=bins, color="#2563eb", alpha=0.85, label="final")
axes[1, 0].set_xscale("log")
axes[1, 0].set(title="marginal-value histogram: wide spread → one price",
               xlabel="marginal value (log scale)", ylabel="# consumers")
axes[1, 0].legend()

axes[1, 1].bar(np.arange(len(edges)) - 0.2, share_matrix[-1][order], width=0.4,
               label="learned", color="#2563eb")
axes[1, 1].bar(np.arange(len(edges)) + 0.2, optimal_share[order], width=0.4,
               label="analytic optimum", color="#dc2626", alpha=0.7)
axes[1, 1].set(title="learned vs analytic allocation", xlabel="consumer (sorted)", ylabel="share")
axes[1, 1].legend()
plt.show()

print(f"max |learned - analytic| share error: {np.max(np.abs(share_matrix[-1] - optimal_share)):.2e}")

# %% [markdown]
# ## Active edges: who stays in the market
#
# With multiplicative updates no share ever hits exactly zero, but low-weight
# consumers decay below any practical threshold — they become *inactive
# destinations*, like attention weights rounding to zero.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for threshold, color in [(1e-2, "#2563eb"), (1e-3, "#059669"), (1e-4, "#7c3aed")]:
    counts = (share_matrix > threshold).sum(axis=1)
    axes[0].plot(counts, color=color, lw=2, label=f"share > {threshold:g}")
axes[0].set(title="number of active destinations over time", xlabel="step", ylabel="# consumers")
axes[0].legend()
axes[0].grid(True, color="#e5e7eb")

axes[1].scatter(alphas, share_matrix[-1], s=26, color="#2563eb", alpha=0.85, zorder=3)
axes[1].plot(np.sort(alphas), np.sort(alphas) / alphas.sum(), "--", color="#dc2626",
             label=r"$s_j = \alpha_j / \sum_k \alpha_k$")
axes[1].set(title="final share vs utility weight", xlabel="utility weight α (log)",
            ylabel="final share (log)", xscale="log", yscale="log")
axes[1].legend()
axes[1].grid(True, color="#e5e7eb")
plt.show()

# %% [markdown]
# ---
# ### Takeaway
#
# With many destinations, market allocation by mirror ascent behaves exactly
# like a softmax attention layer being trained: marginal values are logits,
# shares are attention weights, and "one price for everyone served" is the
# converged attention pattern. The learned allocation matches the analytic
# optimum $s_j \propto \alpha_j$ to numerical precision.
#
# **Next:** [03 · production chain](03_production_chain_backprop_prices.ipynb)
# adds depth — and shows prices *backpropagating* through intermediate goods.
