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
# # 03 · Production chain — *"prices backpropagate"*
#
# A linear chain
#
# ```
# mine → smelter (×3) → factory (×2) → consumer (values output at 5)
# ```
#
# Quantities flow **forward** through production; the value of the final good
# propagates **backward**. With production gains $f_i'$ along the chain, the
# shadow price of the good entering stage $i$ is
#
# $$p_{\text{stage } i} = f_i' \cdot p_{\text{stage } i+1},$$
#
# the product of every downstream marginal product times the consumer's
# valuation — *literally the chain rule*. This is the first "this is backprop"
# picture: the same graph carries quantities right and prices left.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Build and solve the chain
#
# There is nothing to *route* here (each node has one customer), so a single
# forward/backward pass computes the full price system.

# %%
gains = {"smelter": 3.0, "factory": 2.0}
consumer_weight = 5.0

graph = mg.EconomyGraph(["ore"])
graph.add_node("mine", production=mg.FixedResource([2.0]))
graph.add_node("smelter", production=mg.LinearProduction(np.array([[gains["smelter"]]])))
graph.add_node("factory", production=mg.LinearProduction(np.array([[gains["factory"]]])))
graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[consumer_weight]))
graph.add_edge("mine", "smelter")
graph.add_edge("smelter", "factory")
graph.add_edge("factory", "consumer")

history = mg.SharesOptimizer(graph, max_steps=5).optimize()
state = history.states[-1]

chain = ["mine", "smelter", "factory", "consumer"]
quantities = [float(state.x[node][0]) for node in chain]
prices = [float(state.input_values[node][0]) for node in chain]
print("forward quantities:", dict(zip(chain, quantities)))
print("backward prices   :", dict(zip(chain, prices)))

# %% [markdown]
# ## The same graph twice: forward quantities, backward prices
#
# Left: edge thickness = quantity flowing right. Right: node color = shadow
# price flowing left. The consumer's valuation (5) is amplified by each
# marginal product as it travels upstream: $5 \to 5{\times}2 \to
# 5{\times}2{\times}3$.

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
viz.plot_goods_flow(graph, state, good="ore", ax=axes[0])
axes[0].set_title("FORWARD: quantities flow →", loc="left")
viz.plot_adjoint_graph(graph, state, good="ore", ax=axes[1])
axes[1].set_title("BACKWARD: prices flow ←", loc="left")
plt.show()

# %% [markdown]
# ## Chain rule, node by node
#
# Left: each stage's local marginal product $f_i'(x_i)$ (the "layer Jacobian").
# Right: the shadow price of each stage's *input* is the running product of the
# local derivatives, accumulated from the consumer backwards. The mine doesn't
# appear on the price ladder: `FixedResource` consumes nothing, so its own
# input adjoint is 0 — the ore's value lives at the smelter's input, where the
# ore is actually used.

# %%
local_derivative = {
    "mine": 0.0,  # produces from nothing: no input to value
    "smelter": float(graph.nodes["smelter"].production.jacobian(state.x["smelter"])[0, 0]),
    "factory": float(graph.nodes["factory"].production.jacobian(state.x["factory"])[0, 0]),
    "consumer": consumer_weight,  # marginal utility of the input
}
# the shadow price of the good ENTERING each stage; the mine has no priced
# input (FixedResource consumes nothing), so the ladder starts at the smelter
priced_stages = ["consumer", "factory", "smelter"]
expected = {
    "consumer": consumer_weight,
    "factory": consumer_weight * gains["factory"],
    "smelter": consumer_weight * gains["factory"] * gains["smelter"],
}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
bars = axes[0].bar(chain, [local_derivative[n] for n in chain], color="#0891b2", alpha=0.85)
axes[0].bar_label(bars, fmt="%.1f")
axes[0].set(title="local marginal product / utility  $f_i'(x_i)$", ylabel="derivative")
axes[0].grid(True, axis="y", color="#e5e7eb")

stage_prices = [float(state.input_values[n][0]) for n in priced_stages]
axes[1].plot(priced_stages, stage_prices, "o-", color="#7c3aed", lw=2, ms=7, label="shadow price (adjoint)")
axes[1].plot(priced_stages, [expected[n] for n in priced_stages], "x", color="#dc2626", ms=11, mew=2,
             label="chain-rule product")
axes[1].set(title="price of the input accumulates backward:  5 → 5·2 → 5·2·3",
            xlabel="← backward pass", ylabel="price")
axes[1].legend()
axes[1].grid(True, color="#e5e7eb")
plt.show()

for node in ["consumer", "factory", "smelter"]:
    assert np.isclose(float(state.input_values[node][0]), expected[node]), node
print("✓ shadow prices equal the chain-rule products exactly")

# %% [markdown]
# ## Prices as sensitivities
#
# A price is a derivative: "value of one extra unit *here*". Nudge the mine's
# output by $\varepsilon$ and welfare should rise by $p_{\text{smelter}}
# \cdot \varepsilon = 30\varepsilon$ — the finite-difference check below is the
# same test you would run on a hand-written `backward()`.

# %%
def welfare_with_mine_output(extra):
    g = mg.EconomyGraph(["ore"])
    g.add_node("mine", production=mg.FixedResource([2.0 + extra]))
    g.add_node("smelter", production=mg.LinearProduction(np.array([[gains["smelter"]]])))
    g.add_node("factory", production=mg.LinearProduction(np.array([[gains["factory"]]])))
    g.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[consumer_weight]))
    g.add_edge("mine", "smelter")
    g.add_edge("smelter", "factory")
    g.add_edge("factory", "consumer")
    h = mg.SharesOptimizer(g, max_steps=2).optimize()
    return h.welfare[-1]


epsilon = 1e-4
fd_price = (welfare_with_mine_output(epsilon) - welfare_with_mine_output(0.0)) / epsilon
print(f"finite-difference dW/d(ore at smelter): {fd_price:.4f}")
print(f"adjoint price at smelter             : {prices[chain.index('smelter')]:.4f}")
assert np.isclose(fd_price, expected["smelter"], rtol=1e-5)

# %% [markdown]
# ---
# ### Takeaway
#
# Reverse-mode autodiff and competitive pricing are the same algorithm: both
# push a scalar valuation backward through the computation graph, multiplying
# by local Jacobians. The price of ore *is* $\partial W / \partial\,\text{ore}$.
#
# **Next:** [04 · branching network](04_branching_network_competing_uses.ipynb)
# adds the interesting part — *competition* between downstream uses of the same
# intermediate good.
