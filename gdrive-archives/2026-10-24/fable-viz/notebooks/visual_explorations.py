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
# # marketgrad · visual explorations — all twelve in one notebook
#
# The compendium edition: every notebook of the series concatenated in
# reading order. Each section is self-contained (imports and helpers are
# repeated where a section needs them), so you can also run any section
# on its own. The individual notebooks live alongside this file.
#
# - 01 · One resource, two consumers — *"prices equalize"*
# - 02 · One resource, many consumers — *"allocation as soft attention"*
# - 03 · Production chain — *"prices backpropagate"*
# - 04 · Branching production network — *"competing uses of intermediate goods"*
# - 05 · Update geometries — *mirror descent vs projected gradient vs softmax logits*
# - 06 · Cyclic linear economy — *"when feedback is stable"*
# - 07 · Cyclic *nonlinear* economy — *basins of attraction*
# - 08 · Cyclic planner optimization — *inner equilibrium, outer learning*
# - 09 · Shocks — *impulse response, revaluation vs adaptation*
# - 10 · Neural-network analogy — *price propagation **is** backprop*
# - 11 · Welfare landscapes & optimizer paths
# - 12 · Bifurcation & hysteresis — *why recovery needs a big enough push*


# %% [markdown]
# ---

# %% [markdown]
# # 01 · One resource, two consumers — *"prices equalize"*
#
# The simplest possible market in [`marketgrad`](../README.md): a farm produces
# 10 units of grain and must split it between Alice and Bob, who value grain
# logarithmically,
#
# $$U_A(x)=\alpha_A\log x,\qquad U_B(x)=\alpha_B\log x,
# \qquad \alpha_A=1,\ \alpha_B=2.$$
#
# The planner's only decision is the routing share $s_A+s_B=1$. Every
# optimization step has the same three phases as a step of neural-network
# training:
#
# 1. **forward** — route grain along the shares, compute consumption;
# 2. **backward** — compute each consumer's marginal value
#    $U_j'(x_j)=\alpha_j/x_j$, the **shadow price** of grain at that consumer;
# 3. **update** — entropic mirror ascent shifts share toward whoever has the
#    higher price.
#
# **What to look for:** the two marginal values converge to a single number —
# *the* price of grain — and exactly at that point the allocation is optimal,
# with $x_j\propto\alpha_j$. Price convergence *is* the optimality condition.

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
    """Render a FuncAnimation inline without leaving a duplicate static frame."""
    html = anim.to_jshtml(default_mode="loop")
    plt.close("all")
    return HTML(html)


# %% [markdown]
# ## The economy

# %%
graph = mg.EconomyGraph(mg.Goods(["grain"]))
graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
graph.add_node("alice", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 1.0}))
graph.add_node("bob", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 2.0}))
graph.add_edge("farm", "alice")
graph.add_edge("farm", "bob")

viz.plot_graph(graph)
plt.show()

# %% [markdown]
# ## Optimize the split with mirror ascent

# %%
optimizer = mg.SharesOptimizer(graph, update_rule="mirror_ascent", learning_rate=0.15)
history = optimizer.optimize(max_steps=120)
final = history.states[-1]

shares = {f"{s}->{t}": float(v[0]) for (s, t), v in history.diagnostics["final_shares"].items()}
print("final shares    :", shares)
print("final grain     :", {k: float(v[0]) for k, v in final.x.items() if k != "farm"})
print("final prices    :", {k: float(v[0]) for k, v in final.prices.items() if k != "farm"})
print("analytic optimum: alice 10/3 =", 10 / 3, " bob 20/3 =", 20 / 3)

# %% [markdown]
# ## Shares, prices, and welfare over optimization steps
#
# Left: the routing shares drift from the 50/50 initialization to the optimal
# 1/3–2/3 split. Middle: Alice's marginal value starts *low* (she is over-served
# at 50/50) and Bob's starts high; mirror ascent routes grain toward the higher
# price until the two curves meet. Right: welfare climbs monotonically to its
# maximum.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
viz.plot_shares_over_time(history, "farm", good=0, ax=axes[0])
axes[0].set_title("routing shares converge", loc="left")
for name, color in (("alice", "#2563eb"), ("bob", "#dc2626")):
    axes[1].plot([float(p[name][0]) for p in history.price_histories], lw=2, color=color, label=name)
axes[1].set_title("marginal values (prices) equalize", loc="left", fontweight="bold")
axes[1].set(xlabel="step", ylabel="marginal value")
axes[1].legend(frameon=False)
axes[1].grid(True, color="#e5e7eb")
viz.plot_welfare(history, ax=axes[2])
axes[2].set_title("welfare increases", loc="left")
plt.show()

# %% [markdown]
# The gap between the two consumers' marginal values is the "distance from
# equilibrium" — and it is exactly the quantity the optimizer's gradient is
# built from. Watch it close:

# %%
prices_alice = [float(p["alice"][0]) for p in history.price_histories]
prices_bob = [float(p["bob"][0]) for p in history.price_histories]
allocation_alice = [float(s.x["alice"][0]) for s in history.states]
allocation_bob = [float(s.x["bob"][0]) for s in history.states]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].semilogy(np.abs(np.array(prices_alice) - np.array(prices_bob)), color="#7c3aed", lw=2)
axes[0].set(title="price gap  $|U_A'(x_A) - U_B'(x_B)|$  (log scale)", xlabel="step")
axes[0].grid(True, color="#e5e7eb")
axes[1].plot(allocation_alice, label="alice", color="#2563eb", lw=2)
axes[1].plot(allocation_bob, label="bob", color="#dc2626", lw=2)
axes[1].axhline(10 / 3, ls=":", color="#2563eb")
axes[1].axhline(20 / 3, ls=":", color="#dc2626")
axes[1].set(title="allocation vs analytic optimum (dotted)", xlabel="step", ylabel="grain")
axes[1].legend()
axes[1].grid(True, color="#e5e7eb")
plt.show()

assert abs(prices_alice[-1] - prices_bob[-1]) < 1e-3, "prices should equalize"

# %% [markdown]
# ## Animation: flow shifts toward the higher-value consumer
#
# Edge thickness is the routed quantity. The farm→bob edge fattens frame by
# frame while farm→alice thins, settling at the 1/3–2/3 optimum.

# %%
show_animation(viz.animate_flows(graph, history, good="grain", max_frames=18))

# %% [markdown]
# ## Animation: the two shadow prices converging
#
# Node color is each node's marginal value of grain. Alice and Bob start with
# very different colors (prices) and end identical — the visual signature of
# equilibrium.

# %%
show_animation(viz.animate_prices(graph, history, good="grain", max_frames=18))

# %% [markdown]
# ---
# ### Takeaway
#
# *Prices equalizing* and *the allocation becoming optimal* are the same event
# seen from two sides. Mirror ascent learned the optimum by gradually shifting
# shares toward the higher-marginal-value consumer — the market analogue of
# gradient ascent on welfare.
#
# **Next:** [02 · many consumers](02_many_consumers_attention_allocation.ipynb)
# scales this from 2 consumers to 30 and shows the update is literally *softmax
# attention over destinations*.


# %% [markdown]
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


# %% [markdown]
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


# %% [markdown]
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


# %% [markdown]
# ---

# %% [markdown]
# # 05 · Update geometries — *mirror descent vs projected gradient vs softmax logits*
#
# Routing shares live on a **simplex**, and the simplex is not
# Euclidean-friendly. This notebook holds the economy fixed (an 8-consumer
# split with known optimum) and swaps only the *update rule*:
#
# | rule | update | geometry |
# |---|---|---|
# | **mirror ascent** | $s_j \propto s_j e^{\eta a_j}$ | entropic / multiplicative — stays strictly interior |
# | **projected gradient** | $s \leftarrow \Pi_\Delta(s + \eta a)$ | Euclidean — can snap shares to exactly 0 |
# | **softmax logits** | $\theta_j \mathrel{+}= \eta\, \partial W/\partial \theta_j$, $s = \mathrm{softmax}(\theta)$ | reparameterized — smooth but revives dead shares slowly |
#
# Each method gets the largest learning rate at which it is well-behaved; we
# also run projected gradient at the *same* step the others tolerate, as a
# cautionary tale.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)


def build_split(weights, *, total=12.0, good="grain", source="farm"):
    graph = mg.EconomyGraph(mg.Goods([good]))
    graph.add_node(source, production=mg.FixedResource({good: total}))
    for name, weight in weights.items():
        graph.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={good: float(weight)}))
        graph.add_edge(source, name)
    return graph


# %% [markdown]
# ## Run the same problem under each geometry

# %%
rng = np.random.default_rng(3)
weights = {f"c{j}": float(w) for j, w in enumerate(rng.uniform(0.7, 2.2, size=8))}
graph = build_split(weights, total=4.0)
edges = list(graph.edge_ids)
alphas = np.array([weights[t] for _, t in edges])
optimal_share = alphas / alphas.sum()

configs = [
    ("mirror_ascent", 0.05, "mirror (η=0.05)", "#2563eb"),
    ("softmax_logits", 0.05, "softmax (η=0.05)", "#059669"),
    ("projected_gradient", 0.01, "projected (η=0.01)", "#dc2626"),
]
histories = {
    label: mg.SharesOptimizer(graph, update_rule=rule, learning_rate=lr).optimize(max_steps=500)
    for rule, lr, label, _ in configs
}
# cautionary run: projected gradient with the step the others tolerate
unstable = mg.SharesOptimizer(graph, update_rule="projected_gradient", learning_rate=0.05).optimize(max_steps=500)


def share_matrix(history):
    return np.array([[float(state.shares[e][0]) for e in edges] for state in history.states])


def entropies(history):
    p = np.clip(share_matrix(history), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def dist_to_opt(history):
    return np.linalg.norm(share_matrix(history) - optimal_share, axis=1)


def active_counts(history, threshold=1e-3):
    return (share_matrix(history) > threshold).sum(axis=1)


for label, history in histories.items():
    print(f"{label:>20}: steps {len(history.states):>3}  final welfare {history.welfare[-1]:.6f}"
          f"  dist to optimum {dist_to_opt(history)[-1]:.2e}")
print(f"{'projected (η=0.05)':>20}: steps {len(unstable.states):>3}  final welfare {unstable.welfare[-1]:.6f}"
      f"  dist to optimum {np.linalg.norm(share_matrix(unstable)[-1] - optimal_share):.2e}  ← unstable")

# %% [markdown]
# ## Six diagnostics, one economy
#
# All stable runs reach the optimum, but *how* they travel differs: mirror
# ascent moves smoothly inside the simplex; projected gradient (small step)
# takes straighter, harsher paths and can zero out shares; the softmax
# parameterization converges but reshapes the distribution differently. The
# dashed red line is projected gradient at the mirror-sized step — every step
# it hurls the whole simplex onto a single corner and then hops to another,
# a winner-take-all limit cycle that never converges.

# %%
fig, axes = plt.subplots(2, 3, figsize=(17, 8.5), constrained_layout=True)
for (rule, lr, label, color) in configs:
    axes[0, 0].plot(histories[label].welfare, color=color, lw=2, label=label)
axes[0, 0].plot(unstable.welfare, color="#dc2626", ls="--", lw=1.2, alpha=0.8, label="projected (η=0.05)")
axes[0, 0].set(title="welfare vs step", xlabel="step", ylabel="welfare")

for (rule, lr, label, color) in configs:
    axes[0, 1].semilogy(np.array(histories[label].equilibrium_gaps) + 1e-16, color=color, label=label)
    axes[0, 2].plot(entropies(histories[label]), color=color, label=label)
    axes[1, 0].semilogy(dist_to_opt(histories[label]) + 1e-12, color=color, label=label)
    axes[1, 1].plot(active_counts(histories[label]), color=color, label=label)
axes[0, 1].set(title="equilibrium gap vs step (log)", xlabel="step")
axes[0, 2].set(title="share entropy vs step", xlabel="step")
axes[1, 0].set(title="distance to known optimum (log)", xlabel="step")
axes[1, 1].plot(active_counts(unstable), color="#dc2626", ls="--", label="projected (η=0.05) — corner-hopping")
axes[1, 1].set(title="# active edges (projected snaps to a corner)", xlabel="step", ylim=(0, len(edges) + 0.5))

order = np.argsort(-optimal_share)
positions = np.arange(len(edges))
bar_width = 0.2
for offset, ((rule, lr, label, color)) in zip((-1.5, -0.5, 0.5), configs):
    axes[1, 2].bar(positions + offset * bar_width, share_matrix(histories[label])[-1][order],
                   bar_width, color=color, label=label)
axes[1, 2].bar(positions + 1.5 * bar_width, optimal_share[order], bar_width,
               color="#111827", alpha=0.55, label="analytic optimum")
axes[1, 2].set(title="final shares vs optimum", xlabel="consumer (sorted)", ylabel="share")

for ax in axes.flat:
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, color="#e5e7eb")
plt.show()

# %% [markdown]
# ## Why the failure mode matters
#
# Projected gradient with too large a step doesn't diverge — it does something
# sneakier. Log-utility marginal values explode on starved consumers, so the
# Euclidean step is enormous and the projection lands the *entire* budget on
# one destination. Next step that destination is over-served, everyone else's
# marginal value has blown up, and the whole budget slams onto a different
# corner — a winner-take-all limit cycle (the oscillating dashed welfare band
# above). Mirror ascent cannot do this: its update is *multiplicative*, so no
# single step can hand the whole simplex to one destination, and shares shrink
# geometrically without ever hitting the boundary.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True, constrained_layout=True)
for ax, (history, name) in zip(
    axes,
    [(histories["mirror (η=0.05)"], "mirror ascent (η=0.05)"),
     (unstable, "projected gradient (η=0.05), first 80 steps")],
):
    matrix = share_matrix(history)[:80]
    for j in range(matrix.shape[1]):
        ax.plot(matrix[:, j], lw=1.3)
    ax.set(title=f"every share trajectory — {name}", xlabel="step", ylabel="share", ylim=(-0.03, 1.03))
    ax.grid(True, color="#e5e7eb")
plt.show()

stable_final = dist_to_opt(histories["mirror (η=0.05)"])[-1]
assert stable_final < 1e-3, "mirror ascent should reach the optimum"

# %% [markdown]
# ---
# ### Takeaway
#
# The economy defines the *gradient*; the geometry defines the *optimizer*.
# Entropic mirror ascent is the natural geometry for markets (multiplicative,
# interior, scale-free in marginal values) — the same reason exponentiated
# gradient and softmax attention are natural in ML. This diagnostic panel is
# worth rerunning whenever you change the optimizer design.
#
# **Next:** [06 · linear cycles](06_linear_cycle_stability.ipynb) leaves DAGs
# behind: production loops mean the forward pass itself becomes a fixed-point
# problem.


# %% [markdown]
# ---

# %% [markdown]
# # 06 · Cyclic linear economy — *"when feedback is stable"*
#
# Real economies contain loops: steel is needed to mine coal, and coal is
# needed to make steel. The forward pass is no longer a topological sweep — it
# is a **fixed-point equation**
#
# $$x = r + A x,\qquad
#   A = \begin{pmatrix} 0 & a_{sc} \\ a_{cs} & 0 \end{pmatrix},$$
#
# where $r$ is the exogenous resource injection and $A$ the input-output
# coupling ($a_{sc}$ = steel needed per unit of coal, $a_{cs}$ = coal needed
# per unit of steel). Simultaneous (Picard) iteration $x_{k+1} = r + A x_k$
# converges iff the **spectral radius** $\rho(A) = \sqrt{a_{sc} a_{cs}} < 1$ —
# the economics of "is the loop self-sustaining or explosive" and the numerics
# of "does my solver converge" are the same condition. (Leontief would call
# $(I-A)^{-1}$ the total-requirements matrix; ML would call this an RNN
# stability condition.)

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
from marketgrad import diagnostics as dg

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## Picard iteration in three regimes

# %%
r_vec = np.array([2.0, 1.0])  # exogenous [steel, coal] injection


def coupling(a_sc, a_cs):
    return np.array([[0.0, a_sc], [a_cs, 0.0]])


def picard(A, r, x0, steps=40):
    xs = [np.asarray(x0, float)]
    for _ in range(steps):
        xs.append(r + A @ xs[-1])
    return np.array(xs)


cases = {
    "stable ρ=0.5": coupling(0.5, 0.5),
    "near-critical ρ=0.98": coupling(0.98, 0.98),
    "unstable ρ=1.2": coupling(1.2, 1.2),
}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
for (name, A), color in zip(cases.items(), ["#059669", "#ea580c", "#dc2626"]):
    trajectory = picard(A, r_vec, [0.0, 0.0], steps=300)
    residual = np.linalg.norm(np.diff(trajectory[:41], axis=0), axis=1)
    axes[0].semilogy(residual + 1e-18, color=color, lw=2, label=name)
    axes[1].plot(trajectory[:, 0], color=color, lw=2, label=f"steel ({name})")
    if np.sqrt(A[0, 1] * A[1, 0]) < 1:
        x_star = np.linalg.solve(np.eye(2) - A, r_vec)
        axes[1].axhline(x_star[0], color=color, ls=":", lw=1.2)
        axes[1].annotate(f"  $x^*={x_star[0]:.1f}$", (300, x_star[0]), fontsize=8, color=color,
                         xytext=(-40, 5), textcoords="offset points")
axes[0].set(title="fixed-point residual  $\\|x_{k+1}-x_k\\|$", xlabel="iteration")
axes[1].set(title="steel quantity trajectory (dotted = analytic fixed point)", xlabel="iteration", ylim=(0, 85))
for ax in axes:
    ax.legend(fontsize=8)
    ax.grid(True, color="#e5e7eb")
plt.show()

# %% [markdown]
# For $\rho<1$ the residual decays geometrically at rate $\rho$; at
# $\rho\approx 1$ the fixed point still exists but sits far away
# ($x^* = (I-A)^{-1} r$ blows up as $\rho \to 1$) and the crawl toward it takes
# hundreds of iterations; for $\rho>1$ the loop is a Ponzi scheme — each unit
# of steel demands more coal which demands more steel, and quantities diverge.
#
# ## The stability landscape over the two coupling parameters
#
# Left: $\rho(A)=\sqrt{a_{sc}a_{cs}}$ with the stability edge in black.
# Right: *measured* convergence speed — iterations until the residual drops
# below $10^{-8}$, on a log color scale (grey = no convergence within 5000
# iterations). The measured edge matches the analytic one, and the log-scale
# banding shows convergence time blowing up like $1/(1-\rho)$ as the boundary
# is approached.

# %%
grid = np.linspace(0.05, 1.6, 60)
A_sc, A_cs = np.meshgrid(grid, grid)
rho = np.sqrt(A_sc * A_cs)

max_iterations = 5000
steel = np.zeros_like(A_sc)
coal = np.zeros_like(A_cs)
iters = np.full(A_sc.shape, np.nan)
active = np.ones(A_sc.shape, dtype=bool)
with np.errstate(over="ignore", invalid="ignore"):
    for k in range(1, max_iterations + 1):
        new_steel = r_vec[0] + A_sc * coal
        new_coal = r_vec[1] + A_cs * steel
        delta = np.hypot(new_steel - steel, new_coal - coal)
        converged_now = active & (delta < 1e-8)
        iters[converged_now] = k
        active &= ~converged_now
        steel, coal = new_steel, new_coal
        if not active.any():
            break

from matplotlib.colors import LogNorm

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), constrained_layout=True)
im0 = axes[0].pcolormesh(A_sc, A_cs, np.clip(rho, 0, 2), cmap="RdYlGn_r", shading="auto")
axes[0].contour(A_sc, A_cs, rho, levels=[1.0], colors="k", linewidths=2)
axes[0].set(title="spectral radius ρ(A)  (black = stability edge)",
            xlabel="steel per unit coal  $a_{sc}$", ylabel="coal per unit steel  $a_{cs}$")
fig.colorbar(im0, ax=axes[0], fraction=0.046, label="ρ(A)")

cmap_iters = plt.get_cmap("viridis").copy()
cmap_iters.set_bad("#d1d5db")
im1 = axes[1].pcolormesh(A_sc, A_cs, np.ma.masked_invalid(iters), cmap=cmap_iters,
                         norm=LogNorm(vmin=10, vmax=max_iterations), shading="auto")
axes[1].contour(A_sc, A_cs, rho, levels=[1.0], colors="#dc2626", linewidths=2, linestyles="--")
axes[1].set(title="iterations to converge, log scale (grey = divergent; red = ρ=1)",
            xlabel="steel per unit coal  $a_{sc}$", ylabel="coal per unit steel  $a_{cs}$")
fig.colorbar(im1, ax=axes[1], fraction=0.046, label="iterations")
plt.show()

# %% [markdown]
# ## The same economy as a marketgrad graph
#
# `marketgrad` solves cyclic economies with damped Picard iteration and reports
# the spectral radius through its stability diagnostics — the notebook's toy
# math and the library's solver agree on all three regimes.

# %%
for name, A in cases.items():
    graph = mg.EconomyGraph(["steel", "coal"])
    graph.add_node("economy", production=mg.LinearProduction(A), resource=r_vec.tolist())
    graph.add_edge("economy", "economy")
    shares = mg.SharesOptimizer(graph).initialize_shares()
    state = mg.ForwardFixedPointSolver(method="damped_picard", max_iterations=2000).solve(graph, shares)
    stability = dg.fixed_point_stability(graph, state, shares)
    print(f"{name:>22}: ρ ≈ {stability['spectral_radius_estimate']:.3f}  →  {stability['status']}"
          f"   (forward residual {state.diagnostics['forward_residual_norm']:.2e})")

# %% [markdown]
# ---
# ### Takeaway
#
# Cycles turn the forward pass into an equilibrium computation, and one number
# — the spectral radius of the input-output coupling — controls whether that
# equilibrium exists, how fast iteration finds it, and whether the economy's
# feedback is self-limiting or explosive. Everything here was *linear*, so the
# equilibrium was unique.
#
# **Next:** [07 · nonlinear cycles](07_nonlinear_cycle_basins.ipynb) — with
# saturation the same loop supports *multiple* equilibria, and initial
# conditions start to matter.


# %% [markdown]
# ---

# %% [markdown]
# # 07 · Cyclic *nonlinear* economy — *basins of attraction*
#
# Replace the linear coupling of [notebook 06](06_linear_cycle_stability.ipynb)
# with **saturating (Hill) production**:
#
# $$\text{steel} = \frac{K\,\text{coal}^n}{a^n + \text{coal}^n},\qquad
#   \text{coal} = \frac{K\,\text{steel}^n}{a^n + \text{steel}^n},$$
#
# with $K=12$, $n=4$, $a=4$: production needs a critical mass of input before
# it takes off, and saturates at capacity $K$. The loop now supports **three
# fixed points** — a *collapse* equilibrium at the origin, an unstable *saddle*
# on the diagonal, and a *high-output* equilibrium — and **which one you reach
# depends on where you start**. That is the "phase diagram" the whole notebook
# series builds toward.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## The Hill map — and the same function as a marketgrad primitive

# %%
K_hill, n_hill, a_hill = 12.0, 4.0, 4.0
DAMPING = 0.5  # relaxed update x <- 0.5 x + 0.5 F(x), as in the library's damped_picard solver


def hill(c):
    c = max(float(c), 0.0)
    return K_hill * c**n_hill / (a_hill**n_hill + c**n_hill)


def hill_derivative(c):
    c = max(float(c), 1e-12)
    return K_hill * n_hill * c ** (n_hill - 1) * a_hill**n_hill / (a_hill**n_hill + c**n_hill) ** 2


def step_map(x):
    """One synchronous production round: [steel, coal] -> [hill(coal), hill(steel)]."""
    return np.array([hill(x[1]), hill(x[0])])


# saturating production is a first-class marketgrad primitive:
hill_production = mg.UserProduction(
    lambda x: np.array([hill(x[0])]),
    jacobian=lambda x: np.array([[hill_derivative(x[0])]]),
)
assert np.isclose(hill_production.forward(np.array([5.0]))[0], hill(5.0))
print("hill(5) =", hill(5.0), " — UserProduction and raw map agree")

# %% [markdown]
# ## Three fixed points and their stability
#
# On the diagonal the 2-D map reduces to $x = \mathrm{hill}(x)$; its crossings
# are the fixed points, and the local slope classifies them: $|f'|<1$ stable,
# $|f'|>1$ unstable. For the loop's Jacobian the eigenvalues at a diagonal
# fixed point are $\pm\,\mathrm{hill}'(x^*)$.

# %%
def bisect(f, lo, hi, tol=1e-12):
    flo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fmid = f(mid)
        if abs(fmid) < tol:
            return mid
        if (fmid > 0) == (flo > 0):
            lo, flo = mid, fmid
        else:
            hi = mid
    return 0.5 * (lo + hi)


saddle = bisect(lambda x: hill(x) - x, 0.5, 6.0)
high = bisect(lambda x: hill(x) - x, 6.0, 12.0)
fixed_points = [(0.0, 0.0), (saddle, saddle), (high, high)]
print(f"fixed points: collapse (0, 0), saddle ({saddle:.3f}, {saddle:.3f}), high ({high:.3f}, {high:.3f})")
for name, point in zip(["collapse", "saddle", "high"], [0.0, saddle, high]):
    slope = hill_derivative(point) if point > 0 else 0.0
    print(f"  {name:>8}: |hill'(x*)| = {slope:.3f}  →  {'UNSTABLE' if slope > 1 else 'stable'}")

xs = np.linspace(0, 12.5, 400)
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.plot(xs, [hill(x) for x in xs], color="#2563eb", lw=2, label="hill(x)")
ax.plot(xs, xs, color="#9ca3af", lw=1.5, ls="--", label="identity")
for point, name in zip([0.0, saddle, high], ["collapse (stable)", "saddle (unstable)", "high (stable)"]):
    marker = "o" if "stable" in name and "un" not in name else "x"
    ax.plot([point], [hill(point)], marker, ms=10, mew=2.5, color="#111827")
    ax.annotate(f" {name}", (point, hill(point)), fontsize=9, xytext=(6, -4), textcoords="offset points")
ax.set(title="the 1-D skeleton: fixed points of x = hill(x) on the diagonal", xlabel="x", ylabel="hill(x)")
ax.legend()
ax.grid(True, color="#e5e7eb")
plt.show()

# %% [markdown]
# ## The phase diagram
#
# Left: the update field $F(x)-x$ with damped trajectories overlaid — every
# initial condition slides to one of the two stable equilibria, and the saddle
# sits on the boundary. Right: color each initial condition by the equilibrium
# it reaches. The curved boundary between the two basins is the saddle's stable
# manifold — the **separatrix**.

# %%
starts = [[1, 11], [11, 1], [2, 2], [10, 10], [2.5, 4], [4, 2.5], [6, 6], [3, 6], [6, 3]]
fig = viz.plot_phase_diagram(
    step_map,
    xlim=(0.0, 12.0),
    ylim=(0.0, 12.0),
    damping=DAMPING,
    trajectories=starts,
    fixed_points=fixed_points,
    resolution=60,
    classify=lambda x: int(x[0] > saddle),
    class_labels=["collapse", "high output"],
    class_colors=["#93c5fd", "#dc2626"],
    xlabel="steel",
    ylabel="coal",
    suptitle="Nonlinear steel⇄coal loop: two attractors and their basins",
)
plt.show()

# %% [markdown]
# The same basin picture, but colored *continuously* by final steel output —
# useful when equilibria are not known in advance:

# %%
ax = viz.plot_basin_of_attraction(
    step_map,
    xlim=(0.0, 12.0),
    ylim=(0.0, 12.0),
    resolution=60,
    damping=DAMPING,
    colorbar_label="final steel output",
    xlabel="initial steel",
    ylabel="initial coal",
    title="equilibrium steel output vs initial condition",
)
ax.plot([saddle], [saddle], "kx", ms=11, mew=2.5)
plt.show()

low_eq, _, _ = viz.fixed_point_iterate(step_map, [1.0, 1.0], damping=DAMPING)
high_eq, _, _ = viz.fixed_point_iterate(step_map, [10.0, 10.0], damping=DAMPING)
print("collapse equilibrium   :", low_eq.round(3))
print("high-output equilibrium:", high_eq.round(3))
assert high_eq[0] > 11.0 and np.allclose(low_eq, 0.0, atol=1e-6)

# %% [markdown]
# ---
# ### Takeaway — when do initial conditions matter?
#
# In a convex planner problem the optimum does not depend on initialization.
# Dependence appears exactly when the fixed-point system (or the outer
# objective) is **nonconvex** — here, the Hill threshold means an economy
# below critical mass starves itself to collapse, while the same economy
# above it booms to capacity. The separatrix is the economic tipping point,
# and it is the same picture as basins of attraction in a nonconvex loss
# landscape.
#
# **Next:** [08 · cyclic planner](08_cyclic_planner_implicit_backprop.ipynb)
# puts *decisions* inside the loop: every share update requires solving the
# cycle to equilibrium and differentiating *through* it.


# %% [markdown]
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


# %% [markdown]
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


# %% [markdown]
# ---

# %% [markdown]
# # 10 · Neural-network analogy — *price propagation **is** backprop*
#
# This notebook builds a tiny neural network and an economy with the **same
# computational structure**, runs both, and checks — number by number — that
# the economy's shadow prices equal the network's backprop gradients.
#
# | neural network | market graph |
# |---|---|
# | activation | quantity bundle |
# | loss (minimized) | negative utility (maximized) |
# | gradient / cotangent | price / adjoint value |
# | layer function | production function |
# | weight / routing parameter | share / technology parameter |
# | backprop | price propagation |
# | training | allocation optimization |

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## A nonlinear two-layer "network economy"
#
# Network: $\;h = f(w_1 x_0),\quad \hat y = f(w_2 h),\quad R = c\,\hat y$
# with the saturating activation $f(z) = \log(1+z)$ and a *reward* $R$ we
# maximize (= negative loss). Economy: the same two stages as production
# functions, and the reward as a linear utility.

# %%
x0, w1, w2, c = 2.0, 0.8, 1.5, 4.0
f = np.log1p
f_prime = lambda z: 1.0 / (1.0 + z)

# --- neural net: forward pass ---
z1 = w1 * x0
a1 = f(z1)          # hidden activation
z2 = w2 * a1
a2 = f(z2)          # output activation
reward = c * a2
# --- neural net: backward pass (reverse-mode, by hand) ---
g_a2 = c                          # dR/da2
g_a1 = g_a2 * f_prime(z2) * w2    # dR/da1
g_x0 = g_a1 * f_prime(z1) * w1    # dR/dx0
nn_forward = {"x0": x0, "a1": a1, "a2": a2, "R": reward}
nn_backward = {"x0": g_x0, "a1": g_a1, "a2": g_a2, "R": 1.0}
print("NN forward :", {k: round(v, 4) for k, v in nn_forward.items()})
print("NN backward:", {k: round(v, 4) for k, v in nn_backward.items()})

# %% [markdown]
# The same graph as a marketgrad economy — each layer is a `UserProduction`
# with the layer's forward function and Jacobian:

# %%
def layer_production(w):
    return mg.UserProduction(
        lambda x: np.array([f(w * x[0])]),
        jacobian=lambda x: np.array([[f_prime(w * x[0]) * w]]),
    )


graph = mg.EconomyGraph(["signal"])
graph.add_node("input", production=mg.FixedResource([x0]))
graph.add_node("layer1", production=layer_production(w1))
graph.add_node("layer2", production=layer_production(w2))
graph.add_node("reward", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[c]))
graph.add_edge("input", "layer1")
graph.add_edge("layer1", "layer2")
graph.add_edge("layer2", "reward")

state = mg.SharesOptimizer(graph, max_steps=3).optimize().states[-1]
econ_forward = {
    "x0": float(state.y["input"][0]),
    "a1": float(state.y["layer1"][0]),
    "a2": float(state.y["layer2"][0]),
    "R": float(c * state.x["reward"][0]),
}
econ_backward = {
    "x0": float(state.input_values["layer1"][0]),   # value of one more unit entering layer1 (= x0's use)
    "a1": float(state.input_values["layer2"][0]),   # value of one more unit of a1
    "a2": float(state.input_values["reward"][0]),   # value of one more unit of a2
    "R": 1.0,
}
print("economy forward  (quantities):", {k: round(v, 4) for k, v in econ_forward.items()})
print("economy backward (prices)    :", {k: round(v, 4) for k, v in econ_backward.items()})

for key in nn_forward:
    assert np.isclose(nn_forward[key], econ_forward[key]), f"forward mismatch at {key}"
    assert np.isclose(nn_backward[key], econ_backward[key]), f"backward mismatch at {key}"
print("✓ activations == quantities and gradients == prices, exactly")

# %% [markdown]
# ## The two systems, side by side
#
# Same layout for both graphs: forward values (blue, above) travel right;
# backward values (red, below) travel left. Every annotated number matches
# between the panels.

# %%
fig = viz.compare_to_neural_backprop(
    {
        "title": "Neural network — activations forward, gradients backward",
        "names": ["x₀", "f(w₁·)", "f(w₂·)", "reward"],
        "forward": [nn_forward["x0"], nn_forward["a1"], nn_forward["a2"], nn_forward["R"]],
        "backward": [nn_backward["x0"], nn_backward["a1"], nn_backward["a2"], nn_backward["R"]],
    },
    {
        "title": "Economy — quantities forward, prices backward",
        "names": ["input", "layer1", "layer2", "reward"],
        "forward": [econ_forward["x0"], econ_forward["a1"], econ_forward["a2"], econ_forward["R"]],
        "backward": [econ_backward["x0"], econ_backward["a1"], econ_backward["a2"], econ_backward["R"]],
    },
)
plt.show()

# %% [markdown]
# ## One training step in both systems
#
# The analogy extends to *parameter updates*. Take the routing problem of
# [notebook 01](01_split_market_prices_equalize.ipynb) — a resource split
# across consumers with weights $\alpha_j$ — and write it as a one-layer
# "attention network": routing weights $s$ on the simplex, reward
# $\sum_j \alpha_j \log(s_j R)$. Exponentiated-gradient ascent on the network,
#
# $$s_j \leftarrow \frac{s_j\,e^{\eta\,\partial R/\partial s_j}}{\sum_k s_k\,e^{\eta\,\partial R/\partial s_k}},$$
#
# and marketgrad's mirror ascent on the economy are **the same update** — the
# trajectories coincide to machine precision.

# %%
alphas = {"A": 1.0, "B": 3.0, "C": 0.5}
resource = 10.0
eta = 0.1
steps = 60

# --- the economy, trained by marketgrad mirror ascent ---
graph_split = mg.EconomyGraph(mg.Goods(["grain"]))
graph_split.add_node("farm", production=mg.FixedResource({"grain": resource}))
for name, alpha in alphas.items():
    graph_split.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": alpha}))
    graph_split.add_edge("farm", name)
history = mg.SharesOptimizer(graph_split, update_rule="mirror_ascent", learning_rate=eta,
                             tolerance=0).optimize(max_steps=steps)
econ_shares = np.array([[float(s.shares[("farm", name)][0]) for name in alphas] for s in history.states])

# --- the "attention network", trained by exponentiated gradient ---
s = np.full(len(alphas), 1.0 / len(alphas))
alpha_vec = np.array(list(alphas.values()))
nn_shares = [s.copy()]
for _ in range(steps - 1):
    grad = resource * alpha_vec / (s * resource)  # dR/ds_j = y_farm * α_j / x_j, as the economy computes it
    weights = s * np.exp(eta * (grad - s @ grad))
    s = weights / weights.sum()
    nn_shares.append(s.copy())
nn_shares = np.array(nn_shares)

fig, ax = plt.subplots(figsize=(8.5, 4.4))
for j, (name, color) in enumerate(zip(alphas, ["#2563eb", "#dc2626", "#059669"])):
    ax.plot(econ_shares[:, j], color=color, lw=3, alpha=0.45, label=f"economy share → {name}")
    ax.plot(nn_shares[:, j], color=color, lw=1.2, ls="--", label=f"network weight → {name}")
ax.set(title="training curves coincide: mirror ascent (market) ≡ exponentiated gradient (network)",
       xlabel="training step", ylabel="share / routing weight")
ax.legend(fontsize=8, ncols=2)
ax.grid(True, color="#e5e7eb")
plt.show()

assert np.allclose(econ_shares, nn_shares[: len(econ_shares)], atol=1e-10)
print("✓ share trajectories identical to machine precision")
print("final shares:", dict(zip(alphas, econ_shares[-1].round(4))),
      " analytic:", (alpha_vec / alpha_vec.sum()).round(4))

# %% [markdown]
# ---
# ### Takeaway
#
# The correspondence is not a metaphor; it is an isomorphism of algorithms:
#
# * **forward pass** — production propagates quantities exactly as layers
#   propagate activations;
# * **backward pass** — the adjoint/price system is reverse-mode autodiff,
#   Jacobian-transpose products and all;
# * **update** — mirror ascent on routing shares is exponentiated-gradient
#   training of attention weights.
#
# A well-functioning price system is a distributed implementation of
# backpropagation — computed without any central tape.
#
# **Next:** [11 · welfare landscape](11_welfare_landscape_and_optimizer_paths.ipynb)
# looks at the loss surface these optimizers walk on — including a nonconvex
# one.


# %% [markdown]
# ---

# %% [markdown]
# # 11 · Welfare landscapes & optimizer paths
#
# For an economy with **two** scalar share parameters we can draw the entire
# objective — the welfare surface $W(s_1, s_2)$ — and watch optimizers walk on
# it. Three landscapes:
#
# 1. a **concave** economy (two farms, four consumers): every optimizer from
#    every initialization reaches the same peak;
# 2. the same landscape **after a demand shock**: the peak moves, and
#    re-optimization is just a walk downhill-to-uphill on the new surface;
# 3. a **nonconvex cyclic** economy with an ignition threshold: two local
#    optima, and *initialization decides which one you get*.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz
from marketgrad.algorithms.shares import total_welfare

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1 · A concave landscape: two farms, four consumers
#
# `farm1` splits grain between consumers A (α=1) and B (α=3); `farm2` between
# C (α=2) and D (α=1). The two free parameters are $s_1$ = share farm1→A and
# $s_2$ = share farm2→C, with analytic optimum $(1/4,\ 2/3)$.

# %%
def build_two_farms(weights):
    graph = mg.EconomyGraph(mg.Goods(["grain"]))
    for farm in ("farm1", "farm2"):
        graph.add_node(farm, production=mg.FixedResource({"grain": 10.0}))
    for name, (weight, farm) in weights.items():
        graph.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": weight}))
        graph.add_edge(farm, name)
    return graph


base_weights = {"A": (1.0, "farm1"), "B": (3.0, "farm1"), "C": (2.0, "farm2"), "D": (1.0, "farm2")}
graph = build_two_farms(base_weights)
probe = mg.SharesOptimizer(graph)


def shares_from_params(s1, s2):
    return {("farm1", "A"): np.array([s1]), ("farm1", "B"): np.array([1 - s1]),
            ("farm2", "C"): np.array([s2]), ("farm2", "D"): np.array([1 - s2])}


def welfare_surface(builder):
    g = builder
    opt = mg.SharesOptimizer(g)
    return lambda s1, s2: total_welfare(g, opt.forward(shares_from_params(s1, s2)))


def optimizer_path(g, rule, lr, init, steps=120):
    history = mg.SharesOptimizer(g, update_rule=rule, learning_rate=lr).optimize(
        initial_shares=shares_from_params(*init), max_steps=steps)
    return np.array([[float(s.shares[("farm1", "A")][0]), float(s.shares[("farm2", "C")][0])]
                     for s in history.states])


rules = [("mirror_ascent", 0.05, "mirror ascent", "#2563eb"),
         ("softmax_logits", 0.05, "softmax logits", "#059669"),
         ("projected_gradient", 0.01, "projected gradient", "#dc2626")]
inits = [(0.12, 0.90), (0.90, 0.12), (0.55, 0.40)]

paths, labels, colors = [], [], []
for rule, lr, label, color in rules:
    for k, init in enumerate(inits):
        paths.append(optimizer_path(graph, rule, lr, init))
        labels.append(label if k == 0 else None)
        colors.append(color)

ax = viz.plot_welfare_landscape(
    welfare_surface(graph),
    resolution=40,
    paths=paths,
    path_labels=labels,
    path_colors=colors,
    marks=list(inits) + [(0.25, 2 / 3)],
    xlabel="$s_1$ = share farm1→A",
    ylabel="$s_2$ = share farm2→C",
    title="concave landscape: all geometries, all starts, one peak (white dot = analytic optimum)",
)
plt.show()

for path in paths:
    assert np.linalg.norm(path[-1] - np.array([0.25, 2 / 3])) < 0.02
print("✓ every optimizer from every initialization reached (1/4, 2/3)")

# %% [markdown]
# Each geometry traces a different curve — mirror ascent bends smoothly in the
# interior, projected gradient moves in straighter Euclidean segments — but on
# a concave surface all roads lead to the same summit.
#
# ## 2 · After a demand shock: the peak moves
#
# Double consumer A's weight and shift C's down (A: 1→4, C: 2→1). The old
# optimum is now just a *starting point* on a new surface; the impulse
# response of notebook 09, seen from above, is this single trajectory.

# %%
shock_weights = {"A": (4.0, "farm1"), "B": (3.0, "farm1"), "C": (1.0, "farm2"), "D": (1.0, "farm2")}
graph_shock = build_two_farms(shock_weights)
new_optimum = (4 / 7, 1 / 2)
path_after_shock = optimizer_path(graph_shock, "mirror_ascent", 0.05, (0.25, 2 / 3), steps=200)

ax = viz.plot_welfare_landscape(
    welfare_surface(graph_shock),
    resolution=40,
    paths=[path_after_shock],
    path_labels=["mirror ascent from old optimum"],
    path_colors=["#dc2626"],
    marks=[(0.25, 2 / 3), new_optimum],
    xlabel="$s_1$ = share farm1→A",
    ylabel="$s_2$ = share farm2→C",
    title="demand shock: the landscape shifts, the optimizer walks to the new peak",
)
ax.annotate("old optimum", (0.25, 2 / 3), xytext=(8, 8), textcoords="offset points", color="white", fontsize=9)
ax.annotate("new optimum", new_optimum, xytext=(8, -12), textcoords="offset points", color="white", fontsize=9)
plt.show()

assert np.linalg.norm(path_after_shock[-1] - np.array(new_optimum)) < 0.02
print("✓ re-optimization walked from the old peak to the new one")

# %% [markdown]
# ## 3 · A nonconvex landscape: the ignition economy
#
# Now the two parameters control **feedback in a cyclic economy** (the Hill
# loop of [notebook 07](07_nonlinear_cycle_basins.ipynb)). A deposit injects 3
# units of coal into a smelter; the refinery can send a share $s_2$ of its
# coal back to the smelter, and the smelter a share $s_1$ of its steel to the
# refinery; the household consumes the rest of both goods (linear utility):
#
# $$\text{steel} = \mathrm{hill}(s_2\,\text{coal} + 3),\qquad
#   \text{coal} = \mathrm{hill}(s_1\,\text{steel}),\qquad
#   W = (1{-}s_1)\,\text{steel} + (1{-}s_2)\,\text{coal}.$$
#
# Reinvestment only pays if it pushes the loop past its ignition threshold —
# so the surface has **two hills**: a low plateau near zero feedback ("consume
# the deposit's trickle") and a high ridge where the loop runs at capacity.
# The high ridge peaks *right at the lip of the ignition cliff*: keep just
# enough feedback to hold the loop alive, consume everything else. One step
# too far and the loop dies — so the ascent uses backtracking line search,
# which is exactly what protects it from walking off the cliff.

# %%
K_hill, n_hill, a_hill, SEED = 12.0, 4.0, 4.0, 3.0


def hill(c):
    c = max(float(c), 0.0)
    return K_hill * c**n_hill / (a_hill**n_hill + c**n_hill)


def cyclic_welfare(s1, s2):
    step = lambda x: np.array([hill(s2 * x[1] + SEED), hill(s1 * x[0])])
    equilibrium, _, _ = viz.fixed_point_iterate(step, [0.0, 0.0], damping=0.5, steps=300, tol=1e-9)
    return (1 - s1) * equilibrium[0] + (1 - s2) * equilibrium[1]


def ascent_with_backtracking(welfare_fn, init, *, lr=0.05, steps=80, eps=1e-3, min_step=1e-4):
    """Normalized-gradient ascent; a step is only accepted if welfare improves."""
    s = np.asarray(init, dtype=float)
    value = welfare_fn(*s)
    path = [s.copy()]
    for _ in range(steps):
        grad = np.zeros(2)
        for k in range(2):
            up, down = s.copy(), s.copy()
            up[k] += eps
            down[k] -= eps
            grad[k] = (welfare_fn(*up) - welfare_fn(*down)) / (2 * eps)
        norm = np.linalg.norm(grad)
        if norm < 1e-7:
            break
        step = lr
        while step > min_step:
            candidate = np.clip(s + step * grad / norm, 0.01, 0.99)
            candidate_value = welfare_fn(*candidate)
            if candidate_value > value:
                break
            step /= 2
        else:
            break
        s, value = candidate, candidate_value
        path.append(s.copy())
    return np.array(path)


cold_path = ascent_with_backtracking(cyclic_welfare, (0.20, 0.20))
hot_path = ascent_with_backtracking(cyclic_welfare, (0.65, 0.65))

ax = viz.plot_welfare_landscape(
    cyclic_welfare,
    resolution=45,
    paths=[cold_path, hot_path],
    path_labels=["start below ignition (0.20, 0.20)", "start above ignition (0.65, 0.65)"],
    path_colors=["#93c5fd", "#dc2626"],
    marks=[(0.20, 0.20), (0.65, 0.65)],
    xlabel="$s_1$ = steel reinvested in refinery",
    ylabel="$s_2$ = coal fed back to smelter",
    title="nonconvex cyclic economy: two local optima — initialization decides",
)
plt.show()

w_cold, w_hot = cyclic_welfare(*cold_path[-1]), cyclic_welfare(*hot_path[-1])
print(f"cold start settles at s = {cold_path[-1].round(3)}, welfare {w_cold:.3f}  (zero-feedback plateau)")
print(f"hot  start settles at s = {hot_path[-1].round(3)}, welfare {w_hot:.3f}  (lip of the ignition cliff)")
assert w_hot > w_cold + 3.0, "the two initializations should reach different local optima"

# %% [markdown]
# ---
# ### Takeaway
#
# The welfare surface is the economy's loss landscape. Concave economies are
# the "nice deep-learning story": geometry changes the path, not the
# destination, and shocks just relocate the peak. Nonconvex economies break
# that story exactly the way nonconvex losses do — gradient methods are local,
# and being born on the wrong side of an ignition threshold means converging,
# efficiently and confidently, to the worse equilibrium.
#
# **Next:** [12 · bifurcation & hysteresis](12_bifurcation_and_hysteresis.ipynb)
# sweeps a policy parameter across that threshold and shows why *how much*
# intervention matters more than *whether* there is one.


# %% [markdown]
# ---

# %% [markdown]
# # 12 · Bifurcation & hysteresis — *why recovery needs a big enough push*
#
# The finale reuses the nonlinear steel⇄coal cycle of
# [notebook 07](07_nonlinear_cycle_basins.ipynb) and sweeps one policy
# parameter: an **exogenous steel stimulus** $S$ injected into the loop,
#
# $$\text{steel} = S + \mathrm{hill}(\text{coal}),\qquad
#   \text{coal} = \mathrm{hill}(\text{steel}).$$
#
# Three classic pictures follow: the **bifurcation diagram** (equilibria vs
# $S$, including the unstable middle branch), the **hysteresis loop** (ramp
# $S$ up, then down — the economy does not retrace its path), and the
# **killer demo**: a shock knocks the economy from the high-output basin into
# collapse, a too-small stimulus fails, and a large-enough one carries it back
# across the separatrix — after which the stimulus can be removed.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=3, suppress=True)

K_hill, n_hill, a_hill, DAMPING = 12.0, 4.0, 4.0, 0.5


def hill(c):
    c = max(float(c), 0.0)
    return K_hill * c**n_hill / (a_hill**n_hill + c**n_hill)


def hill_derivative(c):
    c = max(float(c), 1e-12)
    return K_hill * n_hill * c ** (n_hill - 1) * a_hill**n_hill / (a_hill**n_hill + c**n_hill) ** 2


def step_map(x, S=0.0):
    return np.array([S + hill(x[1]), hill(x[0])])


def equilibrium(S, x0):
    x, _, _ = viz.fixed_point_iterate(lambda v: step_map(v, S), x0, damping=DAMPING, steps=600, tol=1e-11)
    return x


# %% [markdown]
# ## The bifurcation diagram
#
# For each stimulus level we solve the equilibrium from a *collapsed* start
# and from a *high* start (dots), and trace the **unstable middle branch**
# (dotted black) by finding the third fixed point of the 1-D reduced map
# $u \mapsto S + \mathrm{hill}(\mathrm{hill}(u))$. Where the two dotted
# branches disagree the economy is **bistable**; at the fold the low branch is
# annihilated by the unstable branch and only the boom remains — beyond it the
# collapsed start jumps up and the two dot series coincide.

# %%
stimuli = np.linspace(0.0, 4.0, 90)


def reduced_fixed_points(S, grid=np.linspace(0.0, 16.0, 3000)):
    """All fixed points of u -> S + hill(hill(u)), with stability flags."""
    values = np.array([S + hill(hill(u)) - u for u in grid])
    roots = []
    for k in np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:])):
        lo, hi = grid[k], grid[k + 1]
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if (S + hill(hill(mid)) - mid > 0) == (values[k] > 0):
                lo = mid
            else:
                hi = mid
        root = 0.5 * (lo + hi)
        slope = hill_derivative(hill(root)) * hill_derivative(root)
        roots.append((root, slope < 1.0))
    return roots


ax = viz.plot_bifurcation_diagram(
    equilibrium,
    stimuli,
    [[12.0, 12.0], [0.0, 0.0]],  # high start drawn first so the collapsed start's jump onto the boom stays visible
    labels=["from high start", "from collapsed start"],
    colors=["#dc2626", "#2563eb"],
    xlabel="exogenous steel stimulus $S$",
    ylabel="equilibrium steel output",
    title="bifurcation: equilibria vs stimulus (dotted = unstable branch)",
)
middle = [(S, root) for S in stimuli for root, stable in reduced_fixed_points(S) if not stable]
ax.plot([m[0] for m in middle], [m[1] for m in middle], ".", ms=2.5, color="#111827", label="unstable branch")
ax.legend(fontsize=9, frameon=False)
plt.show()

fold_candidates = [S for S in stimuli if len(reduced_fixed_points(S)) == 1 and equilibrium(S, [0.0, 0.0])[0] > 6.0]
S_fold = min(fold_candidates)
print(f"fold (take-off) at S ≈ {S_fold:.2f}: below it the collapsed economy is self-trapping,"
      " above it only the boom equilibrium exists")

# %% [markdown]
# ## Hysteresis: the way up is not the way down
#
# Ramp the stimulus slowly up from a collapsed economy, then back down from
# the boom. Take-off is *sudden* (at the fold) — and on the way down the
# economy **stays up even at $S=0$**, because the high equilibrium is
# self-sustaining. The two paths enclose the hysteresis loop: the state
# remembers its history.

# %%
def ramp(states, S_values, settle=2000):
    x = np.asarray(states, dtype=float)
    outputs = []
    for S in S_values:
        for _ in range(settle):
            x = (1 - DAMPING) * x + DAMPING * step_map(x, S)
        outputs.append(x[0])
    return np.array(outputs)


up_path = ramp([0.0, 0.0], stimuli)
down_path = ramp([12.0, 12.0], stimuli[::-1])[::-1]

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.plot(stimuli, up_path, color="#2563eb", lw=2.4, label="ramp $S$ up from collapse ↑")
ax.plot(stimuli, down_path, color="#dc2626", lw=2.4, label="ramp $S$ down from boom ↓")
ax.axvline(S_fold, color="#111827", ls=":", lw=1.2)
ax.annotate(f"take-off fold\n$S \\approx {S_fold:.2f}$", (S_fold, 5.5), fontsize=9,
            xytext=(10, 0), textcoords="offset points")
ax.annotate("still booming\nat $S=0$", (0.05, down_path[0]), fontsize=9, xytext=(6, -30),
            textcoords="offset points", color="#dc2626")
ax.set(title="hysteresis: take-off is sudden, and the boom outlives the stimulus",
       xlabel="exogenous stimulus $S$", ylabel="equilibrium steel output")
ax.legend(loc="center right", fontsize=9)
ax.grid(True, color="#e5e7eb")
plt.show()

print(f"down-ramp at S=0: steel = {down_path[0]:.2f} (the boom persists with zero stimulus)")

# %% [markdown]
# ## The killer demo: shock, failed rescue, successful rescue
#
# The full story in one timeline.
#
# 1. The economy hums at the high equilibrium with **no stimulus**.
# 2. A disaster destroys most of the steel and coal stock — the state lands
#    **inside the collapse basin**, and the economy spirals down *even though
#    nothing about its technology changed*.
# 3. A **small stimulus** ($S$ below the fold) props output up while it lasts
#    — and evaporates when withdrawn.
# 4. A **large stimulus** ($S$ above the fold) pushes the state across the
#    separatrix; when it is withdrawn, the economy *stays* at the boom.

# %%
S_small, S_large = 0.7 * S_fold, S_fold + 0.5
high_eq = equilibrium(0.0, [12.0, 12.0])
SHOCK_FACTOR = np.array([0.15, 0.05])
T_SHOCK, T_AID_START, T_AID_END, T_END = 30, 60, 110, 170


def simulate(aid):
    x = high_eq.copy()
    trace = []
    for t in range(T_END):
        if t == T_SHOCK:
            x = x * SHOCK_FACTOR  # stocks destroyed; basin membership flips
        S = aid if T_AID_START <= t < T_AID_END else 0.0
        x = (1 - DAMPING) * x + DAMPING * step_map(x, S)
        trace.append(x.copy())
    return np.array(trace)


scenarios = {
    "no intervention": (0.0, "#6b7280"),
    f"small stimulus S={S_small:.2f} < fold": (S_small, "#ea580c"),
    f"large stimulus S={S_large:.2f} > fold": (S_large, "#059669"),
}
traces = {label: simulate(aid) for label, (aid, _) in scenarios.items()}

fig, ax = plt.subplots(figsize=(11, 5))
for label, (aid, color) in scenarios.items():
    ax.plot(traces[label][:, 0], color=color, lw=2.2, label=label)
ax.axvline(T_SHOCK, color="#dc2626", ls="--", lw=1.4)
ax.text(T_SHOCK + 1, 11.3, "disaster wipes out\n85% steel, 95% coal", color="#dc2626", fontsize=9)
ax.axvspan(T_AID_START, T_AID_END, color="#fef3c7", zorder=0)
ax.text((T_AID_START + T_AID_END) / 2, 12.6, "stimulus window", ha="center", fontsize=9, color="#92400e")
ax.set(title="recovery requires a large enough intervention — and only for a while",
       xlabel="time", ylabel="steel output", ylim=(-0.4, 13.4))
ax.legend(loc="center right", fontsize=9)
ax.grid(True, color="#e5e7eb")
plt.show()

final = {label: trace[-1, 0] for label, trace in traces.items()}
for label, value in final.items():
    print(f"{label:>32}: steel ends at {value:.2f}")
assert final["no intervention"] < 0.5
assert final[f"small stimulus S={S_small:.2f} < fold"] < 0.5
assert final[f"large stimulus S={S_large:.2f} > fold"] > 11.0

# %% [markdown]
# ### The same story on the phase plane
#
# Overlaid on the $S=0$ basin map: the disaster teleports the state from the
# boom into the collapse basin (dashed jump). The small stimulus pushes the
# state upward but never across the separatrix — when the aid ends, the
# dynamics slide it back to the origin. The large stimulus carries the state
# across; from there the *unassisted* economy finishes the climb on its own.

# %%
saddle = 3.0587
ax = viz.plot_basin_of_attraction(
    step_map,
    xlim=(0.0, 12.5),
    ylim=(0.0, 12.5),
    resolution=60,
    damping=DAMPING,
    classify=lambda x: int(x[0] > saddle),
    class_labels=["collapse basin", "boom basin"],
    class_colors=["#dbeafe", "#fecaca"],
    xlabel="steel",
    ylabel="coal",
    title="rescue trajectories on the S=0 basin map",
)
shock_landing = high_eq * SHOCK_FACTOR
ax.annotate("", xy=shock_landing, xytext=high_eq,
            arrowprops={"arrowstyle": "-|>", "color": "#dc2626", "ls": "--", "lw": 1.8})
ax.plot(*high_eq, "o", color="#111827", ms=9)
ax.annotate("boom\nequilibrium", high_eq, fontsize=9, ha="right", xytext=(-10, -16), textcoords="offset points")
for label, (aid, color) in list(scenarios.items())[1:]:
    trace = traces[label]
    ax.plot(trace[T_SHOCK:, 0], trace[T_SHOCK:, 1], ".-", ms=3, lw=1.4, color=color, label=label)
ax.plot(*shock_landing, "v", color="#dc2626", ms=9)
ax.annotate(" shock landing", shock_landing, fontsize=9, xytext=(6, -2), textcoords="offset points")
from matplotlib.patches import Patch

handles, _ = ax.get_legend_handles_labels()
handles += [Patch(color="#dbeafe", label="collapse basin"), Patch(color="#fecaca", label="boom basin")]
ax.legend(handles=handles, fontsize=9, loc="lower right", framealpha=0.92)
ax.set_xlim(0.0, 12.5)
ax.set_ylim(0.0, 12.5)
plt.show()

# %% [markdown]
# ---
# ### Takeaway — and the moral of the whole series
#
# A nonlinear cyclic economy is a dynamical system with multiple attractors,
# and its policy problem is a *basin-escape* problem: marginal nudges below
# the fold buy temporary relief that evaporates; a push past the separatrix is
# permanent and can then be withdrawn entirely. Sudden take-offs, sticky
# recoveries, and history-dependence (hysteresis) all follow from one picture
# — the fold in the bifurcation diagram.
#
# The optimization analogy runs to the end: this is exactly escaping a bad
# basin in a nonconvex loss landscape, where a learning-rate pulse or a strong
# perturbation must carry the parameters over the barrier — half measures
# decay back into the old minimum.
#
# *Series complete. The reusable primitives exercised here —*
# `animate_flows`, `animate_prices`, `plot_phase_diagram`,
# `plot_basin_of_attraction`, `plot_welfare_landscape`,
# `plot_shock_response`, `plot_bifurcation_diagram`,
# `compare_to_neural_backprop` — *live in* `marketgrad.viz`.
