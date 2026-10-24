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
