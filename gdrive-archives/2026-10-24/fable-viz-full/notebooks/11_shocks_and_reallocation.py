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
# # 11 — Shocks: prices spike, then the market re-learns
#
# A shock to an economy is a **distribution shift** to a learner. This notebook
# hits a converged economy with two classic shocks and watches the optimizer
# re-learn the allocation:
#
# 1. **Scarcity shock** — half the wheat harvest is lost. The shadow price of
#    wheat spikes, then decays as routing shares adapt; the least urgent user
#    (linear-utility "industry") is priced out of the market.
# 2. **Embargo** — the efficient trade route is closed. Flows re-route through
#    the lossy alternative; the shadow price of the delivered good reveals the
#    embargo's welfare cost.
#
# Throughout, the *price* is the gradient signal that drives re-learning.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## A wheat-and-rice economy with three unequal consumers
#
# * `subsistence` — log utility, weight 2 on wheat: *urgent, saturating* demand,
# * `industry` — **linear** utility 0.5 on wheat: happy to absorb any surplus,
#   but never desperate,
# * `household` — log utility, mostly rice.
#
# Log/Cobb-Douglas consumers alone would make optimal *shares* scale-invariant
# (halving the harvest changes prices but not routing). Mixing in a linear
# consumer makes the allocation genuinely non-homothetic, so the shock forces
# **real reallocation**: someone must be squeezed out.
#
# Theory says: with 10 wheat, marginal values equalize at the industry anchor
# $p = 0.5$ (subsistence gets $2/0.5 = 4$, household $0.8/0.5 = 1.6$, industry
# the remaining $4.4$). With 5 wheat there is no surplus: industry is priced
# out and $p$ rises to $2.8/5 = 0.56$.

# %%
def build_economy(wheat=10.0):
    graph = mg.EconomyGraph(["wheat", "rice"])
    graph.add_node("wheat_farm", production=mg.FixedResource({"wheat": wheat}))
    graph.add_node("rice_farm", production=mg.FixedResource({"rice": 10.0}))
    graph.add_node(
        "subsistence", production=mg.Sink(), utility=mg.LogUtility(input_weights={"wheat": 2.0, "rice": 0.6})
    )
    graph.add_node("industry", production=mg.Sink(), utility=mg.LinearUtility(input_weights={"wheat": 0.5}))
    graph.add_node(
        "household", production=mg.Sink(), utility=mg.LogUtility(input_weights={"wheat": 0.8, "rice": 1.2})
    )
    for farm in ("wheat_farm", "rice_farm"):
        for consumer in ("subsistence", "industry", "household"):
            graph.add_edge(farm, consumer)
    return graph


CONSUMERS = ("subsistence", "industry", "household")
LR = 0.25
graph = build_economy()
phase1 = mg.SharesOptimizer(graph, learning_rate=LR, max_steps=300, tolerance=1e-10).optimize()
before = phase1.states[-1]
print(f"converged in {len(phase1.states)} steps; welfare {phase1.welfare[-1]:.4f}")
print("wheat allocation:", {c: round(float(before.x[c][0]), 2) for c in CONSUMERS})
print("wheat shadow prices:", {c: round(float(before.input_values[c][0]), 3) for c in CONSUMERS})

# %% [markdown]
# ## The shock: half the harvest is lost
#
# We mutate the farm's technology in place (its `FixedResource` bundle) and
# **continue optimizing from the converged shares** — the market wakes up in a
# world where its learned policy is suddenly wrong.

# %%
T_SHOCK = len(phase1.states)
graph.nodes["wheat_farm"].production.bundle = graph.goods.bundle({"wheat": 5.0})
phase2 = mg.SharesOptimizer(graph, learning_rate=LR, max_steps=300, tolerance=1e-10).optimize(
    initial_shares=phase1.diagnostics["final_shares"]
)
after = phase2.states[-1]
print(f"re-converged in {len(phase2.states)} steps; welfare {phase2.welfare[-1]:.4f}")
print("wheat allocation:", {c: round(float(after.x[c][0]), 2) for c in CONSUMERS})
print("wheat shadow prices:", {c: round(float(after.input_values[c][0]), 3) for c in ("subsistence", "household")})

# %% [markdown]
# ### The price spike
#
# At the instant of the shock every consumer's wheat intake halves (shares are
# still the old ones), so the *subsistence* marginal value jumps from 0.5 to
# 1.0 — a 2× price spike. Mirror ascent then shifts shares toward the urgent
# users and the price relaxes to its new equilibrium 0.56, **above** the old
# level: wheat is permanently scarcer, and the linear consumer no longer
# anchors the price because it gets (asymptotically) nothing.

# %%
wheat_price = {
    c: [float(p[c][0]) for p in phase1.price_histories] + [float(p[c][0]) for p in phase2.price_histories]
    for c in CONSUMERS
}
ax = viz.plot_shock_response(
    {
        "subsistence (log, w=2)": wheat_price["subsistence"],
        "household (log, w=0.8)": wheat_price["household"],
        "industry (linear, w=0.5)": wheat_price["industry"],
    },
    T_SHOCK,
    shock_labels=["harvest halved"],
    title="Shadow price of wheat at each consumer",
    ylabel="marginal value of wheat",
)
ax.axhline(0.5, color="#9ca3af", linewidth=1, linestyle=":")
ax.axhline(0.56, color="#9ca3af", linewidth=1, linestyle=":")
ax.annotate("old price 0.50", (len(wheat_price["industry"]) * 0.98, 0.5), fontsize=8, color="#6b7280", ha="right", va="top")
ax.annotate("new price 0.56", (len(wheat_price["industry"]) * 0.98, 0.565), fontsize=8, color="#6b7280", ha="right", va="bottom")

# %% [markdown]
# ### The reallocation
#
# Quantities tell the other half of the story: subsistence and household give
# up a little, industry is squeezed from 4.4 units to zero. The market
# implements *triage by marginal value* — exactly what gradient ascent on
# welfare must do.

# %%
wheat_intake = {
    c: [float(s.x[c][0]) for s in phase1.states] + [float(s.x[c][0]) for s in phase2.states] for c in CONSUMERS
}
ax = viz.plot_shock_response(
    {f"{c} wheat intake": wheat_intake[c] for c in CONSUMERS},
    T_SHOCK,
    shock_labels=["harvest halved"],
    title="Wheat allocation re-learned after the shock",
    ylabel="wheat received",
)

welfare_series = list(phase1.welfare) + list(phase2.welfare)
ax = viz.plot_shock_response(
    {"welfare": welfare_series},
    T_SHOCK,
    shock_labels=["harvest halved"],
    title="Welfare: instant loss, partial recovery through reallocation",
    ylabel="welfare",
)
recovered = welfare_series[T_SHOCK] if len(welfare_series) > T_SHOCK else welfare_series[-1]
print(f"welfare just after shock: {recovered:.4f} -> re-optimized: {welfare_series[-1]:.4f}")

# %% [markdown]
# ## Market flexibility: recovery speed vs learning rate
#
# How fast the economy re-learns is set by the mirror-ascent learning rate —
# the economy's "reallocation speed". We repeat the same shock at several
# learning rates and measure the **half-life** of the allocation error
# $|x_{\text{subsistence}} - x^*_{\text{subsistence}}|$.

# %%
target_subsistence = 2.0 / (2.8 / 5.0)  # = 3.571…, the post-shock optimum


def shocked_run(lr):
    g = build_economy()
    p1 = mg.SharesOptimizer(g, learning_rate=lr, max_steps=400, tolerance=1e-10).optimize()
    g.nodes["wheat_farm"].production.bundle = g.goods.bundle({"wheat": 5.0})
    p2 = mg.SharesOptimizer(g, learning_rate=lr, max_steps=400, tolerance=1e-12).optimize(
        initial_shares=p1.diagnostics["final_shares"]
    )
    return p2


learning_rates = [0.05, 0.1, 0.2, 0.4]
half_lives = []
for lr in learning_rates:
    p2 = shocked_run(lr)
    gap = np.array([abs(float(s.x["subsistence"][0]) - target_subsistence) for s in p2.states])
    below = np.nonzero(gap <= 0.5 * gap[0])[0]
    half_lives.append(int(below[0]) if below.size else len(gap))

fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
ax.plot(learning_rates, half_lives, "o-", color="#2563eb", linewidth=2)
for lr, hl in zip(learning_rates, half_lives):
    ax.annotate(f"{hl}", (lr, hl), xytext=(5, 5), textcoords="offset points", fontsize=9)
ax.set_xlabel("mirror-ascent learning rate (reallocation speed)")
ax.set_ylabel("half-life of allocation error (steps)")
ax.set_title("Market flexibility: faster learners absorb shocks sooner", loc="left", fontsize=11, fontweight="bold")
ax.grid(True, color="#e5e7eb", linewidth=0.8)

# %% [markdown]
# ## Embargo: closing the good route
#
# A farm ships grain to a city over two routes: an efficient one (`route_a`,
# lossless) and a lossy one (`route_b`, 30% spoilage). The optimizer learns to
# use the efficient route. Then we **embargo route_a** — impose zero share and
# resume. (Under multiplicative mirror ascent an exact zero share stays zero:
# an embargo, once absorbed, is self-sustaining — the market cannot *learn* its
# way back through a forbidden route.)

# %%
def build_trade():
    g = mg.EconomyGraph(["grain"])
    g.add_node("farm", production=mg.FixedResource([10.0]))
    g.add_node("route_a", production=mg.Identity())
    g.add_node("route_b", production=mg.LinearProduction(np.array([[0.7]])))
    g.add_node("city", production=mg.Sink(), utility=mg.LogUtility(input_weights=[1.0]))
    g.add_edge("farm", "route_a")
    g.add_edge("farm", "route_b")
    g.add_edge("route_a", "city")
    g.add_edge("route_b", "city")
    return g


trade = build_trade()
t1 = mg.SharesOptimizer(trade, learning_rate=0.4, max_steps=250, tolerance=1e-12).optimize()
open_state = t1.states[-1]
print("shares before embargo:", {e: round(float(s[0]), 4) for e, s in t1.diagnostics["final_shares"].items() if e[0] == "farm"})

embargo_shares = trade.copy_shares(t1.diagnostics["final_shares"])
embargo_shares[("farm", "route_a")][:] = 0.0
embargo_shares[("farm", "route_b")][:] = 1.0
t2 = mg.SharesOptimizer(trade, learning_rate=0.4, max_steps=120, tolerance=1e-12).optimize(initial_shares=embargo_shares)
closed_state = t2.states[-1]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
viz.plot_goods_flow(trade, open_state, good="grain", ax=axes[0])
axes[0].set_title("before: everything on the efficient route", loc="left", fontsize=10, fontweight="bold")
viz.plot_goods_flow(trade, closed_state, good="grain", ax=axes[1])
axes[1].set_title("after embargo: rerouted through 30% spoilage", loc="left", fontsize=10, fontweight="bold")

city_price = [float(s.input_values["city"][0]) for s in t1.states] + [float(s.input_values["city"][0]) for s in t2.states]
ax = viz.plot_shock_response(
    {"city shadow price of grain": city_price},
    len(t1.states),
    shock_labels=["embargo"],
    title="The embargo's cost shows up as a permanently higher shadow price",
    ylabel="marginal value of grain at the city",
)
print(f"city receives {float(open_state.x['city'][0]):.2f} -> {float(closed_state.x['city'][0]):.2f} grain;"
      f" price {1/float(open_state.x['city'][0]):.3f} -> {1/float(closed_state.x['city'][0]):.3f};"
      f" welfare {t1.welfare[-1]:.3f} -> {t2.welfare[-1]:.3f}")

# %% [markdown]
# ## Takeaways
#
# * A shock invalidates the learned routing policy; **adjoint prices jump
#   instantly** (they are gradients, recomputed each round), while **shares
#   adapt gradually** (they are the learned parameters).
# * Who absorbs a scarcity shock is decided by *utility curvature*: saturating
#   (log) consumers defend their allocation, linear consumers are the shock
#   absorbers.
# * Recovery speed is the learning rate — "market flexibility" is literally a
#   step-size parameter.
# * Embargoes reroute flows and leave a **permanent price premium** equal to
#   the technology gap between routes; with multiplicative updates the closed
#   route cannot revive without explicit exploration mass
#   (`SharesOptimizer(exploration_mass=...)`).
