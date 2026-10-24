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
# # 03 · Same market, three optimization geometries
#
# The routing shares are the *parameterization*; how you move on the simplex
# is the *optimizer*. `marketgrad` implements three update geometries for the
# identical share-gradient $G_{ij} = y_i\, a_j$ (supply × marginal value):
#
# | rule | update | character |
# |---|---|---|
# | `mirror_ascent` | $s \propto s\, e^{\eta G}$ | multiplicative, market-like: reallocate *proportionally* toward value |
# | `projected_gradient` | $s \leftarrow \Pi_\Delta(s + \eta G)$ | Euclidean step, then snap back to the simplex |
# | `softmax_logits` | SGD on logits $\theta$, $s = \mathrm{softmax}(\theta)$ | the deep-learning reflex: reparameterize and run SGD |
#
# Same economy, same gradients, same learning rate — different geometry.
# The differences below are *purely* about geometry.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=4, suppress=True)

NAMES = ["alice", "bob", "dave"]
WEIGHTS = (1.0, 2.0, 4.0)
TOTAL = 12.0
S_STAR = np.array(WEIGHTS) / sum(WEIGHTS)


def build(utility="log"):
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource({"grain": TOTAL}))
    for name, weight in zip(NAMES, WEIGHTS):
        if utility == "log":
            u = mg.LogUtility(input_weights={"grain": weight})
        else:
            u = mg.LinearUtility(input_weights={"grain": weight})
        graph.add_node(name, production=mg.Sink(), utility=u)
        graph.add_edge("farm", name)
    return graph


def share_path(history):
    return np.array([[state.shares[("farm", name)][0] for name in NAMES] for state in history.states])


def run(rule, lr, *, utility="log", initial_shares=None, max_steps=300):
    optimizer = mg.SharesOptimizer(build(utility), update_rule=rule, learning_rate=lr,
                                   max_steps=max_steps, tolerance=0.0)
    init = None if initial_shares is None else {("farm", name): np.array([s]) for name, s in zip(NAMES, initial_shares)}
    return optimizer.optimize(initial_shares=init)


# %% [markdown]
# ## Race 1 — from a uniform start (log utilities, optimum $s^\*=(\frac17,\frac27,\frac47)$)
#
# All three rules get learning rate $0.2$. Watch the welfare curves and the
# distance to the analytic optimum:

# %%
histories = {
    "mirror ascent (lr=0.2)": run("mirror_ascent", 0.2),
    "projected gradient (lr=0.2)": run("projected_gradient", 0.2),
    "softmax logits (lr=0.2)": run("softmax_logits", 0.2),
    "projected gradient (lr=0.02)": run("projected_gradient", 0.02),
}

ax = viz.compare_welfare(list(histories.values()), labels=list(histories.keys()))
ax.set_ylim(3.0, None)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for (label, history), color in zip(histories.items(), ("#2563eb", "#dc2626", "#059669", "#f59e0b")):
    distances = np.linalg.norm(share_path(history) - S_STAR, axis=1)
    ax.semilogy(np.maximum(distances, 1e-16), label=label, color=color, linewidth=1.8)
ax.set_xlabel("step")
ax.set_ylabel("‖shares − s*‖")
ax.set_title("Distance to the optimal allocation", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

for label, history in histories.items():
    distances = np.linalg.norm(share_path(history) - S_STAR, axis=1)
    print(f"{label:32s} steps={len(distances):3d}  final distance={distances[-1]:.2e}")

# %% [markdown]
# What actually happens at lr = 0.2:
#
# * **Mirror ascent** converges to machine precision in a few dozen steps.
#   The multiplicative update is scale-tolerant: it normalizes the gradient
#   internally, so a large step just means faster reallocation.
# * **Softmax-logit SGD** also gets there, more slowly — same softmax
#   parameterization as mirror ascent but a *different* update (SGD on
#   $\theta$ is not mirror ascent; the extra factor $s\,(G - s\!\cdot\!G)$
#   damps it).
# * **Projected gradient** at the same lr *never converges* — log-utility
#   gradients are large ($G = y\,w/x \approx 10$), so the Euclidean step
#   overshoots the simplex every iteration and projection slams it into a
#   face; it rattles around the boundary. Retuned to lr = 0.02 it is
#   perfectly competitive. Euclidean geometry works, but its usable step
#   size is set by the *raw gradient scale*, while mirror ascent's is set by
#   gradient *differences*.

# %% [markdown]
# ## Race 2 — escaping a near-corner start (vanishing gradients at the boundary)
#
# Now the interesting failure mode. Linear utilities (weights $1, 2, 4$) make
# the true optimum a *corner*: all grain to Dave. Start almost everything on
# the wrong consumer: $s_0 = (0.998, 0.001, 0.001)$, learning rate $0.05$ for
# everyone. SPEC §5.3 predicts the softmax-logit gradient
# $\partial W/\partial\theta_j = s_j\,(G_j - s\!\cdot\!G)$ **vanishes as
# $s_j \to 0$** — exactly where the poor consumer needs it most.

# %%
stall_histories = {
    "mirror ascent": run("mirror_ascent", 0.05, utility="linear", initial_shares=(0.998, 0.001, 0.001), max_steps=400),
    "projected gradient": run("projected_gradient", 0.05, utility="linear", initial_shares=(0.998, 0.001, 0.001), max_steps=400),
    "softmax logits": run("softmax_logits", 0.05, utility="linear", initial_shares=(0.998, 0.001, 0.001), max_steps=400),
}

fig, ax = plt.subplots(figsize=(7.5, 4.2))
for (label, history), color in zip(stall_histories.items(), ("#2563eb", "#059669", "#dc2626")):
    dave = share_path(history)[:, 2]
    ax.plot(dave, label=label, color=color, linewidth=1.8)
    first = int(np.argmax(dave > 0.9)) if (dave > 0.9).any() else None
    if first:
        ax.annotate(f"{first} steps to 90%", (first, 0.9), xytext=(6, -14),
                    textcoords="offset points", fontsize=8, color=color)
ax.set_xlabel("step")
ax.set_ylabel("share routed to dave (the right answer)")
ax.set_title("Escaping the wrong corner", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9, loc="center right")
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# * **Projected gradient escapes in one step** — the Euclidean gradient
#   doesn't care how small $s_{dave}$ is, and projection can move mass to a
#   face instantly. Its ability to *set and leave* exact zeros is a feature
#   here.
# * **Mirror ascent** needs a handful of steps: multiplicative growth from
#   $0.001$ is a geometric race, $\sim e^{\eta \Delta G}$ per step — fast,
#   but it can never *create* mass it doesn't have (exact zeros are
#   absorbing).
# * **Softmax-logit SGD crawls**: hundreds of steps, and it still hasn't
#   fully committed by step 400. The $s_j$ factor in its gradient is the
#   vanishing-gradient problem of saturated softmax units, transplanted into
#   an economy.

# %% [markdown]
# ## Coda — when gradients explode instead of vanishing
#
# With *log* utilities the marginal value $w/x$ blows up as an allocation
# approaches zero. Restart the near-corner experiment with log utilities and
# mirror ascent at lr = 0.05: the starved consumers' enormous marginal values
# (clipped internally) catapult the shares corner to corner — the economy
# *thrashes* instead of converging, and can permanently starve a consumer
# whose share hits exact zero.

# %%
chaos = run("mirror_ascent", 0.05, utility="log", initial_shares=(0.998, 0.001, 0.001), max_steps=120)
path = share_path(chaos)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for i, (name, color) in enumerate(zip(NAMES, ("#2563eb", "#059669", "#dc2626"))):
    ax.plot(path[:, i], label=f"share → {name}", color=color, linewidth=1.6)
ax.set_xlabel("step")
ax.set_ylabel("share")
ax.set_title("Log utilities + big multiplicative steps = corner-to-corner thrashing",
             loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# The cure is the usual one — a smaller step near pathological curvature
# (notebook 01 used lr = 0.03 for exactly this reason) — plus the library's
# `min_share` / `exploration_mass` options, which keep dead edges faintly
# alive so they can be revived by price signals.
#
# ## Takeaway
#
# * One economy, one gradient, three geometries, three behaviors: geometry is
#   a real modeling choice, not an implementation detail.
# * Mirror ascent is the "market-natural" geometry — proportional
#   reallocation toward value — and is the most forgiving about step size,
#   but zeros are absorbing.
# * Softmax-logit SGD inherits softmax saturation: near simplex corners it
#   stalls. Projected gradient is corner-friendly but scale-sensitive.
