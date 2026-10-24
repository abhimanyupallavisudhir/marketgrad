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
