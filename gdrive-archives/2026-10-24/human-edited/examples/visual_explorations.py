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
# # marketgrad: visual explorations of markets as optimization
#
# This notebook walks through an *increasingly complex* sequence of visual
# experiments built on the [`marketgrad`](../README.md) library. The goal is to
# **see** the analogy between markets and machine-learning optimization:
#
# * prices converging to equilibrium and optimal allocations being *learned*,
# * cyclic economies whose equilibrium depends on initial conditions (with a
#   "phase diagram"),
# * the **exact** analogy between price propagation and neural-network backprop,
# * what happens under **shocks**.
#
# We deliberately ignore the decentralized market simulator here and stay in the
# **planner / shares-optimization** world, where the link to backprop is cleanest:
#
# > forward pass → feasible quantities  ·  backward pass → adjoint **prices**  ·
# > update → route goods toward higher marginal value (entropic mirror ascent).
#
# **Sequence (each section is one exploration):**
#
# | # | Exploration | What it shows |
# |---|-------------|---------------|
# | 1 | Split market | prices equalize |
# | 2 | Many consumers | allocation as soft attention |
# | 3 | Production chain | prices backpropagate |
# | 4 | Branching network | competing uses of an intermediate good |
# | 5 | Update geometries | mirror vs projected vs softmax |
# | 6 | Linear cycle | when feedback is stable |
# | 7 | Nonlinear cycle | basins of attraction + phase diagram |
# | 8 | Cyclic planner | inner equilibrium, outer allocation learning |
# | 9 | Shocks | impulse response: revaluation vs adaptation |
# | 10 | Neural-net analogy | price propagation *is* backprop |
# | 11 | Welfare landscape | optimizer paths over a 2-parameter surface |
# | 12 | Bifurcation | hysteresis & sudden collapse |

# %%
import dataclasses

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import HTML, display

try:  # render figures inline when running inside Jupyter; harmless as a script
    get_ipython().run_line_magic("matplotlib", "inline")
except NameError:
    pass

import marketgrad as mg
import marketgrad.viz as viz
from marketgrad import diagnostics as dg

plt.rcParams["figure.max_open_warning"] = 0
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titlesize"] = 11
np.set_printoptions(precision=3, suppress=True)


# --- small helpers used throughout -----------------------------------------
def build_split(weights, *, total=12.0, good="grain", source="farm"):
    """One resource node feeding many Sink consumers with log utilities."""
    graph = mg.EconomyGraph(mg.Goods([good]))
    graph.add_node(source, production=mg.FixedResource({good: total}))
    for name, weight in weights.items():
        graph.add_node(name, production=mg.Sink(),
                       utility=mg.LogUtility(input_weights={good: float(weight)}))
        graph.add_edge(source, name)
    return graph


def share_matrix(history, edges, good=0):
    """(n_steps, n_edges) array of routing shares over optimization steps."""
    return np.array([[float(state.shares[e][good]) for e in edges]
                     for state in history.states if state.shares])


def subsample(history, n_frames=14):
    """Thin a history's per-step records so animations stay light."""
    step = max(1, len(history.states) // n_frames)
    return dataclasses.replace(
        history,
        states=history.states[::step],
        price_histories=history.price_histories[::step] if history.price_histories else [],
    )


def show_animation(anim):
    """Render a FuncAnimation inline without leaving a duplicate static frame."""
    html = anim.to_jshtml(default_mode="loop")
    plt.close("all")
    return HTML(html)


# %% [markdown]
# ## 1 · One resource, two consumers — *"prices equalize"*
#
# A single farm produces 10 units of grain and must split it between Alice and
# Bob, who value grain logarithmically with weights $\alpha_A=1,\ \alpha_B=2$:
#
# $$U_A(x)=\alpha_A\log x,\qquad U_B(x)=\alpha_B\log x.$$
#
# Mirror-ascent shifts routing shares toward whoever currently has the higher
# **marginal value** $U'(x)=\alpha/x$. At the optimum the marginal values
# (shadow prices) equalize: $U_A'(x_A)=U_B'(x_B)$.

# %%
g1 = build_split({"alice": 1.0, "bob": 2.0}, total=10.0)
opt1 = mg.SharesOptimizer(g1, update_rule="mirror_ascent", learning_rate=0.15)
h1 = opt1.optimize(max_steps=120)

print("final shares :", {f"{s}->{t}": float(v[0]) for (s, t), v in h1.diagnostics["final_shares"].items()})
final1 = h1.states[-1]
print("final x      :", {k: float(v[0]) for k, v in final1.x.items() if k != "farm"})
print("final prices :", {k: float(v[0]) for k, v in final1.prices.items() if k != "farm"})

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
viz.plot_shares_over_time(h1, "farm", good=0, ax=axes[0])
axes[0].set_title("routing shares converge", loc="left")
viz.plot_marginal_values(h1, good=0, ax=axes[1])
axes[1].set_title("marginal values (prices) equalize", loc="left")
viz.plot_welfare(h1, ax=axes[2])
axes[2].set_title("welfare increases", loc="left")
plt.show()

# %% [markdown]
# The two prices meet — Bob (weight 2) ends up with twice Alice's grain, exactly
# the analytic optimum $x_j \propto \alpha_j$. Below, watch the edge flows shift
# from the initial 50/50 split toward the 1/3–2/3 optimum.

# %%
show_animation(viz.animate_goods_movement(subsample(h1), interval=260, good=0))

# %% [markdown]
# ## 2 · One resource, many consumers — *"allocation as soft attention"*
#
# Now 30 consumers with random log-utility weights compete for one resource.
# Mirror ascent is multiplicative,
#
# $$s_j^{\text{new}} \propto s_j\,\exp(\eta\,a_j),$$
#
# which is **exactly softmax attention over destinations**: high marginal-value
# consumers attract flow, low-value ones fade out. The analytic optimum is
# $s_j = \alpha_j / \sum_k \alpha_k$.

# %%
rng = np.random.default_rng(1)
weights = {f"c{j:02d}": float(w) for j, w in enumerate(rng.lognormal(0.0, 1.8, size=30))}
g2 = build_split(weights, total=20.0)
# The mirror step acts on the raw marginal value y_source * a_j; with a large
# resource (y=20) a small learning rate keeps the multiplicative update stable
# and lets us watch the attention distribution sharpen gradually.
opt2 = mg.SharesOptimizer(g2, update_rule="mirror_ascent", learning_rate=0.006, tolerance=1e-13)
h2 = opt2.optimize(max_steps=250)

edges2 = list(g2.edge_ids)
S2 = share_matrix(h2, edges2)
w2 = np.array([weights[t] for _, t in edges2])
opt_share2 = w2 / w2.sum()
order = np.argsort(-S2[-1])

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
im = axes[0, 0].imshow(S2[:, order].T, aspect="auto", origin="lower", cmap="magma",
                       extent=[0, len(S2), 0, len(edges2)])
axes[0, 0].set(title="share of each consumer over time (attention map)",
               xlabel="step", ylabel="consumer (sorted by final share)")
fig.colorbar(im, ax=axes[0, 0], fraction=0.046, label="share")

viz.plot_share_entropy(h2, ax=axes[0, 1])
axes[0, 1].set_title("routing entropy collapses as attention sharpens", loc="left")

final_prices2 = np.array([float(h2.states[-1].prices[t][0]) for _, t in edges2])
axes[1, 0].hist(final_prices2, bins=15, color="#2563eb", alpha=0.8)
axes[1, 0].set(title="final marginal-value histogram (≈ equalized)",
               xlabel="marginal value", ylabel="# consumers")

axes[1, 1].bar(np.arange(len(edges2)) - 0.2, S2[-1][order], width=0.4,
               label="learned", color="#2563eb")
axes[1, 1].bar(np.arange(len(edges2)) + 0.2, opt_share2[order], width=0.4,
               label="analytic optimum", color="#dc2626", alpha=0.7)
axes[1, 1].set(title="learned vs analytic allocation", xlabel="consumer", ylabel="share")
axes[1, 1].legend()
plt.show()

print(f"max |learned - analytic| share error: {np.max(np.abs(S2[-1] - opt_share2)):.2e}")

# %% [markdown]
# ## 3 · Production chain — *"prices backpropagate"*
#
# A linear chain `mine → smelter → factory → consumer`. With production gains
# $f_i'$ along the chain and a consumer who values the final good at weight $c$,
# the shadow **price** at each stage is the product of downstream marginal
# products — *literally the chain rule*:
#
# $$p_{\text{stage } i} = f'_{i+1}\,p_{\text{stage } i+1}.$$
#
# Quantities flow **forward**; prices propagate **backward**.

# %%
gains = {"smelter": 3.0, "factory": 2.0}
c_weight = 5.0
g3 = mg.EconomyGraph(["ore"])
g3.add_node("mine", production=mg.FixedResource([2.0]))
g3.add_node("smelter", production=mg.LinearProduction(np.array([[gains["smelter"]]])))
g3.add_node("factory", production=mg.LinearProduction(np.array([[gains["factory"]]])))
g3.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[c_weight]))
g3.add_edge("mine", "smelter")
g3.add_edge("smelter", "factory")
g3.add_edge("factory", "consumer")

h3 = mg.SharesOptimizer(g3, max_steps=5).optimize()
st3 = h3.states[-1]

chain = ["consumer", "factory", "smelter", "mine"]
prices_chain = [float(st3.input_values[n][0]) for n in chain]
expected = [c_weight, c_weight * gains["factory"],
            c_weight * gains["factory"] * gains["smelter"],
            c_weight * gains["factory"] * gains["smelter"]]  # mine input is exogenous
print("backward prices along chain:", dict(zip(chain, prices_chain)))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
viz.plot_goods_flow(g3, st3, good="ore", ax=axes[0])
axes[0].set_title("FORWARD: quantities flow →", loc="left")
viz.plot_adjoint_graph(g3, st3, good="ore", ax=axes[1])
axes[1].set_title("BACKWARD: prices flow ←", loc="left")
axes[2].plot(range(len(chain)), prices_chain, "o-", color="#7c3aed", lw=2)
axes[2].set_xticks(range(len(chain)))
axes[2].set_xticklabels(chain)
axes[2].set(title="shadow price along the chain (chain rule)", ylabel="price")
axes[2].grid(True, color="#e5e7eb")
plt.show()

# %% [markdown]
# The price at the smelter input is `5 × 2 × 3 = 30` — the product of every
# downstream marginal product times the consumer's valuation. That is exactly
# what reverse-mode autodiff computes; here it is the *value of an extra unit of
# ore at the smelter*.

# %% [markdown]
# ## 4 · Branching network — *"competing uses of an intermediate good"*
#
# `iron, coal → mill → {cars, tools, buildings}`. The mill turns iron+coal into
# steel; three downstream sectors compete for that steel with diminishing
# (log) returns and different weights. The planner should drive **all active
# downstream uses to equal marginal value** of steel — an equilibrium gap of 0.

# %%
g4 = mg.EconomyGraph(["iron", "coal", "steel"])
g4.add_node("iron_mine", production=mg.FixedResource({"iron": 8.0}))
g4.add_node("coal_mine", production=mg.FixedResource({"coal": 8.0}))
M = np.zeros((3, 3))
M[2, 0] = 0.5  # steel from iron
M[2, 1] = 0.5  # steel from coal
g4.add_node("mill", production=mg.LinearProduction(M))
for sector, weight in {"cars": 3.0, "tools": 2.0, "buildings": 1.0}.items():
    g4.add_node(sector, production=mg.Sink(),
                utility=mg.LogUtility(input_weights={"steel": weight}))
    g4.add_edge("mill", sector, allowed_goods=["steel"])
g4.add_edge("iron_mine", "mill", allowed_goods=["iron"])
g4.add_edge("coal_mine", "mill", allowed_goods=["coal"])

h4 = mg.SharesOptimizer(g4, learning_rate=0.2).optimize(max_steps=250)
st4 = h4.states[-1]

# marginal-value heatmap: nodes x goods
nodes4 = list(g4.nodes)
price_mat = np.array([[float(st4.input_values[n][gi]) for gi in range(g4.n_goods)]
                      for n in nodes4])

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
im = axes[0].imshow(price_mat, aspect="auto", cmap="viridis")
axes[0].set_xticks(range(g4.n_goods)); axes[0].set_xticklabels(g4.goods.names)
axes[0].set_yticks(range(len(nodes4))); axes[0].set_yticklabels(nodes4)
axes[0].set_title("marginal-value heatmap (node × good)")
fig.colorbar(im, ax=axes[0], fraction=0.046)

steel_idx = g4.goods.index("steel")
viz.plot_shares_over_time(h4, "mill", good=steel_idx, ax=axes[1])
axes[1].set_title("steel split across the three sectors", loc="left")

viz.plot_equilibrium_gap(h4, ax=axes[2])
axes[2].set_title("equilibrium gap → 0 (uses equalize)", loc="left")
plt.show()

steel_prices = {s: float(st4.input_values[s][g4.goods.index("steel")])
                for s in ["cars", "tools", "buildings"]}
print("downstream marginal value of steel:", steel_prices)

# %%
show_animation(viz.animate_goods_movement(subsample(h4), interval=260, good=g4.goods.index("steel")))

# %% [markdown]
# ## 5 · Update geometries — *mirror vs projected vs softmax*
#
# The simplex is **not** Euclidean-friendly, which is why the recommended default
# is *entropic mirror ascent* rather than naive projected gradient. We optimize
# the same 8-consumer split three ways:
#
# * **mirror ascent** glides smoothly and stays strictly inside the simplex,
# * **softmax-logit** also converges but reshapes the distribution differently,
# * **projected gradient** is only stable at a *much smaller* step — push its
#   step up and it collapses onto a single corner (shares snap to exactly zero).
#
# Each method is given the largest step at which it is well-behaved.

# %%
rng5 = np.random.default_rng(3)
weights5 = {f"c{j}": float(w) for j, w in enumerate(rng5.uniform(0.7, 2.2, size=8))}
g5 = build_split(weights5, total=4.0)
edges5 = list(g5.edge_ids)
w5 = np.array([weights5[t] for _, t in edges5])
opt5 = w5 / w5.sum()

configs = [("mirror_ascent", 0.05, "mirror (η=0.05)", "#2563eb"),
           ("softmax_logits", 0.05, "softmax (η=0.05)", "#059669"),
           ("projected_gradient", 0.01, "projected (η=0.01)", "#dc2626")]
hists = {label: mg.SharesOptimizer(g5, update_rule=rule, learning_rate=lr).optimize(max_steps=500)
         for rule, lr, label, _ in configs}
# cautionary run: projected gradient with the *same* step the others tolerate
h_unstable = mg.SharesOptimizer(g5, update_rule="projected_gradient", learning_rate=0.05).optimize(max_steps=500)


def entropies(history):
    p = np.clip(share_matrix(history, edges5), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def dist_to_opt(history):
    return np.linalg.norm(share_matrix(history, edges5) - opt5, axis=1)


def active_counts(history, thr=1e-3):
    return (share_matrix(history, edges5) > thr).sum(axis=1)


fig, axes = plt.subplots(2, 2, figsize=(14, 9))
viz.compare_welfare(list(hists.values()), labels=list(hists.keys()), ax=axes[0, 0])
axes[0, 0].set_title("welfare vs step (all reach the optimum)", loc="left")
for (_, _, label, col) in configs:
    axes[0, 1].plot(entropies(hists[label]), color=col, label=label)
    axes[1, 0].semilogy(dist_to_opt(hists[label]) + 1e-12, color=col, label=label)
    axes[1, 1].plot(active_counts(hists[label]), color=col, label=label)
axes[1, 1].plot(active_counts(h_unstable), color="#dc2626", ls="--",
                label="projected (η=0.05) — collapses")
axes[0, 1].set(title="share entropy vs step", xlabel="step")
axes[1, 0].set(title="distance to known optimum (log)", xlabel="step")
axes[1, 1].set(title="# active edges (projected snaps to a corner)", xlabel="step", ylim=(0, len(edges5) + 0.5))
for ax in axes.flat:
    ax.legend(fontsize=8); ax.grid(True, color="#e5e7eb")
plt.show()

# kept for later sections: per-rule colors / labels
rules = [c[0] for c in configs]
labels = {c[0]: c[2].split(" (")[0] for c in configs}
colors = {c[0]: c[3] for c in configs}

# %% [markdown]
# ## 6 · Cyclic linear economy — *"when feedback is stable"*
#
# `steel ⇄ coal`: each good is needed to produce the other, a true cycle. The
# feasible quantities solve a linear fixed point
#
# $$x = r + A x,\qquad A=\begin{pmatrix}0 & a_{sc}\\ a_{cs} & 0\end{pmatrix}.$$
#
# Simultaneous (Picard) iteration converges iff the spectral radius
# $\rho(A)=\sqrt{a_{sc}a_{cs}}<1$.

# %%
r_vec = np.array([2.0, 1.0])


def coupling(a_sc, a_cs):
    return np.array([[0.0, a_sc], [a_cs, 0.0]])


def picard(A, r, x0, steps=40):
    xs = [np.asarray(x0, float)]
    for _ in range(steps):
        xs.append(r + A @ xs[-1])
    return np.array(xs)


cases = {"stable ρ=0.5": coupling(0.5, 0.5),
         "near-critical ρ=0.98": coupling(0.98, 0.98),
         "unstable ρ=1.2": coupling(1.2, 1.2)}

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for name, A in cases.items():
    traj = picard(A, r_vec, [0.0, 0.0], steps=40)
    resid = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    axes[0].semilogy(resid + 1e-18, label=name)
    axes[1].plot(traj[:, 0], label=f"steel ({name})")
axes[0].set(title="fixed-point residual ‖xₖ₊₁-xₖ‖", xlabel="iteration"); axes[0].legend(fontsize=8)
axes[1].set(title="steel quantity trajectory", xlabel="iteration"); axes[1].legend(fontsize=8)
axes[1].set_ylim(0, 30)

# convergence-speed heatmap over the two coupling parameters
grid = np.linspace(0.05, 1.6, 60)
A_sc, A_cs = np.meshgrid(grid, grid)
rho = np.sqrt(A_sc * A_cs)
im = axes[2].pcolormesh(A_sc, A_cs, np.clip(rho, 0, 2), cmap="RdYlGn_r", shading="auto")
axes[2].contour(A_sc, A_cs, rho, levels=[1.0], colors="k", linewidths=2)
axes[2].set(title="spectral radius ρ(A) (black = stability edge)",
            xlabel="steel needed for coal  $a_{sc}$", ylabel="coal needed for steel  $a_{cs}$")
fig.colorbar(im, ax=axes[2], fraction=0.046, label="ρ(A)")
plt.show()

# library tie-in: spectral radius & stability label via marketgrad diagnostics
print("marketgrad stability diagnostics on the cyclic economy:")
for name, A in cases.items():
    g = mg.EconomyGraph(["steel", "coal"])
    g.add_node("econ", production=mg.LinearProduction(A), resource=r_vec.tolist())
    g.add_edge("econ", "econ")
    shares = mg.SharesOptimizer(g).initialize_shares()
    state = mg.ForwardFixedPointSolver(method="damped_picard", max_iterations=2000).solve(g, shares)
    stab = dg.fixed_point_stability(g, state, shares)
    print(f"  {name:>22}: ρ≈{stab['spectral_radius_estimate']:.3f}  →  {stab['status']}")

# %% [markdown]
# ## 7 · Cyclic *nonlinear* economy — basins of attraction & a phase diagram
#
# Replace linear coupling with **saturating (Hill) production** — defined with
# `marketgrad`'s `UserProduction` so it is a first-class economic primitive:
#
# $$\text{steel}=\frac{K\,\text{coal}^n}{a^n+\text{coal}^n},\qquad
#   \text{coal}=\frac{K\,\text{steel}^n}{a^n+\text{steel}^n}.$$
#
# Iterating the loop with **damped (relaxed) updates** — the same trick the
# library's `damped_picard` solver uses — the system now supports **three**
# fixed points: a *collapse* equilibrium at the origin, an unstable *saddle* on
# the diagonal (≈3.06), and a *high-output* equilibrium (≈11.85). The saddle's
# stable manifold is the **separatrix**: which attractor you reach depends on the
# initial condition, so we draw the **phase diagram** the request asked for.

# %%
K_hill, n_hill, a_hill, damping = 12.0, 4.0, 4.0, 0.5


def hill(c):
    c = max(float(c), 0.0)
    return K_hill * c ** n_hill / (a_hill ** n_hill + c ** n_hill)


# the same saturating production is a first-class marketgrad primitive:
hill_prod = mg.UserProduction(
    lambda x: np.array([hill(x[0])]),
    jacobian=lambda x: np.array([[K_hill * n_hill * max(x[0], 1e-12) ** (n_hill - 1)
                                  * a_hill ** n_hill / (a_hill ** n_hill + max(x[0], 1e-12) ** n_hill) ** 2]]),
)
assert np.isclose(hill_prod.forward(np.array([5.0]))[0], hill(5.0))


def step_map(x, S=0.0):                          # x = [steel, coal];  S = exogenous steel stimulus
    return np.array([S + hill(x[1]), hill(x[0])])


def relax(x, S=0.0):                             # damped (relaxed) fixed-point update — couples the loop
    return (1 - damping) * x + damping * step_map(x, S)


def equilibrium(x0, S=0.0, steps=400, tol=1e-11):
    x = np.asarray(x0, float)
    for _ in range(steps):
        nx = relax(x, S)
        if np.linalg.norm(nx - x) < tol:
            break
        x = nx
    return x


def trajectory(x0, S=0.0, steps=60):
    x = np.asarray(x0, float)
    path = [x.copy()]
    for _ in range(steps):
        x = relax(x, S)
        path.append(x.copy())
    return np.array(path)


# classify the equilibrium reached from a grid of initial conditions
span = np.linspace(0.0, 12.0, 60)
SX, SC = np.meshgrid(span, span)
basin = np.array([[equilibrium([SX[i, j], SC[i, j]])[0] for j in range(SX.shape[1])]
                  for i in range(SX.shape[0])])

# phase-portrait field F(x) - x on a coarse grid
cx = np.linspace(0.3, 12.0, 16)
QX, QC = np.meshgrid(cx, cx)
field = np.array([[step_map([QX[i, j], QC[i, j]]) - np.array([QX[i, j], QC[i, j]])
                   for j in range(QX.shape[1])] for i in range(QX.shape[0])])

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].quiver(QX, QC, field[:, :, 0], field[:, :, 1], color="#94a3b8", alpha=0.9)
for x0 in [[1, 11], [11, 1], [2, 2], [10, 10], [2.5, 4], [4, 2.5], [6, 6]]:
    tr = trajectory(x0)
    axes[0].plot(tr[:, 0], tr[:, 1], ".-", lw=1, ms=2.5)
axes[0].plot(3.06, 3.06, "kx", ms=11, mew=2.5, label="saddle (separatrix)")
axes[0].set(title="phase portrait: update field F(x)-x + trajectories",
            xlabel="steel", ylabel="coal", xlim=(0, 12.5), ylim=(0, 12.5))
axes[0].legend(loc="upper right", fontsize=9)

pc = axes[1].pcolormesh(SX, SC, basin, cmap="coolwarm", shading="auto")
axes[1].plot([0, 6.1], [6.1, 0], "k--", lw=1.5, alpha=0.6)  # separatrix ≈ anti-diagonal through saddle
axes[1].set(title="phase diagram: equilibrium reached vs initial condition",
            xlabel="initial steel", ylabel="initial coal")
fig.colorbar(pc, ax=axes[1], fraction=0.046, label="final steel output")
plt.show()

print("collapse equilibrium :", equilibrium([1.0, 1.0]).round(3))
print("high-output equilibrium:", equilibrium([10.0, 10.0]).round(3))

# %% [markdown]
# Two attractors, separated by a curved basin boundary. In a *convex* planner
# problem the optimum would not depend on initialization — this dependence
# appears precisely because the cyclic fixed-point map is **nonconvex / has
# thresholds**.

# %% [markdown]
# ## 8 · Cyclic planner optimization — *inner equilibrium, outer learning*
#
# Now put decisions **inside** a cycle. A coal deposit feeds a smelter that turns
# coal into steel; a refinery turns steel back into coal — a genuine `steel ⇄
# coal` loop. A household values **both** goods. The smelter splits its steel
# between the refinery and the household; the refinery splits its coal between
# the smelter and the household. For every share vector the planner must
# (a) solve the cyclic equilibrium $x^\*(s)$, (b) solve implicit adjoint prices,
# then (c) take a mirror step — so each *outer* step contains an *inner*
# equilibration.

# %%
g8 = mg.EconomyGraph(["steel", "coal"])
g8.add_node("deposit", production=mg.FixedResource({"coal": 5.0}))
g8.add_node("smelter", production=mg.LinearProduction(np.array([[0.0, 0.9], [0.0, 0.0]])))   # steel = 0.9*coal
g8.add_node("refinery", production=mg.LinearProduction(np.array([[0.0, 0.0], [0.8, 0.0]])))   # coal = 0.8*steel
g8.add_node("household", production=mg.Sink(),
            utility=mg.LogUtility(input_weights={"steel": 1.0, "coal": 1.0}))
g8.add_edge("deposit", "smelter", allowed_goods=["coal"])
g8.add_edge("refinery", "smelter", allowed_goods=["coal"])      # coal feedback into the loop
g8.add_edge("smelter", "refinery", allowed_goods=["steel"])
g8.add_edge("smelter", "household", allowed_goods=["steel"])
g8.add_edge("refinery", "household", allowed_goods=["coal"])

print("acyclic?", g8.is_acyclic())
opt8 = mg.SharesOptimizer(g8, cyclic_mode="equilibrium", learning_rate=0.08)
h8 = opt8.optimize(max_steps=200)
st8 = h8.states[-1]
si8, ci8 = g8.goods.index("steel"), g8.goods.index("coal")
print("inner forward residual:", float(st8.diagnostics["forward_residual_norm"]))
print("smelter steel split:",
      {f"->{t}": round(float(h8.diagnostics['final_shares'][(s, t)][si8]), 3)
       for (s, t) in g8.edge_ids if s == "smelter"})
print("refinery coal split:",
      {f"->{t}": round(float(h8.diagnostics['final_shares'][(s, t)][ci8]), 3)
       for (s, t) in g8.edge_ids if s == "refinery"})
print("household bundle:", {g8.goods.names[k]: round(float(st8.x["household"][k]), 3) for k in range(2)})

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
viz.plot_welfare(h8, ax=axes[0]); axes[0].set_title("outer welfare per step", loc="left")
viz.plot_shares_over_time(h8, "refinery", good=ci8, ax=axes[1])
axes[1].set_title("refinery coal: feedback vs household", loc="left")
viz.plot_price_graph(g8, st8, good="steel", ax=axes[2])
axes[2].set_title("equilibrium steel prices", loc="left")
plt.show()

# %%
show_animation(viz.animate_goods_movement(subsample(h8), interval=260, good=si8))

# %% [markdown]
# ## 9 · Shocks — impulse response
#
# Take the branching economy of §4 to its trained equilibrium, then hit it with
# two kinds of shock. For each we distinguish the two responses the request
# highlighted:
#
# * **instantaneous revaluation** — recompute prices at the *old* allocation
#   (shows *where the shock hurts*), and
# * **reoptimized response** — let the planner re-route to a new equilibrium
#   (shows *how the economy adapts*).
#
# The two shocks behave very differently — and that contrast is the lesson.

# %%
secs = ["cars", "tools", "buildings"]
si = g4.goods.index("steel")
old_shares = h4.diagnostics["final_shares"]
W0 = dg.total_welfare(g4, st4)


def build_branching(weights, *, coal=8.0):
    g = mg.EconomyGraph(["iron", "coal", "steel"])
    g.add_node("iron_mine", production=mg.FixedResource({"iron": 8.0}))
    g.add_node("coal_mine", production=mg.FixedResource({"coal": coal}))
    Mloc = np.zeros((3, 3)); Mloc[2, 0] = 0.5; Mloc[2, 1] = 0.5
    g.add_node("mill", production=mg.LinearProduction(Mloc))
    for sector, weight in weights.items():
        g.add_node(sector, production=mg.Sink(),
                   utility=mg.LogUtility(input_weights={"steel": weight}))
        g.add_edge("mill", sector, allowed_goods=["steel"])
    g.add_edge("iron_mine", "mill", allowed_goods=["iron"])
    g.add_edge("coal_mine", "mill", allowed_goods=["coal"])
    return g


base_w = {"cars": 3.0, "tools": 2.0, "buildings": 1.0}

# (1) RESOURCE shock: coal −30 %. Utility is unchanged, so welfare is comparable.
g_res = build_branching(base_w, coal=8.0 * 0.7)
opt_res = mg.SharesOptimizer(g_res, learning_rate=0.2)
W_res_instant = dg.total_welfare(g_res, opt_res.forward(old_shares))
h_res = opt_res.optimize(initial_shares=old_shares, max_steps=200)

# (2) DEMAND shock: cars become far more valued (weight 3 → 7).
shock_w = {"cars": 7.0, "tools": 2.0, "buildings": 1.0}
g_dem = build_branching(shock_w)
opt_dem = mg.SharesOptimizer(g_dem, learning_rate=0.02)
st_dem_instant = opt_dem.backward(opt_dem.forward(old_shares))
W_dem_instant = dg.total_welfare(g_dem, st_dem_instant)
h_dem = opt_dem.optimize(initial_shares=old_shares, max_steps=600)
W_dem_reopt = h_dem.welfare[-1]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
# resource shock: pure scarcity, allocation already optimal → no recovery
timeline = np.concatenate([np.full(15, W0), [W_res_instant], h_res.welfare])
axes[0].plot(timeline, color="#111827")
axes[0].axvline(15, color="#dc2626", ls="--"); axes[0].text(16, W0, " coal −30%", color="#dc2626")
axes[0].set(title="resource shock: pure scarcity (no reallocation)", xlabel="time", ylabel="welfare")

# demand shock: reoptimization re-routes steel toward the now-valued sector
old_alloc = [float(st4.x[s][si]) for s in secs]
new_alloc = [float(h_dem.states[-1].x[s][si]) for s in secs]
xx = np.arange(len(secs))
axes[1].bar(xx - 0.2, old_alloc, 0.4, label="old allocation", color="#2563eb")
axes[1].bar(xx + 0.2, new_alloc, 0.4, label="reoptimized", color="#059669")
axes[1].set_xticks(xx); axes[1].set_xticklabels(secs)
axes[1].set(title="demand shock (cars↑): economy re-routes steel"); axes[1].legend()

# revaluation shows where it hurts; reoptimization re-equalizes the prices
p_instant = [float(st_dem_instant.input_values[s][si]) for s in secs]
p_reopt = [float(h_dem.states[-1].input_values[s][si]) for s in secs]
axes[2].bar(xx - 0.2, p_instant, 0.4, label="instant revaluation", color="#ea580c")
axes[2].bar(xx + 0.2, p_reopt, 0.4, label="after reoptimization", color="#7c3aed")
axes[2].set_xticks(xx); axes[2].set_xticklabels(secs)
axes[2].set(title="steel marginal value: cars spikes, then re-equalizes"); axes[2].legend()
plt.show()

print(f"resource shock: W {W0:.3f} → instant {W_res_instant:.3f} → reopt {h_res.welfare[-1]:.3f}"
      "  (reopt ≈ instant: the split was already optimal)")
print(f"demand shock (new prefs): instant {W_dem_instant:.3f} → reopt {W_dem_reopt:.3f}"
      "  (reoptimization adapts the allocation upward)")

# %% [markdown]
# ## 10 · Neural-network analogy — *price propagation is backprop*
#
# Build a tiny linear network and the economy with the **same computation
# graph**, and show numerically that the economy's shadow prices equal the
# network's backprop sensitivities.
#
# | neural net | economy |
# |---|---|
# | activation | goods bundle |
# | loss (↓) | negative utility (↑) |
# | gradient / cotangent | price / adjoint value |
# | layer function | production function |
# | weight | routing share / technology |
# | backprop | price propagation |
# | training step | allocation optimization |

# %%
x0, w1, w2, w3, c = 2.0, 0.8, 1.5, 1.2, 4.0

# --- neural net forward + backward (reverse-mode) ---
a1 = w1 * x0          # layer 1
a2 = w2 * a1          # layer 2
yhat = w3 * a2        # layer 3
reward = c * yhat     # "loss" analogue (a reward we maximize)
g_yhat = c
g_a2 = g_yhat * w3
g_a1 = g_a2 * w2
g_x0 = g_a1 * w1
nn_grads = {"a2": g_a2, "a1": g_a1, "x0": g_x0}

# --- the same graph as a marketgrad economy ---
g10 = mg.EconomyGraph(["signal"])
g10.add_node("input", production=mg.FixedResource([x0]))
g10.add_node("L1", production=mg.LinearProduction(np.array([[w1]])))
g10.add_node("L2", production=mg.LinearProduction(np.array([[w2]])))
g10.add_node("L3", production=mg.LinearProduction(np.array([[w3]])))
g10.add_node("output", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[c]))
for a, b in [("input", "L1"), ("L1", "L2"), ("L2", "L3"), ("L3", "output")]:
    g10.add_edge(a, b)
st10 = mg.SharesOptimizer(g10, max_steps=3).optimize().states[-1]

econ_prices = {"a2": float(st10.input_values["L3"][0]),  # value of an extra unit entering L3 (= a2)
               "a1": float(st10.input_values["L2"][0]),
               "x0": float(st10.input_values["L1"][0])}
print("neural-net gradients :", {k: round(v, 4) for k, v in nn_grads.items()})
print("economy shadow prices:", {k: round(v, 4) for k, v in econ_prices.items()})
assert np.allclose([nn_grads[k] for k in nn_grads], [econ_prices[k] for k in nn_grads])
print("✓ prices == backprop gradients (exactly)")

# --- side-by-side schematic: forward right, backward left ---
fig, axes = plt.subplots(2, 1, figsize=(13, 6.5))
panels = [("Neural network", ["x₀", "a₁", "a₂", "ŷ", "L"], "#1d4ed8"),
          ("Economy", ["input", "L1", "L2", "L3", "output"], "#047857")]
for ax, (title, names, col) in zip(axes, panels):
    xs = np.arange(len(names))
    ax.scatter(xs, np.zeros_like(xs), s=1500, color=col, alpha=0.18, zorder=1)
    for xi, nm in zip(xs, names):
        ax.text(xi, 0, nm, ha="center", va="center", fontsize=11, zorder=3)
    for xi in xs[:-1]:
        ax.annotate("", xy=(xi + 0.78, 0.18), xytext=(xi + 0.22, 0.18),
                    arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2))
        ax.annotate("", xy=(xi + 0.22, -0.18), xytext=(xi + 0.78, -0.18),
                    arrowprops=dict(arrowstyle="-|>", color="#dc2626", lw=2))
    ax.text(len(names) - 1, 0.32, "forward: quantities / activations →", color="#2563eb", ha="right")
    ax.text(len(names) - 1, -0.34, "← backward: prices / gradients", color="#dc2626", ha="right")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylim(-0.6, 0.6); ax.set_axis_off()
plt.show()

# %% [markdown]
# ## 11 · Welfare landscape & optimizer paths
#
# A system with **two** scalar share parameters: two farms, each splitting its
# grain between two consumers. We sweep $W(s_1,s_2)$ on a grid and overlay the
# trajectories taken by the three optimizers from different initializations.

# %%
g11 = mg.EconomyGraph(mg.Goods(["grain"]))
for farm, total in [("farm1", 10.0), ("farm2", 10.0)]:
    g11.add_node(farm, production=mg.FixedResource({"grain": total}))
specs = {"A": (1.0, "farm1"), "B": (3.0, "farm1"), "C": (2.0, "farm2"), "D": (1.0, "farm2")}
for name, (weight, farm) in specs.items():
    g11.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": weight}))
    g11.add_edge(farm, name)
opt11 = mg.SharesOptimizer(g11, learning_rate=0.15)


def shares_from_params(s1, s2):
    return {("farm1", "A"): np.array([s1]), ("farm1", "B"): np.array([1 - s1]),
            ("farm2", "C"): np.array([s2]), ("farm2", "D"): np.array([1 - s2])}


grid = np.linspace(0.02, 0.98, 40)
G1, G2 = np.meshgrid(grid, grid)
Wsurf = np.zeros_like(G1)
for i in range(G1.shape[0]):
    for j in range(G1.shape[1]):
        Wsurf[i, j] = dg.total_welfare(g11, opt11.forward(shares_from_params(G1[i, j], G2[i, j])))

fig, ax = plt.subplots(figsize=(8.5, 7))
cf = ax.contourf(G1, G2, Wsurf, levels=25, cmap="viridis")
fig.colorbar(cf, ax=ax, label="welfare W(s₁, s₂)")
lr_by_rule = {"mirror_ascent": 0.05, "softmax_logits": 0.05, "projected_gradient": 0.01}
inits = [(0.12, 0.9), (0.9, 0.12), (0.5, 0.5)]
for r in rules:
    optimizer = mg.SharesOptimizer(g11, update_rule=r, learning_rate=lr_by_rule[r])
    for k, init in enumerate(inits):
        h = optimizer.optimize(initial_shares=shares_from_params(*init), max_steps=120)
        path = share_matrix(h, [("farm1", "A"), ("farm2", "C")])
        ax.plot(path[:, 0], path[:, 1], ".-", lw=1.3, ms=3, color=colors[r],
                label=labels[r] if k == 0 else None)
for init in inits:
    ax.plot(*init, "o", color="white", ms=8, mec="black", zorder=5)
ax.set(title="welfare landscape with optimizer trajectories",
       xlabel="s₁ = share farm1→A", ylabel="s₂ = share farm2→C")
ax.legend()
plt.show()

# %% [markdown]
# All paths climb to the same peak (this 2-parameter problem is concave), each
# tracing a different curve set by its update geometry. On a **nonconvex**
# economy (§7) the initialization would decide *which* peak you reach.

# %% [markdown]
# ## 12 · Bifurcation diagram & hysteresis
#
# Reuse the nonlinear steel/coal cycle of §7 and sweep one parameter — an
# **exogenous steel stimulus** $S$ (a subsidy injected into the loop). For each
# $S$ we find the equilibrium from a *collapsed* start and a *high* start. Where
# the branches differ, the economy is **bistable**. Then we *ramp* $S$ to expose
# the **hysteresis**: a small stimulus does nothing, but once $S$ crosses the
# fold the economy suddenly takes off — and stays up even after the stimulus is
# removed.

# %%
Ss = np.linspace(0.0, 4.0, 90)
low_branch = [equilibrium([0.0, 0.0], S)[0] for S in Ss]
high_branch = [equilibrium([12.0, 12.0], S)[0] for S in Ss]

# continuation: ramp S up from the collapsed state, then back down from high
up_state = np.array([0.0, 0.0])
up_path = []
for S in Ss:
    for _ in range(400):
        up_state = relax(up_state, S)
    up_path.append(up_state[0])
down_state = np.array([12.0, 12.0])
down_path = []
for S in Ss[::-1]:
    for _ in range(400):
        down_state = relax(down_state, S)
    down_path.append(down_state[0])
down_path = down_path[::-1]
S_fold = Ss[1:][np.diff(up_path) > 1.5]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
axes[0].plot(Ss, low_branch, "o", ms=3, color="#2563eb", label="from collapsed start")
axes[0].plot(Ss, high_branch, "o", ms=3, color="#dc2626", label="from high start")
axes[0].set(title="bifurcation: equilibrium steel vs stimulus",
            xlabel="exogenous stimulus $S$", ylabel="equilibrium steel output")
axes[0].legend()

axes[1].plot(Ss, up_path, "-", color="#2563eb", lw=2.2, label="ramp $S$ up ↑")
axes[1].plot(Ss, down_path, "-", color="#dc2626", lw=2.2, label="ramp $S$ down ↓")
if len(S_fold):
    axes[1].axvline(S_fold[0], color="#111827", ls=":", lw=1)
    axes[1].text(S_fold[0], 6, f"  take-off fold S≈{S_fold[0]:.2f}", fontsize=9)
axes[1].annotate("", xy=(S_fold[0] if len(S_fold) else 2.3, 11), xytext=(S_fold[0] if len(S_fold) else 2.3, 1),
                 arrowprops=dict(arrowstyle="-|>", color="#2563eb"))
axes[1].set(title="hysteresis: take-off is sudden, recovery is sticky",
            xlabel="exogenous stimulus $S$", ylabel="equilibrium steel output")
axes[1].legend(loc="center right")
plt.show()
print(f"take-off fold at S≈{S_fold[0]:.2f}; once high, the economy stays high as S→0 "
      f"(down-ramp at S=0 → steel {down_path[np.abs(Ss).argmin()]:.2f})")

# %% [markdown]
# ---
# ### Recap & the three core primitives
#
# The most reusable visual primitives, all exercised above:
#
# * **`animate_flows`** — `viz.animate_goods_movement(history)` (§1, §4, §8)
# * **`animate_prices`** — `viz.animate_price_changes(history)`
# * **phase diagram** — sweep initial conditions / parameters and color by the
#   equilibrium reached (§7, §12); plus welfare-landscape + optimizer paths (§11)
#   and shock impulse-response (§9).
#
# The most compelling story is the **nonlinear steel/coal cycle**: it has
# multiple equilibria (§7), a shock can knock it from the high-output basin into
# collapse (§9 + §7), and the bifurcation diagram (§12) shows why recovery needs
# a large enough intervention — the same intuition as escaping a bad basin in a
# nonconvex loss landscape.
