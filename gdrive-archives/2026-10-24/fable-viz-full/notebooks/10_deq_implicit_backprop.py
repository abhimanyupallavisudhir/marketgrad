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
# # 10 — A cyclic economy is a deep equilibrium model
#
# In an acyclic economy, quantities are computed by a forward sweep and prices
# by a backward sweep (notebook 09). In a **cyclic** economy — steel needs coal,
# coal needs steel — there is no sweep order. Quantities solve a **fixed-point
# equation** and prices solve an **implicit adjoint equation**:
#
# $$x^* = r + S^\top f(x^*), \qquad (I - J_F(x^*)^\top)\,\lambda = \nabla_x W .$$
#
# This is *exactly* the mathematics of a **deep equilibrium model (DEQ)**:
#
# | DEQ | cyclic economy |
# |---|---|
# | equilibrium layer $z^* = f_\theta(z^*, x)$ | cyclic feasibility $x^* = r + S^\top f(x^*)$ |
# | fixed-point solver (inference) | production settling into steady state |
# | implicit function theorem (backward) | mutually consistent shadow prices |
# | truncated backprop-through-solver | a few rounds of price renegotiation |
# | contraction rate $\rho(J)$ | how tightly the supply loop is coupled |
#
# We make each row of that table a picture.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz
from marketgrad.solvers import cyclic_jacobian_f_map, fixed_point_map

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=6, suppress=True)

# %% [markdown]
# ## The economy: a steel⇄coal loop with a consumer tap
#
# `mill` turns coal into steel through a saturating (Hill) technology,
# `mine` turns steel into coal, and a consumer taps a fraction
# $\theta = 0.15$ of the mill's steel. The share $\theta$ is the interesting
# control: raise it and you consume more today but starve the loop.

# %%
A, K, N = 16.0, 6.0, 4.0


def hill(z):
    zn = np.maximum(z, 0.0) ** N
    return A * zn / (K**N + zn)


def hill_prime(z):
    z = np.maximum(z, 1e-12)
    return A * N * K**N * z ** (N - 1) / (K**N + z**N) ** 2


def build_loop_economy():
    graph = mg.EconomyGraph(["steel", "coal"])
    mill = mg.UserProduction(
        lambda x: np.array([hill(x[1]), 0.0]),
        jacobian=lambda x: np.array([[0.0, hill_prime(x[1])], [0.0, 0.0]]),
    )
    mine = mg.UserProduction(
        lambda x: np.array([0.0, hill(x[0])]),
        jacobian=lambda x: np.array([[0.0, 0.0], [hill_prime(x[0]), 0.0]]),
    )
    graph.add_node("mill", production=mill)
    graph.add_node("mine", production=mine)
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LogUtility(input_weights={"steel": 2.0}))
    graph.add_edge("mill", "mine")
    graph.add_edge("mill", "consumer")
    graph.add_edge("mine", "mill")
    return graph


THETA = 0.15
graph = build_loop_economy()
shares = {
    ("mill", "mine"): np.array([1.0 - THETA, 1.0]),  # steel share, coal share (mill makes no coal)
    ("mill", "consumer"): np.array([THETA, 0.0]),
    ("mine", "mill"): np.array([1.0, 1.0]),
}
# the loop is bistable: start warm so we settle on the *ignited* equilibrium
warm_start = mg.EconomyState(
    x={"mill": np.array([0.0, 12.0]), "mine": np.array([12.0, 0.0]), "consumer": np.zeros(2)},
    y={},
    q={},
)

# %% [markdown]
# ## 1. Forward solve = DEQ inference
#
# Solving $x^* = r + S^\top f(x)$ is what a DEQ does at inference time. The
# library offers the same menu a DEQ library would: plain iteration
# (`picard`), damped iteration, Anderson acceleration, Newton. We trace the
# residual of damped Picard by iterating the map by hand, and annotate the
# iteration counts the packaged solvers report. This loop is *loosely
# coupled* ($\rho \approx 0.14$), so undamped Picard already converges
# geometrically and the fancier solvers can't beat it — acceleration earns
# its keep near criticality, which part 2 makes painfully visible.

# %%
methods = ["picard", "damped_picard", "anderson", "newton"]
solver_iterations = {}
for method in methods:
    solver = mg.ForwardFixedPointSolver(method=method, tolerance=1e-12, damping=0.5)
    solved = solver.solve(graph, shares, initial_state=warm_start)
    solver_iterations[method] = solved.diagnostics["forward_iterations"]

state = mg.ForwardFixedPointSolver(method="damped_picard", tolerance=1e-14, damping=0.5).solve(
    graph, shares, initial_state=warm_start
)
print("equilibrium coal at mill:", state.x["mill"][1], " steel at mine:", state.x["mine"][0])
print("consumer steel intake:", state.x["consumer"][0])
print("solver iterations to 1e-12:", solver_iterations)

# residual trace of damped Picard, by hand
x = {node: warm_start.x[node].copy() for node in graph.nodes}
residuals = []
for _ in range(40):
    f_x, _, _ = fixed_point_map(graph, x, shares)
    residuals.append(float(np.sqrt(sum(np.sum((f_x[n] - x[n]) ** 2) for n in graph.nodes))))
    x = {node: 0.5 * x[node] + 0.5 * f_x[node] for node in x}

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
ax.semilogy(residuals, linewidth=2, color="#2563eb", label="damped Picard residual (by hand)")
for i, (method, count) in enumerate(solver_iterations.items()):
    ax.axvline(min(count, 39), color="#9ca3af", linewidth=0.9, linestyle=":")
    ax.annotate(f"{method}: {count} its", (min(count, 39), 10 ** (-1 - 2.4 * i)), fontsize=8, color="#374151")
ax.set_xlabel("iteration")
ax.set_ylabel(r"$\|x - F(x)\|$")
ax.set_title("DEQ inference: settling into the production fixed point", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)

# %% [markdown]
# ## 2. Backward solve = implicit differentiation
#
# A DEQ does not backprop through its solver iterations; it solves the
# *adjoint* linear system at the fixed point. The economy's version: prices
# must be **mutually consistent around the loop** — steel is valuable because
# it makes coal, which is valuable because it makes steel, which the consumer
# actually enjoys.
#
# The cheap alternative — run only $k$ rounds of price propagation
# $\lambda \leftarrow \nabla_x W + J_F^\top \lambda$ — is precisely
# **truncated backprop through the loop** (`SharesOptimizer(cyclic_mode="relaxed")`
# uses it). Its error decays geometrically at the loop's contraction rate
# $\rho(J_F)$.

# %%
exact = mg.AdjointSolver(method="direct").solve(graph, state)
opt = mg.SharesOptimizer(graph)  # only used for its gradient formula dW/ds = y * lambda
exact_gradients = opt.compute_share_gradients(exact)
grad_exact = float(exact_gradients[("mill", "consumer")][0])

rho = mg.spectral_radius_estimate(cyclic_jacobian_f_map(graph, state, shares))
print(f"exact dW/ds on the mill->consumer steel share = {grad_exact:.10f}")
print(f"loop contraction rho = {rho:.4f}")

ks = np.arange(1, 31)
errors = []
for k in ks:
    truncated = mg.AdjointSolver(method="fixed_point", max_iterations=int(k), tolerance=0.0).solve(graph, state)
    grad_k = float(opt.compute_share_gradients(truncated)[("mill", "consumer")][0])
    errors.append(abs(grad_k - grad_exact))
errors = np.array(errors)

# %% [markdown]
# For contrast, the same experiment on a **near-critical** loop — a linear
# plant that recycles 97% of its own output ($\rho \approx 0.97$). Tightly
# coupled loops make *both* inference and implicit gradients slow: criticality
# is expensive in economics for the same reason it is in DEQs.

# %%
def build_near_critical():
    graph2 = mg.EconomyGraph(["stuff"])
    graph2.add_node("plant", production=mg.LinearProduction(np.array([[0.99]])), resource=[1.0])
    graph2.add_node("user", production=mg.Sink(), utility=mg.LogUtility(input_weights=[1.0]))
    graph2.add_edge("plant", "plant")
    graph2.add_edge("plant", "user")
    return graph2


graph2 = build_near_critical()
shares2 = {("plant", "plant"): np.array([0.98]), ("plant", "user"): np.array([0.02])}
state2 = mg.ForwardFixedPointSolver(method="anderson", tolerance=1e-13).solve(graph2, shares2)
exact2 = mg.AdjointSolver(method="direct").solve(graph2, state2)
opt2 = mg.SharesOptimizer(graph2)
grad_exact2 = float(opt2.compute_share_gradients(exact2)[("plant", "user")][0])
rho2 = mg.spectral_radius_estimate(cyclic_jacobian_f_map(graph2, state2, shares2))

ks2 = np.arange(1, 201, 4)
errors2 = []
for k in ks2:
    truncated = mg.AdjointSolver(method="fixed_point", max_iterations=int(k), tolerance=0.0).solve(graph2, state2)
    grad_k = float(opt2.compute_share_gradients(truncated)[("plant", "user")][0])
    errors2.append(abs(grad_k - grad_exact2))
errors2 = np.array(errors2)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for ax, kk, err, r, label in (
    (axes[0], ks, errors, rho, f"Hill loop  (rho = {rho:.3f})"),
    (axes[1], ks2, errors2, rho2, f"near-critical linear loop  (rho = {rho2:.3f})"),
):
    positive = err > 0
    ax.semilogy(kk[positive], err[positive], "o-", markersize=3.5, linewidth=1.6, color="#2563eb", label="|truncated - exact|")
    anchor = err[0] if err[0] > 0 else 1e-16
    ax.semilogy(kk, anchor * r ** (kk - kk[0]), "--", color="#dc2626", linewidth=1.4, label=r"predicted $\rho^k$")
    ax.set_xlabel("price-propagation rounds k")
    ax.set_title(label, loc="left", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
axes[0].set_ylabel("share-gradient error")
fig.suptitle("Truncated backprop-through-the-loop converges at the loop's contraction rate", fontsize=11)

# %% [markdown]
# ## 3. Trust but verify: implicit gradient vs finite differences
#
# The implicit adjoint claims to be $\mathrm dW/\mathrm d\theta$ *through the
# equilibrium* — the total effect of tapping more steel, including the loop
# shrinking in response. Central finite differences on the fully re-solved
# equilibrium confirm it. (Moving share mass to the consumer means taking it
# from the mine, so the FD derivative corresponds to $G_{consumer} - G_{mine}$.)

# %%
def welfare_at(theta):
    trial_shares = {
        ("mill", "mine"): np.array([1.0 - theta, 1.0]),
        ("mill", "consumer"): np.array([theta, 0.0]),
        ("mine", "mill"): np.array([1.0, 1.0]),
    }
    solved = mg.ForwardFixedPointSolver(method="damped_picard", tolerance=1e-13, damping=0.5).solve(
        graph, trial_shares, initial_state=state
    )
    return mg.total_welfare(graph, solved)


h = 1e-6
fd = (welfare_at(THETA + h) - welfare_at(THETA - h)) / (2 * h)
implicit = float(exact_gradients[("mill", "consumer")][0] - exact_gradients[("mill", "mine")][0])
trunc5 = mg.AdjointSolver(method="fixed_point", max_iterations=5, tolerance=0.0).solve(graph, state)
g5 = opt.compute_share_gradients(trunc5)
truncated5 = float(g5[("mill", "consumer")][0] - g5[("mill", "mine")][0])

print(f"{'finite differences':>28}: {fd:.8f}")
print(f"{'implicit adjoint (exact)':>28}: {implicit:.8f}")
print(f"{'truncated adjoint (k=5)':>28}: {truncated5:.8f}")
assert abs(fd - implicit) < 1e-5

# %% [markdown]
# ## Takeaways
#
# * **Inference = production settling.** Picard/Anderson/Newton are
#   interchangeable numerics for the same economic fixed point; on a loose
#   loop plain iteration wins, and acceleration matters as $\rho \to 1$.
# * **Implicit differentiation = consistent prices.** No unrolling: one linear
#   solve at equilibrium prices the whole loop.
# * **Truncated backprop = partial renegotiation.** $k$ rounds of price
#   propagation leave a $\rho^k$ error — cheap and fine for loose loops
#   ($\rho \approx 0.14$ here), painful near criticality ($\rho \to 1$),
#   where the fully implicit solve is the only practical option.
# * The gradient the prices deliver is the *true* equilibrium-to-equilibrium
#   derivative — finite differences agree to 6+ digits.
