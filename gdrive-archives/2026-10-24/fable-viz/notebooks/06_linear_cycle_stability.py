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
