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
# # 06 — Cobwebs, hog cycles, and when iteration converges
#
# Notebook 05 met the fixed-point equation of a cyclic economy,
# $x^* = r + S^\top f(x^*)$. This notebook is about the **iteration** that is
# supposed to reach it:
#
# $$x^{t+1} = (1-\alpha)\,x^t + \alpha\big(r + S^\top f(x^t)\big).$$
#
# The same update has two readings, and `marketgrad` keeps them separate:
#
# * a **numerical solver** (damped Picard) hunting for $x^*$, where $\alpha$
#   is a tuning knob;
# * a **literal economic dynamic** with production lags, where $\alpha$ is
#   inertia and convergence is a *prediction about the world*.
#
# One number decides both fates: the spectral radius $\rho(J_F)$ of the
# economy map's Jacobian at the fixed point. $\rho < 1$: self-correcting.
# $\rho > 1$: self-amplifying — and *no amount of patience* fixes it, though
# damping sometimes can. We use 1-D **cobweb diagrams** — the classic tool of
# economic dynamics — to watch all of this happen.

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=3, suppress=True)

A, K, N = 16.0, 6.0, 4.0


def hill(z):
    zn = np.maximum(z, 0.0) ** N
    return A * zn / (K**N + zn)


def composite(c):  # one full trip around the steel-coal loop of notebook 05
    return float(hill(hill(c)))


# %% [markdown]
# ## Cobwebbing the poverty trap
#
# The two-node steel⇄coal loop of notebook 05 reduces to the 1-D map
# $c' = \mathrm{hill}(\mathrm{hill}(c))$: coal this round determines coal two
# production steps later. A cobweb diagram bounces between the map and the
# 45° line — each staircase step is one trip around the loop. Three starts,
# three verdicts: die, ignite, stay ignited.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
for ax, (c0, verdict) in zip(
    axes,
    [(2.0, "below the threshold: spirals into the trap"), (5.2, "just above: ignites"), (15.0, "already industrial: stays")],
):
    viz.plot_cobweb(composite, c0, steps=30, xmax=20.0, ax=ax, title=f"start c = {c0:g} — {verdict}", xlabel="coal this round", ylabel="coal next round")
plt.show()

# %% [markdown]
# ## Damping changes speed, not destiny (here)
#
# The damped map $g_\alpha(c) = (1-\alpha)c + \alpha\,g(c)$ has *the same*
# fixed points for every $\alpha$. Near a fixed point the error shrinks by the
# factor $|1 - \alpha + \alpha\,g'(c^*)|$ per round. The ignited equilibrium
# is strongly contractive ($g'(c^*) \approx 0.007$), so full-speed iteration
# ($\alpha = 1$) converges almost instantly — and damping only *slows it
# down*: an economy with more inertia takes longer to reach the same
# equilibrium.

# %%
c_star = 15.663
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
for alpha, color in [(1.0, "#2563eb"), (0.5, "#dc2626"), (0.2, "#059669")]:
    c, errors = 8.0, []
    for _ in range(40):
        errors.append(abs(c - c_star))
        c = (1 - alpha) * c + alpha * composite(c)
    axes[0].semilogy(errors, color=color, linewidth=2, label=f"damping α = {alpha:g}")
    axes[0].set_xlabel("production round")
    axes[0].set_ylabel("|c − c*|  (distance to ignited equilibrium)")

def damped(c, alpha=0.2):
    return (1 - alpha) * c + alpha * composite(c)

viz.plot_cobweb(damped, 8.0, steps=40, xmax=20.0, ax=axes[1], title="α = 0.2: same staircase, smaller steps", xlabel="coal this round", ylabel="coal next round")
axes[0].set_title("Convergence speed vs inertia", loc="left", fontsize=11, fontweight="bold")
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## The hog cycle: an economy that oscillates forever
#
# So far feedback was *positive* (more coal → more steel → more coal). Classic
# market instability comes from **negative feedback with a lag** — the cobweb
# theorem of agricultural economics. When hog prices are high, everyone
# breeds hogs; next season the market is flooded; prices crash; nobody breeds;
# scarcity returns...
#
# We build the minimal marketgrad version: a single self-loop node whose
# production *decreases* in its input, $f(x) = \max(b - a\,x,\ 0)$ — a
# congestion/glut technology (`LinearProduction` with a negative coefficient
# and a positive bias). The slope at the fixed point is $-a$, so
# $\rho(J_F) = a$: for $a > 1$ the naive economy can never settle.

# %%
def build_hogs(a=1.5, b=10.0, r=1.0):
    graph = mg.EconomyGraph(["hogs"])
    graph.add_node("farm", production=mg.LinearProduction(np.array([[-a]]), bias=[b]), resource=[r])
    graph.add_edge("farm", "farm")
    shares = {("farm", "farm"): np.ones(1)}
    return graph, shares


graph, shares = build_hogs(a=1.5)
x_star = (1.0 + 10.0) / (1.0 + 1.5)  # r + b = (1 + a) x*
state = mg.EconomyState(x={"farm": np.array([x_star])}, y={}, q={})
print("fixed point x* =", round(x_star, 3), "|", mg.fixed_point_stability(graph, state, shares))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
for alpha, color, label in [(1.0, "#dc2626", "no damping (α = 1): permanent hog cycle"), (0.5, "#2563eb", "damping α = 0.5: converges")]:
    path = viz.fixed_point_iterate(graph, shares, {"farm": np.array([1.0])}, steps=30, damping=alpha)
    axes[0].plot([x["farm"][0] for x in path], color=color, linewidth=2, marker="o", markersize=3, label=label)
axes[0].axhline(x_star, color="#6b7280", linewidth=1, linestyle="--")
axes[0].set_xlabel("season")
axes[0].set_ylabel("hogs on the market")
axes[0].set_title("The same economy, with and without inertia", loc="left", fontsize=11, fontweight="bold")
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(True, color="#e5e7eb", linewidth=0.8)

viz.plot_cobweb(lambda x: 1.0 + max(10.0 - 1.5 * x, 0.0), 1.0, steps=24, xmax=12.0, ax=axes[1], title="Cobweb of the hog map: the rectangle never shrinks", xlabel="hogs this season", ylabel="hogs next season")
plt.show()

# %% [markdown]
# The undamped market bounces between glut and scarcity **forever** — a
# period-2 cycle, the textbook cobweb. With inertia $\alpha = 0.5$ (producers
# only partially adjust toward the naive best response), the *same* economy
# converges smoothly. Damping rescues oscillatory instability; notebook 05's
# tipping point (a *positive* unstable eigenvalue) it could not have rescued.

# %% [markdown]
# ## The stability map
#
# For the hog economy, the damped round multiplies errors by
# $|1 - \alpha(1 + a)|$. The heatmap below sweeps glut sensitivity $a$ against
# inertia $\alpha$; the black curve is the stability boundary
# $\rho = 1 \iff \alpha = 2/(1+a)$. Everything left of $a = 1$ is stable even
# undamped; to the right, only sufficiently damped economies settle. We then
# spot-check three cells against the *actual* library solver and report its
# `converged` diagnostic.

# %%
a_grid = np.linspace(0.0, 3.0, 121)
alpha_grid = np.linspace(0.02, 1.0, 99)
multiplier = np.abs(1.0 - alpha_grid[:, None] * (1.0 + a_grid[None, :]))
ax = viz.plot_spectral_radius_heatmap(
    multiplier,
    a_grid,
    alpha_grid,
    title="Damped hog economy: error multiplier per season",
    xlabel="glut sensitivity a   (rho of the undamped economy)",
    ylabel="damping α  (1 = naive best response)",
)

checks = [(1.5, 1.0), (1.5, 0.5), (0.5, 1.0)]
for a, alpha in checks:
    g, s = build_hogs(a=a)
    method = "picard" if alpha == 1.0 else "damped_picard"
    solver = mg.ForwardFixedPointSolver(method=method, damping=alpha, max_iterations=400, tolerance=1e-9)
    solved = solver.solve(g, s)
    predicted = abs(1.0 - alpha * (1.0 + a))
    print(
        f"a={a:3.1f} α={alpha:3.1f}  predicted multiplier {predicted:4.2f}  ->  "
        f"solver converged={solved.diagnostics['converged']} in {solved.diagnostics['forward_iterations']} iterations"
    )
    ax.scatter([a], [alpha], marker="s", s=70, facecolor="none", edgecolor="#111827", linewidth=1.6)
plt.show()

# %% [markdown]
# ## Takeaways
#
# * **One number rules them all**: the spectral radius of the economy map's
#   Jacobian. The library computes it (`fixed_point_stability`) and its three
#   statuses — contractive / near-critical / unstable — are exactly the three
#   behaviors seen here.
# * **Damping ≠ magic**: it divides the eigenvalue story in two. Oscillatory
#   instability (negative feedback, hog cycles) is tamed by inertia
#   ($\alpha < 2/(1+a)$); explosive instability (positive feedback past a
#   tipping point) is not.
# * The ML mirror: damped Picard on the economy is exactly the fixed-point
#   iteration inside a deep equilibrium model, and $\rho(J_F) < 1$ is the same
#   contraction condition DEQs need for their forward pass — and, as notebook
#   10 shows, for their implicit backward pass too.

# %%
