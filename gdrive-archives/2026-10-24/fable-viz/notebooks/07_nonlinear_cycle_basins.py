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
