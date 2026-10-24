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
