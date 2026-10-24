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
# # 08 — The welfare landscape and the cliff
#
# The last three notebooks studied the steel⇄coal loop as a *dynamical
# system*. Now a **planner** enters. We attach a consumer to the mill and let
# the planner choose a routing share $\theta$: the fraction of the mill's
# steel sold to the consumer, versus reinvested in the coal mine that keeps
# the loop alive.
#
# ```
#   mill ──(1-θ steel)──▶ mine ──(coal)──▶ mill        the engine
#   mill ──(  θ steel)──▶ consumer                      the dividend
# ```
#
# The tension: the consumer *is* welfare (log utility on steel), but steel
# sold is steel not reinvested. Sell too much and the loop drops below its
# ignition threshold and dies — taking all future consumption with it. The
# welfare landscape over $\theta$ therefore rises... and then falls off a
# **cliff**. This notebook maps the landscape, then watches the shares
# optimizer walk it — including what happens when it steps off the edge.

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


def hill_prime(z):
    z = np.maximum(z, 1e-12)
    return A * N * K**N * z ** (N - 1) / (K**N + z**N) ** 2


def mill_forward(x):
    return np.array([hill(x[1]), 0.0])


def mill_jacobian(x):
    return np.array([[0.0, hill_prime(x[1])], [0.0, 0.0]])


def mine_forward(x):
    return np.array([0.0, hill(x[0])])


def mine_jacobian(x):
    return np.array([[0.0, 0.0], [hill_prime(x[0]), 0.0]])


def build_economy():
    graph = mg.EconomyGraph(["steel", "coal"])
    graph.add_node(
        "mill",
        production=mg.UserProduction(mill_forward, jacobian=mill_jacobian),
        utility=mg.LogUtility(input_weights={"coal": 0.5}, epsilon=0.01),
    )
    graph.add_node("mine", production=mg.UserProduction(mine_forward, jacobian=mine_jacobian))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LogUtility(input_weights={"steel": 2.0}, epsilon=0.01))
    graph.add_edge("mill", "mine")
    graph.add_edge("mill", "consumer", allowed_goods=["steel"])
    graph.add_edge("mine", "mill")
    return graph


def shares_for(theta):
    return {
        ("mill", "mine"): np.array([1.0 - theta, 1.0]),
        ("mill", "consumer"): np.array([theta, 0.0]),
        ("mine", "mill"): np.array([1.0, 1.0]),
    }


# %% [markdown]
# ## The welfare curve — and its hysteresis
#
# With consumption share $\theta$, the loop's coal input obeys
# $c' = \mathrm{hill}\big((1-\theta)\,\mathrm{hill}(c)\big)$ and welfare is
# $W(\theta) = 2\log(\theta\,\mathrm{hill}(c^*) + 0.01) + \tfrac12\log(c^* + 0.01)$.
#
# But *which* $c^*$? The equilibrium depends on where the economy starts. We
# sweep $\theta$ twice — solving from an **ignited** initial state and from a
# **cold** one — and the two curves disagree everywhere the loop is bistable.
# The cold economy is dead at every $\theta$ (with no stimulus, nothing
# ever bootstraps it), so the entire upper curve is accessible only to an
# economy that is *already running*. Warm-started equilibrium tracking is not
# a numerical shortcut here; it is the economics.
#
# We verify three points of the reduced-map sweep against the full library
# solver — they agree to solver tolerance.

# %%
def solve_c(theta, c0, iters=600, alpha=0.6):
    c = np.asarray(c0, dtype=float)
    for _ in range(iters):
        c = (1 - alpha) * c + alpha * hill((1.0 - np.asarray(theta)) * hill(c))
    return c


def welfare_of(theta, c):
    return 2.0 * np.log(theta * hill(c) + 0.01) + 0.5 * np.log(c + 0.01)


thetas = np.linspace(0.0, 0.9, 271)
c_hot = solve_c(thetas, c0=np.full_like(thetas, 16.0))
c_cold = solve_c(thetas, c0=np.zeros_like(thetas))
w_hot = welfare_of(thetas, c_hot)
w_cold = welfare_of(thetas, c_cold)

ignited = c_hot > 2.0
theta_cliff = thetas[np.nonzero(ignited)[0][-1]]
theta_opt = thetas[np.argmax(w_hot)]
print(f"cliff at θ* ≈ {theta_cliff:.3f}; welfare optimum at θ ≈ {theta_opt:.3f} (W = {w_hot.max():.3f}) — the lip of the cliff")

graph = build_economy()
solver = mg.ForwardFixedPointSolver(method="damped_picard", damping=0.5, max_iterations=6000, tolerance=1e-10)
for theta in [0.2, 0.45, 0.6]:
    hot_state = mg.EconomyState(
        x={"mill": np.array([0.0, 16.0]), "mine": np.array([16.0, 0.0]), "consumer": np.zeros(2)},
        y={},
        q={},
    )
    state = solver.solve(graph, shares_for(theta), initial_state=hot_state)
    print(
        f"  check θ={theta}: library c*={state.x['mill'][1]:8.4f}  reduced map c*={float(solve_c(theta, 16.0)):8.4f}  "
        f"library W={mg.total_welfare(graph, state):7.3f}  reduced W={float(welfare_of(theta, solve_c(theta, 16.0))):7.3f}"
    )

fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
ax.plot(thetas, w_hot, color="#2563eb", linewidth=2.2, label="equilibrium tracked from an ignited economy")
ax.plot(thetas, w_cold, color="#9ca3af", linewidth=2.2, linestyle="--", label="equilibrium from a cold start (dead loop)")
ax.axvline(theta_cliff, color="#dc2626", linewidth=1.2, linestyle=":")
ax.scatter([theta_opt], [w_hot.max()], marker="*", s=160, color="#dc2626", zorder=5)
ax.annotate("the optimum sits on the lip", (theta_opt, w_hot.max()), xytext=(-140, 6), textcoords="offset points", fontsize=9, color="#dc2626")
ax.annotate(f"cliff θ* ≈ {theta_cliff:.2f}", (theta_cliff, -14), xytext=(6, 0), textcoords="offset points", fontsize=9, color="#dc2626")
ax.set_xlabel("θ — share of steel sold to the consumer")
ax.set_ylabel("welfare")
ax.set_title("Sell more, get more — until the loop starves", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9, loc="lower left")
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## The (θ, S) landscape — cliff edge and bistable wedge
#
# Add back notebook 07's coal stimulus $S$ as a second axis. For each
# $(\theta, S)$ we compute the ignited-start welfare (left) and, right, the
# **phase diagram**: where hot and cold starts disagree, the economy's fate —
# and the planner's objective — depends on initial conditions. Stimulus
# widens the survivable range of $\theta$: subsidized fuel lets the planner
# sell more steel without killing the loop.

# %%
theta_grid = np.linspace(0.0, 0.9, 121)
S_grid = np.linspace(0.0, 4.0, 81)
TH, SS = np.meshgrid(theta_grid, S_grid)


def solve_c_stimulus(theta, S, c0, iters=500, alpha=0.6):
    c = np.asarray(c0, dtype=float).copy()
    for _ in range(iters):
        c = (1 - alpha) * c + alpha * (S + hill((1.0 - theta) * hill(c)))
    return c


c_hot2 = solve_c_stimulus(TH, SS, np.full_like(TH, 16.0))
c_cold2 = solve_c_stimulus(TH, SS, np.zeros_like(TH))
w_hot2 = welfare_of(TH, c_hot2)
bistable = np.abs(c_hot2 - c_cold2) > 1.0

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), constrained_layout=True)
viz.plot_welfare_landscape(
    w_hot2,
    theta_grid,
    S_grid,
    ax=axes[0],
    title="Welfare (ignited start): the cliff edge in (θ, S)",
    xlabel="θ — consumption share",
    ylabel="S — coal stimulus",
)
axes[0].contour(theta_grid, S_grid, c_hot2, levels=[2.0], colors="#dc2626", linewidths=2)
axes[0].annotate("cliff edge", (0.62, 1.9), fontsize=9, color="#dc2626", rotation=52)

axes[1].pcolormesh(theta_grid, S_grid, bistable.astype(float), cmap="Purples", vmin=0, vmax=1.6, shading="auto")
axes[1].contour(theta_grid, S_grid, c_cold2, levels=[2.0], colors="#111827", linewidths=1.4, linestyles="--")
axes[1].set_xlabel("θ — consumption share")
axes[1].set_ylabel("S — coal stimulus")
axes[1].set_title("Phase diagram: purple = fate depends on initial conditions", loc="left", fontsize=11, fontweight="bold")
axes[1].annotate("bistable wedge:\nignited if warm,\ndead if cold", (0.08, 1.5), fontsize=9, color="#4c1d95")
axes[1].annotate("self-igniting\n(big push)", (0.12, 3.6), fontsize=9, color="#111827")
axes[1].annotate("dead regardless", (0.62, 0.35), fontsize=9, color="#111827")
plt.show()

# %% [markdown]
# ## The planner walks the lip
#
# Now the actual `SharesOptimizer` (mirror ascent, `cyclic_mode="equilibrium"`,
# warm-started equilibrium tracking): each step solves the loop's fixed point,
# solves the implicit adjoint system for shadow prices, and shifts $\theta$
# toward whichever destination has the higher marginal value of steel.
#
# Four runs, one landscape:
#
# * **lr = 0.02 from θ = 0.05 and θ = 0.45** — both climb to the lip and
#   *stop themselves there*: as the loop nears collapse, the shadow price of
#   reinvested steel diverges, and the price system balances exactly at the
#   optimum. The cliff never has to be seen to be respected.
# * **lr = 0.3 from θ = 0.45** — the greedy planner overshoots, the loop dies,
#   welfare collapses by ~17 log-points, and *no gradient signal remains* to
#   climb back: a dead mill produces no steel, so every share gradient
#   $y \cdot \lambda$ is zero. Falling off this cliff is irreversible.
# * **lr = 0.02 from θ = 0.75** — born past the cliff: the dead economy is a
#   gradient desert; the planner never moves at all.

# %%
def planner_run(theta0, lr, steps=60):
    graph = build_economy()
    optimizer = mg.SharesOptimizer(
        graph,
        cyclic_mode="equilibrium",
        update_rule="mirror_ascent",
        learning_rate=lr,
        damping=0.5,
        tolerance=1e-9,
    )
    shares = optimizer.initialize_shares(shares_for(theta0))
    c_init = float(solve_c(theta0, 16.0))
    state = mg.EconomyState(
        x={
            "mill": np.array([0.0, c_init]),
            "mine": np.array([(1 - theta0) * hill(c_init), 0.0]),
            "consumer": np.array([theta0 * hill(c_init), 0.0]),
        },
        y={},
        q={},
    )
    theta_t, welfare_t, price_consumer, price_mine = [], [], [], []
    for _ in range(steps):
        state = optimizer.forward(shares, initial_state=state)
        state = optimizer.backward(state)
        gradients = optimizer.compute_share_gradients(state)
        theta_t.append(float(shares[("mill", "consumer")][0]))
        welfare_t.append(mg.total_welfare(graph, state))
        price_consumer.append(float(state.input_values["consumer"][0]))
        price_mine.append(float(state.input_values["mine"][0]))
        shares = optimizer.step(shares, gradients)
    return tuple(np.array(series) for series in (theta_t, welfare_t, price_consumer, price_mine))


runs = {
    "lr=0.02 from θ=0.05": planner_run(0.05, 0.02),
    "lr=0.02 from θ=0.45": planner_run(0.45, 0.02),
    "lr=0.30 from θ=0.45 (greedy)": planner_run(0.45, 0.30),
    "lr=0.02 from θ=0.75 (born dead)": planner_run(0.75, 0.02),
}

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), constrained_layout=True)
axes[0].plot(thetas, w_hot, color="#111827", linewidth=1.6, alpha=0.6, label="welfare landscape (ignited branch)")
axes[0].plot(thetas, w_cold, color="#9ca3af", linewidth=1.4, linestyle="--", alpha=0.7)
colors = ["#2563eb", "#059669", "#dc2626", "#7c3aed"]
for (label, (theta_t, welfare_t, _, _)), color in zip(runs.items(), colors):
    axes[0].plot(theta_t, welfare_t, color=color, linewidth=2, marker="o", markersize=3, label=label)
    axes[0].scatter([theta_t[-1]], [welfare_t[-1]], marker="*", s=140, color=color, zorder=5)
axes[0].set_xlabel("θ — consumption share")
axes[0].set_ylabel("welfare")
axes[0].set_title("Optimizer trajectories on the landscape", loc="left", fontsize=11, fontweight="bold")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
axes[0].grid(True, color="#e5e7eb", linewidth=0.8)

for (label, (theta_t, _, _, _)), color in zip(runs.items(), colors):
    axes[1].plot(theta_t, color=color, linewidth=2, label=label)
axes[1].axhline(theta_cliff, color="#dc2626", linewidth=1.2, linestyle=":")
axes[1].annotate("cliff θ*", (1, theta_cliff), xytext=(0, 5), textcoords="offset points", fontsize=9, color="#dc2626")
axes[1].set_xlabel("planner step")
axes[1].set_ylabel("θ")
axes[1].set_title("Path dependence of the optimizer itself", loc="left", fontsize=11, fontweight="bold")
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
axes[1].grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## Prices see the cliff before the planner does
#
# Why does careful mirror ascent stop *at* the lip instead of stepping over?
# Watch the two shadow prices of steel during the climb: the consumer's
# marginal utility falls as it consumes more, while the **mine's adjoint** —
# the marginal welfare of one more unit of steel reinvested in the loop —
# rises steeply as the loop weakens. The optimizer halts where they cross:
# the equilibrium condition $a_{\text{consumer}} = a_{\text{mine}}$ *is* the
# cliff-lip optimum. (The greedy run below jumps past the crossing in one
# multiplicative step and never gets a second chance.)

# %%
fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
theta_t, _, price_consumer, price_mine = runs["lr=0.02 from θ=0.05"]
ax.plot(theta_t, price_consumer, color="#2563eb", linewidth=2, label="shadow price of steel at the consumer  $a_{consumer}$")
ax.plot(theta_t, price_mine, color="#dc2626", linewidth=2, label="shadow price of steel at the mine  $a_{mine}$")
ax.set_xlabel("θ during the climb (lr=0.02 run)")
ax.set_ylabel("adjoint value of one more unit of steel")
ax.set_title("The loop's shadow price diverges as θ nears the cliff", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, color="#e5e7eb", linewidth=0.8)
plt.show()

# %% [markdown]
# ## Takeaways
#
# * The planner's objective over routing shares is **nonconvex with a
#   discontinuity**: equilibrium multiplicity in the economy shows up as a
#   cliff in the welfare landscape, and warm-started equilibrium tracking
#   makes the landscape itself path-dependent (hot vs cold curves).
# * **The optimum lives on the lip** — log-loving consumers push consumption
#   right up against the ignition constraint. Adjoint prices internalize the
#   danger: the diverging shadow value of reinvested steel is the price
#   system's cliff-warning, and careful mirror ascent respects it.
# * **Step size is safety-critical**: multiplicative mirror ascent with a
#   large learning rate can jump the warning zone entirely. And past the
#   cliff there is no way back — a dead economy emits zero gradients
#   ($\partial W/\partial s = y \cdot \lambda$ with $y = 0$), the market
#   equivalent of a dead ReLU.
# * In ML terms: optimizing through a fixed point whose existence depends on
#   your parameters is optimization on a landscape with a **fold-induced
#   discontinuity** — line search / trust regions (here: small multiplicative
#   steps) are not a luxury but the difference between the optimum and ruin.

# %%
