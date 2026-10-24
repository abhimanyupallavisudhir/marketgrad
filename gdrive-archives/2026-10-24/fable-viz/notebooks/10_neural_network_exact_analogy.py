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
# # 10 · Neural-network analogy — *price propagation **is** backprop*
#
# This notebook builds a tiny neural network and an economy with the **same
# computational structure**, runs both, and checks — number by number — that
# the economy's shadow prices equal the network's backprop gradients.
#
# | neural network | market graph |
# |---|---|
# | activation | quantity bundle |
# | loss (minimized) | negative utility (maximized) |
# | gradient / cotangent | price / adjoint value |
# | layer function | production function |
# | weight / routing parameter | share / technology parameter |
# | backprop | price propagation |
# | training | allocation optimization |

# %%
import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
plt.rcParams["figure.max_open_warning"] = 0
np.set_printoptions(precision=4, suppress=True)

# %% [markdown]
# ## A nonlinear two-layer "network economy"
#
# Network: $\;h = f(w_1 x_0),\quad \hat y = f(w_2 h),\quad R = c\,\hat y$
# with the saturating activation $f(z) = \log(1+z)$ and a *reward* $R$ we
# maximize (= negative loss). Economy: the same two stages as production
# functions, and the reward as a linear utility.

# %%
x0, w1, w2, c = 2.0, 0.8, 1.5, 4.0
f = np.log1p
f_prime = lambda z: 1.0 / (1.0 + z)

# --- neural net: forward pass ---
z1 = w1 * x0
a1 = f(z1)          # hidden activation
z2 = w2 * a1
a2 = f(z2)          # output activation
reward = c * a2
# --- neural net: backward pass (reverse-mode, by hand) ---
g_a2 = c                          # dR/da2
g_a1 = g_a2 * f_prime(z2) * w2    # dR/da1
g_x0 = g_a1 * f_prime(z1) * w1    # dR/dx0
nn_forward = {"x0": x0, "a1": a1, "a2": a2, "R": reward}
nn_backward = {"x0": g_x0, "a1": g_a1, "a2": g_a2, "R": 1.0}
print("NN forward :", {k: round(v, 4) for k, v in nn_forward.items()})
print("NN backward:", {k: round(v, 4) for k, v in nn_backward.items()})

# %% [markdown]
# The same graph as a marketgrad economy — each layer is a `UserProduction`
# with the layer's forward function and Jacobian:

# %%
def layer_production(w):
    return mg.UserProduction(
        lambda x: np.array([f(w * x[0])]),
        jacobian=lambda x: np.array([[f_prime(w * x[0]) * w]]),
    )


graph = mg.EconomyGraph(["signal"])
graph.add_node("input", production=mg.FixedResource([x0]))
graph.add_node("layer1", production=layer_production(w1))
graph.add_node("layer2", production=layer_production(w2))
graph.add_node("reward", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[c]))
graph.add_edge("input", "layer1")
graph.add_edge("layer1", "layer2")
graph.add_edge("layer2", "reward")

state = mg.SharesOptimizer(graph, max_steps=3).optimize().states[-1]
econ_forward = {
    "x0": float(state.y["input"][0]),
    "a1": float(state.y["layer1"][0]),
    "a2": float(state.y["layer2"][0]),
    "R": float(c * state.x["reward"][0]),
}
econ_backward = {
    "x0": float(state.input_values["layer1"][0]),   # value of one more unit entering layer1 (= x0's use)
    "a1": float(state.input_values["layer2"][0]),   # value of one more unit of a1
    "a2": float(state.input_values["reward"][0]),   # value of one more unit of a2
    "R": 1.0,
}
print("economy forward  (quantities):", {k: round(v, 4) for k, v in econ_forward.items()})
print("economy backward (prices)    :", {k: round(v, 4) for k, v in econ_backward.items()})

for key in nn_forward:
    assert np.isclose(nn_forward[key], econ_forward[key]), f"forward mismatch at {key}"
    assert np.isclose(nn_backward[key], econ_backward[key]), f"backward mismatch at {key}"
print("✓ activations == quantities and gradients == prices, exactly")

# %% [markdown]
# ## The two systems, side by side
#
# Same layout for both graphs: forward values (blue, above) travel right;
# backward values (red, below) travel left. Every annotated number matches
# between the panels.

# %%
fig = viz.compare_to_neural_backprop(
    {
        "title": "Neural network — activations forward, gradients backward",
        "names": ["x₀", "f(w₁·)", "f(w₂·)", "reward"],
        "forward": [nn_forward["x0"], nn_forward["a1"], nn_forward["a2"], nn_forward["R"]],
        "backward": [nn_backward["x0"], nn_backward["a1"], nn_backward["a2"], nn_backward["R"]],
    },
    {
        "title": "Economy — quantities forward, prices backward",
        "names": ["input", "layer1", "layer2", "reward"],
        "forward": [econ_forward["x0"], econ_forward["a1"], econ_forward["a2"], econ_forward["R"]],
        "backward": [econ_backward["x0"], econ_backward["a1"], econ_backward["a2"], econ_backward["R"]],
    },
)
plt.show()

# %% [markdown]
# ## One training step in both systems
#
# The analogy extends to *parameter updates*. Take the routing problem of
# [notebook 01](01_split_market_prices_equalize.ipynb) — a resource split
# across consumers with weights $\alpha_j$ — and write it as a one-layer
# "attention network": routing weights $s$ on the simplex, reward
# $\sum_j \alpha_j \log(s_j R)$. Exponentiated-gradient ascent on the network,
#
# $$s_j \leftarrow \frac{s_j\,e^{\eta\,\partial R/\partial s_j}}{\sum_k s_k\,e^{\eta\,\partial R/\partial s_k}},$$
#
# and marketgrad's mirror ascent on the economy are **the same update** — the
# trajectories coincide to machine precision.

# %%
alphas = {"A": 1.0, "B": 3.0, "C": 0.5}
resource = 10.0
eta = 0.1
steps = 60

# --- the economy, trained by marketgrad mirror ascent ---
graph_split = mg.EconomyGraph(mg.Goods(["grain"]))
graph_split.add_node("farm", production=mg.FixedResource({"grain": resource}))
for name, alpha in alphas.items():
    graph_split.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": alpha}))
    graph_split.add_edge("farm", name)
history = mg.SharesOptimizer(graph_split, update_rule="mirror_ascent", learning_rate=eta,
                             tolerance=0).optimize(max_steps=steps)
econ_shares = np.array([[float(s.shares[("farm", name)][0]) for name in alphas] for s in history.states])

# --- the "attention network", trained by exponentiated gradient ---
s = np.full(len(alphas), 1.0 / len(alphas))
alpha_vec = np.array(list(alphas.values()))
nn_shares = [s.copy()]
for _ in range(steps - 1):
    grad = resource * alpha_vec / (s * resource)  # dR/ds_j = y_farm * α_j / x_j, as the economy computes it
    weights = s * np.exp(eta * (grad - s @ grad))
    s = weights / weights.sum()
    nn_shares.append(s.copy())
nn_shares = np.array(nn_shares)

fig, ax = plt.subplots(figsize=(8.5, 4.4))
for j, (name, color) in enumerate(zip(alphas, ["#2563eb", "#dc2626", "#059669"])):
    ax.plot(econ_shares[:, j], color=color, lw=3, alpha=0.45, label=f"economy share → {name}")
    ax.plot(nn_shares[:, j], color=color, lw=1.2, ls="--", label=f"network weight → {name}")
ax.set(title="training curves coincide: mirror ascent (market) ≡ exponentiated gradient (network)",
       xlabel="training step", ylabel="share / routing weight")
ax.legend(fontsize=8, ncols=2)
ax.grid(True, color="#e5e7eb")
plt.show()

assert np.allclose(econ_shares, nn_shares[: len(econ_shares)], atol=1e-10)
print("✓ share trajectories identical to machine precision")
print("final shares:", dict(zip(alphas, econ_shares[-1].round(4))),
      " analytic:", (alpha_vec / alpha_vec.sum()).round(4))

# %% [markdown]
# ---
# ### Takeaway
#
# The correspondence is not a metaphor; it is an isomorphism of algorithms:
#
# * **forward pass** — production propagates quantities exactly as layers
#   propagate activations;
# * **backward pass** — the adjoint/price system is reverse-mode autodiff,
#   Jacobian-transpose products and all;
# * **update** — mirror ascent on routing shares is exponentiated-gradient
#   training of attention weights.
#
# A well-functioning price system is a distributed implementation of
# backpropagation — computed without any central tape.
#
# **Next:** [11 · welfare landscape](11_welfare_landscape_and_optimizer_paths.ipynb)
# looks at the loss surface these optimizers walk on — including a nonconvex
# one.
