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
# # 09 — The exact neural-network analogy
#
# The slogan of `marketgrad` is
#
# > **backprop adjoints ≈ shadow prices ≈ Lagrange multipliers.**
#
# This notebook removes the "≈": we build **one computation twice** — once as an
# economy, once as a PyTorch network — and show the numbers are **identical to
# machine precision**.
#
# | neural network | economy |
# |---|---|
# | forward pass | production sweep (topological order) |
# | activation $h_\ell$ | input bundle $x_i$ delivered to a node |
# | layer function $\sigma(W h)$ | production function $f_i$ |
# | loss $\mathcal L$ | negative welfare $-W$ |
# | $\partial \mathcal L/\partial h_\ell$ (autograd) | shadow price $a_i = \partial W/\partial x_i$ (adjoint) |
# | chain rule | value-added pricing through the supply chain |
# | gating / attention weights | routing shares $s_{ij}$ |
# | learning rate | speed of reallocation |
#
# The economy's "hidden units" are **goods**: we use a 4-dimensional goods space
# `u0..u3`, so each node's input bundle is literally a hidden activation vector.

# %%
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import marketgrad as mg
import marketgrad.viz as viz

plt.rcParams["figure.dpi"] = 110
np.set_printoptions(precision=6, suppress=True)
torch.manual_seed(0)

# %% [markdown]
# ## Build the network as an economy
#
# A chain `source → layer1 → layer2 → head`:
#
# * `source` is a `FixedResource` emitting the input vector $h_0$,
# * `layer1`, `layer2` are production nodes computing $\mathrm{softplus}(W_\ell\,x)$
#   via `UserProduction(..., backend="torch")` — **torch autograd supplies the
#   Jacobian-transpose products** the price solver needs,
# * `head` is a consumer whose utility is the **negative MSE loss**
#   $U(x) = -\lVert x - t\rVert^2$.
#
# Maximizing welfare = minimizing the loss.

# %%
GOODS = ["u0", "u1", "u2", "u3"]
W1 = (0.8 * torch.randn(4, 4, dtype=torch.float64)).detach()
W2 = (0.8 * torch.randn(4, 4, dtype=torch.float64)).detach()
h0_value = np.array([1.0, 2.0, 0.5, 1.5])
target = torch.tensor([2.0, 1.0, 3.0, 0.5], dtype=torch.float64)


def build_economy():
    graph = mg.EconomyGraph(GOODS)
    graph.add_node("source", production=mg.FixedResource(h0_value))
    graph.add_node("layer1", production=mg.UserProduction(lambda x: F.softplus(W1 @ x), backend="torch"))
    graph.add_node("layer2", production=mg.UserProduction(lambda x: F.softplus(W2 @ x), backend="torch"))
    graph.add_node(
        "head",
        production=mg.Sink(),
        # utility ignores y (the Sink produces nothing), so give autograd the
        # zero y-gradient explicitly instead of asking it to differentiate a
        # graph y never entered
        utility=mg.UserUtility(
            lambda x, y: -((x - target) ** 2).sum(),
            grad_y=lambda x, y: torch.zeros_like(y),
            backend="torch",
        ),
    )
    graph.add_edge("source", "layer1")
    graph.add_edge("layer1", "layer2")
    graph.add_edge("layer2", "head")
    return graph


graph = build_economy()
optimizer = mg.SharesOptimizer(graph, max_steps=1)  # chain shares are trivially 1; one solve suffices
state = optimizer.backward(optimizer.forward(optimizer.initialize_shares()))
print("welfare (= -loss):", mg.total_welfare(graph, state))
print("head input (network output):", state.x["head"])

# %% [markdown]
# ## The same computation in raw PyTorch
#
# Identical weights, identical input; `retain_grad()` lets us read
# $\partial\mathcal L/\partial h_\ell$ for the *intermediate activations* —
# the quantities a deep-learning framework normally keeps to itself.

# %%
h0 = torch.tensor(h0_value, dtype=torch.float64, requires_grad=True)
h1 = F.softplus(W1 @ h0)
h1.retain_grad()
h2 = F.softplus(W2 @ h1)
h2.retain_grad()
loss = ((h2 - target) ** 2).sum()
loss.backward()
print("loss:", loss.detach().item())

# %% [markdown]
# ## Adjoints == autograd gradients
#
# The economy's adjoint at a node is $a_i = \partial W/\partial x_i$. Since
# welfare is minus the loss and node inputs are activations
# ($x_{\texttt{layer1}} = h_0$, $x_{\texttt{layer2}} = h_1$,
# $x_{\texttt{head}} = h_2$):
#
# $$a_i \;=\; -\,\partial \mathcal L/\partial h_\ell.$$
#
# Every entry of the two heatmaps below must agree. The adjoint of the economy
# — computed by *price propagation in reverse topological order* — **is** the
# backprop gradient.

# %%
node_rows = ["layer1", "layer2", "head"]
adjoint_matrix = np.stack([state.input_values[node] for node in node_rows])
gradient_matrix = np.stack([-h.grad.numpy() for h in (h0, h1, h2)])

assert np.allclose(adjoint_matrix, gradient_matrix, atol=1e-6), "the analogy failed?!"
print("max |adjoint - (-grad)| =", np.abs(adjoint_matrix - gradient_matrix).max())

fig = viz.compare_to_neural_backprop(
    adjoint_matrix,
    gradient_matrix,
    row_labels=[f"{n}  (x = h{i})" for i, n in enumerate(node_rows)],
    col_labels=GOODS,
)

# %% [markdown]
# The maximum discrepancy is at floating-point noise level: **shadow prices are
# backprop gradients**, entry for entry. Nothing in the economy solver calls
# `loss.backward()` — it propagates *marginal values of goods* through
# production Jacobians, which is the same linear algebra.
#
# ## Part 2 — gating is routing: share gradients are attention gradients
#
# Neural networks route information with **gates** (mixture-of-experts,
# attention weights); economies route goods with **shares**. We now split
# `layer2`'s output between two "heads" with different linear read-outs and
# compare
#
# * the economy's share gradient $\partial W/\partial s = y_i \odot a_j$
#   (output × marginal value — a purely *local market signal*), against
# * torch autograd through an explicit gating scalar $g$.

# %%
wa = np.array([3.0, -1.0, 2.0, 0.5])
wb = np.array([1.0, 2.0, -0.5, 1.5])
g0 = 0.3  # initial gate value / routing share


def build_gated_economy():
    graph = mg.EconomyGraph(GOODS)
    graph.add_node("source", production=mg.FixedResource(h0_value))
    graph.add_node("layer1", production=mg.UserProduction(lambda x: F.softplus(W1 @ x), backend="torch"))
    graph.add_node("layer2", production=mg.UserProduction(lambda x: F.softplus(W2 @ x), backend="torch"))
    graph.add_node("head_a", production=mg.Sink(), utility=mg.LinearUtility(input_weights=wa))
    graph.add_node("head_b", production=mg.Sink(), utility=mg.LinearUtility(input_weights=wb))
    graph.add_edge("source", "layer1")
    graph.add_edge("layer1", "layer2")
    graph.add_edge("layer2", "head_a")
    graph.add_edge("layer2", "head_b")
    return graph


gated = build_gated_economy()
gated_optimizer = mg.SharesOptimizer(gated)
shares = gated_optimizer.initialize_shares(
    {("layer2", "head_a"): np.full(4, g0), ("layer2", "head_b"): np.full(4, 1.0 - g0)}
)
gated_state = gated_optimizer.backward(gated_optimizer.forward(shares))
share_gradients = gated_optimizer.compute_share_gradients(gated_state)

# moving share mass from head_b to head_a changes welfare at rate G_a - G_b
economy_gate_gradient = float((share_gradients[("layer2", "head_a")] - share_gradients[("layer2", "head_b")]).sum())

# %%
g = torch.tensor(g0, dtype=torch.float64, requires_grad=True)
h1_t = F.softplus(W1 @ torch.tensor(h0_value, dtype=torch.float64))
h2_t = F.softplus(W2 @ h1_t)
welfare_t = g * (h2_t @ torch.tensor(wa)) + (1.0 - g) * (h2_t @ torch.tensor(wb))
welfare_t.backward()
torch_gate_gradient = float(g.grad)

print(f"economy share gradient  dW/dg = {economy_gate_gradient:.12f}")
print(f"torch autograd gradient dW/dg = {torch_gate_gradient:.12f}")
assert np.isclose(economy_gate_gradient, torch_gate_gradient, atol=1e-9)

# %% [markdown]
# **Attention/gating gradients are exactly the market's marginal-value signals
# $y_i \cdot \lambda_j$.** The economy computes them without any global
# autodiff tape: each source just multiplies *what it shipped* by *what the
# destination's marginal value turned out to be*. That is why mirror ascent on
# shares ("send more to whoever values it most") is literally gradient ascent
# on the network's gates.
#
# ### Where the analogy carries further
#
# * A **cyclic** economy is a *deep equilibrium model* — notebook 10.
# * Mirror ascent on the simplex is *exponentiated-gradient* training of an
#   attention row — notebook 02 shows shares sharpening like attention maps.
# * A shocked economy is a *distribution shift* the market re-learns — notebook 11.
