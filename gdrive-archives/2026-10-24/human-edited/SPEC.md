# SPEC: `marketgrad` — A Python Library for Market-Like Optimization on Production Graphs

## 1. Purpose

`marketgrad` is a Python library for defining, optimizing, simulating, and visualizing market-like production networks.

The core abstraction is a directed graph of productive, consumptive, and resource nodes. Goods flow along edges. Nodes transform input bundles into output bundles via production functions. Some nodes receive utility from input and/or output bundles. The library supports several algorithmic interpretations of such systems:

1. **Shares-based welfare optimization**
   A centralized, physically feasible, backpropagation-like optimizer where edge quantities are parameterized by routing shares.

2. **Decentralized market-like dynamics**
   A more realistic simulation of agents, bids, prices, wealth, budgets, ownership, sales, and production over time.

3. **Primal-dual constrained optimization**
   A general Lagrangian/augmented-Lagrangian/ADMM-style solver that can handle constraints not easily captured by shares, possibly allowing temporary physical infeasibility.

The central conceptual bridge is:

```text
backprop adjoints ≈ shadow prices ≈ Lagrange multipliers
```

and:

```text
gradient ascent over feasible routing decisions ≈ reallocating goods toward higher marginal value
```

The library should support both acyclic and cyclic production graphs. In acyclic graphs, quantities can be computed by a topological forward pass and prices by a reverse backward pass. In cyclic graphs, quantities are defined by fixed-point equations and prices by implicit adjoint equations, as in deep equilibrium models.

---

## 2. Core Mathematical Model

## 2.1 Goods

There is a finite-dimensional goods space:

```python
G = {0, ..., n_goods - 1}
```

A bundle of goods is represented as a vector:

```python
bundle: Array[n_goods]
```

For example:

```python
goods = ["steel", "coal", "labor", "food", "leisure"]
```

Each edge carries a nonnegative vector quantity:

[
q_{i\to j} \in \mathbb{R}*{\geq 0}^{n*{\text{goods}}}.
]

---

## 2.2 Graph

The economy is a directed graph:

[
E \subseteq V \times V.
]

For each node (i), define:

[
x_i = q_{\to i} = r_i + \sum_h q_{h\to i}
]

and:

[
y_i = q_{i\to} = \sum_j q_{i\to j}.
]

Here:

* (x_i) is the input bundle to node (i).
* (y_i) is the output bundle from node (i).
* (r_i) is an exogenous resource/endowment injected into node (i).

---

## 2.3 Production Functions

Each node has a production function:

[
f_i:\mathbb{R}*{\geq 0}^{n*{\text{goods}}}\to \mathbb{R}*{\geq 0}^{n*{\text{goods}}}.
]

The physical production constraint is:

[
y_i = f_i(x_i).
]

Examples include:

* fixed resource production,
* identity/pass-through production,
* linear production,
* Cobb-Douglas-like production,
* Leontief/min-input production,
* user-defined differentiable production,
* neural production functions.

Python interface:

```python
class ProductionFunction(Protocol):
    def forward(self, x: Array) -> Array: ...
    def jacobian(self, x: Array) -> Array: ...
    def vjp(self, x: Array, cotangent: Array) -> Array: ...
```

The `vjp` method is important because the backward pass usually only needs Jacobian-transpose-vector products:

[
J_{f_i}(x_i)^\top p_i.
]

---

## 2.4 Utility Functions

Each node may have a utility function:

[
U_i(x_i,y_i)\to \mathbb{R}.
]

This allows:

* consumers who value inputs,
* workers who dislike labor output,
* households that value leisure,
* factories with output costs or pollution disutility,
* nodes that value retained inventory,
* environmental externalities,
* penalties for waste or bottlenecks.

Python interface:

```python
class UtilityFunction(Protocol):
    def value(self, x: Array, y: Array) -> float: ...
    def grad_x(self, x: Array, y: Array) -> Array: ...
    def grad_y(self, x: Array, y: Array) -> Array: ...
```

The default planner objective is:

[
W = \sum_i U_i(x_i,y_i).
]

The library should also support weighted welfare:

[
W = \sum_i \alpha_i U_i(x_i,y_i).
]

This is important for later extensions to budget-constrained market equilibria, Negishi-style welfare weights, and wealth-dependent utility.

---

# 3. Core Data Structures

## 3.1 `EconomyGraph`

```python
class EconomyGraph:
    nodes: dict[NodeId, Node]
    edges: list[Edge]
    goods: Goods
    resources: dict[NodeId, Array]
    topology: GraphTopology

    def is_acyclic(self) -> bool: ...
    def topological_order(self) -> list[NodeId]: ...
    def reverse_topological_order(self) -> list[NodeId]: ...
    def strongly_connected_components(self) -> list[list[NodeId]]: ...
```

---

## 3.2 `Node`

```python
@dataclass
class Node:
    id: str
    production: ProductionFunction
    utility: UtilityFunction | None = None
    owner: AgentId | None = None
    metadata: dict = field(default_factory=dict)
```

Convenience constructors:

```python
Node.resource(...)
Node.factory(...)
Node.consumer(...)
Node.worker(...)
Node.household(...)
Node.firm(...)
```

Internally, all node types compile down to production and utility functions.

---

## 3.3 `Edge`

```python
@dataclass
class Edge:
    source: NodeId
    target: NodeId
    allowed_goods: Array | None = None
    capacity: Array | None = None
    transport_cost: Array | None = None
    metadata: dict = field(default_factory=dict)
```

Future extensions:

* transport losses,
* tariffs,
* taxes,
* edge capacities,
* transaction costs,
* delivery delays,
* forbidden-goods masks.

---

## 3.4 `EconomyState`

```python
@dataclass
class EconomyState:
    x: dict[NodeId, Array]
    y: dict[NodeId, Array]
    q: dict[tuple[NodeId, NodeId], Array]

    shares: dict[tuple[NodeId, NodeId], Array] | None = None

    input_values: dict[NodeId, Array] | None = None
    output_values: dict[NodeId, Array] | None = None
    prices: dict[NodeId, Array] | None = None

    wealths: dict[AgentId, float] | None = None
    inventories: dict[AgentId, Array] | None = None

    diagnostics: dict = field(default_factory=dict)
```

Interpretation:

* `input_values[i]` is the marginal value of delivering an input bundle to node (i).
* `output_values[i]` is the marginal value of node (i)'s output bundle.
* In planner algorithms, these are adjoints.
* In market simulations, `prices` may be separately evolved observed prices.

---

# 4. Algorithm Family 1: Shares-Based Welfare Optimization

## 4.1 Purpose

The shares-based optimizer is the cleanest backprop-like algorithm.

Instead of treating raw edge quantities as free variables, it parameterizes them by routing shares:

[
q_{i\to j,g} = s_{ij,g} y_{i,g},
]

where:

[
s_{ij,g}\geq 0
]

and:

[
\sum_j s_{ij,g}=1
]

for every source node (i) and good (g).

This ensures physical feasibility:

[
\sum_j q_{i\to j,g}=y_{i,g}.
]

The raw edge quantities are not free optimization variables. They are intermediate computed quantities. The actual free choices are the routing shares, or equivalent parameters that generate routing shares.

---

## 4.2 Forward Pass: Acyclic Case

For a DAG:

```python
for i in topological_order:
    x[i] = resources[i] + sum(q[h, i] for h in in_neighbors(i))
    y[i] = f_i(x[i])

    for j in out_neighbors(i):
        q[i, j] = shares[i, j] * y[i]
```

This maintains:

[
\sum_j q_{i\to j}=y_i=f_i(x_i)
]

at every step.

---

## 4.3 Backward Pass: Acyclic Case

Define:

[
a_i = \frac{\partial W}{\partial x_i}
]

and:

[
b_i = \frac{\partial W}{\partial y_i}.
]

Economic interpretation:

```text
a_i = marginal value of delivering one more input bundle to node i
b_i = marginal value of one more output bundle from node i
```

Backward equations:

[
b_i =
\nabla_{y_i}U_i(x_i,y_i)
+
\sum_j s_{ij}\odot a_j
]

and:

[
a_i =
\nabla_{x_i}U_i(x_i,y_i)
+
J_{f_i}(x_i)^\top b_i.
]

This is the price-propagation/backprop equation.

For a DAG, compute these in reverse topological order.

---

## 4.4 Share Gradients

Since:

[
q_{i\to j}=s_{ij}\odot y_i,
]

the welfare gradient with respect to a share is:

[
\frac{\partial W}{\partial s_{ij}}
==================================

y_i\odot a_j.
]

For a single scalar good:

[
\frac{\partial W}{\partial s_{ij}}
==================================

y_i a_j.
]

Thus the local rule is:

```text
Increase the share sent to destinations with higher marginal input value.
```

At equilibrium, for a source node (i), good (g), and active destinations (j,k):

[
a_{j,g}=a_{k,g}
]

whenever:

[
q_{i\to j,g}>0
]

and:

[
q_{i\to k,g}>0.
]

Inactive destinations have weakly lower marginal value.

---

# 5. Share Update Geometries

The shares-based optimizer should support multiple update rules. The default should be entropic mirror ascent / exponentiated gradient.

The key distinction is:

```text
shares are the parameterization;
mirror descent, projected gradient, and softmax-logit SGD are optimization geometries.
```

---

## 5.1 Entropic Mirror Ascent / Exponentiated Gradient

This should be the default for simplex-valued routing shares.

Given share gradient:

[
G_{ij,g}= \frac{\partial W}{\partial s_{ij,g}} = y_{i,g}a_{j,g},
]

the update is:

[
s_{ij,g}^{new}
==============

\frac{
s_{ij,g}\exp(\eta G_{ij,g})
}{
\sum_k s_{ik,g}\exp(\eta G_{ik,g})
}.
]

Since (y_{i,g}) is common across destinations (j), the implementation may use:

[
s_{ij,g}^{new}
==============

\frac{
s_{ij,g}\exp(\eta a_{j,g})
}{
\sum_k s_{ik,g}\exp(\eta a_{k,g})
}.
]

Economic interpretation:

```text
Shift supply proportionally toward destinations with higher marginal value.
```

API:

```python
optimizer = SharesOptimizer(
    graph,
    update_rule="mirror_ascent",
    learning_rate=0.05,
    entropy_regularization=0.0,
    min_share=1e-12,
)
```

Advantages:

* preserves nonnegativity,
* preserves simplex constraints,
* local and market-like,
* natural for high-dimensional routing splits,
* no Euclidean projection needed.

Caveat:

```text
Exact zero shares remain zero under multiplicative updates.
```

Therefore the implementation should optionally support:

```python
min_share=1e-12
exploration_mass=1e-6
```

to allow inactive edges to revive.

Numerical stabilization:

[
G_{ij,g}\leftarrow G_{ij,g}-\sum_k s_{ik,g}G_{ik,g}.
]

This does not change the normalized update but improves numerical stability.

---

## 5.2 Projected Gradient Ascent

Projected gradient ascent is a strong baseline.

First take a Euclidean gradient step:

[
\tilde{s}*{ij,g}=s*{ij,g}+\eta G_{ij,g}.
]

Then project back onto the simplex:

[
s_{i:,g}^{new}=\Pi_{\Delta}(\tilde{s}_{i:,g}).
]

API:

```python
optimizer = SharesOptimizer(
    graph,
    update_rule="projected_gradient",
    learning_rate=0.01,
    projection="simplex",
)
```

Advantages:

* simple and direct,
* can set shares exactly to zero,
* can revive zero shares,
* useful for box constraints and capacities.

Disadvantages:

* projection may be more expensive than multiplicative normalization,
* Euclidean geometry may be less natural for high-dimensional simplices,
* less market-like than multiplicative reallocation.

Projected gradient is not universally fastest or most robust. It is a strong baseline, especially for boxes and simple constraints. For pure routing simplices, mirror ascent should usually be the default.

---

## 5.3 Softmax / Logit Reparameterization

Softmax reparameterization should be supported for implementation convenience.

Parameterize:

[
s_{ij,g}
========

\frac{\exp(\theta_{ij,g})}
{\sum_k \exp(\theta_{ik,g})}.
]

Then optimize (\theta) using SGD, Adam, LBFGS, or another unconstrained optimizer.

API:

```python
optimizer = SharesOptimizer(
    graph,
    update_rule="softmax_logits",
    optimizer="adam",
    learning_rate=1e-3,
    temperature=1.0,
)
```

Advantages:

* feasible by construction,
* easy with autodiff frameworks,
* convenient for neural production functions,
* no explicit projection.

Disadvantages:

* can be poorly conditioned near simplex boundaries,
* gradients can vanish for near-zero shares,
* the objective can become nonconvex in logits even if well-behaved in shares.

Important distinction:

```text
Softmax-logit SGD is not the same as mirror ascent.
```

For softmax-logit SGD, the gradient is:

[
\frac{\partial W}{\partial \theta_j}
====================================

s_j\left(G_j-\sum_k s_kG_k\right).
]

When (s_j) is tiny, this gradient can become tiny.

Mirror ascent can also be implemented in log-space, but it uses:

[
\theta_j^{new}=\theta_j+\eta G_j,
]

followed by:

[
s^{new}=\operatorname{softmax}(\theta^{new}).
]

That is different from ordinary SGD on (\theta).

---

## 5.4 Recommended Defaults

For products of simplices:

```python
default_update_rule = "mirror_ascent"
```

For box constraints:

```python
default_update_rule = "projected_gradient"
```

For neural/autodiff-heavy prototypes:

```python
recommended_convenience_rule = "softmax_logits"
```

For coupled constraints without cheap projection:

```python
recommended_advanced_rule = "primal_dual_augmented_lagrangian"
```

---

# 6. Cyclic Graphs

## 6.1 Cyclic Forward Feasibility

In cyclic production networks, quantities cannot be computed by a topological sweep.

With shares:

[
x_i = r_i + \sum_h s_{hi}\odot y_h
]

and:

[
y_i=f_i(x_i).
]

Substitute (y_h=f_h(x_h)):

[
x_i = r_i + \sum_h s_{hi}\odot f_h(x_h).
]

In vector form:

[
x = r + S^\top f(x).
]

So cyclic feasibility is a fixed-point equation:

[
x^* = F(x^*,s)
]

where:

[
F(x,s)=r+S^\top f(x).
]

Equivalently:

[
C(x,s)=x-r-S^\top f(x)=0.
]

---

## 6.2 Cyclic Backward Pass / Implicit Adjoint

In cyclic graphs, prices are also determined simultaneously.

Let:

[
W(x,s)=\sum_i U_i(x_i,f_i(x_i)).
]

Since (x^*) is defined implicitly by:

[
C(x^*,s)=0,
]

the adjoint equation is:

[
\left(\frac{\partial C}{\partial x}\right)^\top \lambda
=======================================================

\nabla_x W.
]

For:

[
C(x,s)=x-r-S^\top f(x),
]

we have:

[
\frac{\partial C}{\partial x}=I-S^\top J_f(x).
]

Therefore:

[
\left(I-S^\top J_f(x^*)\right)^\top\lambda
==========================================

\nabla_x W(x^*,s).
]

Equivalently:

[
\left(I-J_f(x^*)^\top S\right)\lambda
=====================================

\nabla_x W(x^*,s).
]

This is the cyclic analogue of backprop. Instead of a reverse topological pass, the library solves a linear system for mutually consistent adjoint prices.

The share gradient is:

[
\frac{\partial W}{\partial s_{ij,g}}
====================================

y_{i,g}\lambda_{j,g},
]

up to direct terms if the objective depends explicitly on edge flows or shares.

---

# 7. Execution Modes for Cyclic Graphs

The library must distinguish three modes for cyclic graphs.

---

## 7.1 Exact Equilibrium Mode

In exact equilibrium mode, each outer optimization step fully solves:

[
x^*(s)=r+S^\top f(x^*(s)).
]

Then it fully solves the adjoint system:

[
\left(I-J_F(x^*)^\top\right)\lambda=\nabla_x W.
]

Only after both systems are solved does it update shares.

API:

```python
optimizer = SharesOptimizer(
    graph,
    cyclic_mode="equilibrium",
    forward_solver="anderson",
    adjoint_solver="gmres",
    update_rule="mirror_ascent",
)
```

This is the cleanest planner-style cyclic algorithm.

Use this when the goal is accurate welfare optimization.

---

## 7.2 Relaxed / Approximate Equilibrium Mode

In relaxed mode, the optimizer does not fully solve the forward or backward systems at every step.

Instead, it runs a limited number of relaxation iterations:

[
x^{k+1}=(1-\alpha)x^k+\alpha F(x^k,s).
]

Similarly for adjoints:

[
\lambda^{k+1}
=============

\nabla_x W
+
J_F(x^*)^\top\lambda^k.
]

Then it updates shares using approximate adjoints.

API:

```python
optimizer = SharesOptimizer(
    graph,
    cyclic_mode="relaxed",
    forward_iterations_per_step=10,
    adjoint_iterations_per_step=10,
    damping=0.5,
    update_rule="mirror_ascent",
)
```

This is cheaper but less exact. It is useful for large systems, exploratory experiments, and truncated implicit-backprop-style approximations.

Diagnostics:

```python
forward_residual_norm
adjoint_residual_norm
approximation_error_estimate
stability_warning
```

---

## 7.3 Dynamic Disequilibrium Mode

In dynamic mode, the library does not interpret updates as solving a static equilibrium. Instead, each iteration is one time step of a real economy.

Example dynamics:

[
x^{t+1}=r+S_t^\top f(x^t)
]

[
p^{t+1}=\operatorname{price_update}(p^t,\text{excess demand}^t)
]

[
s^{t+1}=\operatorname{allocation_update}(s^t,p^t,\text{bids}^t)
]

[
w^{t+1}=\operatorname{wealth_update}(w^t,\text{payments}^t).
]

This is not guaranteed to perform gradient ascent on welfare. It may converge, oscillate, diverge, or become path-dependent.

API:

```python
sim = DecentralizedMarketSimulator(
    graph,
    cyclic_mode="dynamic",
    update_schedule="simultaneous",
    price_update="tatonnement",
    allocation_update="proportional_bidding",
)
```

Supported update schedules:

```python
"simultaneous"   # Jacobi-style updates
"sequential"     # Gauss-Seidel-style updates
"random_async"   # random asynchronous local updates
"custom"         # user-defined update order
```

This mode is for studying market dynamics rather than solving a planner optimum.

---

## 7.4 Stability Diagnostics for Cyclic Graphs

For the fixed-point map:

[
F(x)=r+S^\top f(x),
]

the key local stability object is:

[
J_F(x^*).
]

The library should estimate:

```python
spectral_radius_estimate = rho(J_F)
```

Warnings:

```python
if spectral_radius_estimate < 1:
    status = "locally contractive"
elif spectral_radius_estimate ≈ 1:
    status = "near-critical / slow convergence likely"
else:
    status = "unstable under naive fixed-point iteration"
```

For a linear system:

[
x=r+Ax,
]

naive simultaneous iteration converges when:

[
\rho(A)<1.
]

The library should clearly distinguish:

```text
fixed-point iteration as a numerical solver
```

from:

```text
simultaneous/asynchronous updates as an economic time dynamic
```

The same update equation can have two different interpretations:

1. an iterative attempt to solve a static equilibrium;
2. a literal dynamic economy with production lags.

These must be represented as separate modes.

---

# 8. Forward and Adjoint Solvers

## 8.1 Acyclic Solvers

For DAGs:

```python
DagForwardSolver()
DagBackwardAdjointSolver()
```

Expected complexity:

```text
O(|E| * n_goods + sum_i cost(f_i) + sum_i cost(J_f_i^T v))
```

No full linear solve is needed.

---

## 8.2 Cyclic Forward Solvers

For cyclic graphs:

```python
ForwardFixedPointSolver(method="picard")
ForwardFixedPointSolver(method="damped_picard")
ForwardFixedPointSolver(method="anderson")
ForwardFixedPointSolver(method="newton")
ForwardFixedPointSolver(method="broyden")
```

API:

```python
state = forward_solver.solve(
    graph,
    shares,
    initial_state=None,
)
```

Diagnostics:

```python
state.diagnostics["forward_residual_norm"]
state.diagnostics["forward_iterations"]
state.diagnostics["converged"]
```

---

## 8.3 Cyclic Adjoint Solvers

Adjoint system:

[
\left(\frac{\partial C}{\partial x}\right)^\top \lambda=\nabla_x W.
]

Supported methods:

```python
AdjointSolver(method="direct")
AdjointSolver(method="cg")
AdjointSolver(method="gmres")
AdjointSolver(method="bicgstab")
AdjointSolver(method="implicit_autodiff")
```

API:

```python
adjoints = adjoint_solver.solve(graph, state, shares)
```

Diagnostics:

```python
adjoints.diagnostics["adjoint_residual_norm"]
adjoints.diagnostics["adjoint_iterations"]
adjoints.diagnostics["condition_estimate"]
adjoints.diagnostics["converged"]
```

---

## 8.4 Hybrid SCC Solver

For mixed graphs with both acyclic and cyclic regions, decompose into strongly connected components.

The SCC condensation graph is acyclic.

Use:

* fast DAG passes for singleton acyclic components,
* implicit solvers for cyclic SCCs,
* topological evaluation of the SCC condensation graph.

API:

```python
solver = HybridGraphSolver(
    dag_solver=DagForwardBackwardSolver(),
    cyclic_solver=ImplicitSCCSolver(),
)
```

---

# 9. `SharesOptimizer` API

```python
optimizer = SharesOptimizer(
    graph,
    forward_solver="auto",
    adjoint_solver="auto",
    update_rule="mirror_ascent",
    cyclic_mode="auto",
    learning_rate=0.05,
    entropy_regularization=0.0,
    max_steps=1000,
    tolerance=1e-8,
)

history = optimizer.optimize(initial_shares=None)
```

History object:

```python
@dataclass
class OptimizationHistory:
    states: list[EconomyState]
    welfare: list[float]
    share_grad_norms: list[float]
    equilibrium_gaps: list[float]
    constraint_residuals: list[float]
    price_histories: list[dict[NodeId, Array]]
    diagnostics: dict
```

Required methods:

```python
optimizer.forward(shares)
optimizer.backward(state)
optimizer.compute_share_gradients(state, adjoints)
optimizer.step(shares, gradients)
optimizer.optimize(initial_shares)
```

---

# 10. Algorithm Family 2: Decentralized Market-Like Dynamics

## 10.1 Purpose

The shares optimizer is a planner-style algorithm. It directly optimizes a welfare objective.

The decentralized market simulator instead models agents making local decisions under prices, bids, budgets, ownership, wealth, inventories, and production constraints.

It should answer questions such as:

* Do local prices approximate planner adjoints?
* How do wealths evolve?
* How does budget inequality affect allocation?
* When do decentralized dynamics approximate welfare optimization?
* When do market failures appear?
* How do ownership and profit distribution affect outcomes?

---

## 10.2 Agents

```python
@dataclass
class Agent:
    id: str
    wealth: float
    inventory: Array
    utility: UtilityFunction | None = None
    owned_nodes: list[NodeId] = field(default_factory=list)
    owned_resources: Array | None = None
    metadata: dict = field(default_factory=dict)
```

Nodes may be owned by agents:

```python
Node.owner = agent_id
```

Profits from node operation may flow to owners.

---

## 10.3 Prices, Bids, and Demand

Prices may live on:

* node-good pairs,
* edge-good pairs,
* market-good pairs.

Initial default:

```python
price[i, g] = price of good g at node i
```

Bids:

```python
bid[i, j, g] = amount buyer j offers source i for good g
```

Demand:

```python
demand[i, j, g] = quantity of good g demanded by j from i
```

---

## 10.4 Market Tick

A market tick has seven phases.

### Phase 1: Observe

Agents/nodes observe local information:

* current wealth,
* current inventory,
* local prices,
* neighboring bids,
* available supply,
* production technology,
* recent sales,
* recent unmet demand.

### Phase 2: Bid Formation

Bid policies:

```python
class BidPolicy:
    def compute_bids(self, local_state, prices, wealth) -> Bids: ...
```

Built-ins:

```python
MarginalUtilityBidPolicy()
BudgetCappedBidPolicy()
ProportionalSpendingPolicy()
SoftmaxBidPolicy()
ProfitSeekingFirmPolicy()
CobbDouglasConsumerPolicy()
```

Budget constraint:

[
\sum \text{bids by agent} \leq \text{spending fraction}\times \text{wealth}.
]

### Phase 3: Seller Allocation / Clearing

Physical supply:

[
\text{supply}*{i,g}=y*{i,g}+\text{inventory}_{i,g}.
]

Clearing mechanisms:

```python
HighestBidClearing()
ProportionalClearing()
SoftmaxClearing(beta=...)
AuctionClearing()
MarketMakerClearing()
```

Example proportional clearing:

[
q_{i\to j,g}
============

\text{supply}*{i,g}
\frac{\text{bid}*{i,j,g}}{\sum_k \text{bid}_{i,k,g}}.
]

### Phase 4: Payment and Wealth Transfer

If (j) buys from (i):

[
\text{payment}_{i,j,g}
======================

\text{transaction price}*{i,j,g}\cdot q*{i\to j,g}.
]

Then:

```python
wealth[buyer] -= payment
wealth[seller] += payment
```

Required invariants:

```python
wealth[a] >= 0
inventory[a, g] >= 0
q[i, j, g] >= 0
q[i, j, g] <= available_supply[i, g]
```

### Phase 5: Production

After receiving inputs:

[
y_i=f_i(x_i).
]

Supported timing options:

```python
"same_tick"
"one_tick_delay"
"multi_tick_delay"
```

### Phase 6: Profit Distribution

Policies:

```python
RetainProfitsPolicy()
DistributeProfitsPolicy()
WagePolicy()
RentPolicy()
TaxAndRedistributePolicy()
```

### Phase 7: Price Update

Examples:

[
p_{i,g}^{new}=p_{i,g}\exp(\eta \cdot \text{excess demand}_{i,g})
]

or:

[
p_{i,g}^{new}=\operatorname{moving_average}(p_{i,g},\text{accepted bid}_{i,g}).
]

Built-ins:

```python
TatonnementPriceUpdate()
ExponentialPriceUpdate()
PIDPriceUpdate()
AuctionPriceUpdate()
NoisyAdaptivePriceUpdate()
```

---

## 10.5 `DecentralizedMarketSimulator` API

```python
sim = DecentralizedMarketSimulator(
    graph,
    agents,
    bid_policy="budget_capped_marginal_value",
    clearing="proportional",
    price_update="tatonnement",
    production_timing="same_tick",
    update_schedule="simultaneous",
    initial_prices=None,
    initial_wealths=None,
    max_ticks=1000,
)

history = sim.run()
```

History:

```python
@dataclass
class MarketHistory:
    states: list[EconomyState]
    welfare: list[float]
    wealths: list[dict[AgentId, float]]
    prices: list[dict[NodeId, Array]]
    bids: list[dict[EdgeId, Array]]
    trades: list[dict[EdgeId, Array]]
    inventories: list[dict[AgentId, Array]]
    profits: list[dict[AgentId, float]]
    unmet_demands: list[dict[NodeId, Array]]
    diagnostics: dict
```

---

## 10.6 Market Diagnostics

The simulator should report:

```python
price_volatility
wealth_gini
total_welfare
welfare_by_agent
profit_by_node
excess_demand_norm
unmet_demand_norm
inventory_norm
trade_volume
budget_slack
constraint_violations
```

Comparison to planner optimum:

```python
planner_gap = welfare_planner_optimum - welfare_market_simulation
allocation_distance = norm(q_market - q_planner)
price_adjoint_correlation = corr(prices_market, adjoints_planner)
```

The last diagnostic is especially important:

```text
Do decentralized prices approximate backpropagated shadow prices?
```

---

# 11. Algorithm Family 3: Primal-Dual Optimization

## 11.1 Purpose

The primal-dual optimizer treats quantities, inputs, outputs, and multipliers as explicit variables.

It can handle constraints not easily represented by independent routing shares.

However, it may temporarily violate physical constraints during optimization.

It should not be the default for simple routing-share problems.

Use shares plus mirror/projected updates when constraints decompose into independent simplices or boxes. Use primal-dual methods when constraints are coupled enough that no cheap projection exists.

---

## 11.2 Is Primal-Dual Needed?

Yes, but as an advanced backend.

Shares-based optimization should be preferred for the clean routing case because:

* physical feasibility is maintained by construction,
* the backprop interpretation is clean,
* updates are simple,
* diagnostics are easier,
* DAGs are efficient.

Primal-dual methods are useful for:

* edge capacities shared across goods,
* budget constraints across many trades,
* multi-period inventory constraints,
* transport network constraints,
* pollution/resource caps,
* minimum throughput constraints,
* credit/debt constraints,
* storage constraints,
* constraints that couple many nodes or edges,
* ADMM-style distributed decomposition.

---

## 11.3 Variables

```python
q[i, j, g]        # edge quantity
x[i, g]           # node input bundle
y[i, g]           # node output bundle

lambda_prod[i,g]  # multiplier for y[i] = f_i(x[i])
lambda_in[i,g]    # multiplier for x[i] = resource[i] + incoming_q[i]
lambda_out[i,g]   # multiplier for y[i] = outgoing_q[i]
```

Optional inequality multipliers:

```python
mu_nonneg[i,j,g]
mu_capacity[i,j,g]
mu_budget[a]
```

---

## 11.4 Constraints

[
x_i = r_i+\sum_h q_{h\to i}
]

[
y_i = \sum_j q_{i\to j}
]

[
y_i = f_i(x_i)
]

[
q_{i\to j}\geq 0.
]

---

## 11.5 Lagrangian

One possible sign convention:

[
\mathcal L
==========

## \sum_i U_i(x_i,y_i)

## \sum_i \lambda_i^{prod}\cdot(y_i-f_i(x_i))

## \sum_i \lambda_i^{in}\cdot(x_i-r_i-\sum_h q_{h\to i})

\sum_i \lambda_i^{out}\cdot(y_i-\sum_j q_{i\to j}).
]

Augmented version:

[
\mathcal L_{aug}
================

## \mathcal L

## \frac{\rho_{prod}}{2}\sum_i|y_i-f_i(x_i)|^2

## \frac{\rho_{in}}{2}\sum_i|x_i-r_i-\sum_h q_{h\to i}|^2

\frac{\rho_{out}}{2}\sum_i|y_i-\sum_j q_{i\to j}|^2.
]

The implementation must keep sign conventions consistent and test them against known KKT conditions.

---

## 11.6 Basic Arrow-Hurwicz / Uzawa Updates

Primal ascent:

```python
q = project_nonnegative(q + eta_q * grad_q L)
x = project_nonnegative(x + eta_x * grad_x L)
y = project_nonnegative(y + eta_y * grad_y L)
```

Dual updates:

```python
lambda_prod += eta_lambda * (y - f(x))
lambda_in   += eta_lambda * (x - resource - incoming_q)
lambda_out  += eta_lambda * (y - outgoing_q)
```

These dynamics can be interpreted as disequilibrium price/quantity adjustment, but they can oscillate or converge slowly without augmentation/damping.

---

## 11.7 Augmented Lagrangian Optimizer

```python
optimizer = AugmentedLagrangianOptimizer(
    graph,
    rho=1.0,
    primal_optimizer="adam",
    dual_lr=1e-2,
    max_outer_steps=100,
    max_inner_steps=100,
)
```

Each outer step:

1. optimize primal variables against augmented Lagrangian;
2. update multipliers using residuals;
3. log residuals, welfare, and dual norms.

---

## 11.8 ADMM Optimizer

ADMM is useful when the graph decomposes into node-local subproblems.

```python
optimizer = ADMMOptimizer(
    graph,
    rho=1.0,
    local_solver="lbfgs",
    consensus_variables=["edge_flows", "node_inputs", "node_outputs"],
)
```

Diagnostics:

```python
primal_residual
dual_residual
rho
local_solve_iterations
consensus_error
```

---

## 11.9 `PrimalDualOptimizer` API

```python
optimizer = PrimalDualOptimizer(
    graph,
    method="augmented_lagrangian",
    enforce_nonnegativity=True,
    allow_constraint_violation=True,
    rho=1.0,
    primal_lr=1e-3,
    dual_lr=1e-2,
    max_steps=1000,
)

history = optimizer.optimize(initial_state)
```

History:

```python
@dataclass
class PrimalDualHistory:
    states: list[EconomyState]
    welfare: list[float]
    lagrangian: list[float]
    production_residuals: list[float]
    flow_residuals: list[float]
    input_residuals: list[float]
    dual_norms: list[float]
    primal_grad_norms: list[float]
    dual_grad_norms: list[float]
    diagnostics: dict
```

---

# 12. Visualization and Diagnostics

Visualization is core to the library.

Module:

```python
marketgrad.viz
```

---

## 12.1 Static Graph Visualization

```python
plot_graph(graph)
plot_goods_flow(state)
plot_price_graph(state)
plot_adjoint_graph(state)
plot_utility_graph(state)
```

Features:

* edge thickness proportional to quantity,
* edge color by dominant good,
* node size by utility, wealth, or throughput,
* hover tooltips in interactive mode,
* labels for production, utility, prices, and bottlenecks.

Backends:

```python
matplotlib
plotly
networkx
pyvis
graphviz
```

---

## 12.2 Optimization History Plots

For all algorithms:

```python
plot_welfare(history)
plot_gradient_norms(history)
plot_constraint_residuals(history)
plot_flow_over_time(history, edge, good)
plot_node_input_output(history, node, good)
plot_adjoint_over_time(history, node, good)
```

---

## 12.3 Shares Optimizer Visualizations

```python
plot_share_entropy(history)
plot_shares_over_time(history, source, good)
plot_marginal_values(history, good)
plot_active_edges(history, threshold=1e-6)
plot_equilibrium_gap(history)
```

Equilibrium gap for source (i), good (g):

[
\max_{j:q_{ijg}>0} a_{j,g}
--------------------------

\min_{j:q_{ijg}>0} a_{j,g}.
]

---

## 12.4 Market Simulator Visualizations

```python
plot_wealths(history)
plot_wealth_distribution(history)
plot_wealth_gini(history)
plot_prices(history)
plot_bids(history)
plot_trade_volume(history)
plot_agent_utility(history)
plot_profit_by_node(history)
plot_budget_exhaustion(history)
plot_unmet_demand(history)
plot_inventory_levels(history)
```

Animations:

```python
animate_market_flows(history)
animate_price_changes(history)
animate_wealth_changes(history)
animate_goods_movement(history)
```

The simulator should make it easy to watch:

* wealth accumulation,
* price convergence or oscillation,
* goods moving through the network,
* bottlenecks,
* failed trades,
* unused inventories,
* inequality,
* divergence from the planner optimum.

---

## 12.5 Comparison Visualizations

```python
compare_welfare([shares_history, market_history, primal_dual_history])
compare_allocations(history_a, history_b)
compare_prices_to_adjoints(market_history, shares_history)
compare_constraint_residuals(histories)
compare_wealth_vs_utility(market_history)
```

Metrics:

```python
planner_gap
allocation_distance
price_adjoint_correlation
welfare_loss_by_agent
inequality_welfare_tradeoff
```

---

# 13. Testing Requirements

## 13.1 Unit Tests

### Simple split equilibrium

One resource node sends one good to two utility nodes.

At optimum:

[
U_1'(x_1)=U_2'(x_2)
]

for active recipients.

### Linear chain

For:

```text
resource -> factory -> consumer
```

the adjoint should equal the product of local derivatives times terminal marginal utility.

### Vector goods

Test Jacobian-transpose propagation:

[
a_i=\nabla_{x_i}U_i+J_{f_i}(x_i)^\top b_i.
]

### Share feasibility

For the shares optimizer:

[
\sum_j q_{i\to j}=y_i
]

at every step.

### Cyclic fixed point

For a known linear cyclic system:

[
x=r+Ax,
]

test:

[
x=(I-A)^{-1}r.
]

### Cyclic adjoint

For:

[
C(x)=x-Ax-r,
]

test:

[
(I-A)^\top\lambda=\nabla_x W.
]

---

## 13.2 Gradient Checks

```python
check_share_gradients(graph, shares)
check_adjoint_gradients(graph, state)
check_primal_dual_gradients(graph, state)
```

Use finite differences for small graphs.

---

## 13.3 Market Simulation Invariants

For decentralized dynamics:

```python
wealth[a] >= 0
inventory[a, g] >= 0
q[i, j, g] >= 0
q[i, j, g] <= supply[i, g]
```

For closed monetary systems:

[
\sum_a \text{wealth}_a=\text{constant}
]

unless taxes, subsidies, money creation, or burning are explicitly enabled.

---

# 14. Package Layout

```text
marketgrad/
    __init__.py

    core/
        goods.py
        graph.py
        node.py
        edge.py
        state.py
        agents.py

    functions/
        production.py
        utility.py
        autodiff.py

    solvers/
        dag.py
        fixed_point.py
        adjoint.py
        linear.py
        scc.py

    algorithms/
        shares.py
        mirror.py
        projected.py
        logits.py
        decentralized.py
        primal_dual.py
        augmented_lagrangian.py
        admm.py

    market/
        bids.py
        clearing.py
        pricing.py
        wealth.py
        inventory.py
        policies.py

    diagnostics/
        gradients.py
        residuals.py
        equilibrium.py
        welfare.py
        inequality.py
        stability.py

    viz/
        graph.py
        histories.py
        animation.py
        comparison.py

    examples/
        simple_split.py
        production_chain.py
        cyclic_economy.py
        worker_leisure.py
        decentralized_market.py
        planner_vs_market.py

    tests/
        test_simple_split.py
        test_dag_backprop.py
        test_cyclic_fixed_point.py
        test_adjoint_gradients.py
        test_share_updates.py
        test_market_invariants.py
        test_primal_dual.py
```

---

# 15. Backend Strategy

Start NumPy-first.

## Stage 1: NumPy Prototype

* hand-coded Jacobians,
* finite-difference checks,
* small examples,
* matplotlib/networkx visualization.

## Stage 2: JAX Backend

* automatic Jacobians,
* vectorized graph operations,
* JIT compilation,
* implicit differentiation,
* matrix-free linear solves.

## Stage 3: PyTorch Backend

* neural production functions,
* differentiable market mechanisms,
* GPU experiments.

Backend interface:

```python
class Backend:
    array
    grad
    jacobian
    vjp
    jvp
    solve
    sparse_solve
```

---

# 16. Example User API

## 16.1 Simple Split Economy

```python
import marketgrad as mg

goods = mg.Goods(["grain"])

graph = mg.EconomyGraph(goods=goods)

graph.add_node(
    "farm",
    production=mg.FixedResource({"grain": 10.0}),
)

graph.add_node(
    "alice",
    production=mg.Sink(),
    utility=mg.LogUtility(input_weights={"grain": 1.0}),
)

graph.add_node(
    "bob",
    production=mg.Sink(),
    utility=mg.LogUtility(input_weights={"grain": 2.0}),
)

graph.add_edge("farm", "alice")
graph.add_edge("farm", "bob")
```

---

## 16.2 Shares Optimization

```python
optimizer = mg.SharesOptimizer(
    graph,
    update_rule="mirror_ascent",
    learning_rate=0.05,
)

history = optimizer.optimize(max_steps=500)

mg.viz.plot_welfare(history)
mg.viz.plot_shares_over_time(history, source="farm", good="grain")
mg.viz.plot_marginal_values(history, good="grain")
```

Expected behavior:

```text
Farm output is split until active recipients have equal marginal value of grain.
```

---

## 16.3 Cyclic Planner Optimization

```python
optimizer = mg.SharesOptimizer(
    graph,
    cyclic_mode="equilibrium",
    forward_solver="anderson",
    adjoint_solver="gmres",
    update_rule="mirror_ascent",
    learning_rate=0.01,
)

history = optimizer.optimize(max_steps=1000)

mg.viz.plot_welfare(history)
mg.viz.plot_constraint_residuals(history)
mg.viz.plot_adjoint_over_time(history, node="steel_factory", good="steel")
```

---

## 16.4 Decentralized Market Simulation

```python
agents = {
    "farm_owner": mg.Agent(wealth=0.0, owned_nodes=["farm"]),
    "alice": mg.Agent(wealth=10.0, owned_nodes=["alice"]),
    "bob": mg.Agent(wealth=10.0, owned_nodes=["bob"]),
}

sim = mg.DecentralizedMarketSimulator(
    graph,
    agents=agents,
    bid_policy="budget_capped_marginal_value",
    clearing="proportional",
    price_update="tatonnement",
    update_schedule="simultaneous",
)

history = sim.run(max_ticks=1000)

mg.viz.plot_wealths(history)
mg.viz.plot_prices(history)
mg.viz.animate_market_flows(history)
```

---

## 16.5 Primal-Dual Optimization

```python
optimizer = mg.PrimalDualOptimizer(
    graph,
    method="augmented_lagrangian",
    rho=10.0,
    primal_lr=1e-3,
    dual_lr=1e-2,
)

history = optimizer.optimize(max_steps=1000)

mg.viz.plot_constraint_residuals(history)
mg.viz.plot_welfare(history)
```

---

# 17. Design Principles

## 17.1 Physical Feasibility First

The shares optimizer and decentralized market simulator should maintain physical feasibility at every step.

Primal-dual methods may violate constraints during optimization, but those violations must be explicitly logged.

---

## 17.2 Prices as First-Class Objects

Adjoints, multipliers, bids, and market prices should all be explicit.

Expose:

```python
state.input_values
state.output_values
state.prices
state.bids
state.multipliers
```

---

## 17.3 Separate Planner Optimization from Market Simulation

Planner mode:

```text
solve quantities -> solve adjoints -> update shares
```

Market mode:

```text
agents bid -> sellers allocate -> wealth transfers -> production -> price updates
```

These are related but not identical.

---

## 17.4 Cycles Are First-Class

Cyclic graphs should not be treated as errors.

They require:

* fixed-point forward solvers,
* implicit adjoint solvers,
* stability diagnostics,
* separate equilibrium/relaxed/dynamic modes.

---

## 17.5 Visualization Is Core

The library is for experimentation and intuition-building. Every algorithm should produce rich histories suitable for plots, animations, and comparison.

---

# 18. Minimal Viable Product

The MVP should include:

1. `EconomyGraph`
2. scalar and vector goods
3. production functions:

   * fixed resource,
   * sink,
   * identity,
   * linear,
   * Cobb-Douglas-like
4. utility functions:

   * linear,
   * log,
   * CES-like,
   * output disutility
5. shares-based optimizer for DAGs
6. mirror ascent update rule
7. projected gradient update rule
8. softmax-logit update rule
9. simple cyclic fixed-point solver
10. simple cyclic implicit adjoint solver
11. finite-difference gradient checks
12. simple decentralized market simulator
13. basic primal-dual optimizer
14. visualization:

* graph flow plot,
* welfare over time,
* shares over time,
* prices over time,
* wealths over time,
* constraint residuals.

---

# 19. Open Research Questions

The library should help investigate:

1. When do decentralized prices approximate adjoint shadow prices?
2. When do local bidding rules converge to planner-like allocations?
3. How does wealth inequality affect allocative efficiency?
4. How do cyclic production loops affect price propagation?
5. When are simultaneous market updates stable?
6. When do primal-dual dynamics correspond to plausible disequilibrium markets?
7. Can ADMM-style decomposition be interpreted as distributed negotiation?
8. How do ownership and profit redistribution change optimization trajectories?
9. How do credit, debt, and delayed settlement change feasibility?
10. Can market dynamics be used as a scalable alternative to ordinary backprop in some architectures?

---

# 20. Recommended Development Order

## Phase 1: Planner DAG

Implement:

```python
EconomyGraph
ProductionFunction
UtilityFunction
SharesOptimizer
DagForwardBackwardSolver
MirrorAscentUpdate
ProjectedGradientUpdate
```

Goal:

```text
Get backprop-like price propagation working on acyclic graphs.
```

---

## Phase 2: Visualization and Gradient Checks

Implement:

```python
plot_graph
plot_welfare
plot_shares_over_time
plot_marginal_values
check_share_gradients
```

Goal:

```text
Make it easy to see and verify what the optimizer is doing.
```

---

## Phase 3: Cyclic Shares Optimizer

Implement:

```python
FixedPointForwardSolver
ImplicitAdjointSolver
CyclicSharesOptimizer
StabilityDiagnostics
```

Goal:

```text
Support cyclic economies with fixed-point feasibility and implicit price propagation.
```

---

## Phase 4: Market-Like Simulator

Implement:

```python
Agent
BidPolicy
ClearingMechanism
PriceUpdateRule
WealthAccounting
MarketHistory
```

Goal:

```text
Study how local market rules differ from planner optimization.
```

---

## Phase 5: Primal-Dual / ADMM

Implement:

```python
PrimalDualOptimizer
AugmentedLagrangianOptimizer
ADMMOptimizer
```

Goal:

```text
Support coupled constraints, decomposition, and disequilibrium algorithms.
```

---

# 21. Summary

`marketgrad` treats production economies as differentiable constrained computation graphs.

The primary clean algorithm is shares-based optimization:

```text
forward pass: compute feasible quantities
backward pass: compute adjoint prices
update shares: route goods toward higher marginal value
```

For acyclic graphs, this is ordinary forward/backward propagation.

For cyclic graphs, this becomes:

```text
fixed-point solve for quantities
implicit adjoint solve for prices
```

The default share update should be entropic mirror ascent:

```text
s_new ∝ s_old * exp(learning_rate * marginal_value)
```

Projected gradient and softmax-logit optimization should also be supported, but as alternative update geometries.

The decentralized market simulator is the realistic economic dynamics layer:

```text
agents bid, trade, produce, earn, spend, and update prices locally
```

The primal-dual solver is the advanced constrained-optimization backend:

```text
quantities and multipliers co-evolve, possibly with temporary constraint violations
```

The library’s purpose is to make the analogy between markets and backpropagation precise, programmable, visualizable, and experimentally testable.
