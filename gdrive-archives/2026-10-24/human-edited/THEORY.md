# THEORY: Markets as Differentiable Programs

Living research notes for `marketgrad`. Everything here is stated in the notation of `SPEC.md`. Identities marked **[verified]** are checked numerically against the library in `tests/test_replicator_identities.py`.

---

## 0. Setup and Notation

An **economy** is a finite directed graph $(V, E)$ over a goods space $G = \{1, \dots, n_g\}$. Each node $i$ has a production function $f_i : \mathbb{R}^{n_g}_{\ge 0} \to \mathbb{R}^{n_g}_{\ge 0}$ and optionally a utility $U_i(x_i, y_i)$. Routing is parameterized by shares: for each source $i$ and good $g$, the vector $s_{i \cdot, g} = (s_{ij,g})_{j : (i,j) \in E}$ lies on the simplex $\Delta_i = \{ s \ge 0, \sum_j s_{ij,g} = 1 \}$, and

$$q_{i \to j} = s_{ij} \odot y_i, \qquad
  x_j = r_j + \sum_i q_{i \to j}, \qquad
  y_i = f_i(x_i).$$

The planner objective is welfare $W = \sum_i \alpha_i U_i(x_i, y_i)$ (take $\alpha_i = 1$ w.l.o.g.). Throughout, **adjoints** are total derivatives along the graph:

$$a_i = \frac{\partial W}{\partial x_i} \quad (\text{input value / shadow price at } i),
\qquad
  b_i = \frac{\partial W}{\partial y_i} \quad (\text{output value at } i),$$

computed by the backward recursion (SPEC §4.3)

$$b_i = \nabla_{y_i} U_i + \sum_j s_{ij} \odot a_j, \qquad
  a_i = \nabla_{x_i} U_i + J_{f_i}(x_i)^\top b_i.$$

Define the **average price received** by producer $i$:

$$\bar a_{i,g} \;=\; \sum_j s_{ij,g}\, a_{j,g} \;=\; b_{i,g} - \partial_{y_{i,g}} U_i .$$

**Standing assumptions.** $(V,E)$ is a DAG and $f_i, U_i$ are $C^1$; utilities have no explicit dependence on flows or shares. All statements extend to cyclic graphs whenever the fixed point $x = r + S^\top f(x)$ is locally unique and differentiable in $s$ (then $a$ is the implicit adjoint of SPEC §6.2 and every identity below holds verbatim with these total derivatives).

The basic share-gradient identity (SPEC §4.4) is

$$\frac{\partial W}{\partial s_{ij,g}} = y_{i,g}\, a_{j,g} \tag{0.1}$$

— the marginal welfare of routing more of good $g$ from $i$ to $j$ is the volume shipped times the shadow price at the destination.

---

## 1. The Advantage Identity (softmax logits = policy gradient)

Parameterize $s_{ij,g} = \exp(\theta_{ij,g}) / \sum_k \exp(\theta_{ik,g})$.

**Theorem 1 (advantage identity). [verified]**

$$\frac{\partial W}{\partial \theta_{ij,g}}
  \;=\; s_{ij,g}\, y_{i,g} \left( a_{j,g} - \bar a_{i,g} \right)
  \;=\; q_{i\to j, g} \left( a_{j,g} - \bar a_{i,g} \right). \tag{1.1}$$

*Proof.* Chain rule through the softmax Jacobian $\partial s_{ik}/\partial \theta_{ij} = s_{ik}(\delta_{kj} - s_{ij})$ applied to (0.1). $\square$

**Interpretation.** Gradient ascent on routing logits raises the share sent to buyer $j$ if and only if $j$'s shadow price exceeds the flow-weighted average price the producer currently receives, at a rate proportional to current volume. This is *"shift supply toward buyers paying above your average price."*

**Corollary 1.1 (law of one price).** At any stationary point of (1.1) with $q_{i\to j,g} > 0$ for all $j$ in the support, $a_{j,g} = \bar a_{i,g}$ for every supported destination: all buyers actually served pay the same shadow price, for every producer and every good, simultaneously across the graph.

### 1.2 The reinforcement-learning reading, exactly

The **policy gradient theorem** (Sutton–McAllester–Singh–Mansour 2000) states: for a softmax-parameterized stochastic policy $\pi_\theta(j \mid i)$ in a Markov decision process, the gradient of the expected return $J$ is

$$\frac{\partial J}{\partial \theta_{ij}} \;=\; d^\pi(i)\; \pi_\theta(j \mid i)\; A^\pi(i,j), \qquad A^\pi(i,j) = Q^\pi(i,j) - V^\pi(i), \tag{1.2}$$

where $d^\pi$ is the state-visitation measure, $Q$ the action value, $V = \mathbb{E}_{j \sim \pi}[Q]$ the state value, and $A$ the **advantage** of action $j$ over the policy's own average.

**Theorem 1 is this theorem**, term for term, under the dictionary:

| RL | market |
|---|---|
| state | "one unit of good $g$ sits at node $i$" |
| action | "ship it to $j$" |
| policy $\pi(j \mid i)$ | routing share $s_{ij,g}$ |
| reward | marginal utility $\nabla U$ collected along the way |
| action value $Q(i,j)$ | destination price $a_{j,g}$ |
| state value $V(i)$ | average received price $\bar a_{i,g}$ |
| advantage $A(i,j)$ | price premium $a_{j,g} - \bar a_{i,g}$ |
| visitation measure $d^\pi(i)$ | quantity present $y_{i,g}$ |

*How exact is this?* For pass-through economies ($f_i = $ identity) it is literal: a unit parcel of good performs a random walk with kernel $s$, collecting marginal-utility rewards; $W$ is the expected total reward; the economy *is* an MDP and (1.1) *is* (1.2). General production makes the particle **branch**: at node $i$ a unit of good becomes the bundle $J_{f_i} \cdot (\text{unit})$ to first order — a matrix-valued discount factor. The backward recursion of §0 is then still exactly a Bellman equation,

$$\underbrace{a_i}_{\text{value here}} = \underbrace{\nabla_{x_i} U_i}_{\text{reward}} + J_{f_i}^\top \Big( \nabla_{y_i} U_i + \underbrace{\textstyle\sum_j s_{ij} \odot a_j}_{\mathbb{E}_{j \sim s}[a_j]} \Big)$$

— value = reward + (exchange-rate-discounted) expected continuation value. What differs between the fields is the *method*, not the identity: RL must estimate (1.2) from sampled rollouts in an unknown environment (REINFORCE, actor–critic); the planner computes it exactly by backprop through known technologies. The planner is *exact* policy gradient — `marketgrad` is to REINFORCE what an analytically differentiated simulator is to a black box.

**Where the advantage comes from (it is rivalry).** The raw share gradient (0.1), $\partial W/\partial s_{ij,g} = y_{i,g}\, a_{j,g}$, is the $Q$-side: the *gross* value of routing to $j$, no baseline subtracted. The advantage appears the moment any update respects the simplex: on $\sum_j s_{ij,g} = 1$ you cannot send more to $j$ without sending less elsewhere, so only value *relative to the counterfactual destination* can matter — and every simplex-respecting geometry subtracts a baseline automatically. Euclidean projection onto the tangent space $\{\sum_j v_j = 0\}$ subtracts the uniform average; softmax logits and the Fisher–Rao geometry of §2 subtract the flow-weighted average $\bar a = V$. In all cases the baseline is the Lagrange multiplier of the conservation constraint. So: **advantage = rivalry.** And the answer to "what is the rival resource in RL?" is: *probability itself.* A policy owns exactly one unit of it per state; actions compete for probability mass the way buyers compete for goods. (In attention, the same unit budget is each query's attention — see `ATTENTION.md` §4.)

**"Goods diffuse like probability mass; prices are its value function," unpacked.** Fix a good. Forward, the quantity vector propagates by $x = S^\top y$ — the pushforward of a mass distribution under the Markov kernel $s$; the single-particle view of the same equation is the random walk above, and the economy's flow is its ensemble. Backward, prices satisfy $\bar a_i = \mathbb{E}_{j \sim s_{i\cdot}}[a_j]$ — "value here = expected value at the next stop" (plus rewards, times exchange rates) — which is the defining recursion of a value function. And (1.1) weights node $i$ by $y_{i,g}$: the more good sits at a node, the more the objective cares about the policy there — exactly the visitation measure's role in (1.2).

**Actor–critic = the market protocol.** In this dictionary the price system is a *critic*, trained by policy evaluation: the backward sweep is exact evaluation, and the relaxed adjoint iteration $\lambda \leftarrow \nabla_x W + J_F^\top \lambda$ (SPEC §7.2) is iterative, bootstrapped evaluation — temporal-difference learning in all but name. The share update is the *actor*, moving on advantages. The decentralized protocol of §4 is thus a two-timescale actor–critic: quotes (critic) relax fast, routing (actor) moves slowly. The vanilla/natural distinction maps too: gradient flow on logits = vanilla softmax policy gradient; replicator flow = natural policy gradient (Kakade 2001) — see §2.4.

---

## 2. Replicator Dynamics and the Fundamental Theorem

Let $G_{ij,g} = y_{i,g} a_{j,g}$ denote the share gradient (0.1) and $\bar G_{i,g} = \sum_k s_{ik,g} G_{ik,g} = y_{i,g} \bar a_{i,g}$. Consider the **replicator flow**, run simultaneously on every simplex $(i, g)$:

$$\dot s_{ij,g} \;=\; s_{ij,g}\left( G_{ij,g} - \bar G_{i,g} \right)
  \;=\; s_{ij,g}\, y_{i,g} \left( a_{j,g} - \bar a_{i,g} \right). \tag{2.1}$$

This is the **replicator equation** of evolutionary game theory (Taylor–Jonker 1978): population = producer $i$'s supply of good $g$; strategies = the destinations $j$; **fitness of a strategy = the revenue rate $y_{i,g} a_{j,g}$ at its shadow price**.

### 2.1 Three derivations of one flow

Fix a producer-good pair and drop indices: shares $s \in \Delta$, payoff vector $g$ (components $G_{ij,g}$ over destinations), average payoff $\bar g = \langle s, g \rangle$.

**(a) Small-step limit of multiplicative reweighting.** The discrete market rule "multiply each destination's share by its exponentiated revenue, then renormalize" is multiplicative weights,

$$s_j^+ = \frac{s_j\, e^{\eta g_j}}{Z}, \qquad Z = \sum_k s_k\, e^{\eta g_k},$$

where $Z$ is simply the normalizer returning the update to the simplex — economically: "I ship all of what I have," so only *relative* payoffs can matter, and indeed adding a constant to every $g_k$ cancels in $Z$. Expanding in $\eta$:

$$s_j^+ = s_j\, \frac{1 + \eta g_j + O(\eta^2)}{1 + \eta \bar g + O(\eta^2)} = s_j + \eta\, s_j (g_j - \bar g) + O(\eta^2),$$

so $(s^+ - s)/\eta \to s_j(g_j - \bar g)$: **the replicator flow is the small-learning-rate limit of the library's `mirror_ascent`** (SPEC §5.1). This is the precise content of "continuous-time limit of entropic mirror ascent."

**(b) Steepest ascent when step size is measured in KL (natural gradient).** "Steepest ascent" is meaningless until one fixes what counts as a small step. On a simplex the statistically meaningful metric is Fisher–Rao, $\|v\|_s^2 = \sum_j v_j^2 / s_j$, which is nothing but infinitesimal KL divergence: $\mathrm{KL}(s + v \,\|\, s) = \tfrac12 \|v\|_s^2 + O(\|v\|^3)$. Maximize $\langle g, v \rangle$ over tangent vectors ($\sum_j v_j = 0$) of fixed Fisher–Rao length: Lagrange stationarity gives $v_j \propto s_j (g_j - \mu)$, and the tangency constraint forces $\mu = \bar g$. The steepest-ascent direction under the KL yardstick **is** $s(g - \bar g)$: replicator = Fisher–Rao natural gradient (Shahshahani metric). This is the same Fisher information metric as in statistics — the geometric reason replicator and Bayes coincide in §6.

**(c) Dual averaging: keep a ledger, allocate by softmax.** Let a producer keep a cumulative additive ledger of raw payoffs, $\theta(t) = \theta_0 + \int_0^t g\, d\tau$, and always post $s(t) = \operatorname{softmax}(\theta(t))$. Differentiating: $\dot s_j = s_j (g_j - \bar g)$, the replicator again. Note carefully *what is deposited*: the raw payoff $g$, not the damped logit gradient $\partial W / \partial \theta = s(g - \bar g)$. That one-word difference is the entire gap between mirror ascent and logit SGD (§2.4).

### 2.2 Feeling mirror ascent

Three pictures of the same update $s \mapsto s\, e^{\eta g} / Z$.

**Picture 1: shares are compounding wealth.** Additive steps are the wrong currency for proportions: $1\% \to 2\%$ is a doubling while $50\% \to 51\%$ is noise, yet Euclidean geometry prices them identically. Mirror ascent treats payoffs as *growth rates*: each destination's share is a wealth account compounding continuously at its own revenue rate, and the allocation is read off as relative wealth. Nothing ever "moves" mass from $k$ to $j$ — $j$'s account compounds faster and the ratio shifts. This one picture explains the geometry's signature behaviors: the simplex cannot be violated (ratios of positive accounts stay positive); exact zeros stay zero (a bankrupt account cannot compound — SPEC's `exploration_mass` is a bailout); boundaries are approached exponentially but never crossed. It is also why the very same equation governs wealth selection across traders (Blume–Easley, §6): mirror ascent *is* wealth dynamics.

**Picture 2: every step is a Bayes update.** Mirror ascent is the proximal problem

$$s^+ = \arg\max_{s' \in \Delta} \Big\{ \eta \langle g, s' \rangle - \mathrm{KL}(s' \,\|\, s) \Big\}$$

— "maximize revenue, but pay for statistical surprise relative to your current allocation." KL is the right price of change for a distribution-like object: it charges a move to negative shares infinitely, and charges $1\% \to 2\%$ like $25\% \to 50\%$. Now solve the problem: the maximizer of $\langle \ell, p \rangle - \mathrm{KL}(p \,\|\, \pi)$ is $p \propto \pi\, e^{\ell}$ — which is **Bayes' rule** in its variational characterization (posterior $\propto$ prior $\times$ likelihood). One mirror step is one Bayesian update with log-likelihood $\eta g$. This dissolves the "why exponential?" mystery — $e^{\eta g}$ is not a modeling choice but the unique answer to "greedy, but KL-regularized" — and it is the precise identity behind §6.

**Picture 3: the ledger and the storefront (what "dual space" actually means).** The slogan "gradients live in the dual space" becomes concrete here. A share vector is a *measure* — where stuff goes. The payoff $g = y \cdot a$ is a *price* — value per unit. Adding a price to a fraction is a type error (the units do not even match), and that type error is exactly what naive gradient ascent $s + \eta g$ commits. Mirror ascent installs an accounting layer between the two: an additive **ledger** $\theta$ (log-odds; cumulative advantage per buyer — the natural home of things that *accumulate*, like revenue and evidence) and a multiplicative **storefront** $s = \operatorname{softmax}(\theta)$ (the natural home of things that *allocate*). Gradients are deposited into the ledger; the storefront is read off from it. Primal/dual = storefront/ledger. The normalizer $Z$ is the storefront's budget line — one unit of supply to display — and is the *only* place destinations interact: each ledger entry updates on its own local signal, coupled solely through "it must all sum to my supply." That per-edge locality, plus one renormalization, is what makes this geometry — and not the Euclidean one — market-compatible in §4.

### 2.3 The fundamental theorem

**Theorem 2 (fundamental theorem of welfare dynamics). [verified]** Fix the technologies $f_i$ and utilities $U_i$ and let all shares evolve simultaneously by (2.1). Then

$$\frac{dW}{dt}
  \;=\; \sum_{i \in V} \sum_{g \in G} y_{i,g}^2\;
        \operatorname{Var}_{j \sim s_{i\cdot,g}}\!\left( a_{j,g} \right)
  \;\ge\; 0. \tag{2.2}$$

*Proof.* $\dot W = \sum_{i,j,g} \frac{\partial W}{\partial s_{ij,g}} \dot s_{ij,g}$ (the partials are total derivatives, so this is exact for the coupled system). Substituting (0.1) and (2.1), each $(i,g)$ block contributes $y_{i,g}^2 \sum_j s_{ij,g} a_{j,g}(a_{j,g} - \bar a_{i,g}) = y_{i,g}^2 (\mathbb{E}[a^2] - \bar a^2)$. $\square$

This is **R.A. Fisher's fundamental theorem of natural selection** — *the rate of increase of mean fitness equals the variance in fitness* — transplanted verbatim, with fitness = price:

> **Welfare grows at exactly the flow-weighted variance of prices across destinations. Price dispersion — unexploited arbitrage — is the genetic variance that fuels welfare growth; equilibrium is the exhaustion of variance, i.e. the law of one price.**

Under plain logit gradient flow the rate is instead $\dot W = \sum_{i,j,g} q_{ij,g}^2 (a_{j,g} - \bar a_{i,g})^2$ — a second moment rather than a variance, with the same zero set.

**Corollary 2.1 (convergence).** $W$ is nondecreasing and (if bounded above on the compact product of simplices, with $x(s)$ continuous) converges; every $\omega$-limit point satisfies the law of one price on its support, for every producer and good. No claim of convergence to the *global* optimum is made without concavity — with nonconvex technologies the flow can terminate at local welfare optima, exactly as neural-network training can.

**Corollary 2.2 (complementary slackness = evolutionary stability).** A stationary point with $s_{ij,g} = 0$ for some $j$ is stable against "invasion" of that edge only if $a_{j,g} \le \bar a_{i,g}$: every unserved buyer offers weakly less than the producer's going rate. Stability of boundary equilibria under replicator dynamics is precisely KKT complementary slackness; an evolutionarily stable routing is a **no-arbitrage** allocation.

**Remark 2.3 (multi-layer structure; answer to "is this just one node?").** Theorem 2 is *not* a single-population statement: it holds with every producer-good pair $(i,g)$ running its own replicator concurrently, in an arbitrary DAG (verified numerically on a 3-layer, 2-good economy). The right frame is **multi-population replicator dynamics with endogenous fitness**: population $(i,g)$'s fitness landscape $a_{j,g}$ is not exogenous but is itself recomputed by the pricing recursion as all other populations move — prices are the mean-field coupling the populations. Because all populations share the single potential $W$, the coupled system is a **potential game**, and (2.2) says the potential increases at the total variance summed over populations. Interior deep equilibria satisfy the law of one price at *every layer simultaneously*, which is exactly the first-order condition $\nabla_\theta W = 0$ of the deep network.

### 2.4 One equilibrium, three flows (mirror ascent vs. logit ascent)

Three ascent dynamics recur in this document and in the library. They share their stationary points (law of one price on supports, Cor. 2.1–2.2) and the Lyapunov function $W$, but they are **different trajectories**:

| | update | share-space flow | RL name | character |
|---|---|---|---|---|
| **D1** mirror ascent / MWU (`mirror_ascent`) | $s \leftarrow s\, e^{\eta G} / Z$ | $\to$ replicator as $\eta \to 0$ | natural policy gradient (discrete) | market-canonical; each step a Bayes update; wealth compounding |
| **D2** replicator flow | (2.1) | $\dot s = s(G - \bar G)$ | natural policy gradient flow | Fisher–Rao steepest ascent; $\dot W$ = variance (2.2) |
| **D3** logit gradient flow (`softmax_logits`) | $\dot\theta = \partial W / \partial\theta$ | $\dot s_j = s_j(u_j - \langle s, u \rangle)$, $u_k = s_k(G_k - \bar G)$ | vanilla softmax policy gradient | autodiff-native; speed $\propto s^2$ near vertices, so it stalls at near-deterministic routings |

D1 and D2 are the same object at small $\eta$ (derivation 2.1a); their ledger integrates the *raw* payoff $G$ (derivation 2.1c). D3's ledger integrates the softmax-damped signal $s(G - \bar G)$ instead — one extra factor of the Fisher information — which is exactly the gap between vanilla and natural policy gradient (Kakade 2001; Agarwal–Kakade–Lee–Mahajan 2021 quantify it: natural PG enjoys dimension-free convergence rates, while vanilla softmax PG can take exponentially long to escape a nearly-deterministic corner, Li et al. 2021).

**So, to the obvious question — "do the replicator dynamics arise from the natural decentralized dynamics, or is that the logit ascent?":** the dynamics with the clean decentralized market reading (§4: multiplicative revenue reweighting) and the dynamics with the replicator/Bayes/variance readings are **the same one, D1/D2**. D3 is a same-equilibria, different-clock cousin: informationally just as local (its update uses only $q$ and $a - \bar a$), convenient under autodiff/Adam (SPEC §5.3), but with no compounding-wealth or Bayes interpretation and worse behavior near the simplex boundary.

---

## 3. Reverse Attention: the Market Layer is the Adjoint of an Attention Layer

Fix one good and collect the shares into a row-stochastic matrix $S \in \mathbb{R}^{n \times m}_{\ge 0}$, $S \mathbf{1} = \mathbf{1}$ (row $i$ = how sender $i$ splits over destinations). Compare with a *static* attention layer with row-stochastic weights $A$ ($\alpha_{i\cdot} \in \Delta$ = how receiver $i$ mixes over sources).

Two linear operators are in play for the same stochastic matrix $P$:

$$\text{averaging} \quad \mathcal{K}_P : v \mapsto P v,
  \qquad
  \text{partition} \quad \mathcal{K}_P^* : y \mapsto P^\top y.$$

**Theorem 3 (reverse attention).** Let $P$ be row-stochastic. Then:

**(a) (Adjoint pair.)** $\langle P^\top y, v \rangle = \langle y, P v \rangle$: the routing operator is the adjoint of the attention operator.

**(b) (Forward/backward swap.)** Since reverse-mode differentiation of a linear map is its adjoint:
- market forward pass $x = S^\top y$ **is** the attention *backward* pass (gradients-to-values $\bar v = A^\top \bar o$), and
- market backward pass $\bar y_i = \sum_j s_{ij} a_j = (S a)_i = \bar a_i$ **is** the attention *forward* pass ($o = A v$).

With $A = S$, each layer's forward pass is the other's backward pass.

**(c) (Conservation ↔ copying.)** $P \mathbf{1} = \mathbf{1}$ (the averaging side *copies*: constant inputs pass through unchanged, and the same value $v_j$ is delivered undiminished to every receiver) holds iff $\mathbf{1}^\top P^\top y = \mathbf{1}^\top y$ (the partition side *conserves*: total mass is invariant). One condition, two readings.

**(d) (Markov duality.)** $P$ is a Markov kernel. The partition operator $P^\top$ is its **Perron–Frobenius (pushforward) operator acting on measures**; the averaging operator $P$ is its **Koopman (expectation) operator acting on functions**. Goods are measures; prices are functions on states. The backward price relation $\bar a_i = \mathbb{E}_{j \sim s_{i\cdot}}[a_j]$ says **prices are a martingale along the goods flow**, and the law of one price (Cor. 1.1) says that at equilibrium prices are a.s. constant along each producer's routing distribution.

*Proof.* (a) is $\langle P^\top y, v\rangle = y^\top P v$. (b) follows from (a) plus the definition of a vector-Jacobian product. (c): both statements are $P\mathbf 1 = \mathbf 1$ read against the two pairings. (d) is the standard measure/function duality for Markov kernels. $\square$

**The dictionary.**

| | attention | market routing |
|---|---|---|
| simplex sits on | incoming edges of each *receiver* | outgoing edges of each *sender* |
| forward pass | convex combination (Koopman) | conserved partition (Perron–Frobenius) |
| what flows forward | information — **non-rival**, copied | goods — **rival**, conserved |
| what flows backward | credit/gradient — conserved, partitioned | prices — non-rival, copied |
| weights come from | current activations ($q^\top k$): *dynamic* | trainable logits $\theta$: *static* |

So "reverse attention" is exactly right, in the strong sense that the two layers are mutually adjoint: **a market is attention run through the mirror, with goods in the role of gradients and prices in the role of activations. The adjoint swaps rival and non-rival.** NNs move copyable information forward and conserved credit backward; markets move conserved goods forward and copyable price-information backward. No appeal to any nonstandard architecture is needed — the statement is intrinsic linear algebra plus the definition of reverse-mode AD.

*(A self-contained exposition of attention itself — the soft-lookup picture, what queries/keys/values are, why softmax and $\sqrt{d}$, multi-head — written to be read alongside this section, is maintained in `ATTENTION.md`.)*

**Remark 3.1 (production interleaves).** A full market layer is $x \mapsto f(x) \mapsto S^\top f(x)$; its backward pass is $a = J_f^\top (S\, a_{\text{next}})$. Production enters only through the Jacobian transpose — the "exchange rate" of the price martingale — and does not disturb the duality of the routing step.

**Remark 3.2 (dynamic attention = price-responsive markets).** Transformer attention computes its weights from the current state. The market analogue is routing shares that respond to current bids/prices — which is precisely the decentralized simulator's `SoftmaxClearing` ($s_{ij} \propto \exp(\beta\,\text{bid}_{ij})$): *softmax clearing is a literal attention layer whose queries are bids.* The planner (static logits) and the simulator (bid-responsive clearing) sit at the static/dynamic attention poles.

---

## 4. Decentralization: Backprop + Mirror Ascent *is* a Market Protocol

The planner algorithm (forward solve → adjoint solve → mirror step) looks centralized. This section states the precise sense in which it is not: every quantity it computes is a **node-local** computation on messages from graph neighbors, and every update coincides with a myopically selfish response to posted prices.

### 4.1 First-order incentive alignment

Give each node $i$ the objective ("utility-inclusive profit at posted prices $p$"):

$$J_i \;=\; \underbrace{\sum_j p_j \cdot (s_{ij} \odot y_i)}_{\text{revenue}}
      \;-\; \underbrace{\sum_k \pi_i \cdot q_{k \to i}}_{\text{input bill}}
      \;+\; U_i(x_i, y_i),$$

where $p_j$ are prices posted by $i$'s buyers and $\pi_i$ is the price vector $i$ posts for its inputs. Let node $i$'s **own controls** be its output shares $s_{i\cdot}$ and any internal technology parameters $w_i$ of $f_i$.

**Lemma 4.1 (alignment).** If posted prices equal adjoints, $p_j = a_j$ for all buyers $j$ of $i$, then for every control $u \in \{s_{i\cdot}, w_i\}$:

$$\nabla_u J_i \;=\; \nabla_u W .$$

*Proof.* For shares: $\partial J_i / \partial s_{ij,g} = y_{i,g} p_{j,g} = y_{i,g} a_{j,g} = \partial W / \partial s_{ij,g}$ by (0.1); the input bill does not depend on $i$'s controls (received quantities are set by upstream shares). For technology: $\nabla_{w} J_i = (\partial y_i/\partial w)^\top (\nabla_{y_i} U_i + \sum_j s_{ij} \odot p_j) = (\partial y_i / \partial w)^\top b_i = \nabla_w W$. $\square$

At shadow prices, **selfish first-order incentives coincide exactly with the welfare gradient** — for routing decisions *and* for technology investment. This is a differential form of the first welfare theorem, and it is the economic content of backprop: *the price system is what aligns local greed with global credit assignment.*

### 4.2 The protocol

One round, on a DAG (all steps use only own state + neighbor messages):

1. **Ship** (forward sweep): each node receives $q_{k\to i}$, produces $y_i = f_i(x_i)$, ships $q_{i\to j} = s_{ij} \odot y_i$.
2. **Quote** (backward sweep): each node, having observed the prices $p_j$ posted by its buyers, posts for its own suppliers the bid
   $$\pi_i \;=\; \nabla_{x_i} U_i \;+\; J_{f_i}(x_i)^\top
     \Big( \nabla_{y_i} U_i + \sum\nolimits_j s_{ij} \odot p_j \Big)
     \tag{4.1}$$
   — *"I bid my marginal value: what one more unit of input is worth to me, given what my buyers pay me."* Pure consumers post $\pi_i = \nabla_{x_i} U_i$.
3. **Reroute**: each producer updates each good's shares by multiplicative weights on its own revenue: $s_{ij,g} \leftarrow s_{ij,g} \exp(\eta\, y_{i,g}\, p_{j,g}) / Z_{i,g}$, where $Z_{i,g} = \sum_k s_{ik,g} \exp(\eta\, y_{i,g}\, p_{k,g})$ is the normalizer returning the shares to the simplex (§2.1a) — "I ship all of what I have; only relative track records matter."

**Theorem 4 (decentralized equivalence).** On a DAG, the price fixed point of step 2 is exactly the adjoint system: $\pi_i = a_i$ for every node, reached in one reverse sweep (depth-many asynchronous rounds if updates are unordered). Given these prices, step 3 is identical to the planner's `mirror_ascent` update. Hence the trajectory of the protocol equals the trajectory of `SharesOptimizer(update_rule="mirror_ascent")`, and by Lemma 4.1 each agent is at every step ascending its *own* objective. On cyclic graphs, repeatedly iterating step 2 is precisely the relaxed adjoint iteration of SPEC §7.2 — *asynchronous price negotiation converging to mutually consistent quotes.*

*Proof.* (4.1) with $p_j = a_j$ is literally the backward recursion of §0; uniqueness on a DAG is induction on reverse topological order. The update coincidence is definitional (SPEC §5.1). $\square$

**What is derived and what is posited.** The *equations* of the backward pass are not an ML import: (4.1) is "value inputs at marginal revenue product," the classical competitive pricing condition, and it is computable locally — this is the Hayekian decentralization of backprop. What *is* behavioral: (i) **price-taking truthfulness** — nodes bid their true marginal value rather than shading bids (strategic bidding, market power, and thin markets are open questions here; note that persistent underbidding is punished in the repeated dynamics because suppliers' replicator responses divert goods to better payers); (ii) **myopia** — agents follow instantaneous gradients rather than planning ahead; (iii) **no budgets** — bids in (4.1) are not wealth-constrained, i.e. this is the Negishi-weighted planner, not a Fisher market. Budgets/wealth are exactly where the decentralized simulator departs from the planner and where Eisenberg–Gale/proportional-response theory enters (see §6).

**Remark 4.2 (on "who controls what").** In this protocol a node controls its *output shares* and posts *input bids*, matching the natural reading of the shares parameterization ("a producer decides where its product goes; a buyer signals what inputs are worth"). Bids are per node-good, not per edge — marginal value is a property of the good at the node, so a single $\pi_{i,g}$ is quoted to all suppliers (edge-specific bids only become meaningful with transport costs or price discrimination, both future extensions in SPEC). Note the input bid is *not* chosen to maximize $J_i$ myopically (the myopic optimum is to bid zero); it is the truthful demand signal whose fixed point supports the welfare optimum. An honest game-theoretic treatment of bidding is the main open problem of this section.

**Remark 4.3 (toward perfect competition).** The honest resolution of the price-taking postulate is a large-market limit in which price-taking becomes a theorem rather than an assumption. The classical benchmarks: core convergence under replication (Debreu–Scarf 1963) and economies with a continuum of traders (Aumann 1964), where every individual agent has measure zero and *cannot* move prices. The natural program for this library: replace the finite graph by a measure space of nodes (a **graphon economy**); let each producer control an infinitesimal share of every market it participates in; then bids aggregate by a law of large numbers, prices become deterministic functionals of the mean field, individual bid-shading has vanishing effect (the classical $1/N$ Cournot-to-Walras rate), and the coupled replicator system of §2 becomes a replicator *continuity equation* — a mean-field game whose stationary points are Walrasian. Open questions: (i) does the $N \to \infty$ limit of the honest *strategic* bidding game converge to Protocol P (Cournot–Walras convergence, transplanted onto backprop)? (ii) what is the graphon limit of the network itself — do flows and prices converge to continuum fields (goods as densities, prices as their dual fields), giving a PDE limit of the economy?

---

## 5. Chain Markets are MLPs

**Theorem 5 (chain = MLP). [verified]** Let the economy be a directed chain $0 \to 1 \to \cdots \to L$ with resource $r$ injected at node $0$, production functions $f_\ell$, and a single consumer with utility $u$ at node $L$. Then:

1. All shares are trivial ($s \equiv 1$), and the forward pass is exactly the feedforward computation $h_{\ell+1} = f_\ell(h_\ell)$, $h_0 = r$, with welfare $W = u(h_L)$: **goods bundles are activation vectors** (one neuron per good; a node is a whole layer).
2. The market's shadow prices are exactly the backprop gradients: $a_\ell = \partial W / \partial h_\ell = J_{f_\ell}^\top \cdots J_{f_{L-1}}^\top \nabla u$.
3. (Training.) If $f_\ell$ has parameters $w_\ell$, then by Lemma 4.1, gradient ascent by each firm on its own profit at posted prices is identical to backprop/SGD on the network's weights: $\nabla_{w_\ell}(\text{profit}_\ell) = \nabla_{w_\ell} W$.
4. Conversely, every MLP whose activations are nonnegative arises this way, with **bias vectors = exogenous endowments** $r_\ell$ injected at layer $\ell$ and the loss (negated) as the terminal consumer's utility.

*Proof.* 1–2 are the forward/backward recursions of §0 with a single out-edge; 3 is Lemma 4.1; 4 is construction. $\square$

**Remarks.** (i) The nonnegativity caveat is real: goods live in $\mathbb{R}_{\ge 0}$, so ReLU-family/positive nets embed directly; signed activations require signed goods or good-pairs (long/short). (ii) The converse direction shows the market class is *strictly larger*: a general market is an MLP **plus trainable conserved routing** — in the language of §3, a feedforward net interleaved with transposed-attention layers. (iii) An economy is "deep" in the same sense a network is: chains give compositional depth; routing gives width and credit-assigned allocation.

---

## 6. Markets as Inference: Replicator = Bayes

### 6.1 Continuous-time Bayes

Let $p_t$ be a posterior over a finite hypothesis set $H$ under i.i.d. evidence with log-likelihood rate $\ell_t(h)$. Bayes' rule $p_{t+dt}(h) \propto p_t(h) e^{\ell_t(h)\,dt}$ gives, in the limit,

$$\dot p_t(h) \;=\; p_t(h) \left( \ell_t(h) - \mathbb{E}_{p_t}[\ell_t] \right),$$

which **is the replicator equation with fitness = log-likelihood** (Harper 2009; Shalizi 2009). Equivalently: Bayes = multiplicative weights on log-evidence; the posterior is $\operatorname{softmax}(\log p_0 + \int \ell)$.

### 6.2 The market as a Bayesian learner

Compare with the log-space form of the market flow (§2): $s_{i\cdot,g}(t) = \operatorname{softmax}\!\big(\theta_0 + \int_0^t y_{i,g}\, a_{\cdot,g}\, d\tau\big)$.

**Proposition 6.1 (markets do Bayesian updating).** Under mirror ascent / replicator dynamics, producer $i$'s routing distribution for good $g$ evolves as the Bayesian posterior over the hypothesis set $\{ \text{"} j \text{ is the best use of my good"} \}_j$, with prior $s_{i\cdot,g}(0)$ and accumulated log-evidence $\int \eta\, y_{i,g}\, a_{j,g}\, dt$ — i.e. **revenue streams are log-likelihoods; the price premium $a_j - \bar a_i$ is the instantaneous log-likelihood ratio; the law of one price is the statement that at equilibrium no destination carries further evidence against another.**

This is a formal identification, not an analogy: the two ODEs coincide under fitness $\leftrightarrow$ log-likelihood. Its classical instance is **Kelly betting** (a horse-race gambler's Kelly-optimal wealth shares track the Bayesian posterior; wealth grows at the information rate), and its market-selection form is **Blume–Easley (2006)**: in repeated markets, wealth flows to agents whose beliefs are closest in KL divergence to the truth — the market as a whole implements Bayesian model averaging with wealth as probability. Cover's universal portfolio is the same mathematics.

### 6.3 What the three faces mean

One dynamic, three readings:

| domain | mass | fitness / evidence | equilibrium |
|---|---|---|---|
| evolution | population shares | reproductive fitness | fitness equalized (Fisher) |
| markets | supply shares / wealth | prices, revenue | law of one price, no arbitrage |
| inference | posterior probability | log-likelihood | likelihoods equalized / posterior support |

The fundamental theorem (2.2) is the same statement in all three: *variance of fitness = rate of adaptation; price dispersion = rate of welfare growth; expected log-likelihood-ratio (information gain) = rate of learning.* The philosophical upshot is that Hayek's "markets aggregate information" can be read literally in this model: **prices are the economy's log-likelihoods, the allocation is its posterior, and equilibration is inference.** Conversely, since the same dynamic trains neural networks (§1–§2), *learning, evolution, arbitrage, and inference are one process expressed in four state spaces* — in this library, that sentence is an executable theorem rather than a slogan.

---

## 7. Assumption Ledger (how each result can fail)

| result | needs | fails when |
|---|---|---|
| (0.1), Thm 1 | DAG or differentiable fixed point | non-differentiable $f$ (Leontief kinks), bifurcating cycles |
| Thm 2 | fixed technologies; simultaneous flow | discrete steps too large (use small $\eta$; discrete MWU has its own regret guarantees) |
| Cor 2.1 → global optimum | concavity of $W$ in $s$ | nonconvex production → local optima (a feature: same failure mode as deep learning) |
| Thm 3 | linearity of routing; static shares | dynamic (state-dependent) shares add gradient paths through the weights |
| Thm 4 | price-taking, truthful bids, myopia, no budgets | strategic bidding, market power, wealth constraints |
| Thm 5.4 | nonnegative activations | signed activations (need signed goods) |
| Prop 6.1 | fitness $\leftrightarrow$ log-likelihood identification | risk preferences distorting "beliefs" (non-Kelly behavior) |

---

## 8. Numerically Verified Identities

All in `tests/test_replicator_identities.py` (finite differences through the library's own forward pass; 3-layer 2-good Cobb-Douglas economy unless noted):

1. Advantage identity (1.1), max abs. error $\sim 10^{-9}$.
2. Fundamental theorem (2.2) under simultaneous multi-layer replicator flow, relative error $\sim 10^{-10}$; also on the canonical `simple_split`.
3. Chain adjoints = MLP backprop gradients (Thm 5.2), error $\sim 10^{-10}$.

---

## References

- P. Taylor, L. Jonker (1978), *Evolutionarily stable strategies and game dynamics* — the replicator equation.
- J. Hofbauer, K. Sigmund (1998), *Evolutionary Games and Population Dynamics* — replicator theory, stability, ESS.
- R.A. Fisher (1930), *The Genetical Theory of Natural Selection* — the fundamental theorem.
- K. Arrow, L. Hurwicz, H. Uzawa (1958), *Studies in Linear and Non-Linear Programming* — gradient methods as price adjustment (tâtonnement).
- S. Arora, E. Hazan, S. Kale (2012), *The multiplicative weights update method: a meta-algorithm* — MWU.
- F. Wu, L. Zhang (2007); B. Birnbaum, N. Devanur, L. Xiao (2011) — proportional response dynamics in Fisher markets = mirror descent on Eisenberg–Gale.
- P. Mertikopoulos, W. Sandholm (2016), *Learning in games via reinforcement and regularization* — replicator as FTRL/natural gradient.
- M. Harper (2009), *The replicator equation as an inference dynamic*; C. Shalizi (2009), *Dynamics of Bayesian updating as an evolutionary process* — replicator = Bayes.
- L. Blume, D. Easley (2006), *If you're so smart, why aren't you rich?* — market selection of beliefs.
- J. Kelly (1956), *A new interpretation of information rate*; T. Cover (1991), *Universal portfolios* — betting = Bayes = growth.
- R. Sutton, D. McAllester, S. Singh, Y. Mansour (2000) — the policy gradient theorem (cf. Thm 1).
- S. Kakade (2001), *A natural policy gradient*; A. Agarwal, S. Kakade, J. Lee, G. Mahajan (2021), *On the theory of policy gradient methods*; G. Li et al. (2021) — natural vs. vanilla softmax policy gradient (cf. §2.4).
- G. Debreu, H. Scarf (1963), *A limit theorem on the core of an economy*; R. Aumann (1964), *Markets with a continuum of traders* — perfect competition as a large-market limit (cf. Remark 4.3).
- Y. Tay et al. (2020), *Synthesizer* — attention with directly trained static weights (the NN-side twin of static routing logits).
