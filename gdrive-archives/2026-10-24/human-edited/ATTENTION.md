# ATTENTION: What a Transformer's Router Actually Does

Companion to `THEORY.md` §3. Self-contained — no prior comfort with transformers assumed. The running translation is the one proved there (attention and market routing are adjoint), so every concept is introduced twice: once in network language, once in market language.

---

## 0. One sentence

**Attention is a layer whose connection weights are not parameters but are computed from the data at run time — the network draws its own wiring diagram for each input — with the wiring chosen by content matching, and kept differentiable by replacing "retrieve the best match" with "average, weighted by match quality."**

Everything else — queries, keys, values, softmax, $\sqrt{d}$, heads — is bookkeeping in service of that sentence.

---

## 1. The problem: wiring that depends on content

An ordinary layer $h' = \sigma(Wh)$ has its communication pattern frozen into $W$: entry $W_{uv}$ says how strongly slot $v$ influences slot $u$, the same for every input, forever after training. Call this *position-addressed* communication. It is the right tool when "who should listen to whom" is a fixed fact about the architecture.

For a *set* of tokens it is the wrong tool twice over. In "the cat that the dog chased was black," the token *was* needs to consult *cat* — not because *cat* sits at position 2, but because of what *cat* is; in the next sentence the subject will sit somewhere else. So (i) the useful wiring differs per example, and (ii) a set has no canonical slots for position-addressed weights to even refer to.

The fix is radical: **promote the weights from parameters to activations.** Parameters are slow memory, written by gradient descent over a lifetime of training; activations are fast memory, computed fresh each forward pass. Attention is a layer that *computes* a stochastic weight matrix from the current tokens and immediately uses it to move information:

$$\underbrace{W_{\text{fast}} = \operatorname{softmax}(\text{match scores})}_{\text{decide the wiring}}, \qquad \underbrace{o = W_{\text{fast}} \cdot (\text{messages})}_{\text{use it}}.$$

This divide already exists inside `marketgrad`: the planner's routing shares are *slow* weights (trained logits, fixed at "inference"), while the simulator's `SoftmaxClearing` recomputes shares from current bids at every tick — *fast* weights. Static vs. dynamic attention is exactly planner vs. clearing (THEORY.md, Remark 3.2).

---

## 2. Soft lookup: the differentiable dictionary

Start from an actual dictionary lookup, `d[query] → value`. A hard lookup scores each stored key against the query, takes the argmax, and returns that entry's value. Two problems: argmax is not differentiable, and a wrong-but-close key returns nothing at all.

Soften it: score every key, turn scores into weights with softmax, return the weighted average of *all* values:

$$\alpha_j = \operatorname{softmax}_j\!\big(\langle q, k_j \rangle\big), \qquad o = \sum_j \alpha_j\, v_j.$$

A three-key micro-example: scores $(2.0,\ 0.5,\ -1.0)$ give weights $(0.79,\ 0.18,\ 0.04)$ — mostly the best match, with a whisper of the runner-up, and a gradient flowing into *every* score. Attention is **content-addressable memory with a soft address**.

There is a deeper way to say this. The formula

$$o(q) = \frac{\sum_j e^{\langle q, k_j \rangle}\, v_j}{\sum_j e^{\langle q, k_j \rangle}}$$

is *Nadaraya–Watson kernel regression* (1964): the textbook nonparametric estimator of a conditional expectation $\mathbb{E}[v \mid q]$, with kernel $K(q,k) = e^{\langle q,k \rangle}$. Attention answers the question *"what, on average, is said by things that resonate with what I'm looking for?"* A transformer layer is every token simultaneously running kernel regression against all the others — with the kernel itself learned.

---

## 3. Query, key, value: three roles, one token

Each token's vector $h$ is linearly projected three ways:

$$q = W_Q h \ \ (\text{what I seek}), \qquad k = W_K h \ \ (\text{what I advertise}), \qquad v = W_V h \ \ (\text{what I deliver}).$$

Why not use $h$ itself for all three? Because the roles have different *types*, and conflating them forces bad compromises:

- The features by which *cat* should be **findable** (subject-noun-ish, animate) are not the features *cat* should **deliver** once found (its actual semantics). Key ≠ value: the label on the filing cabinet is not the file.
- Relevance is **directed**: "*was* should consult *cat*" does not imply "*cat* should consult *was*." The score $\langle q_i, k_j \rangle = h_i^\top W_Q^\top W_K\, h_j$ is a learned *asymmetric* bilinear form — a relevance metric, usually low-rank ($d_k \ll d$): compatibility is judged in a cheap subspace while the cargo travels in a richer one.

The market reading makes the three roles vivid: the **query is a bid sheet** (a buyer's declaration of what inputs it needs), the **key is a listing** (a supplier's advertisement of what it offers), and the **value is the shipment** (what actually arrives, which is neither the ad nor the want). $QK^\top$ is the compatibility matrix of a marketplace; each softmax row is one buyer spreading its unit demand across the suppliers whose listings match its bid sheet. An attention layer is one clearing round of a procurement market for information.

---

## 4. What is scarce: the two conservation laws

Here is the question that unlocks the marketgrad connection: *in a transformer, what is conserved?*

Not the values. The same $v_j$ is delivered **at full strength to every token that wants it** — information is non-rival; reading a message does not use it up. So the merchandise is free to copy, and the softmax cannot be conserving *it*.

What the softmax conserves is on the receiver's side: each query's weights sum to one. **Every token has exactly one unit of attention to spend per layer.** That is the scarce resource — the layer is named after the only thing in it that is rationed. An attention layer is a *demand-side* market: buyers with unit budgets, shopping among freely replicable suppliers.

Market routing is the mirror image: a *supply-side* market. Each seller has one unit of (rival, conserved) goods to split over buyers; the simplex sits on the *outgoing* edges instead of the incoming ones. Transpose one and you get the other — that is THEORY.md Theorem 3.

And the transformer's rival, conserved flow does exist — it runs **backward**. In backprop through $o_i = \sum_j \alpha_{ij} v_j$, receiver $i$'s incoming gradient $\bar o_i$ is *partitioned* over the sources it attended, in proportion $\alpha_{ij}$, with $\sum_j \alpha_{ij} = 1$; summing over receivers, total gradient mass is exactly conserved. Credit is rationed the way goods are. So:

- transformer forward = market for **information** (non-rival, copied); transformer backward = market for **credit** (rival, conserved);
- marketgrad forward = market for **goods** (rival, conserved); marketgrad backward = market for **prices** (non-rival — every supplier reads the same posted price).

Training a transformer clears a credit economy backward through every layer; running an economy trains a transformer transposed. Each is the other read through the adjoint.

---

## 5. Softmax, temperature, $\sqrt{d}$: keeping the auction competitive

**Why softmax specifically?** It is the unique way to turn scores into weights that (i) yields a genuine probability distribution — needed for the "weighted average / conditional expectation" reading; (ii) is shift-invariant — only score *differences* matter, and there is no absolute zero of relevance; and (iii) carries a temperature dial $\beta$ interpolating between the two things a lookup could mean:

$$\beta \to 0: \ \text{uniform averaging (attention off)}, \qquad \beta \to \infty: \ \text{hard argmax retrieval (winner-take-all)}.$$

Gibbs' characterization makes (iii) principled: $\operatorname{softmax}(\beta x)$ is the maximum-entropy distribution with the prescribed expected score — the *least committal* soft choice consistent with favoring high scores. And $\tfrac{1}{\beta} \log \sum_j e^{\beta x_j} \to \max_j x_j$: softmax is the gradient of the smooth max.

**Why divide by $\sqrt{d_k}$?** Dot products of $d_k$-dimensional vectors with $O(1)$ coordinates have magnitude $\sim \sqrt{d_k}$. Feed raw scores into softmax at, say, $d_k = 64$ (std $\approx 8$) and the distribution is already nearly one-hot *at initialization*: the auction opens as a monopoly, gradients through the softmax die, and no price discovery ever happens. Dividing by $\sqrt{d_k}$ sets the opening temperature to $O(1)$ — a competitive auction with live gradients. The same dial exists in marketgrad twice: `SoftmaxClearing(beta=...)`, and the planner's entropy regularization $\tau$, where $\tau \to 0$ gives sharp law-of-one-price allocations and $\tau > 0$ gives smooth gravity-model trade. Choosing $\sqrt{d_k}$ is choosing where on the uniform-to-argmax dial training begins.

---

## 6. Multi-head attention = multiple goods

One attention pattern per layer means one scalar currency of relevance. But tokens relate in several ways *at once* — syntactic role, coreference, topic, position — and a single softmax must smear them together. Multi-head attention runs $H$ independent attention markets in parallel low-dimensional subspaces (each with its own $W_Q, W_K, W_V$) and concatenates the $H$ retrieved bundles.

In marketgrad language, **heads are goods**. Vector goods give each good its own routing simplex per seller; multi-head gives each relevance-type its own attention simplex per buyer. This makes the correspondence of THEORY.md §3 dimensionally exact — $H$ heads $\leftrightarrow$ $H$ goods, head by head, good by good — and it explains the design the same way economics would: you cannot clear steel and labor through one price, and you cannot route syntax and topic through one attention pattern.

---

## 7. The stack: trade, then production

*Self*-attention just means the set attends to itself: every token is buyer and seller in the same round. A transformer block then alternates two moves:

$$\text{attention: tokens exchange information} \ \longrightarrow\ \text{MLP: each token processes what it received, alone}.$$

A marketgrad economy alternates the same two moves: routing (goods are exchanged) → production functions (each node transforms its inputs, alone). **The MLP block is the production function.** Depth is re-trading: aggregate, transform, trade again. A transformer is a deep economy for information run on the demand side; a marketgrad economy is a deep transformer for goods run on the supply side. (Cross-attention — a decoder querying an encoder — is import trade between two economies; positional encodings just stamp "where" into content, so that even location must compete for attention as information.)

---

## 8. The dictionary

| transformer | marketgrad |
|---|---|
| token | node |
| value vector $v_j$ | output bundle $y_i$ |
| attention row $\alpha_{i\cdot}$ (simplex over *sources*) | routing shares $s_{i\cdot}$ (simplex over *destinations*) |
| output $o = Av$ | market backward pass $\bar a = S a$ (price averaging) |
| gradient-to-values $\bar v = A^\top \bar o$ | market forward pass $x = S^\top y$ (goods partition) |
| scarce: one unit of attention per query | scarce: one unit of supply per seller-good |
| non-rival: values (copied to all readers) | non-rival: prices (read by all suppliers) |
| conserved (backward): credit | conserved (forward): goods |
| heads | goods |
| MLP block | production function $f_i$ |
| $\operatorname{softmax}(qk^\top/\sqrt{d})$ — *dynamic* weights | `SoftmaxClearing` on bids — *dynamic* shares |
| Synthesizer-style trained static attention | planner's trained routing logits $\theta$ |

---

## 9. The punchline

Strip attention to its skeleton and it is: a row-stochastic matrix, applied to a stack of vectors. Strip market routing to its skeleton and it is: the *transpose* of a row-stochastic matrix, applied to a stack of vectors. Reverse-mode differentiation of a linear map is its adjoint — so each layer's forward pass is the other's backward pass, and the pair (copying constants, conserving mass) is one condition $P\mathbf{1} = \mathbf{1}$ read in the two dual pairings. Formal statement and proof: THEORY.md, Theorem 3.

> **Attention distributes a budget of belief over freely copyable messages. A market distributes a budget of stuff over freely copyable price signals. They are the same operator, read from opposite sides of the duality between measures and functions.**
