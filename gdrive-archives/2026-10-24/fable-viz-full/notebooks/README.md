# Visual explorations: markets as optimization

Thirteen notebooks that walk the markets ↔ machine-learning-optimization analogy
in increasing complexity, using the planner / shares-optimization side of
`marketgrad` (the decentralized market simulator is deliberately out of scope
here). Each notebook is a jupytext pair: edit the `.py` (percent format), the
`.ipynb` carries executed outputs.

Regenerate any notebook from the repo root with:

```bash
uv run --group notebook --extra torch jupytext --to notebook --execute notebooks/<name>.py
```

Do **not** set `MPLBACKEND=Agg` — it overrides the inline backend and figures
silently vanish from the outputs.

`merged.ipynb` / `merged.py` concatenate all thirteen notebooks (with their
executed outputs) into a single document; the numbered pairs remain the
editable sources.

The central dictionary, made precise as you go:

```text
forward pass  = production          backward pass = price propagation
activations   = goods bundles       adjoints      = shadow prices
loss          = negative welfare    gradient step = reallocation
fixed point   = cyclic equilibrium  implicit diff = mutually consistent prices
```

## Section 1 — Prices converge, allocations are learned

| # | Notebook | What you see |
|---|----------|--------------|
| 01 | `01_law_of_one_price` | The simplest market: one farm, two consumers. Marginal utilities collapse onto a single price (the analytic 0.3), shares hit the closed-form optimum from any initialization — the equilibrium condition *is* the first-order condition. |
| 02 | `02_allocation_on_the_simplex` | Allocation-learning made literal: welfare contours on the 2-simplex with optimizer trajectories flowing to the optimum from random starts; an 8-consumer share heatmap sharpening like an attention map while share entropy decays. |
| 03 | `03_optimizer_geometry_race` | Mirror ascent vs projected gradient vs softmax-logit SGD on the same market: convergence race, the SPEC §5.3 vanishing-gradient stall of softmax logits near simplex corners, and an honest coda on corner-start chaos with log utilities. |
| 04 | `04_supply_chain_backprop` | Prices backpropagate through a production chain (5 → 10 → 30 by the chain rule = value-added pricing); linear utilities give winner-take-all routing, log utilities an interior split with prices re-equalizing. |

## Section 2 — Cycles, initial conditions, phase diagrams

The workhorse is a bistable steel⇄coal loop with Hill (threshold) production
`hill(z) = 16 z⁴/(6⁴ + z⁴)`: a dead economy at 0, a tipping point at 4.885
(spectral radius 2.78), an ignited economy at 15.663 (radius 0.084), and an
ignition fold at stimulus S ≈ 3.50.

| # | Notebook | What you see |
|---|----------|--------------|
| 05 | `05_cyclic_phase_portrait` | Streamplot phase portrait of the two-node economy with real-graph trajectories, the three fixed points, and the basin-of-attraction *phase diagram over initial conditions* — a poverty trap. Two economies 13% apart, opposite fates. |
| 06 | `06_cobweb_and_stability` | Cobweb (staircase) diagrams of the reduced 1-D map — die / ignite / stay; damping changes speed, not destiny; a hog-cycle economy whose period-2 oscillations give a genuine stability heatmap with the ρ = 1 boundary at α = 2/(1+a), spot-checked against library solves. |
| 07 | `07_bifurcation_and_hysteresis` | The fold bifurcation diagram (stable/unstable branches) and a real-economy hysteresis sweep: stimulus up → ignition jump at S ≈ 3.5; stimulus back down → the economy stays ignited at S = 0. A temporary big push buys a permanent welfare gain. |
| 08 | `08_welfare_landscape_and_the_cliff` | Route steel out of the loop to a consumer (share θ) and welfare rises — until the loop dies at θ* ≈ 0.52. The optimum sits on the cliff lip (θ ≈ 0.497). Careful mirror ascent self-arrests (the mine's diverging shadow price *is* the guardrail); a large learning rate steps off the cliff and can never climb back — optimizer path dependence, distinct from dynamics path dependence. |

## Section 3 — The exact neural-network analogy

| # | Notebook | What you see |
|---|----------|--------------|
| 09 | `09_neural_network_exact_analogy` | The same computation built twice — as an economy with torch-backed production and as a raw PyTorch net: adjoints equal activation gradients **bit-exactly** (max abs diff 0.0, asserted), shown as paired heatmaps; routing-share gradients equal a gating scalar's autograd gradient to 12 decimals. |
| 10 | `10_deq_implicit_backprop` | The cyclic economy as a deep equilibrium model: forward solvers race to the fixed point; truncated price propagation converges to the exact implicit adjoint geometrically at rate ρ(J_F) (overlaid prediction, loose vs near-critical loop); implicit gradient matches finite differences to 8 decimals. |

## Section 4 — Shocks

| # | Notebook | What you see |
|---|----------|--------------|
| 11 | `11_shocks_and_reallocation` | Halve the wheat harvest mid-run: the price spikes 0.5 → 1.0, decays to the new scarcity level 0.56, the marginal buyer is squeezed out, and re-learning speed scales with the learning rate ("market flexibility"). Plus an embargo that permanently reroutes flows through a lossy backup route. |
| 12 | `12_tipping_point_shocks` | Ties sections 2 and 4 together: destroy 50% of stocks and the ignited economy recovers; destroy 75% and it crosses the separatrix and collapses *permanently* — both trajectories drawn on the basin map. The collapse threshold lands exactly at the closed-form d* = 1 − 4.885/15.663 ≈ 0.69. A temporary big-push stimulus re-ignites it. |
| 13 | `13_constraint_shock_primal_dual` | The augmented-Lagrangian world: multipliers converge to the planner's shadow prices, and when the endowment halves the scarcity price is re-discovered at exactly 2× — Lagrange multipliers behaving as live prices, with temporary infeasibility as disequilibrium trade. |

Supporting primitives live in `marketgrad/viz/experiments.py`
(`plot_phase_portrait`, `plot_basin_of_attraction`, `plot_cobweb`,
`plot_bifurcation_diagram`, `plot_spectral_radius_heatmap`,
`plot_welfare_landscape`, `plot_shock_response`, `plot_share_heatmap`,
`plot_simplex_trajectories`, `compare_to_neural_backprop`,
`fixed_point_iterate`), exported from `marketgrad.viz` and covered by
`tests/test_visualizations.py`.
