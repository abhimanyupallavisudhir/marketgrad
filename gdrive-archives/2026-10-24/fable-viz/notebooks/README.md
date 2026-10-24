# Visual explorations: markets as machine-learning optimization

A progression of twelve notebooks built on `marketgrad`, designed to *see* the
analogy between market equilibration and ML optimization: prices converging,
allocation learned as soft attention, price propagation as backprop, cyclic
economies with multiple equilibria, shocks, welfare landscapes, and
bifurcation/hysteresis.

Prefer one big scroll? [`visual_explorations.ipynb`](visual_explorations.ipynb)
is the compendium edition — all twelve sections concatenated in reading order
(each section repeats its own imports/helpers, so it can also be run
piecewise).

Each notebook is stored as a jupytext-paired `.py` (percent format) next to its
executed `.ipynb`. Regenerate any notebook with:

```bash
uv run --group notebook jupytext --to notebook --execute <name>.py
```

| # | Notebook | What it shows |
|---|----------|---------------|
| 01 | [split market](01_split_market_prices_equalize.ipynb) | prices equalize ⇔ allocation optimal |
| 02 | [many consumers](02_many_consumers_attention_allocation.ipynb) | mirror ascent = softmax attention over destinations |
| 03 | [production chain](03_production_chain_backprop_prices.ipynb) | shadow prices are the chain rule (backprop) |
| 04 | [branching network](04_branching_network_competing_uses.ipynb) | competing uses equalize marginal value |
| 05 | [update geometries](05_update_geometry_comparison.ipynb) | mirror vs projected vs softmax on the simplex |
| 06 | [linear cycle](06_linear_cycle_stability.ipynb) | spectral radius decides if feedback is stable |
| 07 | [nonlinear cycle](07_nonlinear_cycle_basins.ipynb) | multiple equilibria, basins, phase diagram |
| 08 | [cyclic planner](08_cyclic_planner_implicit_backprop.ipynb) | inner equilibrium + implicit adjoints, outer learning |
| 09 | [shocks](09_shocks_and_impulse_response.ipynb) | impulse response: revaluation vs adaptation |
| 10 | [neural-net analogy](10_neural_network_exact_analogy.ipynb) | prices == gradients, exactly, number by number |
| 11 | [welfare landscape](11_welfare_landscape_and_optimizer_paths.ipynb) | optimizer paths; nonconvexity makes init matter |
| 12 | [bifurcation & hysteresis](12_bifurcation_and_hysteresis.ipynb) | folds, sticky recoveries, the basin-escape rescue |

The reusable primitives these notebooks exercise live in `marketgrad.viz`:
`animate_flows`, `animate_prices`, `plot_phase_portrait`,
`plot_basin_of_attraction`, `plot_phase_diagram`, `plot_bifurcation_diagram`,
`plot_welfare_landscape`, `plot_shock_response`, `compare_to_neural_backprop`,
plus the fixed-point helpers `fixed_point_iterate` and `map_trajectory`.

Recommended reading order is numeric. The story arc: DAG economies are convex
and forgiving (01–05); cycles introduce equilibrium computation (06–08);
shocks and landscapes connect the two worlds (09–11); and the finale (12)
shows why nonconvex economies — like nonconvex losses — punish half-measures.
