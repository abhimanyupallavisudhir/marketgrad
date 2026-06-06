# marketgrad

`marketgrad` is a NumPy-first library for market-like optimization on production
graphs. It provides graph primitives, differentiable production and utility
functions, shares-based welfare optimization, cyclic fixed-point and adjoint
solvers, simple decentralized market dynamics, primal-dual optimization
scaffolding, diagnostics, visualizations, examples, and tests.

The implementation follows `SPEC.md` and starts with the minimal viable product:
planner optimization for DAGs, cyclic equilibrium solves, finite-difference
checks, market-simulation invariants, and basic plotting helpers.

Run the test suite with:

```bash
python -m pytest
```
