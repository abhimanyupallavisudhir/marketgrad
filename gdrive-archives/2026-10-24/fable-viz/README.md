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

The [`notebooks/`](notebooks/README.md) directory contains twelve visual
explorations of the market ↔ ML-optimization analogy — from price convergence
and attention-like allocation through cyclic equilibria, shocks, welfare
landscapes, and bifurcation/hysteresis — built on the plotting primitives in
`marketgrad.viz`.

JAX and PyTorch are optional. Install `marketgrad[jax]` to use
`backend="jax"` with `UserProduction`, `UserUtility`, dense linear solves, DAG
solvers, and cyclic fixed-point/adjoint solvers. Install `marketgrad[torch]`
to use `backend="torch"` with the same user-defined production and utility
interfaces. Without either extra, the default NumPy backend and
finite-difference autodiff remain unchanged.
