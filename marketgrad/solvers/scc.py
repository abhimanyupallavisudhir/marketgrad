from __future__ import annotations

from dataclasses import dataclass

from .adjoint import AdjointSolver
from .dag import DagForwardBackwardSolver
from .fixed_point import ForwardFixedPointSolver


@dataclass
class ImplicitSCCSolver:
    forward_solver: ForwardFixedPointSolver | None = None
    adjoint_solver: AdjointSolver | None = None
    backend: object | None = None

    def __post_init__(self) -> None:
        self.forward_solver = self.forward_solver or ForwardFixedPointSolver(backend=self.backend)
        self.adjoint_solver = self.adjoint_solver or AdjointSolver(backend=self.backend)

    def solve(self, graph, shares, initial_state=None):
        state = self.forward_solver.solve(graph, shares, initial_state=initial_state)
        return self.adjoint_solver.solve(graph, state, shares)


@dataclass
class HybridGraphSolver:
    dag_solver: DagForwardBackwardSolver | None = None
    cyclic_solver: ImplicitSCCSolver | None = None
    backend: object | None = None

    def __post_init__(self) -> None:
        self.dag_solver = self.dag_solver or DagForwardBackwardSolver(backend=self.backend)
        self.cyclic_solver = self.cyclic_solver or ImplicitSCCSolver(backend=self.backend)

    def solve(self, graph, shares, initial_state=None):
        if graph.is_acyclic():
            return self.dag_solver.solve(graph, shares)
        return self.cyclic_solver.solve(graph, shares, initial_state=initial_state)
