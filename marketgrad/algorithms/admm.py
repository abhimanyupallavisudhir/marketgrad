from __future__ import annotations

from .primal_dual import PrimalDualOptimizer


class ADMMOptimizer(PrimalDualOptimizer):
    def __init__(
        self,
        graph,
        *,
        rho: float = 1.0,
        local_solver: str = "lbfgs",
        consensus_variables=None,
        max_steps: int = 1000,
    ):
        super().__init__(graph, method="admm", rho=rho, max_steps=max_steps)
        self.local_solver = local_solver
        self.consensus_variables = consensus_variables or ["edge_flows", "node_inputs", "node_outputs"]
