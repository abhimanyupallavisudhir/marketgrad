from __future__ import annotations

from .primal_dual import PrimalDualOptimizer


class AugmentedLagrangianOptimizer(PrimalDualOptimizer):
    def __init__(
        self,
        graph,
        *,
        rho: float = 1.0,
        primal_optimizer: str = "adam",
        dual_lr: float = 1e-2,
        max_outer_steps: int = 100,
        max_inner_steps: int = 100,
        primal_lr: float = 1e-3,
    ):
        super().__init__(
            graph,
            method="augmented_lagrangian",
            rho=rho,
            primal_lr=primal_lr,
            dual_lr=dual_lr,
            max_steps=max_outer_steps,
        )
        self.primal_optimizer = primal_optimizer
        self.max_inner_steps = max_inner_steps
