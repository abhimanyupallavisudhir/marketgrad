from __future__ import annotations

from marketgrad.algorithms.shares import equilibrium_gap


def active_edges(state, *, threshold: float = 1e-6):
    if state.shares is None:
        return []
    return [edge for edge, share in state.shares.items() if (share > threshold).any()]
