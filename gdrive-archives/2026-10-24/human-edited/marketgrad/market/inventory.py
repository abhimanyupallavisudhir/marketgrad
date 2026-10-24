from __future__ import annotations

import numpy as np


def zero_inventories(agents, goods):
    return {agent_id: goods.zeros() for agent_id in agents}


def inventory_norm(inventories) -> float:
    if not inventories:
        return 0.0
    return float(np.linalg.norm(np.concatenate([value.reshape(-1) for value in inventories.values()])))
