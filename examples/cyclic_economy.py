import numpy as np

import marketgrad as mg


def build_graph():
    graph = mg.EconomyGraph(["a", "b"])
    graph.add_node("loop", production=mg.LinearProduction(np.array([[0.2, 0.1], [0.0, 0.3]])), resource=[1.0, 2.0])
    graph.add_edge("loop", "loop")
    return graph


if __name__ == "__main__":
    graph = build_graph()
    optimizer = mg.SharesOptimizer(graph, cyclic_mode="equilibrium", max_steps=1)
    history = optimizer.optimize()
    print(history.states[-1].x)
