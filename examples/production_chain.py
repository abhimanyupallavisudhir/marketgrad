import numpy as np

import marketgrad as mg


def build_graph():
    graph = mg.EconomyGraph(["ore"])
    graph.add_node("mine", production=mg.FixedResource([2.0]))
    graph.add_node("factory", production=mg.LinearProduction(np.array([[3.0]])))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[5.0]))
    graph.add_edge("mine", "factory")
    graph.add_edge("factory", "consumer")
    return graph


if __name__ == "__main__":
    graph = build_graph()
    optimizer = mg.SharesOptimizer(graph, max_steps=1)
    history = optimizer.optimize()
    print(history.states[-1].input_values)
