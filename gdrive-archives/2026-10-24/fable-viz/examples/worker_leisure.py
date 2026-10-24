import marketgrad as mg


def build_graph():
    graph = mg.EconomyGraph(["labor", "food", "leisure"])
    graph.add_node("worker", production=mg.Identity(), utility=mg.OutputDisutility({"labor": 0.2}))
    graph.add_node("farm", production=mg.LinearProduction([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    graph.add_node("household", production=mg.Sink(), utility=mg.LogUtility(input_weights={"food": 1.0, "leisure": 0.5}))
    graph.add_edge("worker", "farm", allowed_goods=["labor"])
    graph.add_edge("farm", "household", allowed_goods=["food"])
    return graph
