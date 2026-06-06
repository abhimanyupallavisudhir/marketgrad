import marketgrad as mg


def build_graph():
    graph = mg.EconomyGraph(goods=mg.Goods(["grain"]))
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
    graph.add_node("alice", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 1.0}))
    graph.add_node("bob", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 2.0}))
    graph.add_edge("farm", "alice")
    graph.add_edge("farm", "bob")
    return graph


if __name__ == "__main__":
    optimizer = mg.SharesOptimizer(build_graph(), learning_rate=0.05)
    history = optimizer.optimize(max_steps=500)
    print(history.diagnostics["final_shares"])
    print(history.welfare[-1])
