import marketgrad as mg
import marketgrad.viz as viz

from _visualization import artifact_dir, print_artifacts, save_figure


def build_graph():
    graph = mg.EconomyGraph(goods=mg.Goods(["grain"]))
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
    graph.add_node("alice", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 1.0}))
    graph.add_node("bob", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 2.0}))
    graph.add_edge("farm", "alice")
    graph.add_edge("farm", "bob")
    return graph


if __name__ == "__main__":
    out_dir = artifact_dir("simple_split")
    optimizer = mg.SharesOptimizer(build_graph(), learning_rate=0.05)
    history = optimizer.optimize(max_steps=500)
    print(history.diagnostics["final_shares"])
    print(history.welfare[-1])

    graph = optimizer.graph
    paths = [
        save_figure(viz.plot_planner_dashboard(graph, history, good="grain"), out_dir / "planner_dashboard.png"),
        save_figure(viz.plot_graph(graph).figure, out_dir / "network.png"),
        save_figure(viz.plot_shares_over_time(history, "farm", good=0).figure, out_dir / "routing_shares.png"),
    ]
    print_artifacts(paths)
