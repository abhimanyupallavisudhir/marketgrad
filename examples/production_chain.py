import numpy as np

import marketgrad as mg
import marketgrad.viz as viz

from _visualization import artifact_dir, print_artifacts, save_figure


def build_graph():
    graph = mg.EconomyGraph(["ore"])
    graph.add_node("mine", production=mg.FixedResource([2.0]))
    graph.add_node("factory", production=mg.LinearProduction(np.array([[3.0]])))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[5.0]))
    graph.add_edge("mine", "factory")
    graph.add_edge("factory", "consumer")
    return graph


if __name__ == "__main__":
    out_dir = artifact_dir("production_chain")
    graph = build_graph()
    optimizer = mg.SharesOptimizer(graph, max_steps=10)
    history = optimizer.optimize()
    print(history.states[-1].input_values)

    paths = [
        save_figure(viz.plot_planner_dashboard(graph, history, good="ore"), out_dir / "planner_dashboard.png"),
        save_figure(viz.plot_goods_flow(graph, history.states[-1], good="ore").figure, out_dir / "ore_flow.png"),
        save_figure(viz.plot_adjoint_over_time(history, "mine", good=0).figure, out_dir / "mine_adjoint.png"),
    ]
    print_artifacts(paths)
