import numpy as np

import marketgrad as mg
import marketgrad.viz as viz

from _visualization import artifact_dir, print_artifacts, save_figure


def build_graph():
    graph = mg.EconomyGraph(["a", "b"])
    graph.add_node("loop", production=mg.LinearProduction(np.array([[0.2, 0.1], [0.0, 0.3]])), resource=[1.0, 2.0])
    graph.add_edge("loop", "loop")
    return graph


if __name__ == "__main__":
    out_dir = artifact_dir("cyclic_economy")
    graph = build_graph()
    optimizer = mg.SharesOptimizer(graph, cyclic_mode="equilibrium", max_steps=20)
    history = optimizer.optimize()
    print(history.states[-1].x)

    paths = [
        save_figure(viz.plot_planner_dashboard(graph, history, good="a"), out_dir / "equilibrium_dashboard_a.png"),
        save_figure(viz.plot_goods_flow(graph, history.states[-1], good="b").figure, out_dir / "cycle_flow_b.png"),
        save_figure(viz.plot_constraint_residuals(history).figure, out_dir / "fixed_point_residual.png"),
    ]
    print_artifacts(paths)
