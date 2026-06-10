import marketgrad as mg
import marketgrad.viz as viz

from _visualization import artifact_dir, print_artifacts, save_figure
from simple_split import build_graph


if __name__ == "__main__":
    out_dir = artifact_dir("planner_vs_market")
    graph = build_graph()
    planner = mg.SharesOptimizer(graph, max_steps=100).optimize()
    agents = {
        "farm_owner": mg.Agent(wealth=0.0, owned_nodes=["farm"]),
        "alice": mg.Agent(wealth=10.0, owned_nodes=["alice"]),
        "bob": mg.Agent(wealth=10.0, owned_nodes=["bob"]),
    }
    market = mg.DecentralizedMarketSimulator(graph, agents=agents, max_ticks=100).run()
    print(mg.planner_gap(planner, market))

    paths = [
        save_figure(viz.plot_planner_market_comparison(planner, market), out_dir / "planner_market_comparison.png"),
        save_figure(viz.compare_welfare([planner, market], labels=["planner", "market"]).figure, out_dir / "welfare_comparison.png"),
        save_figure(viz.compare_wealth_vs_utility(market).figure, out_dir / "wealth_vs_utility.png"),
    ]
    print_artifacts(paths)
