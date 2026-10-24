import marketgrad as mg
import marketgrad.viz as viz

from _visualization import artifact_dir, print_artifacts, save_figure
from simple_split import build_graph


if __name__ == "__main__":
    out_dir = artifact_dir("decentralized_market")
    graph = build_graph()
    agents = {
        "farm_owner": mg.Agent(wealth=0.0, owned_nodes=["farm"]),
        "alice": mg.Agent(wealth=10.0, owned_nodes=["alice"]),
        "bob": mg.Agent(wealth=10.0, owned_nodes=["bob"]),
    }
    sim = mg.DecentralizedMarketSimulator(graph, agents=agents, max_ticks=20)
    history = sim.run()
    print(history.wealths[-1])

    paths = [
        save_figure(viz.plot_market_dashboard(graph, history, good="grain"), out_dir / "market_dashboard.png"),
        save_figure(viz.plot_bids(history).figure, out_dir / "aggregate_bids.png"),
        save_figure(viz.plot_inventory_levels(history).figure, out_dir / "inventories.png"),
        save_figure(viz.plot_wealth_distribution(history).figure, out_dir / "wealth_distribution.png"),
    ]
    print_artifacts(paths)
