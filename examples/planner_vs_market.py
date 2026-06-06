import marketgrad as mg

from simple_split import build_graph


if __name__ == "__main__":
    graph = build_graph()
    planner = mg.SharesOptimizer(graph, max_steps=100).optimize()
    agents = {
        "farm_owner": mg.Agent(wealth=0.0, owned_nodes=["farm"]),
        "alice": mg.Agent(wealth=10.0, owned_nodes=["alice"]),
        "bob": mg.Agent(wealth=10.0, owned_nodes=["bob"]),
    }
    market = mg.DecentralizedMarketSimulator(graph, agents=agents, max_ticks=100).run()
    print(mg.planner_gap(planner, market))
