import marketgrad as mg

from simple_split import build_graph


if __name__ == "__main__":
    graph = build_graph()
    agents = {
        "farm_owner": mg.Agent(wealth=0.0, owned_nodes=["farm"]),
        "alice": mg.Agent(wealth=10.0, owned_nodes=["alice"]),
        "bob": mg.Agent(wealth=10.0, owned_nodes=["bob"]),
    }
    sim = mg.DecentralizedMarketSimulator(graph, agents=agents, max_ticks=20)
    history = sim.run()
    print(history.wealths[-1])
