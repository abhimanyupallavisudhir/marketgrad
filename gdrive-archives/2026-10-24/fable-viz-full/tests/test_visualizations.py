from __future__ import annotations

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt

import marketgrad as mg
import marketgrad.viz as viz


def _build_split_graph():
    graph = mg.EconomyGraph(mg.Goods(["grain"]))
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
    graph.add_node("alice", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 1.0}))
    graph.add_node("bob", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 2.0}))
    graph.add_edge("farm", "alice")
    graph.add_edge("farm", "bob")
    return graph


def _build_chain_graph():
    graph = mg.EconomyGraph(["ore"])
    graph.add_node("mine", production=mg.FixedResource([2.0]))
    graph.add_node("factory", production=mg.LinearProduction(np.array([[3.0]])))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[5.0]))
    graph.add_edge("mine", "factory")
    graph.add_edge("factory", "consumer")
    return graph


def _draw(obj):
    fig = obj.figure if hasattr(obj, "figure") else obj
    fig.canvas.draw()
    return fig


def test_graph_visualizations_draw_with_agg_backend():
    graph = _build_split_graph()
    history = mg.SharesOptimizer(graph, learning_rate=0.05).optimize(max_steps=3)
    state = history.states[-1]

    for plot in (
        lambda: viz.plot_graph(graph),
        lambda: viz.plot_goods_flow(graph, state, good="grain"),
        lambda: viz.plot_price_graph(graph, state, good="grain"),
        lambda: viz.plot_adjoint_graph(graph, state, good="grain"),
        lambda: viz.plot_utility_graph(graph, state),
    ):
        fig = _draw(plot())
        assert fig.axes
        plt.close(fig)


def test_planner_history_visualizations_draw_with_agg_backend():
    graph = _build_chain_graph()
    history = mg.SharesOptimizer(graph, learning_rate=0.05).optimize(max_steps=4)

    axes = [
        viz.plot_welfare(history),
        viz.plot_gradient_norms(history),
        viz.plot_constraint_residuals(history),
        viz.plot_flow_over_time(history, ("mine", "factory"), good=0),
        viz.plot_node_input_output(history, "factory", good=0),
        viz.plot_adjoint_over_time(history, "mine", good=0),
        viz.plot_share_entropy(history),
        viz.plot_shares_over_time(history, "mine", good=0),
        viz.plot_marginal_values(history, good=0),
        viz.plot_active_edges(history),
        viz.plot_equilibrium_gap(history),
    ]
    for ax in axes:
        fig = _draw(ax)
        assert fig.axes
        plt.close(fig)

    dashboard = viz.plot_planner_dashboard(graph, history, good="ore")
    assert _draw(dashboard).axes
    plt.close(dashboard)


def test_market_history_visualizations_draw_with_agg_backend():
    graph = _build_split_graph()
    agents = {
        "farm_owner": mg.Agent(wealth=0.0, owned_nodes=["farm"]),
        "alice": mg.Agent(wealth=10.0, owned_nodes=["alice"]),
        "bob": mg.Agent(wealth=10.0, owned_nodes=["bob"]),
    }
    history = mg.DecentralizedMarketSimulator(graph, agents=agents, max_ticks=4).run()

    axes = [
        viz.plot_wealths(history),
        viz.plot_wealth_distribution(history),
        viz.plot_wealth_gini(history),
        viz.plot_prices(history, good=0),
        viz.plot_bids(history, good=0),
        viz.plot_trade_volume(history),
        viz.plot_agent_utility(history),
        viz.plot_profit_by_node(history),
        viz.plot_budget_exhaustion(history),
        viz.plot_unmet_demand(history),
        viz.plot_inventory_levels(history),
    ]
    for ax in axes:
        fig = _draw(ax)
        assert fig.axes
        plt.close(fig)

    dashboard = viz.plot_market_dashboard(graph, history, good="grain")
    assert _draw(dashboard).axes
    plt.close(dashboard)


def test_comparison_and_animation_visualizations_smoke():
    graph = _build_split_graph()
    planner = mg.SharesOptimizer(graph, learning_rate=0.05).optimize(max_steps=4)
    agents = {
        "farm_owner": mg.Agent(wealth=0.0, owned_nodes=["farm"]),
        "alice": mg.Agent(wealth=10.0, owned_nodes=["alice"]),
        "bob": mg.Agent(wealth=10.0, owned_nodes=["bob"]),
    }
    market = mg.DecentralizedMarketSimulator(graph, agents=agents, max_ticks=4).run()

    for ax in (
        viz.compare_welfare([planner, market], labels=["planner", "market"]),
        viz.compare_constraint_residuals([planner], labels=["planner"]),
        viz.compare_wealth_vs_utility(market),
    ):
        fig = _draw(ax)
        assert fig.axes
        plt.close(fig)

    assert viz.compare_allocations(planner, market) >= 0.0
    assert -1.0 <= viz.compare_prices_to_adjoints(market, planner) <= 1.0

    fig = viz.plot_planner_market_comparison(planner, market)
    assert _draw(fig).axes
    plt.close(fig)

    animations = []
    for animation in (
        viz.animate_market_flows(market, good=0),
        viz.animate_price_changes(market, good=0),
        viz.animate_wealth_changes(market),
        viz.animate_goods_movement(market, good=0),
    ):
        assert animation is not None
        animation._draw_was_started = True
        animations.append(animation)
        plt.close(animation._fig)


def _contraction_step(u, v):
    return 0.5 * u + 0.1, 0.5 * v + 0.2


def test_experiment_primitives_draw_with_agg_backend():
    trajectory = [(1.0, 1.0), (0.6, 0.7), (0.4, 0.55)]
    ax = viz.plot_phase_portrait(
        _contraction_step,
        (0.0, 2.0),
        (0.0, 2.0),
        density=8,
        trajectories=[trajectory],
        fixed_points=[(0.2, 0.4, True), (1.5, 1.5, False)],
    )
    assert _draw(ax).axes
    plt.close(ax.figure)

    ax, basin = viz.plot_basin_of_attraction(
        _contraction_step,
        (0.0, 2.0),
        (0.0, 2.0),
        attractors=[(0.2, 0.4)],
        resolution=12,
        steps=30,
        tolerance=0.2,
    )
    assert basin.shape == (12, 12)
    assert (basin == 0).all()
    assert _draw(ax).axes
    plt.close(ax.figure)

    ax = viz.plot_cobweb(lambda x: 0.5 * x + 1.0, 0.1, steps=15)
    assert _draw(ax).axes
    plt.close(ax.figure)

    branches = [(s, 0.0, True) for s in np.linspace(0, 1, 5)] + [(s, 1.0, False) for s in np.linspace(0, 1, 5)]
    ax = viz.plot_bifurcation_diagram(branches, arrows=[((0.5, 0.0), (0.5, 1.0))])
    assert _draw(ax).axes
    plt.close(ax.figure)

    values = np.linspace(0.0, 2.0, 16).reshape(4, 4)
    ax = viz.plot_spectral_radius_heatmap(values, np.arange(4), np.arange(4))
    assert _draw(ax).axes
    plt.close(ax.figure)

    welfare = np.arange(16, dtype=float).reshape(4, 4)
    ax = viz.plot_welfare_landscape(welfare, np.arange(4), np.arange(4), paths=[[(0, 0), (2, 2)]], path_labels=["ascent"])
    assert _draw(ax).axes
    plt.close(ax.figure)

    ax = viz.plot_shock_response({"price": [1.0, 1.2, 0.9, 1.0]}, 1, shock_labels=["halve endowment"])
    assert _draw(ax).axes
    plt.close(ax.figure)


def test_experiment_share_and_simplex_primitives():
    graph = _build_split_graph()
    history = mg.SharesOptimizer(graph, learning_rate=0.1).optimize(max_steps=5)

    ax = viz.plot_share_heatmap(history, "farm", good=0)
    assert _draw(ax).axes
    plt.close(ax.figure)

    walk = np.array([[0.6, 0.3, 0.1], [0.4, 0.4, 0.2], [0.34, 0.33, 0.33]])
    ax = viz.plot_simplex_trajectories([walk], values=lambda a, b, c: a * b * c)
    assert _draw(ax).axes
    plt.close(ax.figure)

    fig = viz.compare_to_neural_backprop(
        np.array([[1.0, -2.0], [0.5, 0.0]]),
        np.array([[1.0, -2.0], [0.5, 0.0]]),
        row_labels=["layer 1", "layer 2"],
        col_labels=["unit a", "unit b"],
    )
    assert _draw(fig).axes
    plt.close(fig)


def test_fixed_point_iterate_matches_solver_on_cyclic_loop():
    graph = mg.EconomyGraph(["a", "b"])
    graph.add_node("loop", production=mg.LinearProduction(np.array([[0.2, 0.1], [0.0, 0.3]])), resource=[1.0, 2.0])
    graph.add_edge("loop", "loop")
    shares = {("loop", "loop"): np.ones(2)}

    trajectory = viz.fixed_point_iterate(graph, shares, {"loop": np.zeros(2)}, steps=200, damping=0.7)
    assert len(trajectory) == 201

    solver = mg.ForwardFixedPointSolver(method="damped_picard", tolerance=1e-12)
    state = solver.solve(graph, shares)
    assert np.allclose(trajectory[-1]["loop"], state.x["loop"], atol=1e-6)
