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


def test_graph_animations_smoke():
    graph = _build_split_graph()
    history = mg.SharesOptimizer(graph, learning_rate=0.1).optimize(max_steps=6)

    for animation in (
        viz.animate_flows(graph, history, good=0, max_frames=4),
        viz.animate_prices(graph, history, good=0, max_frames=4),
    ):
        assert animation is not None
        animation._draw_was_started = True
        plt.close(animation._fig)


def _hill_step_map(x):
    saturation = lambda c: 12.0 * max(c, 0.0) ** 4 / (4.0**4 + max(c, 0.0) ** 4)
    return np.array([saturation(x[1]), saturation(x[0])])


def test_fixed_point_iterate_finds_both_equilibria():
    high, converged_high, _ = viz.fixed_point_iterate(_hill_step_map, [10.0, 10.0], damping=0.5)
    low, converged_low, _ = viz.fixed_point_iterate(_hill_step_map, [1.0, 1.0], damping=0.5)
    assert converged_high and converged_low
    assert high[0] > 10.0
    assert np.allclose(low, 0.0, atol=1e-6)

    path = viz.map_trajectory(_hill_step_map, [1.0, 11.0], steps=30, damping=0.5)
    assert path.shape == (31, 2)


def test_experiment_visualizations_draw_with_agg_backend():
    for plot in (
        lambda: viz.plot_phase_portrait(
            _hill_step_map,
            xlim=(0.0, 12.0),
            ylim=(0.0, 12.0),
            quiver_grid=6,
            trajectories=[[1.0, 11.0], [6.0, 6.0]],
            damping=0.5,
            fixed_points=[(3.06, 3.06)],
        ),
        lambda: viz.plot_basin_of_attraction(
            _hill_step_map, xlim=(0.0, 12.0), ylim=(0.0, 12.0), resolution=8, damping=0.5
        ),
        lambda: viz.plot_basin_of_attraction(
            _hill_step_map,
            xlim=(0.0, 12.0),
            ylim=(0.0, 12.0),
            resolution=8,
            damping=0.5,
            classify=lambda x: int(x[0] > 5.0),
            class_labels=["collapse", "high output"],
        ),
        lambda: viz.plot_bifurcation_diagram(
            lambda param, x0: viz.fixed_point_iterate(
                lambda x: np.array([param, 0.0]) + _hill_step_map(x), x0, damping=0.5
            )[0],
            np.linspace(0.0, 4.0, 4),
            [[0.0, 0.0], [12.0, 12.0]],
            labels=["low start", "high start"],
        ),
        lambda: viz.plot_welfare_landscape(
            lambda s1, s2: np.log(s1) + np.log(1.0 - s1) + np.log(s2) + np.log(1.0 - s2),
            resolution=8,
            paths=[np.array([[0.2, 0.8], [0.4, 0.6], [0.5, 0.5]])],
            path_labels=["mirror"],
            marks=[(0.2, 0.8)],
        ),
        lambda: viz.plot_shock_response(
            10.0, [8.5, 9.0, 9.3], instant=8.0, shock_label="coal -30%"
        ),
    ):
        fig = _draw(plot())
        assert fig.axes
        plt.close(fig)

    fig = viz.plot_phase_diagram(
        _hill_step_map,
        xlim=(0.0, 12.0),
        ylim=(0.0, 12.0),
        quiver_grid=6,
        resolution=8,
        damping=0.5,
        trajectories=[[1.0, 11.0]],
    )
    assert _draw(fig).axes
    plt.close(fig)

    fig = viz.compare_to_neural_backprop(
        {"title": "net", "names": ["x", "h", "L"], "forward": [1.0, 2.0, 3.0], "backward": [6.0, 3.0, 1.0]},
        {"title": "economy", "names": ["in", "mid", "out"], "forward": [1.0, 2.0, 3.0], "backward": [6.0, 3.0, 1.0]},
    )
    assert _draw(fig).axes
    plt.close(fig)
