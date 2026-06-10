import numpy as np

import marketgrad as mg


def solve_hybrid_and_implicit(graph, shares):
    hybrid = mg.HybridGraphSolver(
        cyclic_solver=mg.ImplicitSCCSolver(
            forward_solver=mg.ForwardFixedPointSolver(tolerance=1e-12, damping=1.0),
            adjoint_solver=mg.AdjointSolver(),
        )
    ).solve(graph, shares)
    implicit = mg.ImplicitSCCSolver(
        forward_solver=mg.ForwardFixedPointSolver(tolerance=1e-12, damping=1.0),
        adjoint_solver=mg.AdjointSolver(),
    ).solve(graph, shares)
    return hybrid, implicit


def assert_states_match(left, right, graph):
    for node_id in graph.nodes:
        assert np.allclose(left.x[node_id], right.x[node_id], atol=1e-8)
        assert np.allclose(left.y[node_id], right.y[node_id], atol=1e-8)
        assert np.allclose(left.input_values[node_id], right.input_values[node_id], atol=1e-8)
    for edge_id in graph.edge_ids:
        assert np.allclose(left.q[edge_id], right.q[edge_id], atol=1e-8)


def test_hybrid_solver_handles_acyclic_region_feeding_cyclic_scc():
    graph = mg.EconomyGraph(["ore"])
    graph.add_node("mine", production=mg.FixedResource([10.0]))
    graph.add_node("a", production=mg.LinearProduction([[0.5]]))
    graph.add_node("b", production=mg.LinearProduction([[0.4]]))
    graph.add_node("sink", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[3.0]))
    graph.add_edge("mine", "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", "a")
    graph.add_edge("b", "sink")
    shares = {
        ("mine", "a"): np.array([1.0]),
        ("a", "b"): np.array([1.0]),
        ("b", "a"): np.array([0.25]),
        ("b", "sink"): np.array([0.75]),
    }

    hybrid, implicit = solve_hybrid_and_implicit(graph, shares)

    assert hybrid.diagnostics["scc_count"] == 3
    assert hybrid.diagnostics["cyclic_scc_count"] == 1
    assert hybrid.diagnostics["converged"]
    assert_states_match(hybrid, implicit, graph)


def test_hybrid_solver_handles_cyclic_scc_feeding_acyclic_region():
    graph = mg.EconomyGraph(["ore"])
    graph.add_node("a", production=mg.LinearProduction([[0.3]]), resource=[8.0])
    graph.add_node("b", production=mg.LinearProduction([[0.2]]))
    graph.add_node("factory", production=mg.LinearProduction([[2.0]]))
    graph.add_node("sink", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[5.0]))
    graph.add_edge("a", "b")
    graph.add_edge("b", "a")
    graph.add_edge("b", "factory")
    graph.add_edge("factory", "sink")
    shares = {
        ("a", "b"): np.array([1.0]),
        ("b", "a"): np.array([0.4]),
        ("b", "factory"): np.array([0.6]),
        ("factory", "sink"): np.array([1.0]),
    }

    hybrid, implicit = solve_hybrid_and_implicit(graph, shares)

    assert hybrid.diagnostics["scc_count"] == 3
    assert hybrid.diagnostics["cyclic_scc_count"] == 1
    assert hybrid.diagnostics["converged"]
    assert_states_match(hybrid, implicit, graph)


def test_hybrid_solver_handles_multiple_cyclic_sccs():
    graph = mg.EconomyGraph(["ore"])
    graph.add_node("source", production=mg.FixedResource([6.0]))
    graph.add_node("a", production=mg.LinearProduction([[0.2]]))
    graph.add_node("b", production=mg.LinearProduction([[0.3]]))
    graph.add_node("c", production=mg.LinearProduction([[0.4]]))
    graph.add_node("d", production=mg.LinearProduction([[0.25]]))
    graph.add_node("sink", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[7.0]))
    graph.add_edge("source", "a")
    graph.add_edge("a", "b")
    graph.add_edge("b", "a")
    graph.add_edge("b", "c")
    graph.add_edge("c", "d")
    graph.add_edge("d", "c")
    graph.add_edge("d", "sink")
    shares = {
        ("source", "a"): np.array([1.0]),
        ("a", "b"): np.array([1.0]),
        ("b", "a"): np.array([0.5]),
        ("b", "c"): np.array([0.5]),
        ("c", "d"): np.array([1.0]),
        ("d", "c"): np.array([0.25]),
        ("d", "sink"): np.array([0.75]),
    }

    hybrid, implicit = solve_hybrid_and_implicit(graph, shares)

    assert hybrid.diagnostics["scc_count"] == 4
    assert hybrid.diagnostics["cyclic_scc_count"] == 2
    assert hybrid.diagnostics["converged"]
    assert_states_match(hybrid, implicit, graph)
