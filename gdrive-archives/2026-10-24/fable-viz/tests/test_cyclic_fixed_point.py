import numpy as np

import marketgrad as mg


def build_linear_cycle():
    matrix = np.array([[0.2, 0.1], [0.0, 0.3]])
    resource = np.array([1.0, 2.0])
    graph = mg.EconomyGraph(["a", "b"])
    graph.add_node("loop", production=mg.LinearProduction(matrix), utility=mg.LinearUtility(input_weights=[4.0, 5.0]), resource=resource)
    graph.add_edge("loop", "loop")
    shares = {("loop", "loop"): np.ones(2)}
    return graph, matrix, resource, shares


def test_cyclic_fixed_point_matches_linear_solution():
    graph, matrix, resource, shares = build_linear_cycle()
    state = mg.ForwardFixedPointSolver(tolerance=1e-12, damping=1.0).solve(graph, shares)
    expected = np.linalg.solve(np.eye(2) - matrix, resource)

    assert state.diagnostics["converged"]
    assert np.allclose(state.x["loop"], expected, atol=1e-8)


def test_cyclic_adjoint_matches_implicit_linear_solution():
    graph, matrix, resource, shares = build_linear_cycle()
    state = mg.ForwardFixedPointSolver(tolerance=1e-12, damping=1.0).solve(graph, shares)
    state = mg.AdjointSolver().solve(graph, state, shares)
    rhs = np.array([4.0, 5.0])
    expected = np.linalg.solve((np.eye(2) - matrix).T, rhs)

    assert np.allclose(state.input_values["loop"], expected)
    assert state.diagnostics["adjoint_residual_norm"] < 1e-10


def test_cyclic_stability_diagnostic():
    graph, _, _, shares = build_linear_cycle()
    state = mg.ForwardFixedPointSolver(tolerance=1e-12, damping=1.0).solve(graph, shares)
    diagnostic = mg.fixed_point_stability(graph, state, shares)
    assert diagnostic["spectral_radius_estimate"] < 1.0
    assert diagnostic["status"] == "locally contractive"
