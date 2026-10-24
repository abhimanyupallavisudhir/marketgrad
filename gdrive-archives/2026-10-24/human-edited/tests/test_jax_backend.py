import numpy as np
import pytest

import marketgrad as mg


@pytest.fixture(scope="module")
def jnp():
    pytest.importorskip("jax")
    return pytest.importorskip("jax.numpy")


def test_jax_user_production_autodiff_matches_analytic_derivatives(jnp):
    production = mg.UserProduction(
        lambda x: jnp.array([x[0] ** 2 + 2.0 * x[1], jnp.log(x[0] + x[1] + 3.0)]),
        backend="jax",
    )
    x = np.array([1.5, 2.0])
    cotangent = np.array([0.25, -1.5])
    expected_y = np.array([6.25, np.log(6.5)])
    expected_jacobian = np.array([[3.0, 2.0], [1.0 / 6.5, 1.0 / 6.5]])

    assert np.allclose(production.forward(x), expected_y)
    assert np.allclose(production.jacobian(x), expected_jacobian)
    assert np.allclose(production.vjp(x, cotangent), expected_jacobian.T @ cotangent)


def test_jax_user_utility_autodiff_matches_analytic_gradients(jnp):
    utility = mg.UserUtility(
        lambda x, y: jnp.sum(0.5 * x**2) + jnp.sum(jnp.log(y + 2.0)),
        backend="jax",
    )
    x = np.array([1.0, 3.0])
    y = np.array([2.0, 6.0])

    assert np.isclose(utility.value(x, y), 5.0 + np.log(4.0) + np.log(8.0))
    assert np.allclose(utility.grad_x(x, y), x)
    assert np.allclose(utility.grad_y(x, y), 1.0 / (y + 2.0))


def test_jax_dag_solver_matches_numpy_solver(jnp):
    matrix = np.array([[2.0, 1.0], [0.5, 3.0]])
    terminal = np.array([7.0, 11.0])
    matrix_jax = jnp.asarray(matrix)
    terminal_jax = jnp.asarray(terminal)

    numpy_graph = mg.EconomyGraph(["a", "b"])
    numpy_graph.add_node("source", production=mg.FixedResource([1.0, 2.0]))
    numpy_graph.add_node("factory", production=mg.LinearProduction(matrix))
    numpy_graph.add_node("sink", production=mg.Sink(), utility=mg.LinearUtility(input_weights=terminal))
    numpy_graph.add_edge("source", "factory")
    numpy_graph.add_edge("factory", "sink")

    jax_graph = mg.EconomyGraph(["a", "b"])
    jax_graph.add_node("source", production=mg.FixedResource([1.0, 2.0]))
    jax_graph.add_node("factory", production=mg.UserProduction(lambda x: matrix_jax @ x, backend="jax"))
    jax_graph.add_node("sink", production=mg.Sink(), utility=mg.UserUtility(lambda x, y: terminal_jax @ x, backend="jax"))
    jax_graph.add_edge("source", "factory")
    jax_graph.add_edge("factory", "sink")

    shares = {("source", "factory"): np.ones(2), ("factory", "sink"): np.ones(2)}
    numpy_state = mg.DagForwardBackwardSolver().solve(numpy_graph, shares)
    jax_state = mg.DagForwardBackwardSolver(backend="jax").solve(jax_graph, shares)

    assert np.allclose(jax_state.y["factory"], numpy_state.y["factory"])
    assert np.allclose(jax_state.output_values["factory"], numpy_state.output_values["factory"])
    assert np.allclose(jax_state.input_values["factory"], numpy_state.input_values["factory"])


def test_jax_cyclic_solvers_match_numpy_solvers(jnp):
    matrix = np.array([[0.2, 0.1], [0.0, 0.3]])
    resource = np.array([1.0, 2.0])
    weights = np.array([4.0, 5.0])
    matrix_jax = jnp.asarray(matrix)
    weights_jax = jnp.asarray(weights)
    shares = {("loop", "loop"): np.ones(2)}

    numpy_graph = mg.EconomyGraph(["a", "b"])
    numpy_graph.add_node("loop", production=mg.LinearProduction(matrix), utility=mg.LinearUtility(input_weights=weights), resource=resource)
    numpy_graph.add_edge("loop", "loop")

    jax_graph = mg.EconomyGraph(["a", "b"])
    jax_graph.add_node(
        "loop",
        production=mg.UserProduction(lambda x: matrix_jax @ x, backend="jax"),
        utility=mg.UserUtility(lambda x, y: weights_jax @ x, backend="jax"),
        resource=resource,
    )
    jax_graph.add_edge("loop", "loop")

    numpy_state = mg.ForwardFixedPointSolver(method="newton", tolerance=1e-12).solve(numpy_graph, shares)
    numpy_state = mg.AdjointSolver().solve(numpy_graph, numpy_state, shares)
    jax_state = mg.ForwardFixedPointSolver(method="newton", tolerance=1e-12, backend="jax").solve(jax_graph, shares)
    jax_state = mg.AdjointSolver(backend="jax").solve(jax_graph, jax_state, shares)

    assert np.allclose(jax_state.x["loop"], numpy_state.x["loop"], atol=1e-10)
    assert np.allclose(jax_state.input_values["loop"], numpy_state.input_values["loop"], atol=1e-10)
    assert jax_state.diagnostics["adjoint_residual_norm"] < 1e-10
