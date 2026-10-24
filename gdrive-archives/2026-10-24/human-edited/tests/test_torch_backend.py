import numpy as np
import pytest

import marketgrad as mg

torch = pytest.importorskip("torch")


def test_torch_user_production_autograd_matches_numpy_jacobian_and_vjp():
    def torch_forward(x):
        return torch.stack([x[0] * x[1], x[0] ** 2 + torch.sin(x[1])])

    production = mg.UserProduction(torch_forward, backend="torch")
    x = np.array([2.0, 3.0])
    cotangent = np.array([5.0, 7.0])
    expected_jacobian = np.array([[3.0, 2.0], [4.0, np.cos(3.0)]])

    assert np.allclose(production.forward(x), np.array([6.0, 4.0 + np.sin(3.0)]))
    assert np.allclose(production.jacobian(x), expected_jacobian)
    assert np.allclose(production.vjp(x, cotangent), expected_jacobian.T @ cotangent)


def test_torch_user_utility_autograd_matches_numpy_gradients():
    def torch_value(x, y):
        return torch.log1p(x[0]) + 2.0 * x[1] ** 2 + 3.0 * y[0] * y[1]

    utility = mg.UserUtility(torch_value, backend="torch")
    x = np.array([1.5, 2.0])
    y = np.array([3.0, 4.0])

    assert np.isclose(utility.value(x, y), np.log1p(1.5) + 8.0 + 36.0)
    assert np.allclose(utility.grad_x(x, y), np.array([1.0 / 2.5, 8.0]))
    assert np.allclose(utility.grad_y(x, y), np.array([12.0, 9.0]))


def test_torch_user_production_vjp_feeds_dag_backward_solver_like_numpy():
    def numpy_forward(x):
        return np.array([x[0] * x[1], x[0] ** 2 + np.sin(x[1])])

    def numpy_jacobian(x):
        return np.array([[x[1], x[0]], [2.0 * x[0], np.cos(x[1])]])

    def torch_forward(x):
        return torch.stack([x[0] * x[1], x[0] ** 2 + torch.sin(x[1])])

    def build_graph(production):
        graph = mg.EconomyGraph(["a", "b"])
        graph.add_node("source", production=mg.FixedResource([2.0, 3.0]))
        graph.add_node("factory", production=production)
        graph.add_node("sink", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[5.0, 7.0]))
        graph.add_edge("source", "factory")
        graph.add_edge("factory", "sink")
        return graph

    numpy_graph = build_graph(mg.UserProduction(numpy_forward, jacobian=numpy_jacobian))
    torch_graph = build_graph(mg.UserProduction(torch_forward, backend="torch"))

    numpy_state = mg.SharesOptimizer(numpy_graph, max_steps=1).optimize().states[-1]
    torch_state = mg.SharesOptimizer(torch_graph, max_steps=1).optimize().states[-1]

    assert np.allclose(torch_state.y["factory"], numpy_state.y["factory"])
    assert np.allclose(torch_state.output_values["factory"], numpy_state.output_values["factory"])
    assert np.allclose(torch_state.input_values["factory"], numpy_state.input_values["factory"])
