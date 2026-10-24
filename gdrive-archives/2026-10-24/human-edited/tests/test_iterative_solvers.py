import copy

import numpy as np

import marketgrad as mg
from marketgrad.solvers.linear import solve_linear_system_result

from tests.test_cyclic_fixed_point import build_linear_cycle


def test_iterative_linear_solvers_match_direct_solution():
    matrix = np.array(
        [
            [4.0, 1.0, 0.0],
            [1.0, 3.0, 1.0],
            [0.0, 1.0, 2.0],
        ]
    )
    rhs = np.array([1.0, 2.0, 3.0])
    expected = np.linalg.solve(matrix, rhs)

    for method in ["cg", "gmres", "bicgstab"]:
        result = solve_linear_system_result(matrix, rhs, method=method, tolerance=1e-12, max_iterations=20)

        assert result.converged
        assert result.iterations > 0
        assert result.residual_norm < 1e-10
        assert np.allclose(result.x, expected, atol=1e-10)


def test_forward_fixed_point_named_methods_match_linear_solution():
    graph, matrix, resource, shares = build_linear_cycle()
    expected = np.linalg.solve(np.eye(2) - matrix, resource)

    for method in ["anderson", "newton", "broyden"]:
        state = mg.ForwardFixedPointSolver(method=method, tolerance=1e-12, max_iterations=200).solve(graph, shares)

        assert state.diagnostics["fixed_point_method"] == method
        assert state.diagnostics["converged"]
        assert state.diagnostics["forward_residual_norm"] < 1e-10
        assert np.allclose(state.x["loop"], expected, atol=1e-8)


def test_adjoint_iterative_methods_match_direct_solution():
    graph, matrix, _, shares = build_linear_cycle()
    state = mg.ForwardFixedPointSolver(tolerance=1e-12, damping=1.0).solve(graph, shares)
    expected = np.linalg.solve((np.eye(2) - matrix).T, np.array([4.0, 5.0]))

    for method in ["cg", "gmres", "bicgstab"]:
        solved = mg.AdjointSolver(method=method, tolerance=1e-12, max_iterations=20).solve(graph, copy.deepcopy(state), shares)

        assert solved.diagnostics["adjoint_method"] == method
        assert solved.diagnostics["adjoint_iterations"] > 0
        assert solved.diagnostics["adjoint_residual_norm"] < 1e-10
        assert np.allclose(solved.input_values["loop"], expected, atol=1e-10)
