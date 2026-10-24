import numpy as np

import marketgrad as mg


def test_linear_chain_adjoint_product_rule():
    graph = mg.EconomyGraph(["ore"])
    graph.add_node("mine", production=mg.FixedResource([2.0]))
    graph.add_node("factory", production=mg.LinearProduction([[3.0]]))
    graph.add_node("consumer", production=mg.Sink(), utility=mg.LinearUtility(input_weights=[5.0]))
    graph.add_edge("mine", "factory")
    graph.add_edge("factory", "consumer")

    state = mg.SharesOptimizer(graph, max_steps=1).optimize().states[-1]

    assert np.isclose(state.x["factory"][0], 2.0)
    assert np.isclose(state.y["factory"][0], 6.0)
    assert np.isclose(state.input_values["consumer"][0], 5.0)
    assert np.isclose(state.output_values["factory"][0], 5.0)
    assert np.isclose(state.input_values["factory"][0], 15.0)


def test_vector_goods_jacobian_transpose_propagation():
    matrix = np.array([[2.0, 1.0], [0.5, 3.0]])
    terminal = np.array([7.0, 11.0])
    graph = mg.EconomyGraph(["a", "b"])
    graph.add_node("source", production=mg.FixedResource([1.0, 2.0]))
    graph.add_node("factory", production=mg.LinearProduction(matrix))
    graph.add_node("sink", production=mg.Sink(), utility=mg.LinearUtility(input_weights=terminal))
    graph.add_edge("source", "factory")
    graph.add_edge("factory", "sink")

    state = mg.SharesOptimizer(graph, max_steps=1).optimize().states[-1]

    assert np.allclose(state.output_values["factory"], terminal)
    assert np.allclose(state.input_values["factory"], matrix.T @ terminal)
