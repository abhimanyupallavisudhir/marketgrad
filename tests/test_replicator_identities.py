"""Numerical checks for the identities in THEORY.md.

1. Advantage identity (Thm 1): dW/dtheta_{ij,g} = q_{ij,g} (a_{j,g} - abar_{i,g}).
2. Fundamental theorem (Thm 2): under simultaneous replicator flow on all
   routing simplices, dW/dt = sum_{i,g} y_{i,g}^2 Var_{j~s_{i.,g}}(a_{j,g}).
3. Chain market = MLP (Thm 5): library adjoints equal backprop gradients of
   the equivalent feedforward network.
4. Grand-unification / free energy (§9): the H-theorem (relative entropy to
   equilibrium is the monotone Lyapunov function), the Gibbs fixed point of
   entropy-regularized routing, and free-energy monotonicity.

All checks are finite differences / trajectories through the library's own
forward pass.
"""

import numpy as np

import marketgrad as mg
from marketgrad.algorithms.mirror import mirror_ascent_update


def build_deep_graph():
    """Three layers, two goods, Cobb-Douglas middle layer, routing at two depths."""
    graph = mg.EconomyGraph(["a", "b"])
    graph.add_node("s1", production=mg.FixedResource([4.0, 2.0]))
    graph.add_node("s2", production=mg.FixedResource([3.0, 5.0]))
    graph.add_node(
        "m1",
        production=mg.CobbDouglasProduction(scales=[2.0, 1.5], exponents=[[0.5, 0.3], [0.2, 0.6]]),
    )
    graph.add_node(
        "m2",
        production=mg.CobbDouglasProduction(scales=[1.0, 2.5], exponents=[[0.4, 0.4], [0.5, 0.1]]),
    )
    graph.add_node("c1", production=mg.Sink(), utility=mg.LogUtility(input_weights=[1.0, 2.0]))
    graph.add_node("c2", production=mg.Sink(), utility=mg.LogUtility(input_weights=[2.0, 1.0]))
    for s in ["s1", "s2"]:
        for m in ["m1", "m2"]:
            graph.add_edge(s, m)
    for m in ["m1", "m2"]:
        for c in ["c1", "c2"]:
            graph.add_edge(m, c)
    return graph


def shares_from_logits(graph, logits):
    shares = {}
    for source in graph.nodes:
        edges = graph.out_edges(source)
        if not edges:
            continue
        z = np.stack([logits[edge.id] for edge in edges])
        z = z - z.max(axis=0, keepdims=True)
        e = np.exp(z)
        s = e / e.sum(axis=0, keepdims=True)
        for edge, row in zip(edges, s):
            shares[edge.id] = row.copy()
    return shares


def welfare_of_shares(graph, opt, shares):
    return mg.total_welfare(graph, opt.forward(shares))


def test_advantage_identity_matches_finite_differences():
    graph = build_deep_graph()
    opt = mg.SharesOptimizer(graph)
    rng = np.random.default_rng(42)
    logits = {edge.id: rng.normal(scale=0.7, size=graph.n_goods) for edge in graph.edges}
    shares = shares_from_logits(graph, logits)
    state = opt.backward(opt.forward(shares))
    a = state.input_values

    h = 1e-6
    for source in graph.nodes:
        edges = graph.out_edges(source)
        if not edges:
            continue
        s = np.stack([shares[edge.id] for edge in edges])
        a_dest = np.stack([a[edge.target] for edge in edges])
        abar = (s * a_dest).sum(axis=0)
        for k, edge in enumerate(edges):
            analytic = state.q[edge.id] * (a_dest[k] - abar)
            for g in range(graph.n_goods):
                perturbed = {e: v.copy() for e, v in logits.items()}
                perturbed[edge.id][g] += h
                w_plus = welfare_of_shares(graph, opt, shares_from_logits(graph, perturbed))
                perturbed[edge.id][g] -= 2 * h
                w_minus = welfare_of_shares(graph, opt, shares_from_logits(graph, perturbed))
                fd = (w_plus - w_minus) / (2 * h)
                assert abs(fd - analytic[g]) < 1e-6, (edge.id, g, fd, analytic[g])


def _replicator_direction_and_predicted_rate(graph, opt, shares):
    """Simultaneous replicator step direction on all simplices and the
    predicted welfare growth rate sum_{i,g} y^2 Var_{s}(a)."""
    state = opt.backward(opt.forward(shares))
    a = state.input_values
    gradients = opt.compute_share_gradients(state)  # G_{ij,g} = y_{i,g} a_{j,g}

    ds = {}
    predicted = 0.0
    for source in graph.nodes:
        edges = graph.out_edges(source)
        if not edges:
            continue
        s = np.stack([shares[edge.id] for edge in edges])
        G = np.stack([gradients[edge.id] for edge in edges])
        G_bar = (s * G).sum(axis=0)
        for k, edge in enumerate(edges):
            ds[edge.id] = s[k] * (G[k] - G_bar)
        a_dest = np.stack([a[edge.target] for edge in edges])
        abar = (s * a_dest).sum(axis=0)
        var = (s * (a_dest - abar) ** 2).sum(axis=0)
        predicted += float((state.y[source] ** 2 * var).sum())
    return ds, predicted


def _check_fundamental_theorem(graph, shares, dt=1e-6, rtol=1e-5):
    opt = mg.SharesOptimizer(graph)
    ds, predicted = _replicator_direction_and_predicted_rate(graph, opt, shares)
    assert predicted > 0  # start away from equilibrium

    plus = {e: shares[e] + dt * ds.get(e, 0.0) for e in shares}
    minus = {e: shares[e] - dt * ds.get(e, 0.0) for e in shares}
    fd = (welfare_of_shares(graph, opt, plus) - welfare_of_shares(graph, opt, minus)) / (2 * dt)
    assert np.isclose(fd, predicted, rtol=rtol), (fd, predicted)


def test_fundamental_theorem_on_simple_split():
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
    graph.add_node("alice", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 1.0}))
    graph.add_node("bob", production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": 2.0}))
    graph.add_edge("farm", "alice")
    graph.add_edge("farm", "bob")
    shares = {("farm", "alice"): np.array([0.7]), ("farm", "bob"): np.array([0.3])}
    _check_fundamental_theorem(graph, shares)


def test_fundamental_theorem_on_multi_layer_graph():
    graph = build_deep_graph()
    rng = np.random.default_rng(7)
    logits = {edge.id: rng.normal(scale=0.5, size=graph.n_goods) for edge in graph.edges}
    shares = shares_from_logits(graph, logits)
    _check_fundamental_theorem(graph, shares)


def test_replicator_flow_satisfies_variance_rate_along_trajectory():
    """Integrate the replicator ODE a few Euler steps: welfare must increase
    and match the variance rate at every step."""
    graph = build_deep_graph()
    opt = mg.SharesOptimizer(graph)
    rng = np.random.default_rng(3)
    logits = {edge.id: rng.normal(scale=0.5, size=graph.n_goods) for edge in graph.edges}
    shares = shares_from_logits(graph, logits)

    dt = 1e-3
    welfare = welfare_of_shares(graph, opt, shares)
    for _ in range(50):
        ds, predicted = _replicator_direction_and_predicted_rate(graph, opt, shares)
        shares = {e: shares[e] + dt * ds.get(e, 0.0) for e in shares}
        new_welfare = welfare_of_shares(graph, opt, shares)
        assert new_welfare > welfare  # monotone ascent
        assert np.isclose((new_welfare - welfare) / dt, predicted, rtol=5e-2)
        welfare = new_welfare


def test_chain_market_adjoints_equal_mlp_backprop():
    r = np.array([2.0, 3.0])
    scales = np.array([2.0, 1.5])
    exponents = np.array([[0.5, 0.3], [0.2, 0.6]])
    matrix = np.array([[1.5, 0.5], [0.25, 2.0]])
    weights = np.array([1.0, 2.0])

    graph = mg.EconomyGraph(["a", "b"])
    graph.add_node("res", production=mg.FixedResource(r))
    graph.add_node("f1", production=mg.CobbDouglasProduction(scales=scales, exponents=exponents))
    graph.add_node("f2", production=mg.LinearProduction(matrix))
    graph.add_node("c", production=mg.Sink(), utility=mg.LogUtility(input_weights=weights))
    graph.add_edge("res", "f1")
    graph.add_edge("f1", "f2")
    graph.add_edge("f2", "c")

    opt = mg.SharesOptimizer(graph)
    state = opt.backward(opt.forward(opt.initialize_shares()))

    def mlp_welfare(x):
        hidden = scales * np.prod(x[None, :] ** exponents, axis=1)
        return float(weights @ np.log(1e-12 + matrix @ hidden))

    h = 1e-6
    fd = np.zeros(2)
    for g in range(2):
        xp, xm = r.copy(), r.copy()
        xp[g] += h
        xm[g] -= h
        fd[g] = (mlp_welfare(xp) - mlp_welfare(xm)) / (2 * h)

    assert np.allclose(state.input_values["f1"], fd, atol=1e-6)


# ---------------------------------------------------------------------------
# Grand unification / free energy (THEORY.md §9)
# ---------------------------------------------------------------------------


def build_split(weights):
    graph = mg.EconomyGraph(["grain"])
    graph.add_node("farm", production=mg.FixedResource({"grain": 10.0}))
    names = []
    for k, w in enumerate(weights):
        name = f"c{k}"
        names.append(name)
        graph.add_node(name, production=mg.Sink(), utility=mg.LogUtility(input_weights={"grain": float(w)}))
        graph.add_edge("farm", name)
    return graph, names


def _shares_vec(shares, names):
    return np.array([shares[("farm", n)][0] for n in names])


def _kl(p, q):
    p = np.clip(p, 1e-300, None)
    q = np.clip(q, 1e-300, None)
    return float(np.sum(p * np.log(p / q)))


def _entropy(p):
    p = np.clip(p, 1e-300, None)
    return float(-np.sum(p * np.log(p)))


def _run_mirror(graph, names, tau=0.0, lr=0.01, steps=4000, start=None):
    opt = mg.SharesOptimizer(graph, entropy_regularization=tau)
    shares = opt.initialize_shares()
    if start is not None:
        for n, val in zip(names, start):
            shares[("farm", n)] = np.array([float(val)])
    traj, welfare, free_energy = [_shares_vec(shares, names)], [], []
    for _ in range(steps):
        state = opt.backward(opt.forward(shares))
        welfare.append(mg.total_welfare(graph, state))
        free_energy.append(welfare[-1] + tau * _entropy(_shares_vec(shares, names)))
        shares = mirror_ascent_update(
            graph, shares, opt.compute_share_gradients(state), learning_rate=lr, entropy_regularization=tau
        )
        traj.append(_shares_vec(shares, names))
    return opt, np.array(traj), np.array(welfare), np.array(free_energy)


def test_h_theorem_relative_entropy_to_equilibrium_is_monotone():
    """Under mirror ascent (small step), KL(s* || s_t) falls monotonically --
    the universal Lyapunov function of §9. State entropy H(s_t) is NOT the
    invariant: it falls toward a low-entropy optimum from a uniform start."""
    for weights in ([1.0, 2.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 5.0]):
        graph, names = build_split(weights)
        start = [0.9] + [0.1 / (len(weights) - 1)] * (len(weights) - 1)
        _, traj, welfare, _ = _run_mirror(graph, names, tau=0.0, lr=0.01, steps=6000, start=start)
        s_star = np.array(weights) / np.sum(weights)  # closed-form interior optimum
        kls = np.array([_kl(s_star, s) for s in traj])
        assert np.all(np.diff(kls) <= 1e-12), weights  # monotone descent (H-theorem)
        assert kls[-1] < 1e-6
        assert np.all(np.diff(welfare) >= -1e-12)  # welfare monotone up

    # entropy is not monotone-universal: from a uniform start at tau=0 it falls
    graph, names = build_split([1.0, 2.0, 3.0])
    opt = mg.SharesOptimizer(graph)
    shares = opt.initialize_shares()  # uniform
    h_start = _entropy(_shares_vec(shares, names))
    for _ in range(4000):
        state = opt.backward(opt.forward(shares))
        shares = mirror_ascent_update(graph, shares, opt.compute_share_gradients(state), learning_rate=0.02)
    assert _entropy(_shares_vec(shares, names)) < h_start  # inference-like sharpening


def test_entropy_regularized_fixed_point_is_gibbs():
    """s*_ij ∝ exp(y_i a_j / τ): the routing optimum is a Boltzmann
    distribution in shadow-price revenue (McFadden logit / gravity model)."""
    for tau in (0.5, 2.0, 8.0):
        graph, names = build_split([1.0, 2.0, 3.0])
        opt, traj, _, _ = _run_mirror(graph, names, tau=tau, lr=0.02, steps=6000)
        final = {("farm", n): np.array([traj[-1][k]]) for k, n in enumerate(names)}
        state = opt.backward(opt.forward(final))
        y = state.y["farm"][0]
        a = np.array([state.input_values[n][0] for n in names])
        gibbs = np.exp(y * a / tau)
        gibbs /= gibbs.sum()
        assert np.allclose(traj[-1], gibbs, atol=1e-9), tau


def test_free_energy_is_monotone_under_entropy_regularized_mirror_ascent():
    """F = W + τH increases monotonically -- the free-energy Lyapunov function
    (§9). Raw state entropy rises here (toward a high-entropy Gibbs optimum),
    the opposite of the tau=0 case: direction is set by the equilibrium."""
    graph, names = build_split([1.0, 2.0, 3.0])
    start = [0.9, 0.05, 0.05]
    _, traj, _, free_energy = _run_mirror(graph, names, tau=2.0, lr=0.01, steps=6000, start=start)
    assert np.all(np.diff(free_energy) >= -1e-9)
    assert _entropy(traj[-1]) > _entropy(traj[0])  # thermo-like spreading
