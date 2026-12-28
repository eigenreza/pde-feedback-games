"""Identities of the game with one state for general weights, and the remark on deviations for a nonlinear system.

The tests of `test_one_state.py` use the model, where the cross weights
s_1 and s_2 vanish. Here the games are drawn at random with cross weights
and state weights of either sign, and every formula is evaluated by code
that does not use the package.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg
from scipy.integrate import quad, solve_ivp
from scipy.optimize import fsolve

from pdegames import onestate


def riccati_map(a, big1, big2, q1, q2, cross1, cross2):
    """Left-hand sides of the coupled Riccati equations of one state as a function of (p1, p2) and the drift."""

    def riccati(p, drift=a):
        return np.array(
            [
                2 * drift * p[0] - big1 * p[0] ** 2 - 2 * big2 * p[0] * p[1] + q1 + cross1 * big2 * p[1] ** 2,
                2 * drift * p[1] - big2 * p[1] ** 2 - 2 * big1 * p[0] * p[1] + q2 + cross2 * big1 * p[0] ** 2,
            ]
        )

    return riccati


def random_games(count: int, seed: int = 4004):
    """Scalar games x' = a x - kappa x^3 + b1 u1 + b2 u2 with a stabilizing solution of the coupled Riccati equations."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        a = rng.uniform(-1, 2)
        kappa = rng.uniform(0.3, 2) * rng.choice([-1, 1])
        b1, b2 = rng.uniform(0.3, 1.5, 2)
        r1, r2 = rng.uniform(0.5, 3, 2)
        s1, s2 = rng.uniform(-0.4, 0.4, 2)
        q1, q2 = rng.uniform(-0.2, 1.5, 2)
        big1, big2 = b1 * b1 / r1, b2 * b2 / r2

        riccati = riccati_map(a, big1, big2, q1, q2, s1 / r2, s2 / r1)

        p, _, flag, _ = fsolve(riccati, rng.uniform(0, 5, 2), full_output=True, xtol=1e-14)
        if flag != 1 or np.max(np.abs(riccati(p))) > 1e-11:
            continue
        g = onestate.OneState(a, kappa, b1, b2, q1, q2, r1, r2, s1, s2, float(p[0]), float(p[1]))
        closed = a - big1 * p[0] - big2 * p[1]
        if closed > -0.3 or abs(g.determinant) < 0.05 or abs(p[0]) < 0.05:
            continue
        out.append((g, riccati))
    return out


def residual_one(g, x, d1, d2):
    """E_1 of the coupled equations with V_1'(x) = d1 and V_2'(x) = d2."""
    f = g.a * x - g.kappa * x**3
    return g.q1 * x * x + d1 * f - g.b1**2 * d1**2 / (4 * g.r1) - g.b2**2 * d1 * d2 / (2 * g.r2) + g.s1 * g.b2**2 * d2**2 / (4 * g.r2**2)


@pytest.fixture(scope="module")
def cases():
    return random_games(12)


def test_block_matrix_is_half_the_derivative_of_the_riccati_equations(cases):
    step = 1e-6
    for g, riccati in cases:
        p = np.array([g.p1, g.p2])
        matrix = np.array([[g.closed_loop, -g.m12], [-g.m21, g.closed_loop]])
        numeric = np.column_stack([(riccati(p + step * e) - riccati(p - step * e)) / (2 * step) for e in np.eye(2)])
        assert np.allclose(numeric, 2 * matrix, rtol=1e-6, atol=1e-7)
        assert np.linalg.det(matrix) == pytest.approx(g.determinant, rel=1e-10)


def test_coupled_equations_factor_through_the_riccati_equations_at_a_shifted_drift(cases):
    rng = np.random.default_rng(4004)
    for g, riccati in cases:
        for _ in range(4):
            x = rng.uniform(-1, 1)
            h1, h2 = rng.normal(size=2)
            drift = g.a - g.kappa * x * x
            e1 = residual_one(g, x, 2 * x * h1, 2 * x * h2)
            e2 = residual_one(g.swapped(), x, 2 * x * h2, 2 * x * h1)
            expected = riccati(np.array([h1, h2]), drift)
            assert e1 == pytest.approx(x * x * expected[0], abs=1e-10)
            assert e2 == pytest.approx(x * x * expected[1], abs=1e-10)


def test_slopes_of_the_best_reply_and_the_residual_of_the_linear_laws(cases):
    step = 1e-6
    for g, _ in cases:
        big1, big2 = g.S1, g.S2

        def reply(p2, drift=g.a):
            # Value coefficient of player 1 against the law of player 2 with the coefficient p2.
            shifted = drift - big2 * p2
            return (shifted + np.sqrt(shifted**2 + big1 * (g.q1 + (g.s1 / g.r2) * big2 * p2**2))) / big1

        assert reply(g.p2) == pytest.approx(g.p1, rel=1e-9)
        assert (reply(g.p2 + step) - reply(g.p2 - step)) / (2 * step) == pytest.approx(g.m12 / g.closed_loop, rel=1e-5, abs=1e-7)
        assert (reply(g.p2, g.a + step) - reply(g.p2, g.a - step)) / (2 * step) == pytest.approx(g.p1 / abs(g.closed_loop), rel=1e-5)
        x = 0.4
        assert residual_one(g, x, 2 * g.p1 * x, 2 * g.p2 * x) == pytest.approx(-2 * g.kappa * g.p1 * x**4, rel=1e-9, abs=1e-12)


def test_quartic_forms_from_the_branch_and_from_the_order_equation_agree(cases):
    for g, _ in cases:
        matrix = np.array([[g.closed_loop, -g.m12], [-g.m21, g.closed_loop]])
        p = np.array([g.p1, g.p2])
        # Derivative of the branch with respect to the drift, then V_i^[4] = -kappa p_i'(a) x^4 / 2.
        from_branch = -g.kappa * np.linalg.solve(2 * matrix, -2 * p) / 2
        from_order = np.linalg.solve(4 * matrix, 2 * g.kappa * p)
        assert np.allclose(from_branch, from_order, rtol=1e-10)


def test_leading_terms_of_the_gain_and_of_the_cost_excess_with_cross_weights(cases):
    for g, _ in cases:
        k1, k2 = g.b1 * g.p1 / g.r1, g.b2 * g.p2 / g.r2
        closed = g.closed_loop
        x0 = 0.02 / np.sqrt(abs(g.kappa)) * min(1.0, abs(closed)) ** 0.5

        def loop(y):
            return closed * y - g.kappa * y**3

        def reply_slope(y):
            # Derivative of the value of player 1's best reply against the linear law of player 2.
            drift = g.a * y - g.kappa * y**3 - g.b2 * k2 * y
            return 2 / g.S1 * (drift + np.sqrt(drift**2 + g.S1 * (g.q1 + g.s1 * k2**2) * y * y))

        options = {"epsabs": 0, "epsrel": 1e-13}
        gain = quad(lambda y: g.r1 * (-k1 * y + g.b1 / (2 * g.r1) * reply_slope(y)) ** 2 / (-loop(y)), 0, x0, **options)[0]
        cost = quad(lambda y: (g.q1 + g.r1 * k1**2 + g.s1 * k2**2) * y * y / (-loop(y)), 0, x0, **options)[0]
        best = quad(reply_slope, 0, x0, **options)[0]
        leading_gain = g.S1 * g.kappa**2 * g.p1**2 / (6 * abs(closed) ** 3)
        leading_excess = -g.kappa * g.p1 / (2 * abs(closed))
        assert gain / x0**6 == pytest.approx(leading_gain, rel=2e-2)
        assert (cost - g.p1 * x0**2) / x0**4 == pytest.approx(leading_excess, rel=2e-2)
        # The cost identity: the gain is the cost of the pair minus the cost of the best reply.
        if gain > 1e-12 * abs(cost):
            assert cost - best == pytest.approx(gain, rel=1e-3)


def test_constant_of_the_inverse_bound_is_the_exact_norm_for_one_state(cases):
    for g, _ in cases:
        matrix = np.array([[g.closed_loop, -g.m12], [-g.m21, g.closed_loop]])
        radius = onestate.majorant_radius(g)
        for degree in (3, 6):
            assert degree * np.linalg.norm(np.linalg.inv(degree * matrix), np.inf) == pytest.approx(radius["Lambda"], rel=1e-10)


def test_discriminant_of_the_majorant_has_real_zeros_and_the_radius_is_the_smallest():
    for g in [onestate.from_model("S"), onestate.from_model("L")] + [case[0] for case in random_games(6, seed=7)]:
        report = onestate.majorant_radius(g)
        lam, beta, a2, kappa = report["Lambda"], report["beta"], report["a2"], abs(g.kappa)
        # (1 - lam kappa t^2)^2 - 4 beta lam^2 a2 kappa t^2 as a polynomial in t.
        zeros = np.roots([(lam * kappa) ** 2, 0.0, -2 * lam * kappa - 4 * beta * lam**2 * a2 * kappa, 0.0, 1.0])
        assert np.max(np.abs(zeros.imag)) < 1e-9 * np.max(np.abs(zeros))
        assert np.min(np.abs(zeros)) == pytest.approx(report["radius"], rel=1e-8)
        eta = lam * np.sqrt(beta * a2 * kappa)
        assert (np.sqrt(eta**2 + lam * kappa) - eta) / (lam * kappa) == pytest.approx(report["radius"], rel=1e-12)


def test_one_round_of_replies_contracts_by_the_stated_factor():
    for weights in ("S", "L"):
        g = onestate.from_model(weights)
        big1, big2 = g.S1, g.S2

        def reply(other, own_big, other_big, q):
            shifted = g.a - other_big * other
            return (shifted + np.sqrt(shifted**2 + own_big * q)) / own_big

        error = 1e-4
        p2 = reply(g.p1 + error, big2, big1, g.q2)
        p1 = reply(p2, big1, big2, g.q1)
        assert (p1 - g.p1) / error == pytest.approx(g.m12 * g.m21 / g.closed_loop**2, rel=1e-2)


def test_exact_pair_leaves_no_gain():
    g = onestate.from_model("S")
    for x0 in (0.2, 0.6, 1.0):
        d1, d2 = onestate.exact_gradients(g, x0)
        # With E_1 = 0 the best reply against the exact law of player 2 has the gradient d1 itself.
        assert residual_one(g, x0, d1, d2) == pytest.approx(0.0, abs=1e-9)
        assert onestate.best_reply_gradient(g, lambda y: -g.b2 * onestate.exact_gradients(g, y)[1] / (2 * g.r2), x0) == pytest.approx(d1, rel=1e-8)


def test_remark_on_deviations_for_a_nonlinear_system():
    """Pointwise and integrated inequality of the remark, and its closing claim, for a system with quadratic and cubic terms."""
    rng = np.random.default_rng(4004)
    n = 3
    a = np.diag([0.8, -0.5, -1.5]) + 0.2 * rng.normal(size=(n, n))
    b1 = rng.normal(size=(n, 1))
    b2 = rng.normal(size=(n, 1))
    c = np.array([[1.0, 0.0, 0.0], [0.0, 0.3, 0.0]])
    k2 = np.array([[0.4, -0.2, 0.1]])
    a_tilde = a - b2 @ k2
    # An observer gain that moves the spectrum of a_tilde + gamma c into the left half plane.
    gamma = -linalg.solve_continuous_are(a_tilde.T, c.T, np.eye(n), np.eye(2)) @ c.T
    shifted = a_tilde + gamma @ c
    assert np.max(np.linalg.eigvals(shifted).real) < 0
    pi = linalg.solve_continuous_lyapunov(shifted.T, -np.eye(n))
    norm_pi, norm_gamma, norm_b1 = (np.linalg.norm(m, 2) for m in (pi, gamma, b1))
    quadratic = 0.3 * rng.normal(size=(n, n, n))

    def g(x):
        # The part of the drift beyond its linearization, with the nonlinear part of the law of player 2.
        return np.einsum("ijk,j,k->i", quadratic, x, x) - x * (x @ x) + b2[:, 0] * (x @ x)

    # Radius of a ball on which |g(x)| <= |x| / (8 |Pi|).
    delta = 1.0
    while True:
        samples = rng.normal(size=(4000, n))
        samples *= (delta * rng.uniform(0, 1, size=(4000, 1)) ** (1 / 3)) / np.linalg.norm(samples, axis=1, keepdims=True)
        if all(np.linalg.norm(g(x)) <= 0.5 * np.linalg.norm(x) / (8 * norm_pi) for x in samples):
            break
        delta *= 0.7

    stabilizing = linalg.solve_continuous_are(a_tilde, b1, np.eye(n), np.eye(1))
    checked = 0
    for _ in range(12):
        x0 = rng.normal(size=n)
        x0 *= 0.2 * delta / np.linalg.norm(x0)
        wave = rng.normal(size=2)

        def control(t, x):
            return -(b1.T @ stabilizing @ x)[0] + 0.02 * delta * np.exp(-0.3 * t) * (wave[0] * np.sin(2 * t) + wave[1] * np.cos(t))

        def field(t, z):
            x = z[:n]
            u = control(t, x)
            dx = a_tilde @ x + g(x) + b1[:, 0] * u
            # Pointwise inequality for the derivative of x' Pi x.
            rate = 2 * x @ pi @ dx
            bound = -0.5 * (x @ x) + 8 * norm_pi**2 * (norm_gamma**2 * np.sum((c @ x) ** 2) + norm_b1**2 * u * u)
            assert rate <= bound + 1e-12
            return np.concatenate([dx, [x @ x, np.sum((c @ x) ** 2), u * u]])

        solution = solve_ivp(field, (0.0, 40.0), np.concatenate([x0, np.zeros(3)]), rtol=1e-9, atol=1e-13, dense_output=True)
        if np.max(np.linalg.norm(solution.y[:n], axis=0)) >= delta:
            continue
        checked += 1
        final = solution.y[:, -1]
        for time in (1.0, 5.0, 20.0, 40.0):
            left = 0.5 * solution.sol(time)[n]
            assert left <= x0 @ pi @ x0 + 8 * norm_pi**2 * (norm_gamma**2 * final[n + 1] + norm_b1**2 * final[n + 2]) + 1e-12
        assert np.linalg.norm(final[:n]) < 1e-2 * np.linalg.norm(x0)
    assert checked >= 6

    # Closing claim: a positive definite Q_1 + s_1 K_2' K_2 gives the bound with a multiple of the identity on a small ball.
    q1_matrix = np.diag([1.0, 0.5, 0.2])
    s1 = -0.8
    smallest = np.min(np.linalg.eigvalsh(q1_matrix + s1 * k2.T @ k2))
    assert smallest > 0
    cubic = rng.normal(size=(n, n, n))
    second = rng.normal(size=(n, n))
    points = rng.normal(size=(5000, n))
    points *= (0.01 * rng.uniform(0, 1, size=(5000, 1)) ** (1 / 3)) / np.linalg.norm(points, axis=1, keepdims=True)
    for x in points:
        cost = x @ q1_matrix @ x + np.einsum("ijk,i,j,k", cubic, x, x, x)
        law = -(k2 @ x)[0] + x @ second @ x
        assert cost + s1 * law**2 >= 0.5 * smallest * (x @ x)
