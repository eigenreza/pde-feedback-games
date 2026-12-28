"""Identities and inequalities behind the expansion of a feedback Nash equilibrium.

Each test evaluates one statement of the theory on data for which nothing
is special: random games with indefinite state weights and nonzero cross
weights, drifts with terms of every degree, and trajectories of controls
with a jump. The games are built backwards from a chosen solution of the
coupled Riccati equations, so that a stabilizing solution is known exactly.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.linalg import expm, solve_continuous_are, solve_continuous_lyapunov, sqrtm

from pdegames import games, nashtaylor, poly, valuefn
from pdegames.poly import Poly

SEED = 4004


def constructed_game(rng, n: int, coupling: float = 1.0, cross: tuple[float, float] = (0.3, -0.2)):
    """A game and a stabilizing solution of its coupled Riccati equations, with state weights of no fixed sign."""
    b1, b2 = rng.normal(size=(n, 1)), coupling * rng.normal(size=(n, 1))
    r1, r2 = 1.3, 0.7
    s1, s2 = cross
    p1, p2 = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    p1, p2 = (p1 + p1.T) / 2, (p2 + p2.T) / 2
    sp1, sp2 = b1 @ b1.T / r1 @ p1, b2 @ b2.T / r2 @ p2
    closed = rng.normal(size=(n, n))
    closed -= (np.linalg.eigvals(closed).real.max() + 1.0) * np.eye(n)
    a = closed + sp1 + sp2
    q1 = -((a - sp2).T @ p1 + p1 @ (a - sp2) - p1 @ sp1 + (s1 / r2) * p2 @ sp2)
    q2 = -((a - sp1).T @ p2 + p2 @ (a - sp1) - p2 @ sp2 + (s2 / r1) * p1 @ sp1)
    game = games.Game(a, b1, b2, (q1 + q1.T) / 2, (q2 + q2.T) / 2, r1, r2, s1, s2)
    return game, p1, p2


def random_form(rng, n: int, degree: int, size: float = 1.0) -> Poly:
    exponents = poly.forms_of_degree(n, degree)
    return Poly.from_arrays(exponents, size * rng.normal(size=len(exponents)))


def tensor_norm(form: Poly, degree: int) -> float:
    exponents = poly.forms_of_degree(form.n, degree)
    return float(np.linalg.norm(nashtaylor.tensor_weights(exponents) * poly.coefficients_on(form.part(degree), exponents)))


def lie(matrix: np.ndarray, form: Poly) -> Poly:
    """The polynomial x -> grad form(x) . (matrix x)."""
    return poly.dot(form.gradient(), [Poly.linear(row) for row in matrix])


def through(b: np.ndarray, form: Poly) -> list[Poly]:
    """The components of B' grad form."""
    gradient = form.gradient()
    out = []
    for column in b.T:
        total = Poly(form.n)
        for weight, partial in zip(column, gradient):
            total = total + partial * float(weight)
        out.append(total)
    return out


def composed(form: Poly, matrix: np.ndarray) -> Poly:
    """The polynomial z -> form(matrix z)."""
    n = form.n
    variables = [Poly.linear(row) for row in matrix]
    total = Poly(n)
    for exponent, coefficient in form.terms.items():
        term = Poly(n, {(0,) * n: float(coefficient)})
        for variable, power in zip(variables, exponent):
            for _ in range(power):
                term = term * variable
        total = total + term
    return total


def general_drift(rng, game, size: float = 0.3) -> list[Poly]:
    """Linear part A x plus random terms of degree two and three."""
    return [Poly.linear(game.A[i]) + random_form(rng, game.n, 2, size) + random_form(rng, game.n, 3, size) for i in range(game.n)]


def test_constructed_games_solve_the_coupled_riccati_equations_with_indefinite_weights():
    rng = np.random.default_rng(SEED)
    signs = set()
    for _ in range(5):
        game, p1, p2 = constructed_game(rng, 3)
        residuals = games.nash_residuals(game, p1, p2)
        assert max(np.abs(r).max() for r in residuals) < 1e-10
        assert np.linalg.eigvals(nashtaylor.coupling_matrices(game, p1, p2)[0]).real.max() < 0
        signs.update(np.sign(np.linalg.eigvalsh(game.Q1)).tolist())
    assert signs == {-1.0, 1.0}


@pytest.mark.parametrize("n", [1, 2, 3])
def test_cost_identity_along_a_trajectory(n):
    """Lemma (cost identity): both sides agree for functions that solve nothing and a control with a jump."""
    rng = np.random.default_rng(SEED + n)
    game, _, _ = constructed_game(rng, n)
    f = general_drift(rng, game)
    q1 = Poly.quadratic(game.Q1) + random_form(rng, n, 3, 0.2)
    q2 = Poly.quadratic(game.Q2)
    v1 = random_form(rng, n, 2) + random_form(rng, n, 3, 0.3) + random_form(rng, n, 4, 0.3)
    v2 = random_form(rng, n, 2) + random_form(rng, n, 3, 0.3)
    e1, _ = nashtaylor.nash_residuals(f, game, q1, q2, v1, v2)
    law1 = [w * (-1.0 / (2 * game.r1)) for w in through(game.B1, v1)]
    law2 = [w * (-1.0 / (2 * game.r2)) for w in through(game.B2, v2)]
    gain = rng.normal(size=(1, n))

    def control(t: float, x: np.ndarray) -> np.ndarray:
        return gain @ x + (0.4 if t < 0.3 else -0.7) * np.cos(5 * t)

    def field(t, z):
        x = z[:n]
        point = x[None, :]
        u = control(t, x)
        other = np.array([w(point)[0] for w in law2])
        own = np.array([w(point)[0] for w in law1])
        drift = np.array([component(point)[0] for component in f])
        running = q1(point)[0] + game.r1 * u @ u + game.s1 * other @ other
        return np.concatenate([drift + game.B1 @ u + game.B2 @ other, [running, e1(point)[0], (u - own) @ (u - own)]])

    x0 = 0.3 * rng.normal(size=n)
    state = np.concatenate([x0, np.zeros(3)])
    for start, stop in ((0.0, 0.3), (0.3, 0.6)):
        state = solve_ivp(field, (start, stop), state, rtol=1e-11, atol=1e-13).y[:, -1]
    end = state[:n]
    left = state[n]
    right = v1(x0[None, :])[0] - v1(end[None, :])[0] + state[n + 1] + game.r1 * state[n + 2]
    assert abs(left - right) < 1e-8 * max(1.0, abs(left))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_right_hand_side_of_the_order_equations_as_printed(n):
    """Proposition (order-by-order equations): L_k V^[k] + N^[k] = 0 with N^[k] taken from its printed formula."""
    rng = np.random.default_rng(SEED + 10 + n)
    game, p1, p2 = constructed_game(rng, n)
    f = general_drift(rng, game)
    q = [Poly.quadratic(game.Q1) + random_form(rng, n, 3, 0.2) + random_form(rng, n, 4, 0.2), Poly.quadratic(game.Q2) + random_form(rng, n, 5, 0.2)]
    top = 5
    solution = nashtaylor.taylor_nash(f, game, p1, p2, top, q1=q[0], q2=q[1], conditioning=False)
    closed, m12, m21 = nashtaylor.coupling_matrices(game, p1, p2)
    v = [solution.V1, solution.V2]
    b = [game.B1, game.B2]
    r = [game.r1, game.r2]
    s = [game.s1, game.s2]
    coupling = [m12, m21]
    for k in range(3, top + 1):
        for i, j in ((0, 1), (1, 0)):
            rest = q[i].part(k)
            for degree in range(2, k):
                rest = rest + poly.dot(v[i].part(degree).gradient(), [component.part(k - degree + 1) for component in f])
            for first in range(3, k):
                second = k + 2 - first
                if not 3 <= second <= k - 1:
                    continue
                own = poly.dot(through(b[i], v[i].part(first)), through(b[i], v[i].part(second)))
                mixed = poly.dot(through(b[j], v[i].part(first)), through(b[j], v[j].part(second)))
                other = poly.dot(through(b[j], v[j].part(first)), through(b[j], v[j].part(second)))
                rest = rest - own * (1 / (4 * r[i])) - mixed * (1 / (2 * r[j])) + other * (s[i] / (4 * r[j] ** 2))
            total = lie(closed, v[i].part(k)) - lie(coupling[i], v[j].part(k)) + rest
            scale = max(v[i].part(k).max_abs(), rest.max_abs(), 1.0)
            assert total.max_abs() < 1e-9 * scale


def test_coupling_matrices_vanish_for_a_team_and_for_a_zero_sum_game():
    rng = np.random.default_rng(SEED)
    n = 3
    a, b1, b2 = rng.normal(size=(n, n)), rng.normal(size=(n, 1)), rng.normal(size=(n, 1))
    q = np.eye(n)
    r1, r2 = 1.3, 0.7
    team = games.Game(a, b1, b2, q, q, r1, r2, r2, r1)
    p = solve_continuous_are(a, np.hstack([b1 / np.sqrt(r1), b2 / np.sqrt(r2)]), q, np.eye(2))
    assert max(np.abs(res).max() for res in games.nash_residuals(team, p, p)) < 1e-9
    _, m12, m21 = nashtaylor.coupling_matrices(team, p, p)
    assert np.abs(m12).max() < 1e-12 and np.abs(m21).max() < 1e-12
    # Zero-sum: player 2 maximizes the cost of player 1. Any symmetric P defines the weight that makes it a solution.
    p = rng.normal(size=(n, n))
    p = (p + p.T) / 2
    s1m, s2m = b1 @ b1.T / r1, b2 @ b2.T / r2
    weight = -(a.T @ p + p @ a - p @ s1m @ p + p @ s2m @ p)
    zero_sum = games.Game(a, b1, b2, weight, -weight, r1, r2, -r2, -r1)
    assert max(np.abs(res).max() for res in games.nash_residuals(zero_sum, p, -p)) < 1e-9
    _, m12, m21 = nashtaylor.coupling_matrices(zero_sum, p, -p)
    assert np.abs(m12).max() < 1e-12 and np.abs(m21).max() < 1e-12


def test_tensor_norm_inequalities_for_values_products_and_derivatives():
    """Norm lemma (a), (b), (c)."""
    rng = np.random.default_rng(SEED)
    n = 3
    for k, l in ((2, 3), (3, 3), (4, 2)):
        form, other = random_form(rng, n, k), random_form(rng, n, l)
        norm = tensor_norm(form, k)
        exponents = poly.forms_of_degree(n, k)
        coefficients = poly.coefficients_on(form, exponents)
        for _ in range(20):
            x = rng.normal(size=n) + 1j * rng.normal(size=n) * rng.integers(0, 2)
            value = np.prod(x[None, :] ** exponents, axis=1) @ coefficients
            assert abs(value) <= norm * np.linalg.norm(x) ** k * (1 + 1e-12)
        assert tensor_norm(form * other, k + l) <= norm * tensor_norm(other, l) * (1 + 1e-12)
        direction = rng.normal(size=n)
        derivative = Poly(n)
        for weight, partial in zip(direction, form.gradient()):
            derivative = derivative + partial * float(weight)
        assert tensor_norm(derivative, k - 1) <= k * np.linalg.norm(direction) * norm * (1 + 1e-12)
        squares = sum(tensor_norm(partial, k - 1) ** 2 for partial in form.gradient())
        assert abs(squares - k**2 * norm**2) < 1e-10 * squares


def test_inverse_of_the_lie_derivative_is_an_integral_along_the_flow():
    """Norm lemma (e): the solution g of L_M g = phi is -int_0^infinity phi(e^{Mt} x) dt."""
    rng = np.random.default_rng(SEED)
    n, k = 2, 3
    skew = rng.normal(size=(n, n))
    m = -np.diag(rng.uniform(0.5, 2.0, size=n)) + (skew - skew.T)
    form = random_form(rng, n, k)
    exponents = poly.forms_of_degree(n, k)
    solved = Poly.from_arrays(exponents, np.linalg.solve(poly.lie_matrix(m, exponents).toarray(), poly.coefficients_on(form, exponents)))
    for _ in range(3):
        x = rng.normal(size=n)
        integral = quad(lambda t: form((expm(m * t) @ x)[None, :])[0], 0.0, 80.0, epsabs=1e-12, epsrel=1e-12, limit=400)[0]
        assert abs(solved(x[None, :])[0] + integral) < 1e-8 * max(1.0, abs(integral))


def test_block_operator_is_singular_exactly_when_the_reply_round_has_the_eigenvalue_one():
    """det L_k = det(L)^2 det(I - D_k) with D_k = L^-1 C_12 L^-1 C_21."""
    rng = np.random.default_rng(SEED)
    for n, k in ((2, 2), (2, 3), (3, 3)):
        game, p1, p2 = constructed_game(rng, n)
        closed, m12, m21 = nashtaylor.coupling_matrices(game, p1, p2)
        exponents = poly.forms_of_degree(n, k)
        own, c12, c21 = (poly.lie_matrix(matrix, exponents).toarray() for matrix in (closed, m12, m21))
        reply = np.linalg.solve(own, c12) @ np.linalg.solve(own, c21)
        block = nashtaylor.block_operator(game, p1, p2, k).toarray()
        sign_a, log_a = np.linalg.slogdet(block)
        sign_b, log_b = np.linalg.slogdet(own)
        sign_c, log_c = np.linalg.slogdet(np.eye(len(exponents)) - reply)
        assert sign_a == sign_c
        assert abs(log_a - 2 * log_b - log_c) < 1e-8 * max(1.0, abs(log_a))
        # Scale one coupling matrix until a real eigenvalue of the round equals one: the operator becomes singular.
        real = [value.real for value in np.linalg.eigvals(reply) if abs(value.imag) < 1e-10 and abs(value.real) > 1e-8]
        if real:
            factor = 1.0 / max(real, key=abs)
            scaled = np.block([[own, -factor * c12], [-c21, own]])
            values = np.linalg.svd(scaled, compute_uv=False)
            assert values[-1] < 1e-9 * values[0]


def test_inverse_bound_under_weak_coupling_for_indefinite_weights_and_cross_weights():
    """Theorem (solvability under weak coupling) on games outside the model: indefinite Q_i, s_i not zero."""
    rng = np.random.default_rng(SEED)
    used = 0
    for _ in range(12):
        game, p1, p2 = constructed_game(rng, 3, coupling=0.25)
        check = nashtaylor.coupling_check(game, p1, p2)
        if not check.holds:
            continue
        used += 1
        h = nashtaylor.weight_matrix(game, p1, p2, check)
        for k in (2, 3, 4, 5):
            assert nashtaylor.inverse_norm(game, p1, p2, k, h) <= check.inverse_bound(k) * (1 + 1e-9)
    assert used >= 4


def moved_game(game, p1, p2, f, h):
    """The game, its solution and its drift in the coordinates z = H^(1/2) x."""
    root = np.real(sqrtm(h))
    back = np.linalg.inv(root)
    moved = games.Game(root @ game.A @ back, root @ game.B1, root @ game.B2, back @ game.Q1 @ back, back @ game.Q2 @ back, game.r1, game.r2, game.s1, game.s2)
    pulled = [composed(component, back) for component in f]
    drift = []
    for row in root:
        total = Poly(game.n)
        for weight, component in zip(row, pulled):
            total = total + component * float(weight)
        drift.append(total)
    return moved, back @ p1 @ back, back @ p2 @ back, drift, back


def test_forms_of_the_expansion_do_not_depend_on_the_coordinates():
    """The expansion computed in z = H^(1/2) x is the expansion in x, composed with the change of coordinates."""
    rng = np.random.default_rng(SEED)
    n = 2
    game, p1, p2 = constructed_game(rng, n)
    f = general_drift(rng, game)
    h = rng.normal(size=(n, n))
    h = h @ h.T + np.eye(n)
    moved, z1, z2, drift, back = moved_game(game, p1, p2, f, h)
    assert max(np.abs(res).max() for res in games.nash_residuals(moved, z1, z2)) < 1e-9
    plain = nashtaylor.taylor_nash(f, game, p1, p2, 5, conditioning=False)
    other = nashtaylor.taylor_nash(drift, moved, z1, z2, 5, conditioning=False)
    points = rng.normal(size=(20, n))
    for here, there in ((plain.V1, other.V1), (plain.V2, other.V2)):
        assert np.allclose(there(points), here(points @ back.T), rtol=1e-8, atol=1e-10)


def test_recursion_of_the_convergence_proof_bounds_the_forms_for_two_states():
    """Convergence proof, Step 2: a_k <= Lambda (sum a_j |f^[m]| + beta sum a_j a_l) in the norm of H, and a_k <= A_k."""
    n, top = 2, 10
    game = games.model_game(n, weights="S")
    pair = games.nash_by_replies(game)[0]
    f = [Poly.linear(game.A[i]) + cubic for i, cubic in enumerate(valuefn.cubic_polynomials(n, 1.0))]
    check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
    assert check.holds
    h = nashtaylor.weight_matrix(game, pair.P1, pair.P2, check)
    moved, z1, z2, drift, _ = moved_game(game, pair.P1, pair.P2, f, h)
    solution = nashtaylor.taylor_nash(drift, moved, z1, z2, top, conditioning=False)
    big_lambda = check.inverse_bound(1)
    cubic = float(np.sqrt(sum(tensor_norm(component, 3) ** 2 for component in drift)))
    frobenius = {1: np.linalg.norm(moved.B1) ** 2, 2: np.linalg.norm(moved.B2) ** 2}
    beta = max(
        frobenius[1] / (4 * moved.r1) + frobenius[2] / (2 * moved.r2) + abs(moved.s1) * frobenius[2] / (4 * moved.r2**2),
        frobenius[2] / (4 * moved.r2) + frobenius[1] / (2 * moved.r1) + abs(moved.s2) * frobenius[1] / (4 * moved.r1**2),
    )
    a = {k: k * max(tensor_norm(solution.V1, k), tensor_norm(solution.V2, k)) for k in range(2, top + 1)}
    majorant = {2: a[2]}
    for k in range(3, top + 1):

        def right(values):
            products = sum(values[j] * values[k + 2 - j] for j in range(3, k) if 3 <= k + 2 - j <= k - 1)
            return big_lambda * ((values[k - 2] * cubic if k >= 4 else 0.0) + beta * products)

        assert a[k] <= right(a) * (1 + 1e-9) + 1e-12
        majorant[k] = right(majorant)
        assert a[k] <= majorant[k] * (1 + 1e-9) + 1e-12
    assert a[4] > 0 and a[6] > 0


def test_generating_function_of_the_majorant_has_the_closed_form():
    """Convergence proof, Step 3: the coefficients of the analytic root of the quadratic equation are the numbers A_k."""
    rng = np.random.default_rng(SEED)
    order = 24
    big_lambda, beta, a2 = 0.8, 0.6, 1.7
    drift = np.concatenate([[0.0, 0.0], rng.uniform(0.0, 0.5, size=order)])  # drift[m]: bound on the form of degree m >= 2
    cost = np.concatenate([[0.0, 0.0, 0.0], rng.uniform(0.0, 0.5, size=order)])  # cost[k]: bound on the form of degree k >= 3
    majorant = {2: a2}
    for k in range(3, order + 3):
        linear = sum(majorant[j] * drift[k - j + 1] for j in range(2, k))
        products = sum(majorant[j] * majorant[k + 2 - j] for j in range(3, k) if 3 <= k + 2 - j <= k - 1)
        majorant[k] = big_lambda * (cost[k] + linear + beta * products)
    # Power series in t up to the given order: phi = sum drift[m] t^(m-1), chi = sum cost[k] t^(k-2).
    phi = np.zeros(order + 1)
    chi = np.zeros(order + 1)
    for m in range(2, order + 2):
        phi[m - 1] = drift[m]
    for k in range(3, order + 3):
        chi[k - 2] = cost[k]

    def times(u, w):
        return np.convolve(u, w)[: order + 1]

    one_minus = -big_lambda * phi
    one_minus[0] += 1.0
    under = times(one_minus, one_minus) - 4 * beta * big_lambda**2 * (chi + a2 * phi)
    root = np.zeros(order + 1)
    root[0] = 1.0
    for index in range(1, order + 1):
        root[index] = (under[index] - sum(root[i] * root[index - i] for i in range(1, index))) / 2.0
    closed_form = (one_minus - root) / (2 * beta * big_lambda)
    assert abs(closed_form[0]) < 1e-14
    for index in range(1, order + 1):
        assert abs(closed_form[index] - majorant[index + 2]) < 1e-9 * max(1.0, majorant[index + 2])


def scalar_game():
    game = games.Game(np.array([[1.0]]), np.array([[1.0]]), np.array([[0.6]]), np.array([[1.0]]), np.array([[0.7]]), 1.0, 1.5, 0.2, -0.1)
    pair = games.nash_by_replies(game)[0]
    assert max(np.abs(res).max() for res in games.nash_residuals(game, pair.P1, pair.P2)) < 1e-10
    return game, float(pair.P1[0, 0]), float(pair.P2[0, 0])


def test_slope_of_the_best_reply_for_one_state():
    """dp_1/dp_2 = m_12 / a_c along the best reply of player 1, and the same with the players exchanged."""
    game, p1, p2 = scalar_game()
    a, s1m, s2m = game.A[0, 0], game.S1[0, 0], game.S2[0, 0]
    closed, m12, m21 = (float(matrix[0, 0]) for matrix in nashtaylor.coupling_matrices(game, np.array([[p1]]), np.array([[p2]])))

    def reply_1(other: float) -> float:
        drift = a - s2m * other
        return (drift + np.sqrt(drift**2 + s1m * (game.Q1[0, 0] + game.s1 / game.r2 * s2m * other**2))) / s1m

    def reply_2(other: float) -> float:
        drift = a - s1m * other
        return (drift + np.sqrt(drift**2 + s2m * (game.Q2[0, 0] + game.s2 / game.r1 * s1m * other**2))) / s2m

    assert abs(reply_1(p2) - p1) < 1e-9 and abs(reply_2(p1) - p2) < 1e-9
    step = 1e-5
    assert abs((reply_1(p2 + step) - reply_1(p2 - step)) / (2 * step) - m12 / closed) < 1e-7
    assert abs((reply_2(p1 + step) - reply_2(p1 - step)) / (2 * step) - m21 / closed) < 1e-7


@pytest.mark.parametrize("degree, order", [(2, 4), (3, 6)])
def test_gain_from_deviating_in_the_generic_case(degree, order):
    """Theorem (approximate equilibria) when the drift is not odd: residual of order p = k + 1, gain of order 2 (p - 1)."""
    game, p1, p2 = scalar_game()
    f = [Poly(1, {(1,): game.A[0, 0], (2,): 0.5, (3,): -0.3})]
    solution = nashtaylor.taylor_nash(f, game, np.array([[p1]]), np.array([[p2]]), degree, conditioning=False)
    b1, b2 = game.B1[0, 0], game.B2[0, 0]
    d1, d2 = solution.V1.derivative(0), solution.V2.derivative(0)
    s1m = game.S1[0, 0]

    def at(function: Poly, x: float) -> float:
        return float(function(np.array([[x]]))[0])

    def gain(x0: float) -> float:
        def integrand(x: float) -> float:
            own = -b1 / (2 * game.r1) * at(d1, x)
            other = -b2 / (2 * game.r2) * at(d2, x)
            drift = at(f[0], x) + b2 * other
            cost = game.Q1[0, 0] * x**2 + game.s1 * other**2
            best = -b1 / (2 * game.r1) * (2 / s1m) * (drift + np.sqrt(drift**2 + s1m * cost))
            closed = at(f[0], x) + b1 * own + b2 * other
            assert closed < 0
            return game.r1 * (own - best) ** 2 / (-closed)

        return quad(integrand, 0.0, x0, epsabs=0.0, epsrel=1e-11)[0]

    small, large = gain(0.01), gain(0.02)
    assert small > 0
    assert abs(np.log(large / small) / np.log(2.0) - order) < 0.1


def test_distance_of_two_trajectories_is_bounded_by_the_deviation():
    """Proof of the approximate-equilibrium theorem, Step 3: int |x - y|^2 <= 8 |Pi|^2 |B_1|^2 int |w|^2 inside the ball."""
    n = 2
    game = games.model_game(n, weights="S")
    pair = games.nash_by_replies(game)[0]
    closed = nashtaylor.coupling_matrices(game, pair.P1, pair.P2)[0]
    cubic = valuefn.cubic_polynomials(n, 1.0)
    jacobian = [[component.derivative(j) for j in range(n)] for component in cubic]
    pi = solve_continuous_lyapunov(closed.T, -np.eye(n))
    norm_pi = np.linalg.norm(pi, 2)
    angles = np.linspace(0.0, 2 * np.pi, 400)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    largest = max(np.linalg.norm(np.array([[entry(point[None, :])[0] for entry in row] for row in jacobian]), 2) for point in circle)
    delta = np.sqrt(1.0 / (8 * norm_pi * largest))  # then 2 |Pi| |DG - A_c| <= 1/4 on the ball
    spread = np.sqrt(np.linalg.cond(pi))

    def drift(x):
        return closed @ x + np.array([component(x[None, :])[0] for component in cubic])

    for trial, size in enumerate((0.02, 0.05, 0.1)):
        x0 = 0.9 * delta / spread * circle[37 * (trial + 1)]

        def w(t):
            return np.array([size * np.sin(3 * t + trial) * np.exp(-0.3 * t)])

        def field(t, z):
            x, y = z[:n], z[n : 2 * n]
            return np.concatenate([drift(x) + game.B1 @ w(t), drift(y), [np.sum((x - y) ** 2), np.sum(w(t) ** 2)]])

        result = solve_ivp(field, (0.0, 30.0), np.concatenate([x0, x0, [0.0, 0.0]]), rtol=1e-10, atol=1e-14, dense_output=True)
        times = np.linspace(0.0, 30.0, 600)
        assert np.linalg.norm(result.sol(times)[:n], axis=0).max() < delta
        distance, deviation = result.y[2 * n, -1], result.y[2 * n + 1, -1]
        assert distance > 0
        assert distance <= 8 * norm_pi**2 * np.linalg.norm(game.B1, 2) ** 2 * deviation


def test_finite_cost_forces_a_square_integrable_state_under_detectability():
    """Remark on the allowed deviations: (1/2) int |x|^2 <= x0' Pi x0 + 8 |Pi|^2 (|L|^2 int |Cx|^2 + |B|^2 int |u|^2)."""
    rng = np.random.default_rng(SEED)
    n = 3
    for _ in range(4):
        a = rng.normal(size=(n, n))
        a += (0.3 - np.linalg.eigvals(a).real.max()) * np.eye(n)  # one eigenvalue with real part 0.3: unstable
        c = rng.normal(size=(1, n))
        b = rng.normal(size=(n, 1))
        observer = solve_continuous_are(a.T, c.T, np.eye(n), np.eye(1))
        injection = -observer @ c.T
        assert np.linalg.eigvals(a + injection @ c).real.max() < 0
        pi = solve_continuous_lyapunov((a + injection @ c).T, -np.eye(n))
        gain = b.T @ solve_continuous_are(a, b, np.eye(n), np.eye(1))

        def control(t, x):
            return -gain @ x + 0.5 * np.sin(2 * t) * np.exp(-0.2 * t)

        def field(t, z):
            x = z[:n]
            u = control(t, x)
            return np.concatenate([a @ x + b @ u, [x @ x, float((c @ x) @ (c @ x)), float(u @ u)]])

        x0 = rng.normal(size=n)
        end = solve_ivp(field, (0.0, 60.0), np.concatenate([x0, np.zeros(3)]), rtol=1e-10, atol=1e-12).y[:, -1]
        norm_pi = np.linalg.norm(pi, 2)
        bound = x0 @ pi @ x0 + 8 * norm_pi**2 * (np.linalg.norm(injection, 2) ** 2 * end[n + 1] + np.linalg.norm(b, 2) ** 2 * end[n + 2])
        assert 0.5 * end[n] <= bound
        assert np.linalg.norm(end[:n]) < 1e-3
