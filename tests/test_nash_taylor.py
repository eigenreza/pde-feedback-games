"""Tests of the coupled Taylor expansion of a feedback Nash equilibrium.

The expansion is checked against the coupled equations themselves, against
three games whose answers are known (one controller, a team, a zero-sum
game), against the derivative of the coupled Riccati equations at degree
two, and by an equilibrium test that uses neither the expansion nor its
equations: each player re-optimizes against the other's fixed law.
"""

import numpy as np
import pytest

from pdegames import galerkin, games, nashtaylor, poly, riccati, trajectories, valuefn
from pdegames.poly import Poly


def cubic_drift(game, kappa=1.0):
    return [Poly.linear(game.A[i]) + cubic for i, cubic in enumerate(valuefn.cubic_polynomials(game.n, kappa))]


def quadratic_forms(game):
    return Poly.quadratic(game.Q1), Poly.quadratic(game.Q2)


@pytest.mark.parametrize("n, degree, weights", [(2, 6, "S"), (4, 6, "L"), (6, 4, "F")])
def test_expansion_solves_the_coupled_equations_up_to_its_degree(n, degree, weights):
    game = games.model_game(n, weights=weights, s1=0.3)
    pair = games.nash_by_replies(game)[0]
    solution = nashtaylor.taylor_nash(cubic_drift(game), game, pair.P1, pair.P2, degree)
    e1, e2 = nashtaylor.nash_residuals(cubic_drift(game), game, *quadratic_forms(game), solution.V1, solution.V2)
    scale = max(solution.V1.max_abs(), solution.V2.max_abs())
    assert e1.truncate(degree).max_abs() <= 1e-10 * scale
    assert e2.truncate(degree).max_abs() <= 1e-10 * scale
    # The model is odd, so the forms of odd degree vanish and the first correction is quartic.
    assert solution.V1.part(3).max_abs() == 0 and solution.V1.part(4).max_abs() > 0
    assert [report.degree for report in solution.orders] == list(range(4, degree + 1, 2))
    for report in solution.orders:
        # Conditioning varies widely with the weights (1e-4 to 5 here); the systems stay solvable.
        assert report.smallest_singular_value > 1e-6
        assert report.residual_after <= 1e-9 * max(1.0, report.right_side_norm)


def test_team_game_gives_the_value_function_of_one_controller():
    n = 4
    game = games.model_game(n, weights="S")
    _, value = games.team(game)
    solution = nashtaylor.taylor_nash(cubic_drift(game), games.team_version(game), value, value, 4)
    model = galerkin.make_model(n, kappa=1.0)
    single = valuefn.taylor_value(valuefn.model_problem(model, np.hstack([game.B1, game.B2]), game.Q1 + game.Q2, 1.0), 4)
    assert (solution.V1 - solution.V2).max_abs() <= 1e-11 * single.V.max_abs()
    assert (solution.V1 - single.V).max_abs() <= 1e-11 * single.V.max_abs()


def test_a_player_without_actuator_leaves_the_other_with_its_own_control_problem():
    n = 4
    full = games.model_game(n, weights="S")
    game = games.Game(full.A, full.B1, np.zeros_like(full.B2), full.Q1, full.Q2, full.r1, full.r2, 0.0, 0.5)
    p1 = riccati.care(game.A, game.B1, game.Q1, game.r1)
    k1 = game.B1.T @ p1 / game.r1
    pair = games.cost_matrices(game, k1, np.zeros((1, n)))
    solution = nashtaylor.taylor_nash(cubic_drift(game), game, pair.P1, pair.P2, 4)
    model = galerkin.make_model(n, kappa=1.0)
    single = valuefn.taylor_value(valuefn.model_problem(model, game.B1, game.Q1, game.r1), 4)
    assert (solution.V1 - single.V).max_abs() <= 1e-10 * single.V.max_abs()
    # The idle player's value is the cost it pays under the other's law: a linear equation along the closed loop.
    problem = valuefn.model_problem(model, game.B1, game.Q1, game.r1)
    closed = [component + sum((u * float(game.B1[i, c]) for c, u in enumerate(single.law)), Poly(n)) for i, component in enumerate(problem.f)]
    paid = Poly.quadratic(game.Q2) + poly.dot(single.law, single.law) * game.s2
    transport = paid + poly.dot(solution.V2.gradient(), closed)
    assert transport.truncate(4).max_abs() <= 1e-9 * solution.V2.max_abs()


def test_zero_sum_game_gives_opposite_value_functions():
    n = 4
    game = games.model_game(n, weights="S")
    penalty = 2.0 * riccati.smallest_penalty(game.A, game.B1, game.B2, game.Q1, game.r1)
    saddle = riccati.zero_sum_solution(game.A, game.B1, game.B2, game.Q1, game.r1, penalty)
    zero_sum = games.zero_sum_version(game, penalty)
    q1, q2 = quadratic_forms(zero_sum)
    solution = nashtaylor.taylor_nash(cubic_drift(game), zero_sum, saddle, -saddle, 4, q1=q1, q2=q2)
    assert (solution.V1 + solution.V2).max_abs() <= 1e-9 * solution.V1.max_abs()
    e1, _ = nashtaylor.nash_residuals(cubic_drift(game), zero_sum, q1, q2, solution.V1, solution.V2)
    assert e1.truncate(4).max_abs() <= 1e-9 * solution.V1.max_abs()


def test_block_operator_at_degree_two_is_the_derivative_of_the_coupled_riccati_equations():
    n = 3
    game = games.model_game(n, weights="L", s1=0.4)
    pair = games.nash_by_replies(game)[0]
    rng = np.random.default_rng(4004)
    d1, d2 = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    d1, d2 = d1 + d1.T, d2 + d2.T
    step = 1e-6
    plus = games.nash_residuals(game, pair.P1 + step * d1, pair.P2 + step * d2)
    minus = games.nash_residuals(game, pair.P1 - step * d1, pair.P2 - step * d2)
    exponents = poly.forms_of_degree(n, 2)
    operator = nashtaylor.block_operator(game, pair.P1, pair.P2, 2)
    image = operator @ np.concatenate([poly.coefficients_on(Poly.quadratic(d1), exponents), poly.coefficients_on(Poly.quadratic(d2), exponents)])
    for index, (up, down) in enumerate(zip(plus, minus)):
        expected = poly.coefficients_on(Poly.quadratic((up - down) / (2 * step)), exponents)
        assert np.allclose(image[index * len(exponents) : (index + 1) * len(exponents)], expected, atol=1e-6 * np.abs(expected).max())


@pytest.mark.parametrize("degree, radii, defect_order, value_order, slack", [(2, (0.1, 0.2), 6, 4, 0.6), (4, (0.4, 0.8), 10, 6, 1.2)])
def test_gain_from_deviating_falls_with_the_predicted_power_of_the_radius(degree, radii, defect_order, value_order, slack):
    """Player 1 re-optimizes against player 2's fixed polynomial law from two states on one ray.

    For the odd model truncated at even degree k, the best-reply value
    differs from the truncated polynomial at order k + 2 and the gain from
    deviating is of order 2 k + 2. At degree four the gain is above the
    accuracy of the reference only for radii that are not small, where the
    observed power is somewhat below its limit; hence the wider slack.
    """
    n = 2
    game = games.model_game(n, weights="S")
    model = galerkin.make_model(n, kappa=1.0)
    pair = games.nash_by_replies(game)[0]
    solution = nashtaylor.taylor_nash(cubic_drift(game), game, pair.P1, pair.P2, degree)
    reply = valuefn.with_feedback(valuefn.model_problem(model, game.B1, game.Q1, game.r1), game.B2, solution.law2, weight_on_other=game.s1)
    horizon = trajectories.horizon_for(reply, pair.P1, decades=8)
    direction = np.array([0.8, 0.6])
    defects, value_errors = [], []
    for radius in radii:
        x0 = radius * direction
        best = trajectories.solve_optimal(reply, x0, horizon, pair.P1, tol=1e-10).value
        own = trajectories.closed_loop_cost(reply, lambda x: np.array([u(x) for u in solution.law1]), x0, horizon, pair.P1)
        defects.append(own - best)
        value_errors.append(abs(solution.V1(x0) - best))
    assert defects[0] > 0 and defects[1] > 0
    ratio = np.log(radii[1] / radii[0])
    assert abs(np.log(defects[1] / defects[0]) / ratio - defect_order) < slack
    assert abs(np.log(value_errors[1] / value_errors[0]) / ratio - value_order) < 1.1


def test_norm_bounds_behind_the_weak_coupling_condition():
    """In the tensor norm, |L(M)| <= k |M| and |L(A)^(-1)| <= 1 / (k rate) when A + A' <= -2 rate."""
    rng = np.random.default_rng(4004)
    n = 3
    m = rng.normal(size=(n, n))
    skew = rng.normal(size=(n, n))
    a = -np.diag(rng.uniform(0.5, 3.0, size=n)) + 2.0 * (skew - skew.T)
    rate = -np.linalg.eigvalsh((a + a.T) / 2).max()
    for k in (2, 3, 5):
        exponents = poly.forms_of_degree(n, k)
        lie_m = nashtaylor.in_tensor_norm(poly.lie_matrix(m, exponents).toarray(), exponents)
        lie_a = nashtaylor.in_tensor_norm(poly.lie_matrix(a, exponents).toarray(), exponents)
        assert np.linalg.norm(lie_m, 2) <= k * np.linalg.norm(m, 2) * (1 + 1e-12)
        assert np.linalg.svd(lie_a, compute_uv=False).min() >= k * rate * (1 - 1e-12)


def test_tensor_norm_is_the_frobenius_norm_of_the_symmetric_tensor():
    rng = np.random.default_rng(4004)
    n, k = 3, 3
    tensor = rng.normal(size=(n,) * k)
    symmetric = sum(np.transpose(tensor, axes) for axes in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]) / 6
    exponents = poly.forms_of_degree(n, k)
    coefficients = np.zeros(len(exponents))
    index = {tuple(row): position for position, row in enumerate(exponents.tolist())}
    for i in range(n):
        for j in range(n):
            for l in range(n):
                key = [0] * n
                for variable in (i, j, l):
                    key[variable] += 1
                coefficients[index[tuple(key)]] += symmetric[i, j, l]
    assert abs(np.linalg.norm(nashtaylor.tensor_weights(exponents) * coefficients) - np.linalg.norm(symmetric)) < 1e-12


@pytest.mark.parametrize("weights", ["S", "L"])
def test_weak_coupling_condition_bounds_the_inverse_at_every_degree(weights):
    n = 4
    game = games.model_game(n, weights=weights)
    pair = games.nash_by_replies(game)[0]
    check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
    assert check.holds
    # The bound is stated in the coordinates in which the rate was measured; test it with the identity.
    closed, m12, m21 = nashtaylor.coupling_matrices(game, pair.P1, pair.P2)
    rate = -np.linalg.eigvalsh((closed + closed.T) / 2).max()
    a, b = np.linalg.norm(m12, 2), np.linalg.norm(m21, 2)
    if rate > 0 and a * b < rate**2:
        for k in (2, 4, 6):
            exponents = poly.forms_of_degree(n, k)
            operator = nashtaylor.in_tensor_norm(nashtaylor.block_operator(game, pair.P1, pair.P2, k).toarray(), exponents, blocks=2)
            bound = (1 + max(a, b) / rate) / ((1 - a * b / rate**2) * k * rate)
            assert 1.0 / np.linalg.svd(operator, compute_uv=False).min() <= np.sqrt(2.0) * bound


@pytest.mark.parametrize("weights", ["S", "L", "F"])
def test_inverse_bound_holds_in_the_coordinates_of_the_coupling_check(weights):
    n = 4
    game = games.model_game(n, weights=weights)
    pair = games.nash_by_replies(game)[0]
    check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
    assert check.holds
    h = nashtaylor.weight_matrix(game, pair.P1, pair.P2, check)
    for k in (2, 3, 4, 6):
        measured = nashtaylor.inverse_norm(game, pair.P1, pair.P2, k, h)
        assert measured <= check.inverse_bound(k) * (1 + 1e-9)
        assert measured > 0.01 * check.inverse_bound(k)


def test_alternating_replies_on_polynomial_laws_reach_the_coupled_expansion():
    """A second route to the same polynomials: one-controller expansions, alternated.

    The error falls by a constant factor per sweep, close to the spectral
    radius of the linearized sweep and below the weak-coupling ratio.
    """
    from pdegames import nashstudy

    result = nashstudy.reply_iteration(4, "S", degree=4, sweeps=12)
    final = result["history"][-1]
    for key in ("V1_degree_2", "V2_degree_2", "V1_degree_4", "V2_degree_4"):
        assert final[key] < 1e-10
    quadratic = result["factors"]["degree_2"]
    assert abs(quadratic["observed_factor"] - quadratic["spectral_radius"]) < 0.1 * quadratic["spectral_radius"]
    for factor in result["factors"].values():
        assert factor["spectral_radius"] < result["weak_coupling_ratio"] < 1.0


def test_quantities_of_the_weak_coupling_condition_settle_under_refinement():
    from pdegames import nashstudy

    rows = [nashstudy.coupling_under_refinement(n, "S") for n in (4, 8, 16)]
    for row in rows:
        assert row["ratio"] < 1.0 and row["rate"] > 0.0
        # The constant of the bound on the inverse block operators, written out.
        expected = (1.0 + max(row["norm_m12"], row["norm_m21"]) / row["rate"]) / ((1.0 - row["ratio"]) * row["rate"])
        assert row["Lambda"] == pytest.approx(expected, rel=1e-12)
        assert row["rate"] <= -row["spectral_abscissa"] + 1e-12
        assert row["smallest_weight_1"] == pytest.approx(1.0)
    # The state weight of player 2 is positive definite for a small number of modes and degenerates quickly.
    assert rows[0]["smallest_weight_2"] > 1e-5 > rows[1]["smallest_weight_2"] > 0.0
    for name in ("ratio", "rate", "Lambda"):
        assert rows[2][name] == pytest.approx(rows[1][name], rel=1e-3)
