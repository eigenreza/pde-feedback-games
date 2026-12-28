"""Tests of the expansion of the leader's cost under a committed law with cubic terms."""

import numpy as np

from pdegames import commitstudy, cubiclaw, galerkin, games, nashstudy
from pdegames.committed import CommittedProblem
from pdegames.poly import Poly


def model_case(n=4, modes=4):
    game = games.model_game(n, weights="S")
    covariance = galerkin.ensemble_covariance(n, 2.0)
    problem = CommittedProblem(game, covariance, modes=modes)
    best = problem.minimize(problem.restrict(games.nash_by_replies(game)[0].K1))
    return game, covariance, problem, best


def test_quadratic_part_is_the_cost_matrix_of_the_linear_problem():
    game, covariance, problem, best = model_case()
    for kappa in (0.0, 1.0):
        expansion = cubiclaw.leader_expansion(nashstudy.cubic_drift(game, kappa), game, cubiclaw.linear_law(best.K), 4)
        evaluation = problem.evaluate(best.K)
        variances = np.diag(covariance)
        assert abs(cubiclaw.gaussian_mean(expansion.V1.part(2), variances) - evaluation.leader_cost) < 1e-9 * evaluation.leader_cost
        assert abs(cubiclaw.gaussian_mean(expansion.V2.part(2), variances) - evaluation.follower_cost) < 1e-9 * evaluation.follower_cost
        if kappa == 0.0:
            assert expansion.V1.part(4).max_abs() < 1e-10


def test_one_state_slope_in_the_cubic_coefficient_vanishes_at_stationary_gains():
    # With one state and u1 = -K x + c x^3, V1 of degree four is -c b1 (rho (a - z) + P z / w) / (2 w) x^4,
    # and the bracket
    # is proportional to the derivative of the leader's cost with respect to z.
    for data in ((1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0), (0.7, 1.3, 0.8, 2.0, 0.05, 0.5, 2.0), (-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)):
        a, b1, b2, q1, q2, r1, r2 = data
        one = np.ones((1, 1))
        game = games.Game(a * one, b1 * one, b2 * one, q1 * one, q2 * one, r1, r2, 0.0, 0.0)
        drift = [Poly.linear(np.array([a]))]
        monomial = cubiclaw.cubic_monomials(1, 1)
        rho, c = r1 / b1**2, b2**2 * q2 / r2
        for point in commitstudy.scalar_stationary_points(*data):
            gain = np.array([[point["leader_gain"]]])
            assert abs(cubiclaw.cubic_sensitivity(drift, game, gain, np.array([1.0]), monomial)[0]) < 1e-10
        for z in (-2.0, 0.3, 1.7):
            gain = np.array([[(a - z) / b1]])
            w = np.sqrt(z * z + c)
            cost_matrix = (q1 + rho * (a - z) ** 2) / (2 * w)
            # E[x^4] = 3 for a standard normal variable.
            expected = -3.0 * b1 * (rho * (a - z) + cost_matrix * z / w) / (2 * w)
            assert abs(cubiclaw.cubic_sensitivity(drift, game, gain, np.array([1.0]), monomial)[0] - expected) < 1e-9 * (1 + abs(expected))


def test_slope_in_the_cubic_coefficients_does_not_depend_on_the_cubic_drift():
    game, covariance, _, best = model_case()
    variances = np.diag(covariance)
    monomials = cubiclaw.cubic_monomials(game.n, 2, variances)
    slopes = [cubiclaw.cubic_sensitivity(nashstudy.cubic_drift(game, kappa), game, best.K, variances, monomials) for kappa in (0.0, 1.0)]
    assert np.abs(slopes[0]).max() > 1e-3
    assert np.abs(slopes[0] - slopes[1]).max() < 1e-9 * np.abs(slopes[0]).max()


def test_sixth_order_model_reproduces_direct_expansions():
    game, covariance, _, best = model_case()
    variances = np.diag(covariance)
    cuts = np.array([2.0, 2.0, np.inf, np.inf])
    monomials = cubiclaw.cubic_monomials(game.n, 2, variances)
    drift = nashstudy.cubic_drift(game, 1.0)
    model = cubiclaw.cubic_model(drift, game, best.K, variances, monomials, cuts)
    rng = np.random.default_rng(7)
    for _ in range(3):
        c = rng.normal(size=len(monomials))
        law = cubiclaw.linear_law(best.K)[0]
        for value, monomial in zip(c, monomials):
            law = law + monomial * float(value)
        parts = cubiclaw.averaged_parts(cubiclaw.leader_expansion(drift, game, [law], 6).V1, variances, 6, cuts)
        for eps in (0.2, 0.5):
            direct = sum(eps**k * v for k, v in parts.items())
            assert abs(model.cost(c, eps) - direct) < 1e-9 * abs(direct)


def test_sixth_order_model_depends_on_the_cubic_drift_as_the_lemma_says():
    """With the drift kappa times a fixed cubic: H and l4 do not change, l6 and J4 are multiples of kappa, J6 of kappa squared."""
    game, covariance, _, best = model_case()
    variances = np.diag(covariance)
    cuts = np.array([2.0, 2.0, np.inf, np.inf])
    monomials = cubiclaw.cubic_monomials(game.n, 2, variances)
    without, one, more = (
        cubiclaw.cubic_model(nashstudy.cubic_drift(game, kappa), game, best.K, variances, monomials, cuts) for kappa in (0.0, 1.0, 2.5)
    )

    def differ(a, b):
        return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())

    for model in (without, more):
        assert differ(model.H, one.H) < 1e-9
        assert differ(model.g, one.g) < 1e-9
        assert differ(model.j2, one.j2) < 1e-12
    assert without.j4 == 0.0 and without.j6 == 0.0 and np.abs(without.h).max() < 1e-9 * np.abs(one.h).max()
    assert differ(more.h, 2.5 * one.h) < 1e-9
    assert differ(more.j4, 2.5 * one.j4) < 1e-9
    assert differ(more.j6, 2.5**2 * one.j6) < 1e-9
    # For the linear equation the relative gain of the model is the same at every scale.
    formula = -without.g @ np.linalg.solve(without.H, without.g) / (4.0 * without.j2)
    for eps in (0.1, 0.4):
        c = without.best(eps)
        gain = (without.cost(c, eps) - without.cost(0.0 * c, eps)) / without.cost(0.0 * c, eps)
        assert abs(gain - formula) < 1e-9 * abs(formula)


def test_moments_of_the_restricted_normal_variable():
    rng = np.random.default_rng(11)
    z = rng.normal(size=4_000_000)
    z = z[np.abs(z) <= 2.0]
    for order in (2, 4, 6):
        assert abs(cubiclaw._moment(order, 1.0, 2.0) - float(np.mean(z**order))) < 0.02 * cubiclaw._moment(order, 1.0, 2.0)
        assert abs(cubiclaw._moment(order, 0.25, 2.0) - 0.25 ** (order // 2) * cubiclaw._moment(order, 1.0, 2.0)) < 1e-12
    assert cubiclaw._moment(4, 2.0) == 12.0 and cubiclaw._moment(3, 2.0, 2.0) == 0.0


def test_polynomial_of_the_expansion_agrees_with_the_simulated_cost_near_the_origin():
    game, covariance, _, best = model_case()
    variances = np.diag(covariance)
    monomials = cubiclaw.cubic_monomials(game.n, 2, variances)
    law = [cubiclaw.linear_law(best.K)[0] + monomials[0] * 3.0 - monomials[2] * 5.0]
    expansion = cubiclaw.leader_expansion(nashstudy.cubic_drift(game, 1.0), game, law, 6)
    direction = np.sqrt(variances) * np.array([1.0, -0.7, 0.5, 0.2])
    errors = []
    for radius in (0.1, 0.2):
        check = cubiclaw.simulation_check(galerkin.make_model(game.n, kappa=1.0), game, expansion, radius * direction[None, :], replies=1)
        errors.append(abs(check["simulated"][0] - check["predicted"][0]))
        assert errors[-1] < 1e-4 * check["simulated"][0]
        assert abs(check["follower_relative_gain_from_deviating"][0]) < 1e-5
    # The polynomial of degree six leaves an error of degree eight.
    assert errors[1] / errors[0] > 2.0**6
