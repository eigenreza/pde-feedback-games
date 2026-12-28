"""Tests of the game with one state, where the feedback Nash equilibrium is known exactly.

The exact solution is checked against the coupled equations themselves and
against the general expansion code. The gain from deviating is computed in
two independent ways. The exact radius of convergence is checked against
the growth of the coefficients at a high order.
"""

import warnings

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

from pdegames import games, nashtaylor, onestate
from pdegames.poly import Poly


@pytest.fixture(scope="module")
def game_s():
    return onestate.from_model("S")


def coupled_residuals(g, x, d1, d2):
    """E_1 and E_2 of the coupled equations with V_1'(x) = d1 and V_2'(x) = d2."""
    f = g.a * x - g.kappa * x**3
    e1 = g.q1 * x * x + d1 * f - g.b1**2 * d1**2 / (4 * g.r1) - g.b2**2 * d1 * d2 / (2 * g.r2) + g.s1 * g.b2**2 * d2**2 / (4 * g.r2**2)
    e2 = g.q2 * x * x + d2 * f - g.b2**2 * d2**2 / (4 * g.r2) - g.b1**2 * d1 * d2 / (2 * g.r1) + g.s2 * g.b1**2 * d1**2 / (4 * g.r1**2)
    return e1, e2


@pytest.mark.parametrize("weights", ["S", "L", "F"])
def test_exact_gradients_solve_the_coupled_equations(weights):
    g = onestate.from_model(weights)
    for x in (0.1, 0.5, 1.0, 1.2):
        d1, d2 = onestate.exact_gradients(g, x)
        e1, e2 = coupled_residuals(g, x, d1, d2)
        assert abs(e1) <= 1e-10 * max(1.0, abs(d1)) and abs(e2) <= 1e-10 * max(1.0, abs(d2))
    # At the origin the branch is the stored equilibrium of the linearization.
    d1, d2 = onestate.exact_gradients(g, 1e-4)
    assert d1 == pytest.approx(2e-4 * g.p1, rel=1e-6) and d2 == pytest.approx(2e-4 * g.p2, rel=1e-6)


def test_coefficients_agree_with_the_general_expansion(game_s):
    g = game_s
    game = games.model_game(1, weights="S")
    pair = games.nash_by_replies(game)[0]
    drift = [Poly.linear(game.A[0]) + Poly(1, {(3,): -g.kappa})]
    solution = nashtaylor.taylor_nash(drift, game, pair.P1, pair.P2, 10, conditioning=False)
    v = onestate.value_coefficients(g, 10)
    for degree in range(2, 11):
        for index, value in enumerate((solution.V1, solution.V2)):
            general = value.part(degree).terms.get((degree,), 0.0)
            assert general == pytest.approx(v[index, degree], rel=1e-9, abs=1e-12)


def test_series_reproduces_the_exact_solution_inside_the_radius(game_s):
    g = game_s
    v = onestate.value_coefficients(g, 120)
    powers = np.arange(121)
    for x in (0.3, 0.6, 0.9):
        series = [float(np.sum(powers[1:] * v[i, 1:] * x ** (powers[1:] - 1))) for i in range(2)]
        exact = onestate.exact_gradients(g, x)
        assert series[0] == pytest.approx(exact[0], rel=1e-8)
        assert series[1] == pytest.approx(exact[1], rel=1e-8)


@pytest.mark.parametrize("degree, player", [(2, 1), (2, 2), (4, 1), (4, 2)])
def test_gain_from_the_cost_identity_equals_the_difference_of_costs(game_s, degree, player):
    row = onestate.deviation_gain(game_s, degree, player, 0.8)
    assert row["gain"] > 0.0
    assert row["cost"] - row["reply_cost"] == pytest.approx(row["gain"], rel=1e-5)


def test_orders_of_the_gain_and_of_the_cost_excess(game_s):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        for degree in (2, 4, 6):
            small, large = (onestate.deviation_gain(game_s, degree, 1, x0) for x0 in (0.1, 0.2))
            gain_order = np.log(large["gain"] / small["gain"]) / np.log(2.0)
            excess_order = np.log(abs(large["cost"] - large["polynomial"]) / abs(small["cost"] - small["polynomial"])) / np.log(2.0)
            # The model is odd: the residual has the order p = degree + 2, the gain 2 (p - 1), the cost excess p.
            assert gain_order == pytest.approx(2 * degree + 2, abs=0.1)
            assert excess_order == pytest.approx(degree + 2, abs=0.05)


@pytest.mark.parametrize("player", [1, 2])
def test_leading_coefficients_for_the_linear_laws(game_s, player):
    x0 = 0.02
    row = onestate.deviation_gain(game_s, 2, player, x0)
    assert row["gain"] / x0**6 == pytest.approx(onestate.leading_gain_degree_two(game_s, player), rel=2e-3)
    assert (row["cost"] - row["polynomial"]) / x0**4 == pytest.approx(onestate.leading_cost_excess_degree_two(game_s, player), rel=2e-3)


def test_block_operator_of_one_state_is_explicit(game_s):
    g = game_s
    game = games.model_game(1, weights="S")
    pair = games.nash_by_replies(game)[0]
    for degree in (2, 3, 6):
        matrix = nashtaylor.block_operator(game, pair.P1, pair.P2, degree).toarray()
        expected = degree * np.array([[g.closed_loop, -g.m12], [-g.m21, g.closed_loop]])
        assert np.allclose(matrix, expected, rtol=1e-12)
    assert g.determinant > 0 and g.closed_loop < 0


@pytest.mark.parametrize("weights", ["S", "L"])
def test_exact_radius_agrees_with_coefficient_growth(weights):
    g = onestate.from_model(weights)
    radius = onestate.exact_radius(g)
    c = onestate.drift_series(g, 600)
    # Coefficients near a branch point of square-root type decay like m^(-3/2) rho^(-m).
    m = 599
    estimate = np.abs(c[:, m]) ** (-1.0 / m) / m ** (1.5 / m)
    assert estimate.max() == pytest.approx(radius["drift_radius"], rel=2e-2)
    assert radius["radius"] == pytest.approx(np.sqrt(radius["drift_radius"] / g.kappa))
    # A singular drift that lies closer to a belongs to another solution: the branch is regular there.
    for other in onestate.singular_drifts(g):
        if other["distance"] < radius["drift_radius"] * (1 - 1e-9):
            p1, p2 = onestate.follow_branch(g, other["alpha"], steps=2000)
            assert abs(onestate.branch_determinant(g, other["alpha"], p1, p2)) > 1e-2 * abs(g.determinant)
            assert abs(p1 - other["p1"]) + abs(p2 - other["p2"]) > 1e-2 * (abs(p1) + abs(p2))


@pytest.mark.parametrize("weights", ["S", "L", "F"])
def test_singular_drifts_come_in_mirror_pairs(weights):
    g = onestate.from_model(weights)
    drifts = onestate.singular_drifts(g)
    assert 2 <= len(drifts) <= 8 and len(drifts) % 2 == 0
    for point in drifts:
        e1, e2 = onestate.riccati_residuals(g, point["alpha"], point["p1"], point["p2"])
        assert max(abs(e1), abs(e2), abs(onestate.branch_determinant(g, point["alpha"], point["p1"], point["p2"]))) <= 1e-7
        assert any(abs(point["alpha"] + other["alpha"]) <= 1e-6 for other in drifts)


def test_guaranteed_radius_is_below_the_exact_one_and_bounds_the_coefficients(game_s):
    g = game_s
    bound = onestate.majorant_radius(g)
    assert 0.0 < bound["radius"] < onestate.exact_radius(g)["radius"]
    # The majorant recursion of the convergence proof, evaluated with the constants of one state.
    top = 60
    v = np.abs(onestate.value_coefficients(g, top)).max(axis=0)
    a = np.arange(top + 1) * v
    majorant = np.zeros(top + 1)
    majorant[2] = a[2]
    for k in range(3, top + 1):
        linear = majorant[k - 2] * abs(g.kappa) if k >= 4 else 0.0
        products = sum(majorant[j] * majorant[k + 2 - j] for j in range(3, k))
        majorant[k] = bound["Lambda"] * (linear + bound["beta"] * products)
        assert a[k] <= majorant[k] * (1 + 1e-9) + 1e-300
    # Its growth rate matches the radius computed from the discriminant.
    rate = (majorant[top] / majorant[top - 2]) ** -0.5
    assert rate == pytest.approx(bound["radius"], rel=0.1)


def test_branch_continues_on_the_real_axis_or_ends_at_the_radius():
    # Weights S: the nearest singular drifts are a complex pair and the exact solution continues on the real axis.
    g = onestate.from_model("S")
    radius = onestate.exact_radius(g)
    assert abs(radius["drift"].imag) > 0.1
    d1, d2 = onestate.exact_gradients(g, 2.0)
    assert max(abs(e) for e in coupled_residuals(g, 2.0, d1, d2)) <= 1e-10
    # Weights L: the nearest singular drift is real; two real solutions meet there and the branch ends.
    g = onestate.from_model("L")
    radius = onestate.exact_radius(g)
    assert abs(radius["drift"].imag) <= 1e-9
    onestate.exact_gradients(g, radius["radius"] * 0.999)
    with pytest.raises(ValueError):
        onestate.exact_gradients(g, radius["radius"] * 1.01)


@pytest.mark.parametrize("weights", ["S", "L", "F"])
def test_decay_rates_of_the_stabilizing_solutions_are_the_positive_roots_of_one_quartic(weights):
    """Without cross weights the decay rate l of every solution satisfies one quartic, and at most three roots count.

    With P = S1 p1, R = S2 p2 and l = P + R - a the two Riccati equations read
    P^2 - 2 l P + S1 q1 = 0 and R^2 - 2 l R + S2 q2 = 0, which gives
    ((a - l)^2 - 2 l^2 + S1 q1 + S2 q2)^2 = 4 (l^2 - S1 q1)(l^2 - S2 q2).
    """
    g = onestate.from_model(weights)
    assert g.s1 == 0.0 and g.s2 == 0.0
    c1, c2 = g.S1 * g.q1, g.S2 * g.q2
    inner = np.poly1d([-1.0, -2.0 * g.a, g.a**2 + c1 + c2])
    quartic = inner * inner - 4.0 * np.poly1d([1.0, 0.0, -c1]) * np.poly1d([1.0, 0.0, -c2])
    assert quartic.order == 4
    assert quartic.c[1] / quartic.c[0] == pytest.approx(-4.0 * g.a / 3.0)
    positive = sorted(r.real for r in quartic.r if abs(r.imag) < 1e-9 and r.real > 0.0)
    solutions = onestate.stabilizing_solutions(g)
    rates = sorted(-s.closed_loop for s in solutions)
    assert len(solutions) == 3
    assert len(positive) == 3
    assert rates == pytest.approx(positive, rel=1e-8)


@pytest.mark.parametrize("weights", ["S", "L", "F"])
def test_the_branch_in_the_drift_is_not_a_pair_of_polynomials(weights):
    """Along the branch P (P + 2R - 2 alpha) = S1 q1 and R (R + 2P - 2 alpha) = S2 q2, and the series do not end."""
    g = onestate.from_model(weights)
    for shift in (-0.3, -0.1, 0.0, 0.1):
        alpha = g.a + shift
        p1, p2 = onestate.follow_branch(g, alpha)
        P, R = g.S1 * p1, g.S2 * p2
        assert P * (P + 2.0 * R - 2.0 * alpha) == pytest.approx(g.S1 * g.q1, rel=1e-9)
        assert R * (R + 2.0 * P - 2.0 * alpha) == pytest.approx(g.S2 * g.q2, rel=1e-9)
    series = onestate.drift_series(g, 40)
    assert series.shape == (2, 40)
    assert np.all(np.abs(series[:, -8:]) > 0.0)
