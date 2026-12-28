"""What the weak-coupling condition excludes and what it only fails to cover.

Three examples are checked. A game with diagonal data has a block operator
that is a two by two matrix on every monomial, which gives an exact case of
a singular operator of degree three and a case in which every operator is
invertible while the inverses do not decay. The game with one state has
three stabilizing solutions, and at the middle one the condition fails
while the expansion exists and converges. The guaranteed radius of the
convergence proof is followed under a rescaling of one cost and under
refinement of the model.
"""

import numpy as np
import pytest

from pdegames import galerkin, games, nashstudy, nashtaylor, onestate
from pdegames.poly import Poly, forms_of_degree


def diagonal_game(p2: float = 1.5):
    """Two states, both players act on both: A = diag(1, 2), costs chosen so that P1 = P2 = diag(2, p2)."""
    a = np.diag([1.0, 2.0])
    p = np.diag([2.0, p2])
    # Each mode is a game with one state: 2 (a - p) p - p^2 + q = 0.
    q = np.diag([-(2.0 * (a[i, i] - p[i, i]) * p[i, i] - p[i, i] ** 2) for i in range(2)])
    game = games.Game(A=a, B1=np.eye(2), B2=np.eye(2), Q1=q, Q2=q, r1=1.0, r2=1.0)
    return game, p


def determinant_on(alpha, closed, m12, m21) -> float:
    return float((alpha @ closed) ** 2 - (alpha @ m12) * (alpha @ m21))


def test_diagonal_game_has_rational_data_and_a_stabilizing_solution():
    game, p = diagonal_game()
    assert np.allclose(np.diag(game.Q1), [8.0, 0.75])
    residual = (game.A - game.S2 @ p).T @ p + p @ (game.A - game.S2 @ p) - p @ game.S1 @ p + game.Q1
    assert np.abs(residual).max() == 0.0
    closed, m12, m21 = nashtaylor.coupling_matrices(game, p, p)
    assert np.allclose(np.diag(closed), [-3.0, -1.0])
    assert np.allclose(np.diag(m12), [2.0, 1.5]) and np.allclose(m21, m12)


@pytest.mark.parametrize("degree", [2, 3, 4, 5])
def test_block_operator_of_a_diagonal_game_is_two_by_two_on_every_monomial(degree):
    game, p = diagonal_game()
    closed, m12, m21 = (np.diag(m) for m in nashtaylor.coupling_matrices(game, p, p))
    exponents = forms_of_degree(2, degree)
    count = len(exponents)
    operator = nashtaylor.block_operator(game, p, p, degree).toarray()
    expected = np.zeros_like(operator)
    for index, alpha in enumerate(exponents):
        expected[index, index] = expected[count + index, count + index] = alpha @ closed
        expected[index, count + index] = -(alpha @ m12)
        expected[count + index, index] = -(alpha @ m21)
    assert np.allclose(operator, expected, atol=1e-13)


def test_operator_of_degree_three_is_singular_while_degree_two_is_not():
    game, p = diagonal_game()
    closed, m12, m21 = (np.diag(m) for m in nashtaylor.coupling_matrices(game, p, p))
    values = {tuple(alpha): determinant_on(alpha, closed, m12, m21) for k in (2, 3) for alpha in forms_of_degree(2, k)}
    assert values[(2, 0)] == 20.0 and values[(1, 1)] == 3.75 and values[(0, 2)] == -5.0
    assert values[(1, 2)] == 0.0
    assert all(value != 0.0 for alpha, value in values.items() if alpha != (1, 2))
    second = nashtaylor.block_operator(game, p, p, 2).toarray()
    third = nashtaylor.block_operator(game, p, p, 3).toarray()
    assert np.linalg.svd(second, compute_uv=False).min() > 0.4
    singular = np.linalg.svd(third, compute_uv=False)
    assert singular[-1] < 1e-13 and singular[-2] > 1.0
    # The kernel is spanned by the pair (x1 x2^2, -x1 x2^2).
    exponents = [tuple(alpha) for alpha in forms_of_degree(2, 3)]
    kernel = np.zeros(2 * len(exponents))
    kernel[exponents.index((1, 2))] = 1.0
    kernel[len(exponents) + exponents.index((1, 2))] = -1.0
    assert np.abs(third @ kernel).max() < 1e-13


def test_a_cubic_term_in_one_cost_leaves_the_equations_of_degree_three_without_solution():
    game, p = diagonal_game()
    exponents = [tuple(alpha) for alpha in forms_of_degree(2, 3)]
    third = nashtaylor.block_operator(game, p, p, 3).toarray()
    # With f linear and q_1 = x'Qx + x1 x2^2 the right-hand side is -(x1 x2^2, 0).
    rhs = np.zeros(2 * len(exponents))
    rhs[exponents.index((1, 2))] = -1.0
    solution, *_ = np.linalg.lstsq(third, rhs, rcond=None)
    assert np.linalg.norm(third @ solution - rhs) > 0.5
    # The same term in both costs gives a solvable system with a solution that is not unique.
    rhs[len(exponents) + exponents.index((1, 2))] = -1.0
    solution, *_ = np.linalg.lstsq(third, rhs, rcond=None)
    assert np.linalg.norm(third @ solution - rhs) < 1e-12


def test_inverses_do_not_decay_when_the_determinant_changes_sign_on_an_edge():
    # P = diag(2, sqrt 2): the determinant vanishes on the edge at t = (3 + sqrt 2) / 7, which is irrational.
    game, p = diagonal_game(p2=float(np.sqrt(2.0)))
    closed, m12, m21 = (np.diag(m) for m in nashtaylor.coupling_matrices(game, p, p))
    assert closed.max() < 0.0
    assert determinant_on(np.array([1.0, 0.0]), closed, m12, m21) > 0.0 > determinant_on(np.array([0.0, 1.0]), closed, m12, m21)
    grid = np.linspace(0.0, 1.0, 20001)
    edge = np.array([determinant_on(np.array([1.0 - t, t]), closed, m12, m21) for t in grid])
    slope = np.abs(np.gradient(edge, grid)).max()
    bound = slope / (2.0 * np.abs(closed).min())
    products = []
    for degree in range(2, 61):
        operator = nashtaylor.block_operator(game, p, p, degree).toarray()
        eigenvalues = np.abs(np.linalg.eigvals(operator))
        assert eigenvalues.min() > 0.0
        # Some eigenvalue stays below a number that does not depend on the degree ...
        assert eigenvalues.min() <= bound * (1.0 + 1e-9)
        products.append(degree / eigenvalues.min())
    # ... so the degree times the norm of the inverse is unbounded.
    assert products[-1] > 10.0 * products[0] / 2.0
    assert max(products) >= 60.0 / bound * (1.0 - 1e-9)


@pytest.mark.parametrize("weights", ["S", "L", "F"])
def test_one_state_has_three_stabilizing_solutions_and_the_middle_one_violates_the_condition(weights):
    g = onestate.from_model(weights)
    solutions = onestate.stabilizing_solutions(g)
    assert len(onestate.riccati_solutions(g)) == 4
    assert len(solutions) == 3
    for solution in solutions:
        assert max(abs(e) for e in onestate.riccati_residuals(solution, solution.a, solution.p1, solution.p2)) < 1e-8 * max(solution.p1, solution.p2) ** 2
        assert solution.closed_loop < 0.0 and solution.p1 > 0.0 and solution.p2 > 0.0
    factors = [s.m12 * s.m21 / s.closed_loop**2 for s in solutions]
    assert factors[0] < 1.0 and factors[2] < 1.0 and factors[1] > 3.0
    # The stored equilibrium, reached by alternating replies, is the one with the largest p1.
    assert abs(solutions[2].p1 - g.p1) < 1e-8 * g.p1 and abs(solutions[2].p2 - g.p2) < 1e-6 * g.p2


def test_expansion_at_the_middle_solution_exists_and_converges_although_the_condition_fails():
    g = onestate.stabilizing_solutions(onestate.from_model("S"))[1]
    assert g.m12 * g.m21 / g.closed_loop**2 > 3.0 and g.determinant < 0.0
    radius = onestate.exact_radius(g)
    assert abs(radius["drift"].imag) < 1e-9 and 0.0 < radius["drift"].real < g.a
    # The coefficients of the series grow at the rate that this radius gives.
    growth = onestate.growth_estimates(g, [200, 400])
    assert abs(growth[1]["root_V1"] - radius["radius"]) < 0.05 * radius["radius"]
    assert abs(growth[1]["ratio_V1"] - radius["radius"]) < abs(growth[0]["ratio_V1"] - radius["radius"])
    # Inside the radius the series satisfies both coupled equations.
    x = 0.6 * radius["radius"]
    p1, p2 = onestate.follow_branch(g, g.a - g.kappa * x * x)
    assert max(abs(e) for e in onestate.riccati_residuals(g, g.a - g.kappa * x * x, p1, p2)) < 1e-9 * max(p1, p2) ** 2


@pytest.mark.parametrize("weights", ["S", "L"])
def test_rescaling_one_cost_keeps_the_game_and_improves_the_guaranteed_radius(weights):
    g = onestate.from_model(weights)
    plain = onestate.majorant_radius(g)
    best = onestate.best_majorant_radius(g)
    scaled = onestate.rescaled(g, best["factor"])
    assert abs(scaled.closed_loop - g.closed_loop) < 1e-12
    assert abs(scaled.m12 * scaled.m21 - g.m12 * g.m21) < 1e-12 * abs(g.m12 * g.m21)
    assert max(abs(e) for e in onestate.riccati_residuals(scaled, scaled.a, scaled.p1, scaled.p2)) < 1e-9 * max(scaled.p1, scaled.p2) ** 2
    assert plain["radius"] < best["radius"] < onestate.exact_radius(g)["radius"]
    # The smallest constant of the inverse bound over the rescalings is 1 / ((1 - sqrt(theta)) |a_c|).
    theta = g.m12 * g.m21 / g.closed_loop**2
    balanced = onestate.majorant_radius(onestate.rescaled(g, float(np.sqrt(abs(g.m12 / g.m21)))))
    assert abs(balanced["Lambda"] - 1.0 / ((1.0 - np.sqrt(theta)) * abs(g.closed_loop))) < 1e-10
    assert balanced["Lambda"] <= plain["Lambda"]


@pytest.mark.parametrize("weights", ["S", "L"])
def test_guaranteed_radius_for_one_mode_is_the_one_state_formula(weights):
    game = games.model_game(1, weights=weights)
    pair = games.nash_by_replies(game)[0]
    check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
    cubic = -galerkin.quartic_tensor(1)
    g = onestate.from_model(weights)
    for h in (np.eye(1), 4.0 * np.eye(1), nashtaylor.weight_matrix(game, pair.P1, pair.P2, check)):
        found = nashtaylor.guaranteed_radius(game, pair.P1, pair.P2, cubic, h, check)
        assert abs(found["radius"] - onestate.majorant_radius(g)["radius"]) < 1e-10
    best = nashtaylor.best_guaranteed_radius(game, pair.P1, pair.P2, cubic, np.eye(1), check)
    assert abs(best["radius"] - onestate.best_majorant_radius(g)["radius"]) < 1e-7


def test_guaranteed_radius_shrinks_and_the_cubic_term_grows_under_refinement():
    rows = [nashstudy.coupling_under_refinement(n, "S") for n in (1, 2, 4, 8)]
    radii = [row["best_guaranteed_radius"] for row in rows]
    norms = [row["cubic_norm"] for row in rows]
    assert all(later < earlier for earlier, later in zip(radii, radii[1:]))
    assert all(later > 2.0 * earlier for earlier, later in zip(norms, norms[1:]))
    assert all(row["guaranteed_radius"] <= row["best_guaranteed_radius"] * (1.0 + 1e-9) for row in rows)
    # The forms of the expansion stay below the majorant: its radius is a lower bound for the growth of the forms.
    game = games.model_game(2, weights="S")
    pair = games.nash_by_replies(game)[0]
    solution = nashtaylor.taylor_nash(nashstudy.cubic_drift(game, 1.0), game, pair.P1, pair.P2, 12, conditioning=False)
    for degree in (4, 8, 12):
        exponents, coefficients = solution.V1.part(degree).arrays()
        size = float(np.linalg.norm(nashtaylor.tensor_weights(exponents) * coefficients))
        assert size * rows[1]["guaranteed_radius"] ** degree < 2.0 * np.linalg.norm(pair.P1)


def test_gain_from_the_reply_expansion_agrees_with_the_difference_of_two_costs():
    radius = 0.4
    result = nashstudy.gain_by_reply_expansion(2, "S", degrees=(2,), reply_degrees=(8,), radii=(radius,), count=3)
    directions = nashstudy.held_out_directions(2, 2.0, 3)
    for row in result["rows"]:
        task = (2, "S", 1.0, 2, row["player"], radius, row["state"], tuple(radius * directions[row["state"]]), 1e-10, 8.0)
        reference = nashstudy.defect_task(task)
        difference = reference["cost"] - reference["best"]
        assert abs(row["gain_8"] - difference) < 2e-3 * difference


def test_a_case_that_runs_out_of_memory_in_a_worker_is_repeated_alone(monkeypatch):
    tasks = [("a",), ("b",), ("c",)]
    rows = [{"cost": 1.0}, {"out_of_memory": True}, {"cost": 3.0}]
    seen = []

    def run(task):
        seen.append(task)
        return {"cost": 2.0}

    assert nashstudy.repeat_marked(rows, tasks, run=run) == 1
    assert seen == [("b",)]
    assert rows == [{"cost": 1.0}, {"cost": 2.0}, {"cost": 3.0}]
    assert nashstudy.repeat_marked(rows, tasks, run=run) == 0

    def no_memory(task):
        raise MemoryError

    monkeypatch.setattr(nashstudy, "defect_task", no_memory)
    assert nashstudy.guarded_defect_task(tasks[0]) == {"out_of_memory": True}


def test_gain_from_the_reply_expansion_has_the_predicted_orders_without_cancellation():
    result = nashstudy.gain_by_reply_expansion(2, "S", degrees=(2, 4), reply_degrees=(8, 10), radii=(0.05, 0.1, 0.2), count=3)
    for entry in result["summary"]:
        expected = 6.0 if entry["degree"] == 2 else 10.0
        # The order is asymptotic: terms of higher degree move it by a few hundredths at these radii.
        for line in entry["radii"][1:]:
            assert abs(line["order_10"] - expected) < 0.1
            assert abs(line["largest_gain_8"] - line["largest_gain_10"]) < 1e-2 * line["largest_gain_10"]


def test_gain_from_truncations_of_a_convergent_expansion_falls_geometrically_in_the_degree():
    g = onestate.from_model("S")
    radius = onestate.exact_radius(g)["radius"]
    x0 = 0.4
    gains = [onestate.deviation_gain(g, degree, 1, x0)["gain"] for degree in (2, 4, 6, 8)]
    assert all(gain > 0.0 for gain in gains)
    # Two more degrees multiply the gain by about (x0 / radius)^4, up to a factor that grows slowly.
    for earlier, later in zip(gains, gains[1:]):
        assert later < 4.0 * (x0 / radius) ** 4 * earlier


def test_residuals_of_all_truncated_pairs_obey_one_bound_inside_the_domain_of_convergence():
    from numpy.polynomial import polynomial as npoly

    g = onestate.from_model("S")
    inner = 0.8 * onestate.exact_radius(g)["radius"]
    circle = inner * np.exp(2j * np.pi * np.arange(720) / 720)
    series = onestate.drift_series(g, 21)
    alpha = np.array([g.a, 0.0, -g.kappa])
    residuals, largest = {}, {}
    for degree in range(2, 42, 2):
        # V_i' = 2 x h_i with h_i the Taylor polynomial of p_i(a - kappa x^2) of degree k - 2.
        h = []
        for i in range(2):
            coefficients = np.zeros(degree - 1)
            coefficients[::2] = series[i, : degree // 2] * (-g.kappa) ** np.arange(degree // 2)
            h.append(coefficients)
        h1h2 = npoly.polymul(h[0], h[1])
        bracket = npoly.polyadd(2.0 * npoly.polymul(alpha, h[0]), -g.S1 * npoly.polymul(h[0], h[0]))
        bracket = npoly.polyadd(bracket, -2.0 * g.S2 * h1h2)
        bracket = npoly.polyadd(bracket, g.s1 / g.r2 * g.S2 * npoly.polymul(h[1], h[1]))
        bracket[0] += g.q1
        residuals[degree] = np.concatenate([[0.0, 0.0], bracket])
        largest[degree] = float(np.max(np.abs(npoly.polyval(circle, residuals[degree]))))
    bound = max(largest.values())
    # The truncations converge on the complex ball, so the bound is set by the low degrees.
    assert largest[40] < largest[2]
    points = np.linspace(0.02, 0.499, 60) * inner
    for degree, residual in residuals.items():
        # The residual starts above the degree of the pair; what is left below is rounding.
        assert np.max(np.abs(residual[: degree + 1])) < 1e-9 * bound
        residual = residual.copy()
        residual[: degree + 1] = 0.0
        values = np.abs(npoly.polyval(points, residual))
        slopes = np.abs(npoly.polyval(points, npoly.polyder(residual)))
        assert np.all(values <= 1.001 * bound * (points / inner) ** (degree + 1))
        assert np.all(slopes <= 1.001 * 4 * degree * bound * points**degree / inner ** (degree + 1))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_control_that_takes_the_state_out_of_the_ball_pays_for_crossing_the_shell(seed):
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)
    a = np.array([[1.0, 0.4], [-0.3, 0.5]])
    b1 = np.array([1.0, 0.5])
    feedback2 = np.outer(np.array([0.3, 1.0]), np.array([0.8, 1.5]))
    q1 = np.array([[1.0, 0.2], [0.2, 0.6]])
    r1, delta = 0.7, 0.5
    c0 = float(np.linalg.eigvalsh(q1)[0])
    # |A x - B2 K2 x - |x|^2 x| <= L |x| on the ball of radius delta.
    lipschitz = float(np.linalg.norm(a - feedback2, 2)) + delta**2
    threshold = min(c0 / (16 * lipschitz), r1 * lipschitz / (4 * float(b1 @ b1))) * delta**2

    def crossing_cost(amplitude, frequency, phase, x0):
        def control(t):
            return amplitude * (1.0 + 0.5 * np.sin(frequency * t + phase))

        def field(t, z):
            x = z[:2]
            u = control(t)
            return np.concatenate([(a - feedback2) @ x - (x @ x) * x + b1 * u, [x @ q1 @ x + r1 * u * u]])

        def leaves(t, z):
            return float(np.linalg.norm(z[:2])) - delta

        leaves.terminal = True
        solution = solve_ivp(field, (0.0, 200.0), np.concatenate([x0, [0.0]]), events=leaves, rtol=1e-9, atol=1e-12)
        return (solution.y[2, -1], True) if solution.t_events[0].size else (solution.y[2, -1], False)

    left = 0
    for amplitude in (0.05, 0.2, 1.0, 5.0, 40.0, 400.0):
        for _ in range(4):
            direction = rng.standard_normal(2)
            x0 = 0.2 * delta * direction / np.linalg.norm(direction)
            sign = rng.choice([-1.0, 1.0])
            cost, crossed = crossing_cost(sign * amplitude, rng.uniform(0.0, 5.0), rng.uniform(0.0, 6.0), x0)
            if crossed:
                left += 1
                # The cost collected before the state first reaches the sphere already exceeds the bound.
                assert cost >= threshold
    assert left >= 12
