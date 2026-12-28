"""Tests of the value-function layer on one controller.

The validation problem is one controller with both actuators, the state
weight of the first player and unit control weight. Four routes are
compared: the Taylor expansion, optimal trajectories, least squares on
trajectory data, and a grid solver on two states.
"""

import numpy as np
import pytest

from pdegames import galerkin, games, gridhjb, poly, trajectories, valuefn
from pdegames.poly import Poly
from pdegames.riccati import care


def validation_problem(n, kappa):
    model = galerkin.make_model(n, kappa=kappa)
    q1, _ = galerkin.state_weights(n)
    b = np.hstack([model.B1, model.B2])
    problem = valuefn.model_problem(model, b, q1, 1.0)
    p = care(model.A, b, q1, 1.0)
    return model, problem, p, trajectories.horizon_for(problem, p)


def ensemble_states(n, scale, count, seed):
    sigma = np.sqrt(np.diag(galerkin.ensemble_covariance(n, 2.0)))
    return scale * sigma * np.random.default_rng(seed).normal(size=(count, n)), sigma


# ---------------------------------------------------------------------- polynomial algebra
def test_polynomial_algebra_matches_pointwise_evaluation():
    rng = np.random.default_rng(4004)
    n = 3
    exps = poly.total_degree_set(n, 0, 3)
    p = Poly.from_arrays(exps, rng.normal(size=len(exps)))
    q = Poly.from_arrays(exps, rng.normal(size=len(exps)))
    x = rng.normal(size=(7, n))
    assert np.allclose((p * q)(x), p(x) * q(x))
    assert np.allclose((p + q * 2.0 - 1.0)(x), p(x) + 2.0 * q(x) - 1.0)
    assert np.allclose(poly.product_part(p, q, 4)(x), (p * q).part(4)(x))
    step = 1e-6
    for i in range(n):
        shift = np.zeros(n)
        shift[i] = step
        assert np.allclose(p.derivative(i)(x), (p(x + shift) - p(x - shift)) / (2 * step), atol=1e-7)
    gradients = poly.monomial_gradients(exps, x)
    coefficients = p.arrays()[1]
    direct = np.column_stack([p.derivative(i)(x) for i in range(n)])
    assert np.allclose(np.einsum("pvm,m->pv", gradients, poly.coefficients_on(p, exps)), direct)
    assert len(coefficients) == len(exps)


def test_lie_matrix_is_the_derivative_along_a_linear_field():
    rng = np.random.default_rng(4004)
    n, degree = 3, 4
    matrix = rng.normal(size=(n, n))
    exps = poly.forms_of_degree(n, degree)
    form = Poly.from_arrays(exps, rng.normal(size=len(exps)))
    image = Poly.from_arrays(exps, poly.lie_matrix(matrix, exps) @ poly.coefficients_on(form, exps))
    x = rng.normal(size=(5, n))
    direct = sum(form.derivative(i)(x) * (x @ matrix[i]) for i in range(n))
    assert np.allclose(image(x), direct)


def test_index_sets():
    n = 5
    full = poly.total_degree_set(n, 2, 4)
    cross = poly.hyperbolic_cross_set(n, 2, 4)
    assert len(poly.forms_of_degree(n, 2)) == 15
    assert len(full) == 15 + 35 + 70
    # The default level keeps everything up to degree three and the quartic monomials in at most two variables.
    kept = {tuple(row) for row in cross.tolist()}
    for row in full.tolist():
        expected = sum(row) <= 3 or sum(1 for power in row if power) <= 2
        assert (tuple(row) in kept) == expected
    assert len(poly.hyperbolic_cross_set(n, 2, 4, level=15)) == len(full)


def test_cubic_polynomials_match_the_projection():
    n = 5
    model = galerkin.make_model(n, kappa=0.7)
    cubic = valuefn.cubic_polynomials(n, 0.7)
    x = np.random.default_rng(4004).normal(size=(6, n))
    assert np.allclose(np.column_stack([c(x) for c in cubic]), -0.7 * galerkin.cubic_projection(x), atol=1e-12)
    problem = valuefn.model_problem(model, model.B1, np.eye(n), 1.0)
    polynomial_drift = np.column_stack([component(x) for component in problem.f])
    assert np.allclose(polynomial_drift, problem.drift(x), atol=1e-12)
    # Jacobian and second-derivative evaluators against the polynomial data.
    point, costate = x[0], x[1]
    step = 1e-6
    jacobian = np.column_stack([(problem.drift((point + step * e)[None])[0] - problem.drift((point - step * e)[None])[0]) / (2 * step) for e in np.eye(n)])
    assert np.allclose(problem.jacobian(point), jacobian, atol=1e-7)
    contracted = valuefn.poly_hessian(poly.dot([Poly(n, {(0,) * n: float(v)}) for v in costate], problem.f), point)
    assert np.allclose(problem.curvature(point, costate), contracted, atol=1e-10)


# ---------------------------------------------------------------------- Taylor expansion
@pytest.mark.parametrize("n", [2, 8])
def test_taylor_of_the_linear_model_is_the_riccati_solution(n):
    _, problem, p, _ = validation_problem(n, 0.0)
    taylor = valuefn.taylor_value(problem, 4)
    assert taylor.V.degree() == 2
    assert np.allclose(valuefn.quadratic_matrix(taylor.V), p, rtol=0, atol=1e-12 * np.abs(p).max())


@pytest.mark.parametrize("n, degree", [(2, 6), (4, 6), (8, 4)])
def test_taylor_polynomial_solves_the_equation_up_to_its_degree(n, degree):
    _, problem, _, _ = validation_problem(n, 1.0)
    taylor = valuefn.taylor_value(problem, degree)
    residual = valuefn.hjb_residual(problem, taylor.V)
    assert residual.truncate(degree).max_abs() <= 1e-7 * taylor.V.max_abs()
    assert residual.part(degree + 2).max_abs() > 0
    assert taylor.V.part(3).max_abs() == 0 and taylor.V.part(4).max_abs() > 0
    # The cubic term removes energy, so the quartic correction lowers the cost of a uniform state.
    assert taylor.V.part(4)(np.eye(n)[0]) < 0


def test_reply_problem_at_degree_two_is_the_linear_best_reply():
    n = 6
    game = games.model_game(n, weights="S", s1=0.5)
    model = galerkin.make_model(n, kappa=0.0)
    k2 = np.random.default_rng(4004).normal(size=(1, n)) * 0.3 + game.B2.T @ care(game.A, game.B2, game.Q2, game.r2) / game.r2
    gain, value = games.best_reply(game, 1, k2)
    base = valuefn.model_problem(model, game.B1, game.Q1, game.r1)
    law = [Poly.linear(-row) for row in k2]
    reply = valuefn.with_feedback(base, game.B2, law, weight_on_other=game.s1)
    taylor = valuefn.taylor_value(reply, 3)
    assert np.allclose(taylor.P, value, atol=1e-8 * np.abs(value).max())
    x = np.random.default_rng(1).normal(size=(4, n))
    assert np.allclose(taylor.control(x), -x @ gain.T, atol=1e-8 * np.abs(gain).max())
    assert np.allclose(reply.drift(x), x @ (game.A - game.B2 @ k2).T, atol=1e-12)
    assert np.allclose(reply.jacobian(x[0]), game.A - game.B2 @ k2, atol=1e-12)


# ---------------------------------------------------------------------- optimal trajectories
@pytest.mark.parametrize("n", [2, 8])
def test_trajectories_of_the_linear_model_give_the_riccati_value(n):
    _, problem, p, horizon = validation_problem(n, 0.0)
    states, _ = ensemble_states(n, 0.5, 2, 2002)
    for x0 in states:
        trajectory = trajectories.solve_optimal(problem, x0, horizon, p)
        assert abs(trajectory.value - x0 @ p @ x0) <= 1e-7 * (x0 @ p @ x0)
        assert np.allclose(trajectory.gradient, 2 * p @ x0, atol=1e-7 * np.linalg.norm(p @ x0))
        along = np.einsum("ki,ij,kj->k", trajectory.states, p, trajectory.states)
        assert np.allclose(trajectory.cost_to_go, along, atol=1e-7 * along[0])


def test_costate_is_the_gradient_and_the_riccati_sweep_gives_the_hessian():
    n = 2
    _, problem, p, horizon = validation_problem(n, 1.0)
    x0 = np.array([0.5, -0.3])
    trajectory = trajectories.solve_optimal(problem, x0, horizon, p, tol=1e-9)
    step = 1e-4
    gradient = np.zeros(n)
    hessian = np.zeros((n, n))
    for i in range(n):
        shift = np.zeros(n)
        shift[i] = step
        plus = trajectories.solve_optimal(problem, x0 + shift, horizon, p, tol=1e-9)
        minus = trajectories.solve_optimal(problem, x0 - shift, horizon, p, tol=1e-9)
        gradient[i] = (plus.value - minus.value) / (2 * step)
        hessian[:, i] = (plus.gradient - minus.gradient) / (2 * step)
    assert np.allclose(trajectory.gradient, gradient, rtol=1e-5)
    sweep = trajectories.value_hessians(problem, trajectory, p, at=np.array([0.0, 0.5]))
    assert np.allclose(sweep[0], hessian, rtol=1e-4, atol=1e-4 * np.abs(hessian).max())
    # Late on the trajectory the state is small and the Hessian is close to that of the Taylor polynomial.
    taylor = valuefn.taylor_value(problem, 6)
    late = trajectory.interpolant(0.5)[:n]
    assert np.allclose(sweep[1], valuefn.poly_hessian(taylor.V, late), rtol=2e-2, atol=2e-2 * np.abs(p).max())


def test_backward_integration_from_the_stable_manifold_agrees_with_the_boundary_value_problem():
    n = 2
    _, problem, p, horizon = validation_problem(n, 1.0)
    for angle in (0.3, 2.0, 4.1):
        endpoint = 1e-5 * np.array([np.cos(angle), np.sin(angle)])
        back = trajectories.backward_from_manifold(problem, p, endpoint, radius=0.8)
        start = back.states[0]
        assert np.linalg.norm(start) > 0.5
        forward = trajectories.solve_optimal(problem, start, horizon, p)
        assert abs(back.cost_to_go[0] - forward.value) <= 1e-5 * forward.value
        assert np.allclose(back.costates[0], forward.gradient, rtol=1e-4, atol=1e-5 * np.linalg.norm(forward.gradient))


# ---------------------------------------------------------------------- least squares
def test_regression_on_the_linear_model_returns_the_riccati_solution():
    n = 4
    _, problem, p, horizon = validation_problem(n, 0.0)
    states, _ = ensemble_states(n, 0.5, 8, 1001)
    data = trajectories.collect(problem, states, horizon, p, min_norm=1e-3, per_trajectory=40)
    assert len(data["failed"]) == 0
    exps = poly.even_degree_only(poly.total_degree_set(n, 2, 4))
    fit, info = valuefn.fit_value(data["points"], data["values"], data["gradients"], exps)
    assert info["rank"] == info["unknowns"]
    assert np.abs(valuefn.quadratic_matrix(fit) - p).max() <= 1e-7 * np.abs(p).max()
    sigma = np.sqrt(np.diag(galerkin.ensemble_covariance(n, 2.0)))
    forms = poly.forms_of_degree(n, 4)
    quartic = poly.coefficients_on(fit.part(4), forms) * np.prod(sigma**forms, axis=1) * 0.5**2
    assert np.abs(quartic).max() <= 1e-6 * np.abs(p).max()


@pytest.mark.parametrize("n, count", [(2, 12), (4, 30)])
def test_regression_and_taylor_coefficients_agree_near_the_origin(n, count):
    _, problem, p, horizon = validation_problem(n, 1.0)
    scale = 0.15
    states, sigma = ensemble_states(n, scale, count, 1001)
    data = trajectories.collect(problem, states, horizon, p, min_norm=1e-3 * scale, per_trajectory=40)
    assert len(data["failed"]) == 0
    exps = poly.even_degree_only(poly.total_degree_set(n, 2, 4))
    fit, info = valuefn.fit_value(data["points"], data["values"], data["gradients"], exps)
    assert info["rank"] == info["unknowns"]
    taylor = valuefn.taylor_value(problem, 4)
    for degree, tolerance in ((2, 1e-3), (4, 5e-2)):
        forms = poly.forms_of_degree(n, degree)
        weights = np.prod(sigma**forms, axis=1)
        fitted = poly.coefficients_on(fit.part(degree), forms) * weights
        expanded = poly.coefficients_on(taylor.V.part(degree), forms) * weights
        assert np.linalg.norm(fitted - expanded) <= tolerance * np.linalg.norm(expanded)


def test_fit_with_hessians_reproduces_a_known_polynomial():
    rng = np.random.default_rng(4004)
    n = 3
    exps = poly.total_degree_set(n, 2, 4)
    target = Poly.from_arrays(exps, rng.normal(size=len(exps)))
    x = rng.normal(size=(12, n))
    gradient = np.column_stack([target.derivative(i)(x) for i in range(n)])
    hessian = np.array([valuefn.poly_hessian(target, point) for point in x])
    fit, info = valuefn.fit_value(x, None, None, exps, hessians=hessian)
    # Hessians alone determine every coefficient of degree at least two.
    assert np.allclose(poly.coefficients_on(fit, exps), poly.coefficients_on(target, exps), atol=1e-8)
    fit, info = valuefn.fit_value(x, target(x), gradient, exps, hessians=hessian)
    assert np.allclose(poly.coefficients_on(fit, exps), poly.coefficients_on(target, exps), atol=1e-8)
    assert info["relative_residual_hessians"] < 1e-9


def test_closed_loop_cost_of_the_fitted_law_is_close_to_the_optimal_cost():
    n = 2
    _, problem, p, horizon = validation_problem(n, 1.0)
    scale = 0.6
    states, _ = ensemble_states(n, scale, 12, 1001)
    data = trajectories.collect(problem, states, horizon, p, min_norm=1e-3 * scale, per_trajectory=40)
    fit, _ = valuefn.fit_value(data["points"], data["values"], data["gradients"], poly.even_degree_only(poly.total_degree_set(n, 2, 4)))
    law = valuefn.feedback_from_value(problem, fit)
    held_out, _ = ensemble_states(n, scale, 5, 2002)
    gain = problem.B.T @ p / problem.r
    for x0 in held_out:
        optimal = trajectories.solve_optimal(problem, x0, horizon, p).value
        fitted = trajectories.closed_loop_cost(problem, lambda x: np.array([u(x) for u in law]), x0, horizon, p)
        linear = trajectories.closed_loop_cost(problem, lambda x: -gain @ x, x0, horizon, p)
        assert -1e-7 * optimal <= fitted - optimal <= 1e-3 * optimal
        # No feedback law can do better than the optimal trajectory.
        assert linear >= optimal * (1 - 1e-7)
    errors = trajectories.polynomial_errors(problem, fit, held_out, horizon, p)
    assert errors["value"].max() < 2e-2 and errors["gradient"].max() < 5e-2


# ---------------------------------------------------------------------- grid solver
def test_grid_solver_agrees_with_trajectories_and_with_the_taylor_polynomial():
    n = 2
    _, problem, p, horizon = validation_problem(n, 1.0)
    coarse = gridhjb.solve_on_grid(problem, 2.0, 50)
    fine = gridhjb.solve_on_grid(problem, 2.0, 100)
    assert coarse.last_change < 1e-8 and fine.last_change < 1e-8
    assert fine.clipped_nodes == 0
    points = np.array([[0.3, 0.2], [-0.5, 0.4], [0.8, -0.6], [0.1, 0.9], [1.0, 1.0]])
    exact = np.array([trajectories.solve_optimal(problem, x, horizon, p).value for x in points])
    # First order in the mesh width: the error halves when the mesh is halved.
    ratio = (coarse(points) - exact) / (fine(points) - exact)
    assert np.all((ratio > 1.7) & (ratio < 2.4))
    combined = gridhjb.extrapolated(coarse, fine, points)
    assert np.all(np.abs(combined - exact) <= 2e-2 * exact)
    near = np.array([[0.3, 0.2], [-0.25, 0.3], [0.0, 0.4], [0.35, -0.15]])
    taylor = valuefn.taylor_value(problem, 6)
    assert np.all(np.abs(gridhjb.extrapolated(coarse, fine, near) - taylor.V(near)) <= 2e-2 * taylor.V(near))
