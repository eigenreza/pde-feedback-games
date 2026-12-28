"""Checks of the Riccati tools, the game solvers and the committed-feedback problem."""

import numpy as np
import pytest

from pdegames import galerkin, games, riccati
from pdegames.committed import CommittedProblem


def small_game(s1=0.0, s2=0.0):
    """A two-state game with one unstable direction for each actuator."""
    return games.Game(
        A=np.array([[1.0, 0.3], [0.0, 0.5]]),
        B1=np.array([[1.0], [0.2]]),
        B2=np.array([[0.1], [1.0]]),
        Q1=np.eye(2),
        Q2=np.diag([0.2, 1.0]),
        r1=0.5,
        r2=0.8,
        s1=s1,
        s2=s2,
    )


def ensembles(n):
    return [galerkin.ensemble_covariance(n, s) for s in (2, 1, 0)]


# ---------------------------------------------------------------------- Riccati tools
def test_stabilizing_gain_and_newton_kleinman_match_the_library():
    for n in (4, 16, 32):
        game = games.model_game(n)
        gain = riccati.stabilizing_gain(game.A, game.B1)
        assert riccati.is_stable(game.A - game.B1 @ gain)
        reference = riccati.care(game.A, game.B1, game.Q1, game.r1)
        own, solves = riccati.newton_kleinman(game.A, game.B1, game.Q1, game.r1)
        assert solves < 40
        assert np.abs(own - reference).max() <= 1e-8 * np.abs(reference).max()
        assert riccati.riccati_residual(game.A, game.B1, game.Q1, game.r1, own) < 1e-9


def test_game_riccati_agrees_with_the_library_for_a_definite_problem():
    game = games.model_game(8)
    reference = riccati.care(game.A, game.B1, game.Q1, game.r1)
    assert np.abs(riccati.game_riccati(game.A, game.S1, game.Q1) - reference).max() < 1e-8


def test_smallest_penalty_separates_solvable_from_unsolvable():
    game = games.model_game(8)
    penalty = riccati.smallest_penalty(game.A, game.B1, game.B2, game.Q1, game.r1)
    riccati.zero_sum_solution(game.A, game.B1, game.B2, game.Q1, game.r1, penalty)
    with pytest.raises(riccati.NoStabilizingSolution):
        riccati.zero_sum_solution(game.A, game.B1, game.B2, game.Q1, game.r1, 0.99 * penalty)


# ---------------------------------------------------------------------- feedback Nash
@pytest.mark.parametrize("n", [2, 8, 16])
def test_three_routes_to_feedback_nash_agree(n):
    game = small_game(0.3, 0.2) if n == 2 else games.model_game(n)
    by_replies, _ = games.nash_by_replies(game)
    assert games.residual_norm(game, by_replies.P1, by_replies.P2) < 1e-9
    assert riccati.is_stable(by_replies.closed_loop(game))
    by_lyapunov, _ = games.nash_by_lyapunov_iteration(game, by_replies.K1 * 1.05, by_replies.K2 * 0.95)
    assert np.abs(by_lyapunov.K1 - by_replies.K1).max() < 1e-7 * np.abs(by_replies.K1).max()
    start = riccati.care(game.A, game.B1, game.Q1, game.r1), riccati.care(game.A, game.B2, game.Q2, game.r2)
    p1, p2, _, residual = games.nash_newton(game, *start)
    assert residual < 1e-10


def test_nash_jacobian_is_the_derivative_of_the_residuals():
    game = small_game(0.3, 0.2)
    rng = np.random.default_rng(4004)
    p1, p2, d1, d2 = (riccati.symmetrize(m) for m in rng.standard_normal((4, 2, 2)))
    step = 1e-6
    plus = games.nash_residuals(game, p1 + step * d1, p2 + step * d2)
    minus = games.nash_residuals(game, p1 - step * d1, p2 - step * d2)
    numeric = np.concatenate([((a - b) / (2 * step)).ravel(order="F") for a, b in zip(plus, minus)])
    exact = games.nash_jacobian(game, p1, p2) @ np.concatenate([d1.ravel(order="F"), d2.ravel(order="F")])
    assert np.abs(numeric - exact).max() < 1e-7


def test_cost_matrices_of_the_nash_pair_are_its_value_matrices():
    game = games.model_game(8)
    pair, _ = games.nash_by_replies(game)
    again = games.cost_matrices(game, pair.K1, pair.K2)
    assert np.abs(again.P1 - pair.P1).max() < 1e-8
    assert np.abs(again.P2 - pair.P2).max() < 1e-8


# ---------------------------------------------------------------------- anchors
@pytest.mark.parametrize("n", [2, 8])
def test_team_anchor_on_every_route(n):
    """When both players pay the same cost, every concept returns the centralized regulator."""
    base = small_game() if n == 2 else games.model_game(n)
    game = games.team_version(base)
    central, value = games.team(base)
    nash, _ = games.nash_by_replies(game, k1=central.K1 * 0.9)
    assert np.abs(nash.K1 - central.K1).max() < 1e-7 * np.abs(central.K1).max()
    assert np.abs(nash.K2 - central.K2).max() < 1e-7 * np.abs(central.K2).max()
    assert np.abs(nash.P1 - value).max() < 1e-8 * np.abs(value).max()
    for sigma0 in ensembles(game.n):
        problem = CommittedProblem(game, sigma0)
        at_team = problem.evaluate(central.K1)
        assert np.abs(at_team.K2 - central.K2).max() < 1e-7 * np.abs(central.K2).max()
        assert abs(at_team.leader_cost - np.trace(value @ sigma0)) < 1e-8 * np.trace(value @ sigma0)
        assert problem.scaled_gradient_norm(at_team, problem.factor_at(central.K1)) < 1e-7
        found = problem.minimize(central.K1 * 0.8)
        assert found.converged
        assert abs(found.leader_cost - at_team.leader_cost) < 1e-8 * at_team.leader_cost


@pytest.mark.parametrize("n", [2, 8])
def test_zero_sum_anchor_on_every_route(n):
    """When the follower pays the negative of the leader's cost, commitment gives the saddle point."""
    base = small_game() if n == 2 else games.model_game(n)
    penalty = 4.0 * riccati.smallest_penalty(base.A, base.B1, base.B2, base.Q1, base.r1)
    saddle = riccati.zero_sum_solution(base.A, base.B1, base.B2, base.Q1, base.r1, penalty)
    game = games.zero_sum_version(base, penalty)
    k_saddle = base.B1.T @ saddle / base.r1
    p1, p2, _, residual = games.nash_newton(game, saddle, -saddle)
    assert residual < 1e-10
    assert np.abs(p1 - saddle).max() < 1e-8 and np.abs(p2 + saddle).max() < 1e-8
    rng = np.random.default_rng(4004)
    for sigma0 in ensembles(game.n):
        problem = CommittedProblem(game, sigma0)
        at_saddle = problem.evaluate(k_saddle)
        assert abs(at_saddle.leader_cost - np.trace(saddle @ sigma0)) < 1e-8 * np.trace(saddle @ sigma0)
        assert problem.scaled_gradient_norm(at_saddle, problem.factor_at(k_saddle)) < 1e-6
        for _ in range(10):
            other = problem.evaluate(k_saddle * (1 + 0.1 * rng.standard_normal(k_saddle.shape)))
            if other is not None:
                assert np.abs(other.P1 + other.P2).max() < 1e-7 * np.abs(other.P1).max()
                assert np.linalg.eigvalsh(other.P1 - saddle).min() > -1e-8


# ---------------------------------------------------------------------- committed feedback
@pytest.mark.parametrize("n", [2, 8])
def test_gradient_against_central_differences(n):
    game = small_game(0.3, 0.2) if n == 2 else games.model_game(n, theta=0.7, s1=0.2)
    rng = np.random.default_rng(4004)
    for sigma0 in ensembles(game.n):
        problem = CommittedProblem(game, sigma0)
        nash, _ = games.nash_by_replies(game)
        gain = nash.K1 * (1 + 0.2 * rng.standard_normal(nash.K1.shape))
        exact = problem.gradient(problem.evaluate(gain))
        numeric = np.zeros_like(gain)
        for index in np.ndindex(*gain.shape):
            bump = np.zeros_like(gain)
            bump[index] = 1e-5 * max(1.0, abs(gain[index]))
            numeric[index] = (problem.cost(gain + bump) - problem.cost(gain - bump)) / (2 * bump[index])
        assert np.abs(exact - numeric).max() <= 1e-6 * np.abs(exact).max()


def test_follower_reply_is_unique_and_optimal():
    """The stabilizing Riccati solution is the only one, and the follower's cost is that form plus a square."""
    from itertools import combinations

    game = small_game(0.3, 0.2)
    nash, _ = games.nash_by_replies(game)
    gain = nash.K1 * np.array([[1.3, 0.6]])
    evaluation = CommittedProblem(game, np.eye(2)).evaluate(gain)
    assert evaluation is not None
    p2, k2 = evaluation.P2, evaluation.K2
    assert np.linalg.eigvalsh(p2).min() >= -1e-12
    # Every symmetric solution comes from an invariant subspace of the Hamiltonian matrix; exactly one stabilizes.
    f = game.A - game.B1 @ gain
    s2 = game.B2 @ game.B2.T / game.r2
    weight = game.Q2 + game.s2 * gain.T @ gain
    values, vectors = np.linalg.eig(np.block([[f, -s2], [-weight, -f.T]]))
    stabilizing = []
    for pick in combinations(range(4), 2):
        basis = vectors[:, list(pick)]
        if abs(np.linalg.det(basis[:2])) < 1e-10:
            continue
        solution = basis[2:] @ np.linalg.inv(basis[:2])
        if np.abs(solution.imag).max() > 1e-9 or np.abs(solution - solution.T).max() > 1e-8:
            continue
        solution = solution.real
        residual = f.T @ solution + solution @ f - solution @ s2 @ solution + weight
        assert np.abs(residual).max() < 1e-9 * (1.0 + np.abs(solution).max() ** 2)
        if riccati.is_stable(f - s2 @ solution):
            stabilizing.append(solution)
    assert len(stabilizing) == 1 and np.abs(stabilizing[0] - p2).max() < 1e-8
    # The cost of another stabilizing feedback is the form P2 plus r2 times the integral of |u2 + K2 x|^2.
    rng = np.random.default_rng(4004)
    for _ in range(5):
        other = k2 + 0.3 * rng.standard_normal(k2.shape)
        closed = f - game.B2 @ other
        if not riccati.is_stable(closed):
            continue
        cost = riccati.lyapunov(closed, weight + game.r2 * other.T @ other)
        square = riccati.lyapunov(closed, game.r2 * (other - k2).T @ (other - k2))
        assert np.abs(cost - p2 - square).max() < 1e-9
        assert np.linalg.eigvalsh(cost - p2).min() >= -1e-10


def test_gradient_with_one_controller_is_the_regulator_gradient():
    """Without a second input the second term of the gradient vanishes and the first is the known formula."""
    base = small_game()
    game = games.Game(A=base.A, B1=base.B1, B2=np.zeros_like(base.B2), Q1=base.Q1, Q2=base.Q2, r1=base.r1, r2=base.r2)
    sigma0 = np.diag([1.0, 0.4])
    gain = game.B1.T @ riccati.care(game.A, game.B1, game.Q1, game.r1) / game.r1
    gain = gain * np.array([[1.1, 1.3]])
    closed = game.A - game.B1 @ gain
    assert riccati.is_stable(closed)
    p1 = riccati.lyapunov(closed, game.Q1 + game.r1 * gain.T @ gain)
    x = riccati.lyapunov(closed.T, sigma0)
    known = 2.0 * (game.r1 * gain - game.B1.T @ p1) @ x
    problem = CommittedProblem(game, sigma0)
    evaluation = problem.evaluate(gain)
    assert evaluation is not None and np.abs(evaluation.K2).max() == 0.0
    assert abs(evaluation.leader_cost - np.trace(p1 @ sigma0)) < 1e-10
    assert np.abs(problem.gradient(evaluation) - known).max() < 1e-9 * np.abs(known).max()


def test_reply_to_the_nash_gain_is_the_nash_gain_and_commitment_does_not_lose():
    game = games.model_game(8)
    nash, _ = games.nash_by_replies(game)
    for sigma0 in ensembles(game.n):
        problem = CommittedProblem(game, sigma0)
        at_nash = problem.evaluate(nash.K1)
        assert np.abs(at_nash.K2 - nash.K2).max() < 1e-8
        assert abs(at_nash.leader_cost - np.trace(nash.P1 @ sigma0)) < 1e-9
        found = problem.minimize(nash.K1)
        assert found.converged
        assert found.leader_cost <= at_nash.leader_cost + 1e-12


def test_scalar_example_of_the_1978_paper():
    """x' = -x + u1 + u2 with equal quadratic costs: the printed gains and cost are reproduced."""
    one = np.array([[1.0]])
    game = games.Game(A=-one, B1=one, B2=one, Q1=one, Q2=one, r1=1.0, r2=1.0)
    nash, _ = games.nash_by_replies(game)
    assert abs(nash.K1[0, 0] - 1 / 3) < 1e-10 and abs(nash.P1[0, 0] - 1 / 3) < 1e-10
    problem = CommittedProblem(game, one)
    found = problem.minimize(nash.K1)
    assert found.converged
    evaluation = problem.evaluate(found.K)
    # Exact solution: the leader's gain is the cube root of 2 minus 1.
    exact_gain = 2.0 ** (1.0 / 3.0) - 1.0
    exact_rate = np.sqrt(2.0 ** (2.0 / 3.0) + 1.0)
    assert abs(found.K[0, 0] - exact_gain) < 1e-7
    assert abs(-evaluation.closed_loop[0, 0] - exact_rate) < 1e-7
    assert abs(evaluation.K2[0, 0] - (exact_rate - 1.0 - exact_gain)) < 1e-7
    assert abs(found.leader_cost - (exact_gain**2 + 1.0) / (2.0 * exact_rate)) < 1e-9
    # The values printed in the paper come from an iteration stopped at 0.1 percent.
    for computed, printed in ((found.K[0, 0], 0.2602), (evaluation.K2[0, 0], 0.3486), (found.leader_cost, 0.3318), (-evaluation.closed_loop[0, 0], 1.6088)):
        assert abs(computed - printed) <= 1.5e-3 * printed


def test_restricted_class_keeps_the_other_entries_zero():
    game = games.model_game(8)
    problem = CommittedProblem(game, galerkin.ensemble_covariance(8, 1), modes=4)
    nash, _ = games.nash_by_replies(game)
    found = problem.minimize(nash.K1)
    assert found.converged
    assert np.all(found.K[:, 4:] == 0.0)
    unrestricted = CommittedProblem(game, galerkin.ensemble_covariance(8, 1)).minimize(nash.K1)
    assert unrestricted.leader_cost <= found.leader_cost + 1e-10
