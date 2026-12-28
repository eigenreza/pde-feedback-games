"""Tests of the experiments on committed feedback and on open-loop data.

The game with one state has a closed form, which the general code must
reproduce. The comparison of open-loop and feedback equilibria is checked
on a team, where the two coincide.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pdegames import commitstudy, galerkin, games, openfit, openloop
from pdegames.committed import CommittedProblem


def scalar_game(a, b1, b2, q1, q2, r1, r2):
    one = np.ones((1, 1))
    return games.Game(a * one, b1 * one, b2 * one, q1 * one, q2 * one, r1, r2, 0.0, 0.0)


@pytest.mark.parametrize("data", [(1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0), (0.7, 1.3, 0.8, 2.0, 0.05, 0.5, 2.0), (-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)])
def test_one_state_formulas_agree_with_the_general_code(data):
    game = scalar_game(*data)
    problem = CommittedProblem(game, np.eye(1))
    a, b1, b2, q1, q2, r1, r2 = data
    c = b2**2 * q2 / r2
    for gain in (-1.5, -0.2, 0.0, 0.4, 2.5):
        z = a - b1 * gain
        evaluation = problem.evaluate(np.array([[gain]]))
        assert abs(evaluation.leader_cost - (q1 + r1 * gain**2) / (2 * np.sqrt(z * z + c))) < 1e-10
        assert abs(evaluation.follower_cost - (r2 / b2**2) * (z + np.sqrt(z * z + c))) < 1e-10
    for point in commitstudy.scalar_stationary_points(*data):
        evaluation = problem.evaluate(np.array([[point["leader_gain"]]]))
        assert abs(evaluation.leader_cost - point["leader_cost"]) < 1e-10
        assert abs(evaluation.follower_cost - point["follower_cost"]) < 1e-10
        assert abs(problem.gradient(evaluation)[0, 0]) < 1e-9
        assert abs(evaluation.K2[0, 0] - point["follower_gain"]) < 1e-9


def test_one_state_example_of_the_literature_has_one_stationary_point():
    points = commitstudy.scalar_stationary_points(-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    assert len(points) == 1 and points[0]["minimum"]
    assert abs(points[0]["leader_gain"] - (2.0 ** (1.0 / 3.0) - 1.0)) < 1e-12


def test_one_state_game_with_a_weak_follower_has_two_minima_and_the_leader_prefers_to_step_back():
    data = (1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0)
    points = commitstudy.scalar_stationary_points(*data)
    assert [p["minimum"] for p in points] == [True, False, True]
    alone, _, back = points
    # In the first minimum the leader's own loop is stable; in the second it is not.
    assert alone["z"] < 0 < back["z"]
    assert back["leader_cost"] < alone["leader_cost"]
    assert back["follower_cost"] > alone["follower_cost"]
    # The descent of the general code finds each of them from its side.
    problem = CommittedProblem(scalar_game(*data), np.eye(1))
    for point, start in ((alone, 3.0), (back, -1.0)):
        found = problem.minimize(np.array([[start]]))
        assert abs(found.K[0, 0] - point["leader_gain"]) < 1e-6
    # Two minima exist exactly when beta < -3 (a c)^(2/3).
    a, c = 1.0, 0.1
    assert 2 * c - a * a - 1.0 < -3 * (a * c) ** (2 / 3)
    assert len(commitstudy.scalar_stationary_points(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)) == 1


def test_for_a_team_the_finite_horizon_limit_is_the_team_optimum_and_not_the_leftmost_subspace():
    """With an unstable plant the open-loop conditions have several stable solutions.

    For a team the equilibria with zero terminal cost tend to the team
    optimum, which is also the feedback Nash pair. The rule that takes the
    leftmost eigenvalues assumes a generic game and selects another solution
    here, so the comparison of this module is not to be used for a team.
    """
    n = 6
    base = games.model_game(n, weights="S")
    game = games.team_version(base)
    covariance = galerkin.ensemble_covariance(n, 2.0)
    team_value = games.team(base)[1]
    finite = openloop.finite_horizon_open_loop_nash(game, horizons=(20.0, 40.0))
    assert np.abs(finite[40.0]["L1"] - team_value).max() < 1e-6 * np.abs(team_value).max()
    assert np.abs(games.nash_by_replies(game)[0].P1 - team_value).max() < 1e-8 * np.abs(team_value).max()
    report = openfit.linear_comparison(game, covariance)
    assert report["open_loop_nash"]["cost_1"] > (1 + 1e-4) * float(np.trace(team_value @ covariance))


def test_expensive_follower_gives_two_equilibria_of_alternating_replies():
    n = 4
    game = games.model_game(n, weights="F")
    pairs = openfit.reply_equilibria(game)
    assert len(pairs) == 2
    for pair in pairs:
        assert games.residual_norm(game, pair.P1, pair.P2) < 1e-8
    alone, shared = pairs
    assert np.sum(np.linalg.eigvals(game.A - game.B1 @ alone.K1).real > 0) == 0
    assert np.sum(np.linalg.eigvals(game.A - game.B1 @ shared.K1).real > 0) == 1
    assert len(openfit.reply_equilibria(games.model_game(n, weights="S"))) == 1


def test_one_state_slope_formula_and_the_ordering_of_the_minima():
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(200):
        a, c, rho, q1 = rng.uniform(0.1, 2.0), rng.uniform(0.02, 2.0), rng.uniform(0.2, 3.0), rng.uniform(0.1, 20.0)
        sigma = rng.uniform(0.0, 2.0)
        z = rng.uniform(-6.0, 6.0, 7)
        h = 1e-6
        numeric = (commitstudy.scalar_leader_cost(z + h, a, c, rho, q1, sigma) - commitstudy.scalar_leader_cost(z - h, a, c, rho, q1, sigma)) / (2 * h)
        assert np.allclose(numeric, commitstudy.scalar_leader_slope(z, a, c, rho, q1, sigma), rtol=1e-6, atol=1e-7)
        # Without a weight on the follower's effort: the largest root exceeds a and is the global minimum.
        beta = 2 * c - a * a - q1 / rho
        roots = np.roots([1.0, 0.0, beta, -2 * a * c])
        real = np.sort(roots[np.abs(roots.imag) < 1e-9].real)
        assert real[-1] > a
        grid = np.linspace(-40.0, 40.0, 160001)
        costs = commitstudy.scalar_leader_cost(grid, a, c, rho, q1)
        assert abs(grid[np.argmin(costs)] - real[-1]) < 1e-3
        two = beta < -3 * (a * a * c * c) ** (1 / 3)
        assert (len(real) == 3) == two
        if two:
            checked += 1
            assert real[0] < real[1] < 0 < a < real[2]
            assert commitstudy.scalar_leader_cost(real[2], a, c, rho, q1) < commitstudy.scalar_leader_cost(real[0], a, c, rho, q1)
    assert checked > 20


def test_one_state_weight_on_the_follower_effort_removes_the_minimum_with_unstable_own_loop():
    rng = np.random.default_rng(6)
    for _ in range(100):
        a, c, rho, q1 = rng.uniform(0.0, 2.0), rng.uniform(0.02, 2.0), rng.uniform(0.2, 3.0), rng.uniform(0.0, 20.0)
        sigma = 1.001 * commitstudy.scalar_effort_weight_bound(a, c, rho, q1) + 1e-12
        z = np.linspace(0.0, 80.0, 40001)
        assert np.all(commitstudy.scalar_leader_slope(z, a, c, rho, q1, sigma) > 0.0)
        assert all(m["z"] < 0.0 for m in commitstudy.scalar_minima(a, c, rho, q1, sigma))


def test_one_state_cost_with_cross_weight_agrees_with_the_general_code():
    one = np.ones((1, 1))
    a, b1, b2, q1, q2, r1, r2, s1 = 0.9, 1.2, 0.7, 2.0, 0.3, 0.8, 1.5, 0.6
    game = games.Game(a * one, b1 * one, b2 * one, q1 * one, q2 * one, r1, r2, s1, 0.0)
    problem = CommittedProblem(game, np.eye(1))
    for gain in (-1.0, 0.0, 0.5, 2.0):
        z = a - b1 * gain
        expected = commitstudy.scalar_leader_cost(z, a, b2**2 * q2 / r2, r1 / b1**2, q1, s1 / b2**2)
        assert abs(problem.evaluate(np.array([[gain]])).leader_cost - expected) < 1e-10


def test_bounds_on_the_gains_in_a_sublevel_set_when_the_leader_pays_for_the_follower_effort():
    """With s1 > 0 the leader's cost c bounds the gain and the follower's gain by 2 c kappa0 / (sigma sqrt(r))."""
    from scipy.linalg import solve_continuous_lyapunov

    from pdegames import galerkin, games
    from pdegames.committed import CommittedProblem

    n = 6
    rng = np.random.default_rng(5)
    for weights, s1 in (("S", 0.5), ("L", 0.1), ("F", 2.0)):
        game = games.model_game(n, weights=weights, s1=s1)
        covariance = galerkin.ensemble_covariance(n, 1.0)
        problem = CommittedProblem(game, covariance, modes=None)
        sigma = np.linalg.eigvalsh(covariance).min()
        q = np.linalg.eigvalsh(game.Q1).min()
        norm = lambda m: np.linalg.norm(m, 2)
        kappa0 = norm(game.A) / np.sqrt(q) + norm(game.B1) / np.sqrt(game.r1) + norm(game.B2) / np.sqrt(game.s1)
        gains = [games.nash_by_replies(game)[0].K1, np.zeros((1, n))] + [rng.normal(size=(1, n)) * scale for scale in (0.3, 1.0, 3.0, 10.0, 30.0)]
        checked = 0
        for gain in gains:
            evaluation = problem.evaluate(gain)
            if evaluation is None:
                continue
            checked += 1
            c = evaluation.leader_cost
            x = solve_continuous_lyapunov(evaluation.closed_loop, -covariance)
            parts = np.trace(game.Q1 @ x) + game.r1 * np.trace(gain @ x @ gain.T) + game.s1 * np.trace(evaluation.K2 @ x @ evaluation.K2.T)
            assert abs(parts - c) < 1e-8 * c
            assert np.linalg.norm(gain) <= 2.0 * c * kappa0 / (sigma * np.sqrt(game.r1))
            assert np.linalg.norm(evaluation.K2) <= 2.0 * c * kappa0 / (sigma * np.sqrt(game.s1))
        assert checked >= 4


def test_costs_with_a_bump_agree_with_integration_in_time():
    """The closed formula for the cost after one jump of the state equals the integrated cost, for laws and for a plan."""
    from scipy.integrate import solve_ivp

    from pdegames import commitstudy, galerkin, games, openloop

    n = 5
    game = games.model_game(n, weights="S")
    x0 = galerkin.profile_coefficients(n, "two-humps")
    g = commitstudy.bump_profile(n, 0.5, 0.05)
    assert abs(np.linalg.norm(commitstudy.bump_profile(48, 0.5, 0.05)) - 1.0) < 1e-6
    pair = games.nash_by_replies(game)[0]
    plan = openloop.announced_plan(game)
    reply = openloop.reply_to_plan(game, 2, plan.F, plan.c1)
    joint, l1, l2 = openloop.costs_of_plan_against_reply(game, plan.F, plan.c1, reply)
    lift = np.vstack([np.eye(n), plan.E])
    planned = openloop.plan_cost_matrices(game, plan)
    for own, both in zip((l1, l2), planned):
        assert abs(x0 @ lift.T @ own @ lift @ x0 - x0 @ both @ x0) < 1e-8 * abs(x0 @ both @ x0)

    def integrated(generator, weights, start, bump):
        size = start.size

        def rhs(_, z):
            w = z[:size]
            return np.concatenate([generator @ w, [w @ weights[0] @ w, w @ weights[1] @ w]])

        first = solve_ivp(rhs, (0.0, 1.0), np.concatenate([start, [0.0, 0.0]]), rtol=1e-11, atol=1e-13).y[:, -1]
        first[:size] += bump
        return solve_ivp(rhs, (1.0, 60.0), first, rtol=1e-11, atol=1e-13).y[size:, -1]

    bump = 0.5 * np.linalg.norm(x0) * g
    closed = pair.closed_loop(game)
    running = (
        game.Q1 + game.r1 * pair.K1.T @ pair.K1 + game.s1 * pair.K2.T @ pair.K2,
        game.Q2 + game.r2 * pair.K2.T @ pair.K2 + game.s2 * pair.K1.T @ pair.K1,
    )
    _, with_bump = commitstudy.costs_with_bump(closed, (pair.P1, pair.P2), x0, 1.0, bump)
    assert np.allclose(with_bump, integrated(closed, running, x0, bump), rtol=1e-7)

    state = np.hstack([np.eye(n), np.zeros((n, 2 * n))])
    u1 = np.hstack([np.zeros((1, n)), plan.c1])
    u2 = -np.hstack([reply.state_gain, reply.plan_gain])
    running = (
        state.T @ game.Q1 @ state + game.r1 * u1.T @ u1 + game.s1 * u2.T @ u2,
        state.T @ game.Q2 @ state + game.r2 * u2.T @ u2 + game.s2 * u1.T @ u1,
    )
    joint_bump = np.concatenate([bump, np.zeros(2 * n)])
    _, with_bump = commitstudy.costs_with_bump(joint, (l1, l2), lift @ x0, 1.0, joint_bump)
    assert np.allclose(with_bump, integrated(joint, running, lift @ x0, joint_bump), rtol=1e-7)


def test_averaged_cost_of_a_bump_is_the_quadratic_term():
    """Over a pair of opposite initial states the extra cost of the bump is the quadratic term alone."""
    from pdegames import commitstudy, galerkin, games

    n = 6
    game = games.model_game(n, weights="S")
    report = commitstudy.disturbance_test(game, 2.0, 2, random_starts=2)
    pair = games.nash_by_replies(game)[0]
    g = commitstudy.bump_profile(n, 0.5, 0.05)
    x0 = galerkin.profile_coefficients(n, "tilt") + 0.3 * galerkin.profile_coefficients(n, "one-hump")
    extra = np.zeros(2)
    for sign in (1.0, -1.0):
        without, with_bump = commitstudy.costs_with_bump(pair.closed_loop(game), (pair.P1, pair.P2), sign * x0, 1.0, 0.5 * np.linalg.norm(x0) * g)
        extra += 0.5 * (np.array(with_bump) - np.array(without))
    expected = 0.25 * (x0 @ x0) * np.array([g @ pair.P1 @ g, g @ pair.P2 @ g])
    assert np.allclose(extra, expected, rtol=1e-10)
    nash = report["feedback_nash"][0]
    total = np.trace(galerkin.ensemble_covariance(n, 2.0))
    assert np.allclose([nash["leader_cost_of_bump"], nash["follower_cost_of_bump"]], 0.25 * total * np.array([g @ pair.P1 @ g, g @ pair.P2 @ g]), rtol=1e-8)
    assert not report["announced_plan"]["bounded_after_bump"] and report["announced_plan_follower_in_feedback_form"]["bounded_after_bump"]


def test_the_set_with_a_price_on_the_follower_effort_differs_from_the_base_set_in_that_price_only():
    """In the set S1 the leader pays for the follower's effort with the follower's own weight."""
    base, priced = games.model_game(8, weights="S"), games.model_game(8, weights="S1")
    assert priced.s1 == priced.r2 == 1.0 and base.s1 == 0.0 and priced.s2 == 0.0
    for name in ("A", "B1", "B2", "Q1", "Q2"):
        assert np.array_equal(getattr(base, name), getattr(priced, name))
    assert (priced.r1, priced.r2) == (base.r1, base.r2)


def test_leader_cost_grows_without_bound_at_a_gain_that_is_not_admissible():
    """Two states: the follower reaches the second state through the coupling 0.7 - k1 only.

    At k1 = 0.7 the second state is unstable and out of the follower's reach, so the gain is not
    admissible. Near it the leader's cost grows like the inverse square of the distance.
    """
    a = np.array([[1.0, 0.0], [0.7, 0.5]])
    game = games.Game(a, np.array([[0.0], [1.0]]), np.array([[1.0], [0.0]]), np.eye(2), np.diag([1.0, 0.5]), 1.0, 1.0, 0.0, 0.0)
    problem = CommittedProblem(game, np.eye(2))
    assert problem.evaluate(np.array([[0.7, 0.0]])) is None
    scaled = []
    for distance in (0.1, 0.03, 0.01, 0.003):
        for side in (1.0, -1.0):
            evaluation = problem.evaluate(np.array([[0.7 - side * distance, 0.0]]))
            scaled.append(evaluation.leader_cost * distance**2)
    assert min(scaled) > 1.0 and max(scaled) < 4.0


# ---------------------------------------------------------------------- claims of the text about the result files
def _result(name):
    path = Path(__file__).resolve().parents[1] / "results" / "commit" / f"{name}.json"
    if not path.exists():
        pytest.skip("the result file is not present")
    return json.loads(path.read_text(encoding="utf-8"))


def _numbers():
    from pdegames import paperfiles

    values = paperfiles.commit_numbers(Path(__file__).resolve().parents[1] / "results")
    if values is None:
        pytest.skip("a result file is missing")
    return values


def _near(minima):
    return next(m for m in minima if m["from_nash"])


@pytest.mark.parametrize("weights", ["S", "L", "F", "S1"])
def test_follower_pays_more_than_in_the_nash_equilibrium_at_every_minimum_found(weights):
    for case in _result(f"minima_{weights}_n32")["cases"]:
        nash = case["feedback_nash"][0]["follower_cost"]
        assert case["minima"]
        for minimum in case["minima"]:
            assert minimum["follower_cost"] > nash


def test_along_the_path_the_follower_pays_more_except_in_the_team_game():
    for tag in ("smooth", "rough"):
        for point in _result(f"alignment_S_n16_m4_{tag}")["path"]:
            nash = point["feedback_nash"][0]["follower_cost"]
            for minimum in point["minima"]:
                if point["theta"] == 0.0 and point["phi"] == 0.0:
                    assert abs(minimum["follower_cost"] - nash) < 1e-6 * nash
                else:
                    assert minimum["follower_cost"] > nash


def test_with_the_price_the_minimum_reached_from_the_nash_gain_is_the_best_found_for_both_players():
    for case in _result("minima_S1_n32")["cases"]:
        near = _near(case["minima"])
        assert near["unstable_without_follower"] == 1
        for minimum in case["minima"]:
            if abs(minimum["leader_cost"] - near["leader_cost"]) < 5e-5 * near["leader_cost"]:
                continue
            assert minimum["leader_cost"] > near["leader_cost"] and minimum["follower_cost"] > near["follower_cost"]


def test_without_the_price_the_best_minimum_found_leaves_unstable_modes_to_the_follower():
    for weights in ("S", "L"):
        for case in _result(f"minima_{weights}_n32")["cases"]:
            if case["ensemble_exponent"] != 2.0 or case["leader_modes"] < 4:
                continue
            near = _near(case["minima"])
            lowest = min(case["minima"], key=lambda m: m["leader_cost"])
            assert near["unstable_without_follower"] == 1
            assert lowest["unstable_without_follower"] >= 2
            assert lowest["leader_cost"] < 0.9 * near["leader_cost"] and lowest["follower_cost"] > 5.0 * near["follower_cost"]


def test_what_the_text_says_about_the_bumps_holds_for_the_quoted_numbers():
    v = {key: float(value) for key, value in _numbers().items() if key.startswith(("b.", "x.", "c.")) and value.replace(".", "", 1).replace("-", "", 1).isdigit()}
    # First bump: the gain reached from the Nash gain keeps its advantage, the best gain found for S loses it.
    for weights in ("S", "S1"):
        assert v[f"b.mid.{weights}.smooth.near.one"] < v[f"b.mid.{weights}.smooth.nash.one"]
    assert v["b.mid.S.smooth.best.one"] > v["b.mid.S.smooth.nash.one"] > v["b.mid.S.smooth.best.before.one"]
    for weights in ("L", "F"):
        assert v[f"b.mid.{weights}.smooth.best.one"] < v[f"b.mid.{weights}.smooth.nash.one"]
    # Second bump: with the smooth ensemble the committed gain costs the leader more than the Nash gain.
    for weights in ("S", "S1", "L"):
        assert v[f"b.far.{weights}.smooth.near.one"] > v[f"b.far.{weights}.smooth.nash.one"]
        assert v[f"b.far.{weights}.smooth.near.before.one"] < v[f"b.far.{weights}.smooth.nash.before.one"]
    for weights in ("S", "S1"):
        assert abs(v[f"b.far.{weights}.rough.near.one"] / v[f"b.far.{weights}.rough.nash.one"] - 1.0) < 2e-3
    # With the price the plan against a reacting follower is hit harder than the committed gain.
    assert v["b.mid.S1.smooth.planfb.one"] > 1.9 * v["b.mid.S1.smooth.planfb.before.one"]
    assert v["b.mid.S1.smooth.near.one"] < 1.1 * v["b.mid.S1.smooth.near.before.one"]
    # Other ensembles: the gain chosen for smooth initial states loses on rough ones, the other keeps a part of its advantage.
    for weights in ("S", "S1"):
        assert v[f"x.{weights}.four.smooth.on.rough.one"] > v[f"x.{weights}.nash.on.rough.one"]
        assert v[f"x.{weights}.four.smooth.on.white.one"] > v[f"x.{weights}.nash.on.white.one"]
        assert v[f"x.{weights}.four.smooth.on.smooth.one"] < v[f"x.{weights}.four.rough.on.smooth.one"] < v[f"x.{weights}.nash.on.smooth.one"]
        for chosen in ("smooth", "rough"):
            for ensemble in ("smooth", "rough", "white"):
                assert v[f"x.{weights}.four.{chosen}.on.{ensemble}.two"] > v[f"x.{weights}.nash.on.{ensemble}.two"]
    # The sum of the costs: team below Nash below the committed gain.
    assert v["c.S.smooth.team.sum"] < v["c.S.smooth.nash.sum"] < v["c.S.smooth.near.sum"]


@pytest.mark.parametrize("tag", ["", "_follower"])
def test_two_control_functions_do_not_keep_the_costs_finite_after_a_bump(tag):
    for case in _result(f"disturbance{tag}_n32_m4")["cases"]:
        for concept in ("open_loop_nash", "announced_plan"):
            record = case[concept]
            assert record["bump_on_growing_modes"] > 0.1 and record["largest_growth_rate"] > 0.0
            assert record["bounded_after_bump"] is False
        reacting = case["announced_plan_follower_in_feedback_form"]
        assert reacting["bounded_after_bump"] is True
        assert reacting["leader_cost_of_bump"] > 0.0 and reacting["follower_cost_of_bump"] > 0.0


def test_simulated_gain_of_the_cubic_terms_is_within_one_standard_error_of_the_model():
    rows = [row for case in _result("cubic_law_S_n8_m4")["cases"] for row in case["scales"]]
    assert len(rows) == 4
    for row in rows:
        model, simulated = row["model_leader_change_percent"], row["simulated_leader_change_percent"]
        assert model < simulated < 0.0
        assert simulated - model < row["standard_error_of_change_percent"]
        assert row["samples_from_which_the_cubic_law_does_not_stabilize"] == 0


def test_kernels_record_agrees_with_a_direct_evaluation():
    record = commitstudy.kernels("S1", 2.0, 4, 8, samples=41)
    game = games.model_game(8, weights="S1")
    gain = np.array(record["leader_gain_by_mode"]).reshape(1, 8)
    assert np.abs(gain[:, 4:]).max() == 0.0
    for exponent, name in ((2.0, "2"), (1.0, "1"), (0.0, "0")):
        covariance = galerkin.ensemble_covariance(8, exponent)
        evaluation = CommittedProblem(game, covariance, modes=4).evaluate(gain)
        on = record["on_ensemble"][name]
        assert abs(on["leader_cost"] - evaluation.leader_cost) < 1e-8 * evaluation.leader_cost
        assert abs(on["follower_cost"] - evaluation.follower_cost) < 1e-8 * evaluation.follower_cost
    x = np.linspace(0.0, 1.0, 41)
    kernel = np.array(record["leader_kernel"]).ravel()
    assert abs(np.sqrt(np.trapezoid(kernel**2, x)) - np.linalg.norm(gain)) < 1e-3 * np.linalg.norm(gain)
