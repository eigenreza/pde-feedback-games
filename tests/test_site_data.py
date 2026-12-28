"""Checks of the data of the interactive page for the cubic model, and of its reference simulation."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg

from pdegames import cubicplan, galerkin, games, nashstudy, nashtaylor, openloop, simulate, sitedata, valuefn
from pdegames.poly import Poly, dot

ROOT = Path(__file__).resolve().parents[1]
MODES = 5
HORIZON = 16.0


@pytest.fixture(scope="module")
def small():
    """The data of the cubic model for a small instance, with a coarser step and one tested radius."""
    return sitedata.build_play_cubic(
        n=MODES,
        leader_modes=3,
        random_starts=2,
        step=0.01,
        horizon=14.0,
        plan_every=2,
        plan_tol=1e-6,
        radii=(0.55,),
        directions=4,
        reoptimized=1,
        bump_directions=0,
        bill_time=24.0,
    )


def linear_part(entry: dict, n: int) -> np.ndarray:
    """Coefficients of the linear terms of a stored law, as a vector."""
    out = np.zeros(n)
    for indices, value in zip(entry["monomials"], entry["coefficients"]):
        if len(indices) == 1:
            out[indices[0]] = value
    return out


@pytest.fixture(scope="module")
def laws(small):
    gain = -linear_part(small["rules"]["committed"]["u1"], MODES)[None, :]
    return sitedata.cubic_laws(MODES, "S", 1.0, gain)


@pytest.fixture(scope="module")
def planned():
    """The game, a starting profile and its announced plan for the cubic model."""
    game = games.model_game(MODES)
    x0 = galerkin.profile_coefficients(MODES, "one-hump")
    return game, x0, cubicplan.solve_plan(game, 1.0, x0, HORIZON, tol=1e-8)


@pytest.fixture(scope="module")
def planned_linear():
    """The same for the linear model, with a weight on the follower's effort in the leader's cost."""
    game = games.model_game(MODES, s1=0.3)
    x0 = galerkin.profile_coefficients(MODES, "one-hump")
    return game, x0, cubicplan.solve_plan(game, 0.0, x0, HORIZON, tol=1e-8)


# ---------------------------------------------------------------------- polynomial laws
def test_linear_parts_of_the_laws_are_the_gains_of_the_linear_model(small, laws):
    game = laws.game
    team, _ = games.team(game)
    nash = games.nash_by_replies(game)[0]
    reply, _ = games.best_reply(game, 2, laws.committed_gain)
    expected = {"team": (team.K1, team.K2), "rivals": (nash.K1, nash.K2), "committed": (laws.committed_gain, reply)}
    for rule, gains in expected.items():
        for name, gain in zip(("u1", "u2"), gains):
            stored = linear_part(small["rules"][rule][name], MODES)
            assert np.abs(stored + gain[0]).max() < 1e-9 * np.abs(gain).max()


def test_stored_laws_have_odd_degrees_up_to_three_and_evaluate_the_polynomials(small, laws):
    rng = np.random.default_rng(2002)
    points = 0.4 * rng.standard_normal((6, MODES))
    for rule, pair in laws.pairs().items():
        for name, poly in zip(("u1", "u2"), pair):
            entry = small["rules"][rule][name]
            assert {len(indices) for indices in entry["monomials"]} <= {1, 3}
            assert all(list(indices) == sorted(indices) for indices in entry["monomials"])
            stored = sitedata.StoredLaw(entry)
            values = poly(points)
            assert np.abs(stored(points) - values).max() < 1e-12 * np.abs(values).max()
            assert abs(stored(points[0]) - values[0]) < 1e-12 * np.abs(values).max()


def test_laws_solve_their_hamilton_jacobi_equations_up_to_degree_four(laws):
    game = laws.game

    def low_part(poly: Poly) -> float:
        return max((abs(value) for exponent, value in poly.terms.items() if sum(exponent) <= 4), default=0.0)

    assert low_part(valuefn.hjb_residual(laws.team_problem, laws.team.V)) < 1e-10 * laws.team.V.max_abs()
    assert low_part(valuefn.hjb_residual(laws.follower_problem, laws.committed.V2)) < 1e-10 * laws.committed.V2.max_abs()
    assert low_part(valuefn.hjb_residual(laws.regulator_problem, laws.regulator.V)) < 1e-10 * laws.regulator.V.max_abs()

    drift = nashstudy.cubic_drift(game, 1.0)
    q1, q2 = Poly.quadratic(game.Q1), Poly.quadratic(game.Q2)
    scale = max(laws.rivals.V1.max_abs(), laws.rivals.V2.max_abs())
    for degree in (2, 3, 4):
        e1, e2 = nashtaylor.nash_residuals(drift, game, q1, q2, laws.rivals.V1, laws.rivals.V2, degree=degree)
        assert max(e1.max_abs(), e2.max_abs()) < 1e-10 * scale

    # The leader's cost under its committed law and the follower's reply: grad V1 . F + q1 + r1 u1^2 + s1 u2^2 = 0.
    u1, u2 = laws.committed.law1[0], laws.committed.law2[0]
    field = [laws.follower_problem.f[i] + u2 * float(game.B2[i, 0]) for i in range(game.n)]
    expression = dot(laws.committed.V1.gradient(), field) + q1 + u1 * u1 * game.r1 + u2 * u2 * game.s1
    assert low_part(expression) < 1e-10 * laws.committed.V1.max_abs()


def test_team_laws_are_the_feedback_of_the_common_value_function(laws):
    game = laws.game
    gradient = laws.team.V.gradient()
    rng = np.random.default_rng(2002)
    points = 0.3 * rng.standard_normal((4, game.n))
    values = np.column_stack([component(points) for component in gradient])
    u1, u2 = laws.pairs()["team"]
    assert np.abs(u1(points) + values @ game.B1[:, 0] / (2 * (game.r1 + game.s2))).max() < 1e-12
    assert np.abs(u2(points) + values @ game.B2[:, 0] / (2 * (game.r2 + game.s1))).max() < 1e-12


# ---------------------------------------------------------------------- time step
def test_midpoint_rule_for_the_cubic_term_is_exact_with_sixteen_modes():
    n = 16
    tensor = galerkin.quartic_tensor(n)
    rng = np.random.default_rng(2002)
    x = rng.standard_normal((4, n))
    exact = np.einsum("lijk,pi,pj,pk->pl", tensor, x, x, x, optimize=True)
    scale = np.abs(exact).max()
    assert 2 * sitedata.CUBIC_POINTS > 4 * (n - 1)
    for count in (32, sitedata.CUBIC_POINTS):
        cube = sitedata.MidpointCube(n, count)
        assert np.abs(cube(x) - exact).max() < 1e-12 * scale
        assert np.abs(cube(x[0]) - galerkin.cubic_projection(x[0])).max() < 1e-12 * scale
    # With 2 * count = 4 (n - 1) the highest frequency is no longer integrated exactly.
    assert np.abs(sitedata.MidpointCube(n, 30)(x) - exact).max() > 1e-3 * scale


def test_reference_simulation_agrees_with_the_integrator_of_the_library(small, laws):
    game, model = laws.game, laws.model
    u1, u2 = laws.pairs()["rivals"]
    x0 = np.array(small["profiles"]["two-humps"])

    def running(x, a, b):
        return np.array([x @ game.Q1 @ x + game.r1 * a @ a + game.s1 * b @ b, x @ game.Q2 @ x + game.r2 * b @ b + game.s2 * a @ a])

    state, costs = simulate.closed_loop_costs(model, lambda t, x: u1(x), lambda t, x: u2(x), running, x0, 1.5, small["step"])
    run = sitedata.simulate_rule_cubic(small, "rivals", x0, 1.5)
    assert np.abs(run["state"] - state).max() < 1e-11
    assert abs(run["bills"][0] + run["bills"][1] - costs[0]) < 1e-11
    assert abs(run["bills"][2] + run["bills"][3] - costs[1]) < 1e-11

    batch = sitedata.simulate_rule_cubic(small, "rivals", np.array([x0, 0.5 * x0]), 1.5)
    assert np.abs(batch["state"][0] - run["state"]).max() < 1e-13
    assert np.abs(batch["bills"][0] - run["bills"]).max() < 1e-13


def test_bills_from_a_small_start_agree_with_the_polynomial_values(small, laws):
    """The values of degree four differ from the bills at the sixth order in the size of the start.

    Relative to the bill the difference is of the fourth order: below 5e-7
    for a start of norm 0.02, and sixteen times larger for twice that norm.
    """
    direction = np.array(small["profiles"]["one-hump"])
    direction /= np.linalg.norm(direction)
    errors = []
    for size in (0.02, 0.04):
        x0 = size * direction
        runs = {rule: sitedata.simulate_rule_cubic(small, rule, x0, 20.0)["bills"] for rule in sitedata.FEEDBACK_RULES}
        pairs = [
            (runs["team"].sum(), laws.team.V(x0)),
            (runs["rivals"][:2].sum(), laws.rivals.V1(x0)),
            (runs["rivals"][2:].sum(), laws.rivals.V2(x0)),
            (runs["committed"][:2].sum(), laws.committed.V1(x0)),
            (runs["committed"][2:].sum(), laws.committed.V2(x0)),
        ]
        errors.append(max(abs(bill - value) / value for bill, value in pairs))
    assert errors[0] < 5e-7
    assert 12 < errors[1] / errors[0] < 20


# ---------------------------------------------------------------------- announced plan
def test_plan_system_without_cubic_term_is_the_linear_optimality_system():
    game = games.model_game(MODES, s1=0.3)
    rng = np.random.default_rng(2002)
    z = rng.standard_normal((4 * MODES, 3))
    system = cubicplan.PlanSystem(game, 0.0)
    assert np.abs(system.field(0.0, z) - openloop.announced_plan_matrix(game) @ z).max() == 0.0
    assert np.abs(system.jacobian(0.0, z) - openloop.announced_plan_matrix(game)[:, :, None]).max() == 0.0


def test_plan_system_agrees_with_the_tensor_form_of_its_equations():
    n, kappa = MODES, 0.7
    game = games.model_game(n, s1=0.3)
    tensor = galerkin.quartic_tensor(n)
    rng = np.random.default_rng(2002)
    z = rng.standard_normal(4 * n)
    x, mu, lam, p = z[:n], z[n : 2 * n], z[2 * n : 3 * n], z[3 * n :]
    jacobian = game.A - 3 * kappa * np.einsum("lijk,j,k->li", tensor, x, x)
    curvature = -6 * kappa * np.einsum("lijk,l,k->ij", tensor, p, x)
    expected = np.concatenate(
        [
            game.A @ x - kappa * np.einsum("lijk,i,j,k->l", tensor, x, x, x) - game.S1 @ lam - game.S2 @ p,
            jacobian @ mu + game.S2 @ lam - (game.s1 / game.r2) * game.S2 @ p,
            -game.Q1 @ x + game.Q2 @ mu - jacobian.T @ lam + curvature @ mu,
            -game.Q2 @ x - jacobian.T @ p,
        ]
    )
    system = cubicplan.PlanSystem(game, kappa)
    assert np.abs(system.field(0.0, z) - expected).max() < 1e-12 * np.abs(expected).max()

    step = 1e-6
    differences = np.array([(system.field(0.0, z + step * e) - system.field(0.0, z - step * e)) / (2 * step) for e in np.eye(4 * n)]).T
    assert np.abs(system.jacobian(0.0, z)[:, :, 0] - differences).max() < 1e-6 * np.abs(differences).max()


def test_cubic_plan_without_cubic_term_is_the_linear_plan(planned_linear):
    game, x0, plan = planned_linear
    linear = openloop.announced_plan(game)
    generator, graph = cubicplan.stable_graph(game)
    assert np.abs(generator - linear.F).max() < 1e-12 * np.abs(linear.F).max()
    assert np.abs(-game.B1.T @ graph[: game.n] / game.r1 - linear.c1).max() < 1e-12
    times = np.linspace(0.0, 8.0, 33)
    u1, u2, states = linear.controls(x0, times)
    own1, own2 = plan.controls(times)
    assert np.abs(own1 - u1).max() < 1e-8 * np.abs(u1).max()
    assert np.abs(own2 - u2).max() < 1e-8 * np.abs(u2).max()
    assert np.abs(plan.states(times) - states).max() < 1e-8 * np.abs(states).max()


def test_neighboring_feedback_without_cubic_term_is_the_reply_to_the_plan(planned_linear):
    game, x0, plan = planned_linear
    linear = openloop.announced_plan(game)
    reply = openloop.reply_to_plan(game, 2, linear.F, linear.c1)
    times, hessians = cubicplan.follower_hessians(plan, 0.01, every=50)
    assert np.abs(hessians - reply.P).max() < 1e-9 * np.abs(reply.P).max()
    rng = np.random.default_rng(2002)
    for time, hessian in zip(times[:9], hessians[:9]):
        x = rng.standard_normal(game.n)
        zeta = linalg.expm(linear.F * time) @ (linear.E @ x0)
        expected = -(reply.state_gain @ x + reply.plan_gain @ zeta)
        own = plan.controls(time)[1][0] - (game.B2.T @ hessian / game.r2) @ (x - plan.states(time)[0])
        assert np.abs(own - expected).max() < 1e-8 * np.abs(expected).max()


def test_plan_satisfies_its_equations(planned):
    game, x0, plan = planned
    assert plan.residual <= 1e-8
    between = np.linspace(0.0, HORIZON, 4001)[1:-1]
    assert plan.defect(between) < 1e-6
    assert plan.boundary_defect() < 1e-12
    assert np.linalg.norm(plan.states(HORIZON)) < 1e-6 * np.linalg.norm(x0)


def test_follower_schedule_is_optimal_against_the_leader_schedule(planned):
    """Solving the follower's problem again, against the leader's schedule alone, returns the follower's schedule."""
    game, x0, plan = planned
    reply = cubicplan.reply_to_schedule(game, 1.0, lambda t: plan.controls(t)[0], x0, HORIZON, tol=1e-7)
    times = np.linspace(0.0, HORIZON, 401)
    expected = plan.controls(times)[1]
    assert np.abs(reply.controls(times) - expected).max() < 1e-6 * np.abs(expected).max()
    assert np.abs(reply.states(times) - plan.states(times)).max() < 1e-6 * np.abs(x0).max()


def test_leader_schedule_is_stationary(planned):
    """The leader's cost, with the follower replying optimally, has no first-order change at the plan.

    The slope of the cost along a perturbation of the schedule is taken by
    central differences at two sizes and extrapolated to size zero; it is
    compared with the curvature along the same perturbation.
    """
    game, x0, plan = planned
    grid = np.linspace(0.0, HORIZON, 6401)

    def shape(t: np.ndarray) -> np.ndarray:
        return (np.exp(-t) * np.sin(2.0 * t))[:, None]

    def leader_cost(size: float) -> float:
        def schedule(t: np.ndarray) -> np.ndarray:
            t = np.atleast_1d(t)
            return plan.controls(t)[0] + size * shape(t)

        reply = cubicplan.reply_to_schedule(game, 1.0, schedule, x0, HORIZON, tol=1e-8, max_nodes=20000)
        return cubicplan.path_costs(game, reply.states(grid), schedule(grid), reply.controls(grid), grid[1])[0]

    base = leader_cost(0.0)
    slopes, curvatures = {}, {}
    for size in (0.03, 0.06):
        above, below = leader_cost(size), leader_cost(-size)
        slopes[size] = (above - below) / (2 * size)
        curvatures[size] = (above + below - 2 * base) / size**2
    assert curvatures[0.03] > 0.1
    assert abs((4 * slopes[0.03] - slopes[0.06]) / 3) < 1e-4 * curvatures[0.03]
    own = cubicplan.path_costs(game, plan.states(grid), *plan.controls(grid), grid[1])[0]
    assert abs(own - base) < 1e-7 * base


def test_neighboring_feedback_is_the_derivative_of_the_follower_reply(planned):
    """The follower's costate at time zero changes with the start as Pi(0) predicts, up to the third order."""
    game, x0, plan = planned
    _, hessians = cubicplan.follower_hessians(plan, 0.01, every=100)
    linear = cubicplan.follower_hessians(cubicplan.solve_plan(game, 0.0, x0, HORIZON, tol=1e-6), 0.01, every=100)[1]
    rng = np.random.default_rng(2002)
    direction = rng.standard_normal(game.n)
    direction /= np.linalg.norm(direction)
    errors = []
    for size in (2e-3, 8e-3):
        shift = size * direction
        above = cubicplan.reply_to_schedule(game, 1.0, lambda t: plan.controls(t)[0], x0 + shift, HORIZON, tol=1e-7)
        below = cubicplan.reply_to_schedule(game, 1.0, lambda t: plan.controls(t)[0], x0 - shift, HORIZON, tol=1e-7)
        change = (above.costates(0.0)[0] - below.costates(0.0)[0]) / 2
        errors.append(np.abs(change - hessians[0] @ shift).max() / np.abs(change).max())
    assert errors[0] < 1e-4
    assert 8 < errors[1] / errors[0] < 32
    # The cubic term matters here: the matrix differs from the constant one of the linear model.
    assert np.abs(hessians[0] - linear[0]).max() > 1e-2 * np.abs(linear[0]).max()


# ---------------------------------------------------------------------- stored plan
def test_stored_plan_is_followed_by_the_reference_simulation(small):
    plan = small["rules"]["plan"]
    assert plan["available"]
    step, every = small["step"], plan["grid_every"]
    for name in ("one-hump", "tilt"):
        schedule, checks = plan["schedules"][name], small["plan_checks"][name]
        path = np.array(schedule["path"])
        assert len(schedule["u1"]) == len(schedule["u2"]) == len(path) == plan["steps"] // every + 1
        assert 1 <= len(schedule["gain_change"]) <= len(path)
        run = sitedata.simulate_rule_cubic(small, "plan", None, 4.0, record_every=every, profile=name)
        states = run["frames"][:, :MODES]
        assert np.abs(states - path[1 : len(states) + 1]).max() < 5e-3 * np.abs(path).max()
        # Undisturbed, the bills approach the costs of the plan computed from the boundary value problem.
        bills, costs = small["bills"]["plan"][name], checks["costs_by_quadrature"]
        assert abs(bills[0] - costs[0]) < 2e-3 * costs[0]
        assert abs(bills[1] - costs[1]) < 2e-3 * costs[1]
        assert checks["follower_resolve_difference"] < 1e-4
        assert checks["collocation_residual"] <= 1e-6


def test_bump_does_not_change_the_plan_and_the_follower_reacts(small):
    plan = small["rules"]["plan"]
    name = "one-hump"
    schedule = plan["schedules"][name]
    bump = sitedata.bump_coefficients(MODES, 0.3, 0.05, 0.5)
    step, every = small["step"], plan["grid_every"]
    quiet = sitedata.simulate_rule_cubic(small, "plan", None, 1.0, profile=name)
    bumped = sitedata.simulate_rule_cubic(small, "plan", None, 1.0, kick=(0.5, bump), profile=name)
    index = int(round(1.0 / (every * step)))
    assert bumped["controls"][0] == quiet["controls"][0] == schedule["u1"][index]
    change = np.zeros(MODES)
    if index < len(schedule["gain_change"]):
        change = np.array(schedule["gain_change"][index])
    expected = schedule["u2"][index] - (np.array(plan["gain"]) + change) @ (bumped["state"] - np.array(schedule["path"][index]))
    assert abs(bumped["controls"][1] - expected) < 1e-12 * max(1.0, abs(expected))
    assert abs(bumped["controls"][1] - quiet["controls"][1]) > 1e-3

    # After the horizon the leader is silent and the follower uses its linear law alone.
    late = sitedata.simulate_rule_cubic(small, "plan", None, plan["horizon"] + 0.5, kick=(plan["horizon"] - 0.2, bump), profile=name)
    assert late["controls"][0] == 0.0
    assert abs(late["controls"][1] + np.array(plan["gain"]) @ late["state"]) < 1e-12
    assert np.linalg.norm(late["state"]) > 1e-3


def test_presets_lie_inside_the_trusted_range(small):
    trusted = small["trusted"]
    assert max(trusted["profile_norms"].values()) <= trusted["radius"] <= trusted["pause_radius"]
    row = trusted["results"][0]
    assert row["behaves"] and row["passes"]
    for rule in sitedata.FEEDBACK_RULES:
        assert row["rules"][rule]["largest_reoptimization_gain"] < trusted["test"]["reoptimization_gain_limit"]
        assert row["rules"][rule]["largest_growth"] <= trusted["test"]["growth_limit"]
    for name in sitedata.PROFILES:
        for rule in sitedata.FEEDBACK_RULES + ("plan",):
            assert small["bills"][rule][name][0] > 0 and small["bills"][rule][name][1] > 0
        assert small["bills"]["none"][name] is None
    assert small["state_left_at_bill_time"] < 1e-8


def test_parity_runs_cover_every_rule_and_the_end_of_the_plan(small):
    parity = sitedata.build_parity_cubic(small)
    rules = {case["rule"] for case in parity["cases"]}
    assert rules == set(sitedata.RULES)
    horizon = small["rules"]["plan"]["horizon"]
    assert any(case["rule"] == "plan" and case["t_end"] > horizon > case["kick_time"] for case in parity["cases"])
    for case in parity["cases"]:
        frames = np.array(case["frames"])
        assert frames.shape == (int(round(case["t_end"] / small["step"])) // case["record_every"], MODES + 4)
        assert np.all(np.isfinite(frames))


# ---------------------------------------------------------------------- recorded files
def recorded(*parts: str) -> dict:
    path = ROOT.joinpath(*parts)
    if not path.is_file():
        pytest.skip("the result file has not been computed")
    return json.loads(path.read_text(encoding="utf-8"))


def test_recorded_laws_have_the_gains_of_the_linear_page():
    cubic = recorded("results", "site", "play_cubic.json")
    linear = recorded("results", "site", "play_linear.json")
    n = cubic["model"]["modes"]
    assert n == linear["model"]["modes"] and cubic["step"] == linear["step"]
    assert cubic["profiles"] == linear["profiles"] and cubic["stepper"] == linear["stepper"]
    for rule in sitedata.FEEDBACK_RULES:
        for law, gain in (("u1", "k1"), ("u2", "k2")):
            expected = np.array(linear["rules"][rule][gain])
            assert np.abs(linear_part(cubic["rules"][rule][law], n) + expected).max() < 1e-9 * np.abs(expected).max()


def test_recorded_presets_lie_inside_the_trusted_range_and_have_plans():
    cubic = recorded("results", "site", "play_cubic.json")
    trusted = cubic["trusted"]
    norms = {name: float(np.linalg.norm(values)) for name, values in cubic["profiles"].items()}
    assert max(norms.values()) <= trusted["radius"] <= trusted["pause_radius"]
    plan = cubic["rules"]["plan"]
    assert plan["available"] and set(plan["schedules"]) == set(cubic["profiles"])
    for name, checks in cubic["plan_checks"].items():
        assert checks["collocation_residual"] <= 1e-8
        assert checks["defect_between_nodes"] < 1e-6
        assert checks["state_at_horizon"] < 1e-6
        assert checks["follower_resolve_difference"] < 1e-5
        bills, costs = cubic["bills"]["plan"][name], checks["costs_by_quadrature"]
        assert abs(bills[0] - costs[0]) < 2e-3 * costs[0] and abs(bills[1] - costs[1]) < 2e-3 * costs[1]
    default = cubic["default_profile"]
    assert cubic["bills"]["committed"][default][0] <= cubic["bills"]["rivals"][default][0]


def test_recorded_parity_runs_and_exported_file_match_the_data():
    cubic = recorded("results", "site", "play_cubic.json")
    parity = recorded("results", "site", "play_cubic_parity.json")
    exported = recorded("site", "public", "data", "play-cubic.json")
    for name, value in exported.items():
        assert value == cubic[name]
    bump = np.array(parity["bump"]["coefficients"])
    for case in parity["cases"][:10]:
        every = case["record_every"]
        run = sitedata.simulate_rule_cubic(cubic, case["rule"], None, every * cubic["step"], kick=(case["kick_time"], bump), profile=case["profile"])
        frame = np.concatenate([run["state"], run["bills"]])
        assert np.abs(frame - np.array(case["frames"][0])).max() < 1e-12 * max(1.0, np.abs(frame).max())
