"""Checks of the data of the pages Compare, How it is computed and Results of the interactive site."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate

from pdegames import commitstudy, galerkin, games, openloop, sitedata, sitepages, textblocks
from pdegames.committed import CommittedProblem

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODES = 8
LEADER_MODES = 3


@pytest.fixture(scope="module")
def game():
    return games.model_game(MODES)


@pytest.fixture(scope="module")
def sigma0():
    return galerkin.ensemble_covariance(MODES, 1.0)


def recorded(*parts: str) -> dict:
    path = ROOT.joinpath(*parts)
    if not path.is_file():
        pytest.skip("the result file has not been computed")
    return json.loads(path.read_text(encoding="utf-8"))


def close(a, b, tol: float = 1e-9) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return bool(np.abs(a - b).max() <= tol * max(1.0, np.abs(b).max()))


# ---------------------------------------------------------------------- bills
def test_unsteered_bills_are_the_integrals_of_the_state_costs(game):
    rates = np.diag(game.A)
    growing = rates >= 0
    assert growing.sum() == 2
    rng = np.random.default_rng(2002)
    x0 = rng.standard_normal(MODES)
    assert sitepages.unsteered_bills(game, x0) is None
    x0[growing] = 0.0
    bills = sitepages.unsteered_bills(game, x0)
    for q, bill in zip((game.Q1, game.Q2), bills):
        integrand = lambda t: (np.exp(rates * t) * x0) @ q @ (np.exp(rates * t) * x0)
        value, _ = integrate.quad(integrand, 0.0, 40.0, limit=200, epsabs=1e-13, epsrel=1e-12)
        assert abs(bill - value) < 1e-9 * value
    # A part on a growing mode at the level of rounding does not count.
    x0[0] = 1e-14
    assert close(sitepages.unsteered_bills(game, x0), bills)


def test_rule_costs_average_is_the_mean_of_the_bills_over_the_ensemble(game, sigma0):
    nash = games.nash_by_replies(game)[0]
    costs = sitepages.feedback_costs(game, nash.K1, nash.K2)
    assert close(costs.average(sigma0), [np.trace(nash.P1 @ sigma0), np.trace(nash.P2 @ sigma0)])
    # The average of x0' P x0 over the coordinate directions scaled by the standard deviations is the trace.
    scaled = np.sqrt(np.diag(sigma0))[:, None] * np.eye(MODES)
    total = np.sum([costs.from_start(column) for column in scaled.T], axis=0)
    assert close(total, costs.average(sigma0))


def test_plan_costs_are_the_costs_of_the_plan_and_a_bump_reaches_the_follower_only(game):
    plan = openloop.announced_plan(game)
    costs = sitepages.plan_costs(game)
    x0 = galerkin.profile_coefficients(MODES, "one-hump")
    # Without a bump the reply in feedback form reproduces the plan, so the costs are those of the plan.
    first, second = openloop.plan_cost_matrices(game, plan)
    assert close(costs.from_start(x0), [x0 @ first @ x0, x0 @ second @ x0], 1e-8)
    # The state of the plan moves by itself: a bump of the rod's state does not enter it.
    assert np.abs(costs.generator[MODES:, :MODES]).max() == 0.0
    g = commitstudy.bump_profile(MODES, 0.5, 0.05)
    lifted = costs.padded(g)
    assert np.all(lifted[MODES:] == 0.0) and np.array_equal(lifted[:MODES], g)
    # The follower's control depends on the rod's state, so the follower reacts.
    reply = openloop.reply_to_plan(game, 2, plan.F, plan.c1)
    assert np.abs(reply.state_gain).max() > 0.0
    _, with_bump = commitstudy.costs_with_bump(costs.generator, (costs.first, costs.second), costs.lift @ x0, 1.0, lifted)
    assert np.all(np.isfinite(with_bump))


def test_average_cost_of_a_bump_has_no_term_linear_in_the_start(game, sigma0):
    """With a bump of size c |x0| the costs from x0 and from -x0 average to the cost without the bump plus c^2 |x0|^2 g' L g."""
    nash = games.nash_by_replies(game)[0]
    g = commitstudy.bump_profile(MODES, 0.5, 0.05)
    rng = np.random.default_rng(2002)
    for costs in (sitepages.feedback_costs(game, nash.K1, nash.K2), sitepages.plan_costs(game)):
        lifted = costs.padded(g)
        x0 = rng.standard_normal(MODES) * np.sqrt(np.diag(sigma0))
        size = 0.5 * np.linalg.norm(x0)
        pair = [
            commitstudy.costs_with_bump(costs.generator, (costs.first, costs.second), costs.lift @ start, 1.0, size * lifted)
            for start in (x0, -x0)
        ]
        mean_with = 0.5 * (np.array(pair[0][1]) + np.array(pair[1][1]))
        extra = size**2 * np.array([lifted @ costs.first @ lifted, lifted @ costs.second @ lifted])
        assert close(mean_with, np.array(pair[0][0]) + extra, 1e-10)


# ---------------------------------------------------------------------- the descent and the known answers
def test_digits_count_the_leading_digits_that_agree():
    assert sitepages.digits(1.0, 1.0) == 15
    assert sitepages.digits(1.0 + 3e-7, 1.0) == 6
    assert sitepages.digits(100.0 + 3e-5, 100.0) == 6
    assert sitepages.digits(np.array([2.0, 0.0011]), np.array([2.0, 0.001])) == 4
    assert sitepages.digits(2.0, 1.0) == 0


def test_recorded_descent_is_the_descent_from_the_nash_gain(game, sigma0):
    record = sitepages.descent_record(game, sigma0, LEADER_MODES)
    problem, start, found = sitepages.descent_from_rivals(game, sigma0, LEADER_MODES)
    steps = record["steps"]
    assert len(steps) == found.iterations + 1
    assert close(steps[0]["k1"], start[0, :LEADER_MODES], 0.0)
    assert close(steps[-1]["k1"], found.K[0, :LEADER_MODES], 0.0)
    assert np.all(start[0, LEADER_MODES:] == 0.0)
    blue = [step["blue"] for step in steps]
    assert all(later <= earlier for earlier, later in zip(blue, blue[1:]))
    assert steps[-1]["blue"] == found.leader_cost and steps[-1]["orange"] == found.follower_cost
    assert steps[-1]["slope"] < 1e-8 < steps[0]["slope"]
    # The bills of every step are those of the gain of that step.
    for step in steps[1:3]:
        gain = np.zeros((1, MODES))
        gain[0, :LEADER_MODES] = step["k1"]
        evaluation = problem.evaluate(gain)
        assert close([evaluation.leader_cost, evaluation.follower_cost], [step["blue"], step["orange"]], 1e-12)
    nash = games.nash_by_replies(game)[0]
    assert close(record["rivals"], [np.trace(nash.P1 @ sigma0), np.trace(nash.P2 @ sigma0)])
    assert steps[-1]["blue"] < record["rivals"][0]


def test_descent_reproduces_the_three_known_answers(game, sigma0):
    checks = sitepages.known_answers(game, sigma0)
    for name in ("one_controller", "team", "opponents"):
        check = checks[name]
        assert check["converged"] and check["passed"]
        assert check["rule_digits"] >= sitepages.GAIN_DIGITS
        assert check["bill_digits"] >= sitepages.COST_DIGITS
        assert abs(check["found_bill"] - check["known_bill"]) < 1e-10 * check["known_bill"]
    assert checks["opponents"]["slope_digits"] >= sitepages.COST_DIGITS

    # The known answers come from other routines than the descent.
    regulator = games.single_controller(game)
    assert close(checks["one_controller"]["known_bill"], np.trace(regulator.P1 @ sigma0))
    _, value = games.team(game)
    assert close(checks["team"]["known_bill"], np.trace(value @ sigma0))
    # From a start on the other side of the known gain the descent comes back to it as well.
    other = sitepages.known_answers(game, sigma0, start_factor=1.2)
    assert all(other[name]["passed"] for name in ("one_controller", "team", "opponents"))


def test_a_check_fails_when_the_answer_is_not_the_known_one(game, sigma0):
    regulator = games.single_controller(game)
    # With the follower present, the committed gain is not the gain of a single controller.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = sitepages._returned(CommittedProblem(game, sigma0), regulator.K1, float(np.trace(regulator.P1 @ sigma0)), 0.8)
    assert not record["passed"]


def test_refinement_record_keeps_the_leader_class_and_measures_the_change():
    rows = sitepages.refinement_record("S", 1.0, LEADER_MODES, (4, 8))
    assert [row["modes"] for row in rows] == [4, 8]
    assert rows[0]["change"] is None
    for row in rows:
        assert len(row["k1"]) == LEADER_MODES and len(row["k2"]) == row["modes"]
    k1 = [np.array(row["k1"]) for row in rows]
    k2 = [np.concatenate([row["k2"], np.zeros(8 - row["modes"])]) for row in rows]
    expected = [np.linalg.norm(k1[1] - k1[0]) / np.linalg.norm(k1[1]), np.linalg.norm(k2[1] - k2[0]) / np.linalg.norm(k2[1])]
    assert close(rows[1]["change"], expected, 1e-12)
    assert max(rows[1]["change"]) < 1e-2


# ---------------------------------------------------------------------- recorded files: Compare
def test_recorded_compare_file_is_what_the_builder_gives_for_the_recorded_page():
    linear = recorded("results", "site", "play_linear.json")
    compare = recorded("results", "site", "compare.json")
    again = json.loads(json.dumps(sitepages.build_compare(linear)))

    def same(a, b, where="compare"):
        if isinstance(a, dict):
            assert set(a) == set(b), where
            for name in a:
                same(a[name], b[name], f"{where}.{name}")
        elif isinstance(a, list):
            assert len(a) == len(b), where
            for index, (x, y) in enumerate(zip(a, b)):
                same(x, y, f"{where}[{index}]")
        elif isinstance(a, float) and isinstance(b, (int, float)):
            assert abs(a - b) <= 1e-7 * max(1e-3, abs(b)), where
        else:
            assert a == b, where

    same(again, compare)


def test_recorded_compare_bills_are_those_of_the_interactive_page():
    linear = recorded("results", "site", "play_linear.json")
    compare = recorded("results", "site", "compare.json")
    for rule in ("team", "rivals", "committed"):
        assert close(compare["bills"]["average"][rule], linear["average_costs"][rule])
    for name in linear["profiles"]:
        for rule in sitepages.RULES:
            assert close(compare["bills"]["shapes"][name][rule], linear["bills"][rule][name], 1e-8)
        assert compare["bump"]["shapes"][name]["none"] is None
    assert compare["bills"]["average"]["none"] is None and compare["bump"]["average"]["none"] is None
    assert close(compare["expects"]["rules"]["rough"]["k1"], linear["rules"]["committed"]["k1"][: linear["leader_modes"]], 0.0)
    assert compare["default_profile"] == linear["default_profile"]


def test_recorded_rule_for_smooth_starts_is_a_minimizer_and_the_follower_replies_to_it():
    linear = recorded("results", "site", "play_linear.json")
    compare = recorded("results", "site", "compare.json")
    game = sitepages.page_game(linear)
    n, modes = game.n, linear["leader_modes"]
    smooth = galerkin.ensemble_covariance(n, sitepages.SMOOTH)
    rough = galerkin.ensemble_covariance(n, sitepages.ROUGH)
    gain = np.zeros((1, n))
    gain[0, :modes] = compare["expects"]["rules"]["smooth"]["k1"]
    problem = CommittedProblem(game, smooth, modes=modes)
    evaluation = problem.evaluate(gain)
    assert problem.scaled_gradient_norm(evaluation, problem.factor_at(gain)) < 1e-6 * (1.0 + evaluation.leader_cost)
    average = compare["expects"]["average"]
    assert close(average["smooth"]["smooth"], [evaluation.leader_cost, evaluation.follower_cost], 1e-8)
    reply, _ = games.best_reply(game, 2, gain)
    costs = sitepages.feedback_costs(game, gain, reply)
    assert close(average["smooth"]["rough"], costs.average(rough), 1e-8)
    # The third kind of start, with the same variance on every mode: both rules and the rivals.
    flat = compare["expects"]["flat"]
    assert flat["exponent"] == 0.0
    identity = np.eye(n)
    assert close(flat["average"]["smooth"], costs.average(identity), 1e-8)
    rules = sitepages.rule_costs(game, linear)
    assert close(flat["average"]["rough"], rules["committed"].average(identity), 1e-8)
    assert close(flat["average"]["rivals"], rules["rivals"].average(identity), 1e-8)
    assert flat["average"]["smooth"][0] > flat["average"]["rough"][0]
    # Each rule is the better one of the two for the leader on the starts it was computed for.
    assert average["smooth"]["smooth"][0] < average["rough"]["smooth"][0]
    assert average["rough"]["rough"][0] < average["smooth"]["rough"][0]
    assert average["smooth"]["smooth"][0] < average["rivals"]["smooth"][0]
    assert average["rough"]["rough"][0] < average["rivals"]["rough"][0]


def test_recorded_bills_with_a_bump_agree_with_a_simulation_of_the_page():
    """The bills with a bump come from matrix exponentials; here two of them come from the time stepping of the page."""
    linear = recorded("results", "site", "play_linear.json")
    compare = recorded("results", "site", "compare.json")
    bump = compare["bump"]
    n = compare["modes"]
    g = commitstudy.bump_profile(n, bump["center"], bump["standard_deviation"])
    name = compare["default_profile"]
    x0 = np.array(linear["profiles"][name])
    kick = (bump["time"], bump["size_over_norm_of_start"] * np.linalg.norm(x0) * g)
    for rule in ("rivals", "committed", "plan"):
        bills = sitedata.simulate_rule(linear, rule, x0, 30.0, kick=kick)["bills"]
        assert close([bills[0] + bills[1], bills[2] + bills[3]], bump["shapes"][name][rule]["with"], 2e-4)


def test_recorded_schedules_note_agrees_with_the_result_file_of_the_study():
    compare = recorded("results", "site", "compare.json")
    schedules = compare["bump"]["schedules"]
    assert not schedules["bounded_after_bump"]
    assert schedules["growing_modes"] == 2 and schedules["bump_on_growing_modes"] > 0.1
    study = recorded("results", "commit", "disturbance_n32_m4.json")
    case = next(c for c in study["cases"] if c["weights"] == "S")
    # The bump is the same profile, and its part on the two growing modes does not depend on the number of modes.
    assert abs(case["announced_plan"]["bump_on_growing_modes"] - schedules["bump_on_growing_modes"]) < 1e-9
    assert not case["announced_plan"]["bounded_after_bump"]


# ---------------------------------------------------------------------- recorded files: How it is computed
def test_recorded_descent_ends_at_the_rule_of_the_interactive_page():
    linear = recorded("results", "site", "play_linear.json")
    method = recorded("results", "site", "method.json")
    descent = method["descent"]
    modes = linear["leader_modes"]
    assert descent["modes"] == linear["model"]["modes"] and descent["leader_modes"] == modes
    assert close(descent["steps"][-1]["k1"], linear["rules"]["committed"]["k1"][:modes], 1e-12)
    assert close([descent["steps"][-1]["blue"], descent["steps"][-1]["orange"]], linear["average_costs"]["committed"])
    assert close(descent["rivals"], linear["average_costs"]["rivals"])
    assert close(descent["steps"][0]["k1"], linear["rules"]["rivals"]["k1"][:modes], 1e-12)
    blue = [step["blue"] for step in descent["steps"]]
    assert all(later <= earlier for earlier, later in zip(blue, blue[1:]))
    game = sitepages.page_game(linear)
    again = sitepages.descent_record(game, galerkin.ensemble_covariance(game.n, linear["ensemble_exponent"]), modes)
    assert len(again["steps"]) == len(descent["steps"])
    for a, b in zip(again["steps"], descent["steps"]):
        assert close(a["k1"], b["k1"], 1e-9) and close([a["blue"], a["orange"]], [b["blue"], b["orange"]], 1e-10)


def test_recorded_refinement_contains_the_page_and_settles():
    linear = recorded("results", "site", "play_linear.json")
    method = recorded("results", "site", "method.json")
    rows = method["refinement"]
    assert [row["modes"] for row in rows] == [4, 8, 16, 32, 64]
    page = next(row for row in rows if row["modes"] == linear["model"]["modes"])
    assert close(page["k1"], linear["rules"]["committed"]["k1"][: linear["leader_modes"]], 1e-9)
    assert close(page["k2"], linear["rules"]["committed"]["k2"], 1e-8)
    changes = np.array([row["change"] for row in rows[1:]])
    assert np.all(np.diff(changes, axis=0) < 0) and changes.max() < 1e-3


def test_recorded_checks_pass_and_are_reproduced():
    linear = recorded("results", "site", "play_linear.json")
    method = recorded("results", "site", "method.json")
    checks = method["checks"]
    game = sitepages.page_game(linear)
    again = sitepages.known_answers(game, galerkin.ensemble_covariance(game.n, linear["ensemble_exponent"]))
    for name in ("one_controller", "team", "opponents"):
        check = checks[name]
        assert check["passed"] and check["converged"]
        assert check["rule_digits"] >= checks["gain_digits_required"] == sitepages.GAIN_DIGITS
        assert check["bill_digits"] >= checks["bill_digits_required"] == sitepages.COST_DIGITS
        assert again[name]["passed"]
        assert abs(again[name]["known_bill"] - check["known_bill"]) < 1e-10 * check["known_bill"]
        assert abs(again[name]["found_bill"] - check["found_bill"]) < 1e-9 * check["known_bill"]
        assert abs(again[name]["rule_digits"] - check["rule_digits"]) <= 1


def test_recorded_slice_is_the_polynomial_and_its_dots_are_simulated_bills():
    cubic = recorded("results", "site", "play_cubic.json")
    method = recorded("results", "site", "method.json")
    piece = method["slice"]
    assert piece["degree"] == cubic["degree"] and piece["radius"] <= cubic["trusted"]["radius"]
    # The value function is even, so only terms of degree two and four appear.
    assert sorted({i + j for i, j, _ in piece["terms"]}) == [2, 4]
    points = piece["points"]
    for point in points:
        surface = sum(c * point["a"] ** i * point["b"] ** j for i, j, c in piece["terms"])
        quadratic = sum(c * point["a"] ** i * point["b"] ** j for i, j, c in piece["terms"] if i + j == 2)
        assert abs(surface - point["surface"]) < 1e-12 and abs(quadratic - point["quadratic"]) < 1e-12
        assert point["measured"] > 0.0
    largest = max(abs(p["surface"] / p["measured"] - 1.0) for p in points)
    assert abs(largest - piece["largest_difference"]) < 1e-12
    assert piece["largest_difference"] < piece["largest_difference_quadratic"]
    # Near rest the polynomial and the measured bill agree much better than at the edge.
    radius = np.array([np.hypot(p["a"], p["b"]) for p in points])
    error = np.array([abs(p["surface"] / p["measured"] - 1.0) for p in points])
    assert error[radius < 0.25].max() < 0.1 * error[radius > 0.55].max()
    # Two of the dots, simulated again.
    n = piece["modes"]
    chosen = [points[0], points[-1]]
    starts = np.zeros((2, n))
    for row, point in zip(starts, chosen):
        row[piece["axes"][0]], row[piece["axes"][1]] = point["a"], point["b"]
    run = sitedata.simulate_rule_cubic(cubic, "rivals", starts, piece["bill_time"])
    assert close(run["bills"][:, 0] + run["bills"][:, 1], [p["measured"] for p in chosen], 1e-9)


def test_exported_files_of_the_two_pages_are_the_result_files():
    for name in ("compare", "method"):
        assert recorded("site", "public", "data", f"{name}.json") == recorded("results", "site", f"{name}.json")


# ---------------------------------------------------------------------- recorded files: Results
def charts_by_name(data: dict) -> dict[str, dict]:
    return {finding["name"]: finding for paper in data["papers"] for finding in paper["findings"] if "chart" in finding}


def bars(finding: dict) -> list[list[float | None]]:
    return [[bar["value"] for bar in group["bars"]] for group in finding["chart"]["groups"]]


def test_exported_findings_are_the_findings_of_the_project():
    exported = recorded("site", "public", "data", "results.json")
    found = textblocks.findings(RESULTS)
    if found is None:
        pytest.skip("a result file behind the findings has not been computed")
    assert exported == json.loads(json.dumps(sitepages.build_results(RESULTS)))
    assert [paper["key"] for paper in exported["papers"]] == ["nash", "commit"]
    listed = [(paper["key"], f["name"], f["status"], f["text"]) for paper in exported["papers"] for f in paper["findings"]]
    assert listed == [(f["paper"], f["name"], f["status"], f["text"]) for f in found]
    assert {status for _, _, status, _ in listed} <= {"proved", "observed", "conjectured"}
    commit = exported["papers"][1]
    first = next(f for f in found if f["paper"] == "commit")
    assert (commit["modes"], commit["leader_modes"]) == (first["modes"], first["leader_modes"])
    for paper in exported["papers"]:
        for finding in paper["findings"]:
            assert ("chart" in finding) == ("look" in finding) == ("caption" in finding)
            # The sentence on what to look at states no number of its own.
            assert not any(character.isdigit() for character in finding.get("look", ""))


def test_charts_of_the_findings_show_the_numbers_of_their_sentences():
    """A number that a finding states is the rounded value of a mark of its chart."""
    exported = recorded("site", "public", "data", "results.json")
    charts = charts_by_name(exported)

    def stated(name: str, values, form: str) -> None:
        text = charts[name]["text"]
        for value in values:
            assert format(value, form) in text, (name, value)

    stated("no-price", [v for group in bars(charts["no-price"]) for v in group], ".2f")
    stated("price", [v for group in bars(charts["price"]) for v in group], ".2f")
    stated("open-loop", [v for group in bars(charts["open-loop"]) for v in group], ".2f")
    stated("convergence", bars(charts["convergence"])[0], ".3f")
    stated("several", [group[0] for group in bars(charts["several"])][:2], ".2f")
    stated("several", [bars(charts["several"])[2][0]], ".1f")
    rivals, plan, bumped = bars(charts["schedules"])
    stated("schedules", [plan[0]], ".2f")
    stated("schedules", [plan[1]], ".1f")
    assert bumped == [None, None]
    assert all(bar["note"] == "runs away" for bar in charts["schedules"]["chart"]["groups"][2]["bars"])
    rules = bars(charts["withdrawal"])[1:]
    assert f"finds {len(rules)} locally best rules" in charts["withdrawal"]["text"]
    stated("withdrawal", [rules[0][0]], ".2f")
    stated("withdrawal", [rules[0][1]], ".1f")
    still, middle, rivals_middle, far, rivals_far = bars(charts["bump"])
    stated("bump", still + middle + rivals_middle + [far[0], rivals_far[0]], ".2f")
    ratio = {series["label"]: series["points"] for series in charts["ratio"]["chart"]["series"]}
    stated("ratio", [ratio["equal effort prices"][-1][1], ratio["expensive first player"][-1][1]], ".3f")
    radius = dict(map(tuple, charts["refinement"]["chart"]["series"][0]["points"]))
    assert f"{radius[8.0]:.4f}" in charts["refinement"]["text"]
    assert f"{radius[64.0]:.1e}".replace("e-0", "e-") in charts["refinement"]["text"]


def test_charts_of_the_findings_read_the_result_files():
    exported = recorded("site", "public", "data", "results.json")
    charts = charts_by_name(exported)
    concepts = recorded("results", "commit", "concepts_n32_m4.json")["cases"]
    case = next(c for c in concepts if c["weights"] == "S" and c["ensemble_exponent"] == 2.0)
    near = next(m for m in case["committed"] if m["from_nash"])
    assert bars(charts["no-price"]) == [
        [case["feedback_nash"][0]["leader_cost"], case["feedback_nash"][0]["follower_cost"]],
        [case["team"]["leader_cost"], case["team"]["follower_cost"]],
        [near["leader_cost"], near["follower_cost"]],
    ]
    assert len(bars(charts["withdrawal"])) == 1 + len(case["committed"])
    bound = [c for c in recorded("results", "nash", "inverse_bound.json")["cases"] if c["weights"] == "S"]
    count = min(c["n"] for c in bound)
    measured, proved = charts["solvability"]["chart"]["series"]
    assert measured["points"] == [[float(c["degree"]), c["measured"]] for c in sorted(bound, key=lambda c: c["degree"]) if c["n"] == count]
    assert f"{count} modes" in charts["solvability"]["caption"]
    refinement = recorded("results", "nash", "refinement.json")["cases"]
    assert charts["refinement"]["chart"]["series"][0]["points"] == [
        [float(c["n"]), c["guaranteed_radius"]] for c in sorted(refinement, key=lambda c: c["n"]) if c["weights"] == "S"
    ]
    gain = next(c for c in recorded("results", "nash", "gain.json")["cases"] if c["name"] == "S_n8")
    for player, who in ((1, "blue"), (2, "orange")):
        for degree, dash in ((2, False), (4, True)):
            series = next(s for s in charts["orders"]["chart"]["series"] if s["who"] == who and s["dash"] == dash and not s.get("guide"))
            assert series["points"] == [[float(x), y] for x, y in sitepages.resolved_gains(gain, degree, player)]
            assert len(series["points"]) >= 3


def test_sentences_on_what_to_look_at_hold_for_the_numbers_of_the_charts():
    exported = recorded("site", "public", "data", "results.json")
    charts = charts_by_name(exported)

    def series(name: str) -> list[np.ndarray]:
        return [np.array(s["points"]) for s in charts[name]["chart"]["series"] if not s.get("guide")]

    measured, proved = series("solvability")
    assert np.all(measured[:, 1] < proved[:, 1]) and np.all(np.diff(measured[:, 1]) < 0) and np.all(np.diff(proved[:, 1]) < 0)

    for line in series("ratio"):
        later = line[line[:, 0] >= 8, 1]
        assert np.ptp(later) < 1e-3 * later[-1] and line[:, 1].max() < 0.2

    def slope(points: np.ndarray) -> float:
        return float(np.polyfit(np.log(points[:3, 0]), np.log(points[:3, 1]), 1)[0])

    linear_blue, linear_orange, cubic_blue, cubic_orange = series("orders")
    assert all(abs(slope(line) - 6.0) < 0.1 for line in (linear_blue, linear_orange))
    assert all(abs(slope(line) - 10.0) < 0.1 for line in (cubic_blue, cubic_orange))
    guides = [s for s in charts["orders"]["chart"]["series"] if s.get("guide")]
    assert [round(np.log(g["points"][1][1] / g["points"][0][1]) / np.log(g["points"][1][0] / g["points"][0][0])) for g in guides] == [6, 10]

    computed, guaranteed = bars(charts["convergence"])[0]
    assert guaranteed < computed

    radius = series("refinement")[0][:, 1]
    assert np.all(radius[1:] < 0.5 * radius[:-1])

    ratios = [group[0] for group in bars(charts["several"])]
    assert ratios[0] < 1 and ratios[1] < 1 and ratios[2] > 2
    assert charts["several"]["chart"]["reference"]["value"] == 1.0

    open_loop, feedback = bars(charts["open-loop"])
    assert open_loop[0] < feedback[0] and open_loop[1] < feedback[1]
    assert 0 < 1 - open_loop[0] / feedback[0] < 0.05 and 0 < 1 - open_loop[1] / feedback[1] < 0.05

    away, toward = bars(charts["one-state"])
    assert away[0] < toward[0] and away[1] > toward[1]

    rivals, team, rule = bars(charts["no-price"])
    assert 0 < 1 - rule[0] / rivals[0] < 0.05 and 0 < rule[1] / rivals[1] - 1 < 0.05

    rules = np.array(bars(charts["withdrawal"])[1:])
    assert np.all(np.diff(rules[:, 0]) > 0) and np.all(np.diff(rules[:, 1]) < 0)

    rivals, rule = bars(charts["price"])
    assert 0 < 1 - rule[0] / rivals[0] < 0.02 and 0 < rule[1] / rivals[1] - 1 < 0.02

    rivals, plan, _ = bars(charts["schedules"])
    assert plan[0] < rivals[0] and plan[1] > 5 * rivals[1]

    still, middle, rivals_middle, far, rivals_far = bars(charts["bump"])
    assert far[0] > rivals_far[0] and middle[0] < rivals_middle[0]
    assert middle[0] > still[0] and middle[1] > still[1]
