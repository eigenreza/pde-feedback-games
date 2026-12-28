"""Data for the pages Compare, How it is computed and Results of the interactive site.

The three pages show numbers and curves only. Everything they show is
computed here, for the game of the interactive page: the linear model with
the settings of `sitedata.build_play_linear`, and the cubic model of
`sitedata.build_play_cubic` for one picture.

Compare
-------
`build_compare` returns both bills under every set of rules, from each
preset profile and averaged over the ensemble of the page. An average is
the trace of a cost matrix against the covariance of the ensemble, so it
is exact and carries no sampling error. The same is done for runs with one
bump of the state at a fixed time. Two committed gains are compared: the
one of the page, found for the ensemble with exponent s = 1 (rough
starts), and one found in the same way for s = 2 (smooth starts). Both,
and the pair of rival rules, are also evaluated on the ensemble with
exponent s = 0, in which every mode has the same variance.

How it is computed
------------------
`build_method` records the descent that produces the committed gain of the
page, iterate by iterate; the committed gain and the follower's reply as
the number of modes grows; one polynomial value function of the cubic
model on a plane of states, next to bills measured by simulation from
points of that plane; and three checks of the descent against problems
whose solution is known.

Results
-------
`build_results` returns the findings of `textblocks.findings`, and for
each finding that has one a chart whose numbers are read from a result
file.

Charts are described by plain dictionaries of two kinds.

    {"kind": "bars", "unit": ..., "groups": [{"label": ..., "bars": [...]}]}

A bar is {"who": "blue" | "orange" | "plain", "value": number or None},
with a "label" for a plain bar and a "note" where there is no value. Blue
is the leader, or player 1, and orange the follower, or player 2. An
optional "reference" is a labeled level drawn across the chart.

    {"kind": "lines", "x": {"label": ..., "log": ...}, "y": {...}, "series": [...]}

A series is {"label": ..., "who": ..., "dash": ..., "points": [[x, y], ...]}.
A series with "guide" set is a reference line without measured points.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path

import numpy as np

from . import commitstudy, galerkin, games, openloop, paperfiles, riccati, sitedata, textblocks
from .committed import CommittedProblem, Minimum

RULES = ("team", "rivals", "plan", "committed")
SMOOTH, ROUGH, FLAT = 2.0, 1.0, 0.0
# Mode coefficients of a starting profile below this size are rounding noise; the page sets them to zero.
NOISE = 1e-12


def page_game(linear: dict) -> games.Game:
    """The game of the interactive page, from the settings stored in its data."""
    return games.model_game(linear["model"]["modes"], weights=linear["model"]["weights"])


def _bills(first: np.ndarray, second: np.ndarray, weight: np.ndarray) -> list[float]:
    """Both bills as traces of the two cost matrices against a second-moment matrix."""
    return [float(np.trace(first @ weight)), float(np.trace(second @ weight))]


def _from(first: np.ndarray, second: np.ndarray, x0: np.ndarray) -> list[float]:
    return [float(x0 @ first @ x0), float(x0 @ second @ x0)]


def descent_from_rivals(game: games.Game, sigma0: np.ndarray, modes: int) -> tuple[CommittedProblem, np.ndarray, Minimum]:
    """The descent for the leader's gain that starts at its feedback Nash gain, cut to the leader's class.

    Returns the problem with its scaling fixed at the start, the start and
    the minimizer. This is the run that gives the committed gain of the
    interactive page.
    """
    problem = CommittedProblem(game, sigma0, modes=modes)
    start = problem.restrict(games.nash_by_replies(game)[0].K1)
    problem.factor = problem.factor_at(start)
    found = problem.minimize(start)
    if found is None or not found.converged:
        raise RuntimeError("the descent from the Nash gain did not converge")
    return problem, start, found


def unsteered_bills(game: games.Game, x0: np.ndarray) -> list[float] | None:
    """Both bills from a start when no one steers, or None when the rod runs away.

    The rod runs away when the start has a part on a mode that does not
    decay. Otherwise the state is a sum of decaying modes and the bills are
    the integrals of the two state costs along it.
    """
    rates = np.diag(game.A)
    if np.abs(game.A - np.diag(rates)).max() > 0:
        raise ValueError("the matrix A must be diagonal")
    x = np.where(np.abs(x0) < NOISE, 0.0, x0)
    decaying = rates < 0
    if np.any(x[~decaying] != 0.0):
        return None
    lam, part = rates[decaying], x[decaying]
    out = []
    for q in (game.Q1, game.Q2):
        cost = -q[np.ix_(decaying, decaying)] / (lam[:, None] + lam[None, :])
        out.append(float(part @ cost @ part))
    return out


@dataclasses.dataclass(frozen=True)
class RuleCosts:
    """One set of rules as a linear system: w' = generator w, w(0) = lift x0, bills w(0)' L_i w(0)."""

    generator: np.ndarray
    first: np.ndarray
    second: np.ndarray
    lift: np.ndarray

    def average(self, sigma0: np.ndarray) -> list[float]:
        return _bills(self.lift.T @ self.first @ self.lift, self.lift.T @ self.second @ self.lift, sigma0)

    def from_start(self, x0: np.ndarray) -> list[float]:
        return _from(self.first, self.second, self.lift @ x0)

    def padded(self, vector: np.ndarray) -> np.ndarray:
        """A vector of the rod's state as a vector of the system's state, with zeros elsewhere."""
        return np.concatenate([vector, np.zeros(self.generator.shape[0] - vector.size)])


def feedback_costs(game: games.Game, k1: np.ndarray, k2: np.ndarray) -> RuleCosts:
    pair = games.cost_matrices(game, np.atleast_2d(k1), np.atleast_2d(k2))
    return RuleCosts(pair.closed_loop(game), pair.P1, pair.P2, np.eye(game.n))


def plan_costs(game: games.Game) -> RuleCosts:
    """The announced plan as the page runs it: the leader on its schedule, the follower's reply in feedback form.

    The state of the system is the rod's state followed by the state of the
    plan. A bump moves the first part only, so the leader's control stays
    the announced function of time and the follower reacts.
    """
    plan = openloop.announced_plan(game)
    reply = openloop.reply_to_plan(game, 2, plan.F, plan.c1)
    joint, first, second = openloop.costs_of_plan_against_reply(game, plan.F, plan.c1, reply)
    return RuleCosts(joint, first, second, np.vstack([np.eye(game.n), plan.E]))


def rule_costs(game: games.Game, linear: dict) -> dict[str, RuleCosts]:
    """The four sets of rules that steer, with the gains stored for the interactive page."""
    rules = linear["rules"]
    out = {rule: feedback_costs(game, np.array(rules[rule]["k1"]), np.array(rules[rule]["k2"])) for rule in ("team", "rivals", "committed")}
    out["plan"] = plan_costs(game)
    return {rule: out[rule] for rule in RULES}


def _same(first: list[float], second: list[float], tol: float = 1e-8) -> bool:
    return all(abs(a - b) <= tol * max(abs(a), abs(b)) for a, b in zip(first, second))


def build_compare(linear: dict, bump_time: float = 1.0, bump_center: float = 0.5, bump_width: float = 0.05, bump_size: float = 0.5) -> dict:
    """Everything the Compare page shows, as plain lists and numbers.

    `linear` is the data of `sitedata.build_play_linear`. The bills without
    a bump are computed again from the stored gains and must agree with the
    bills stored there.

    The bump is the Gaussian profile of `commitstudy.bump_profile`, of
    unit norm, scaled to `bump_size` times the norm of the start and added
    to the state at `bump_time`. Its extra cost averaged over the ensemble
    is bump_size^2 * trace(covariance) * g' L g, because the term linear in
    the bump is odd in the start.
    """
    game = page_game(linear)
    n, modes = game.n, linear["leader_modes"]
    if linear["ensemble_exponent"] != ROUGH:
        raise ValueError("the page's committed gain is expected to be the one for rough starts")
    ensembles = {"smooth": galerkin.ensemble_covariance(n, SMOOTH), "rough": galerkin.ensemble_covariance(n, ROUGH)}
    profiles = {name: np.array(values) for name, values in linear["profiles"].items()}
    costs = rule_costs(game, linear)

    # Bills without a bump.
    average = {rule: costs[rule].average(ensembles["rough"]) for rule in RULES}
    shapes = {name: {rule: costs[rule].from_start(x0) for rule in RULES} for name, x0 in profiles.items()}
    for rule in ("team", "rivals", "committed"):
        if not _same(average[rule], linear["average_costs"][rule]):
            raise RuntimeError(f"the averaged bills under the rule {rule} differ from those of the interactive page")
    for name in profiles:
        for rule in RULES:
            if not _same(shapes[name][rule], linear["bills"][rule][name]):
                raise RuntimeError(f"the bills from {name} under the rule {rule} differ from those of the interactive page")
        shapes[name]["none"] = unsteered_bills(game, profiles[name])
    average["none"] = None

    # The committed gain for smooth starts, found as the one for rough starts is.
    _, _, smooth = descent_from_rivals(game, ensembles["smooth"], modes)
    smooth_reply, _ = games.best_reply(game, 2, smooth.K)
    rule_for = {"smooth": feedback_costs(game, smooth.K, smooth_reply), "rough": costs["committed"], "rivals": costs["rivals"]}
    expects = {
        "rules": {
            "smooth": {"k1": smooth.K[0, :modes].tolist(), "kernel_norm": smooth.kernel_norm, "iterations": smooth.iterations},
            "rough": {"k1": linear["rules"]["committed"]["k1"][:modes], "kernel_norm": float(np.linalg.norm(linear["rules"]["committed"]["k1"]))},
        },
        "rivals_k1": linear["rules"]["rivals"]["k1"],
        "average": {rule: {starts: system.average(sigma0) for starts, sigma0 in ensembles.items()} for rule, system in rule_for.items()},
        "shapes": {rule: {name: system.from_start(x0) for name, x0 in profiles.items()} for rule, system in rule_for.items()},
        # A third kind of start, with the same variance on every mode. No rule is computed for it.
        "flat": {"exponent": FLAT, "average": {rule: system.average(galerkin.ensemble_covariance(n, FLAT)) for rule, system in rule_for.items()}},
    }

    # Bills with one bump.
    g = commitstudy.bump_profile(n, bump_center, bump_width)
    total = float(np.trace(ensembles["rough"]))
    bumped_average: dict = {"none": None}
    bumped_shapes: dict = {name: {"none": None} for name in profiles}
    for rule in RULES:
        system = costs[rule]
        lifted = system.padded(g)
        extra = [bump_size**2 * total * float(lifted @ matrix @ lifted) for matrix in (system.first, system.second)]
        bumped_average[rule] = {"without": average[rule], "with": [average[rule][0] + extra[0], average[rule][1] + extra[1]]}
        for name, x0 in profiles.items():
            without, with_bump = commitstudy.costs_with_bump(
                system.generator, (system.first, system.second), system.lift @ x0, bump_time, bump_size * float(np.linalg.norm(x0)) * lifted
            )
            bumped_shapes[name][rule] = {"without": without, "with": with_bump}
    rates = np.diag(game.A)
    growing = rates >= 0
    if not np.any(g[growing] != 0.0):
        raise RuntimeError("the bump has no part on a growing mode, so the rod would not run away after it")

    minima = sorted(linear["committed_search"]["minima"], key=lambda m: m["leader_cost"])
    return {
        "modes": n,
        "weights": linear["model"]["weights"],
        "leader_modes": modes,
        "leader_interval": linear["model"]["leader_interval"],
        "follower_interval": linear["model"]["follower_interval"],
        "ensemble_exponents": {"smooth": SMOOTH, "rough": ROUGH},
        "default_profile": linear["default_profile"],
        "bills": {"average": average, "shapes": shapes},
        "expects": expects,
        "bump": {
            "time": bump_time,
            "center": bump_center,
            "standard_deviation": bump_width,
            "size_over_norm_of_start": bump_size,
            "average": bumped_average,
            "shapes": bumped_shapes,
            # When both players carry out control functions of time, nobody reacts to the bump.
            "schedules": {
                "bounded_after_bump": False,
                "bump_on_growing_modes": float(np.linalg.norm(g[growing])),
                "growing_modes": int(np.sum(growing)),
                "largest_growth_rate": float(rates.max()),
            },
        },
        "rules_found": [
            {"blue": m["leader_cost"], "orange": m["follower_cost"], "used_on_the_page": bool(m["from_nash"]), "starts": m["hits"]} for m in minima
        ],
        "search_starts": linear["committed_search"]["starts"],
    }


# ---------------------------------------------------------------------- how it is computed
def digits(found: np.ndarray | float, known: np.ndarray | float, cap: int = 15) -> int:
    """Number of leading decimal digits in which two quantities agree, relative to the largest known entry."""
    known = np.asarray(known, dtype=float)
    difference = float(np.abs(np.asarray(found, dtype=float) - known).max() / np.abs(known).max())
    if difference <= 10.0 ** (-cap):
        return cap
    return max(0, int(np.floor(-np.log10(difference))))


def descent_record(game: games.Game, sigma0: np.ndarray, modes: int) -> dict:
    """The iterates of the descent from the Nash gain, with both averaged bills at each.

    The iterates are obtained by running the same descent with the limits
    0, 1, 2, ... on its number of iterations. The runs are deterministic,
    so run k ends at iterate k + 1 of the full descent, and the last one
    ends at its minimizer.
    """
    problem, start, found = descent_from_rivals(game, sigma0, modes)
    solves = problem.riccati_solves
    gains = [start] + [problem.minimize(start, max_iterations=limit).K for limit in range(found.iterations)]
    if not np.array_equal(gains[-1], found.K):
        raise RuntimeError("the recorded iterates do not end at the minimizer")
    steps = []
    for gain in gains:
        evaluation = problem.evaluate(gain)
        steps.append(
            {
                "k1": gain[0, :modes].tolist(),
                "blue": evaluation.leader_cost,
                "orange": evaluation.follower_cost,
                "slope": problem.scaled_gradient_norm(evaluation, problem.factor) / (1.0 + abs(evaluation.leader_cost)),
            }
        )
    nash = games.nash_by_replies(game)[0]
    return {
        "modes": game.n,
        "leader_modes": modes,
        "rivals": _bills(nash.P1, nash.P2, sigma0),
        "rivals_k1": nash.K1[0].tolist(),
        "steps": steps,
        "riccati_solves": solves,
    }


def refinement_record(weights: str, s: float, modes: int, sizes: tuple[int, ...]) -> list[dict]:
    """The committed gain and the follower's reply for each number of modes, the leader's class kept fixed.

    `change` is the distance of each gain to the one of the size before,
    relative to its own norm. The basis is orthonormal, so this is the
    distance of the two kernels in L2.
    """
    rows = []
    previous: tuple[np.ndarray, np.ndarray] | None = None
    for n in sizes:
        game = games.model_game(n, weights=weights)
        sigma0 = galerkin.ensemble_covariance(n, s)
        problem, _, found = descent_from_rivals(game, sigma0, modes)
        evaluation = problem.evaluate(found.K)
        k1, k2 = found.K[0], evaluation.K2[0]
        row = {"modes": n, "k1": k1[:modes].tolist(), "k2": k2.tolist(), "blue": found.leader_cost, "orange": found.follower_cost, "change": None}
        if previous is not None:
            before1, before2 = (np.concatenate([gain, np.zeros(n - gain.size)]) for gain in previous)
            row["change"] = [float(np.linalg.norm(k1 - before1) / np.linalg.norm(k1)), float(np.linalg.norm(k2 - before2) / np.linalg.norm(k2))]
        previous = (k1, k2)
        rows.append(row)
    return rows


def value_slice(cubic: dict, laws: sitedata.CubicLaws, axes: tuple[int, int] = (0, 1), radii: tuple[float, ...] = (0.2, 0.4, 0.6), directions: int = 12) -> dict:
    """The leader's polynomial value function at the Nash pair on a plane of states, next to measured bills.

    The plane holds the states with coefficients (a, b) on the two modes
    `axes` and zero elsewhere. `terms` lists the polynomial on the plane as
    [power of a, power of b, coefficient]. At each point of a polar grid
    the leader's bill is measured by the reference simulation of the cubic
    model under the stored polynomial laws of the rivals, run until the
    time `bill_time`. `surface` is the polynomial there and `quadratic` its
    part of degree two, which is the value function of the linear model.
    """
    n = cubic["model"]["modes"]
    i, j = axes
    if max(radii) > cubic["trusted"]["radius"]:
        raise ValueError("a point of the plane lies outside the trusted range of the laws")
    value = laws.rivals.V1
    terms = [[e[i], e[j], float(c)] for e, c in sorted(value.terms.items()) if c != 0.0 and all(p == 0 for k, p in enumerate(e) if k not in axes)]
    angles = 2.0 * np.pi * np.arange(directions) / directions
    plane = np.array([[radius * np.cos(angle), radius * np.sin(angle)] for radius in radii for angle in angles])
    starts = np.zeros((len(plane), n))
    starts[:, i], starts[:, j] = plane[:, 0], plane[:, 1]
    time = cubic["bill_time"]
    run = sitedata.simulate_rule_cubic(cubic, "rivals", starts, time)
    left = float((np.linalg.norm(run["state"], axis=1) / np.linalg.norm(starts, axis=1)).max())
    if left > 1e-8:
        raise RuntimeError("the runs for the measured bills have not settled")
    measured = run["bills"][:, 0] + run["bills"][:, 1]
    surface, quadratic = value(starts), value.part(2)(starts)
    points = [
        {"a": float(a), "b": float(b), "measured": float(m), "surface": float(v), "quadratic": float(q)}
        for (a, b), m, v, q in zip(plane, measured, surface, quadratic)
    ]
    return {
        "rule": "rivals",
        "player": "blue",
        "modes": n,
        "kappa": cubic["model"]["kappa"],
        "degree": value.degree(),
        "axes": list(axes),
        "radius": float(max(radii)),
        "trusted_radius": cubic["trusted"]["radius"],
        "terms": terms,
        "points": points,
        "bill_time": time,
        "state_left_at_bill_time": left,
        "largest_difference": float(np.abs(surface / measured - 1.0).max()),
        "largest_difference_quadratic": float(np.abs(quadratic / measured - 1.0).max()),
    }


# Digits that a check must reach to count as passed: for the gain and for the leader's averaged cost.
GAIN_DIGITS, COST_DIGITS = 5, 10


def _returned(problem: CommittedProblem, known_gain: np.ndarray, known_cost: float, start_factor: float) -> dict:
    """Run the descent from a multiple of the known gain and compare where it ends with the known answer."""
    with warnings.catch_warnings():
        # The Lyapunov solver warns at trial gains near the edge of the admissible set, which the line search rejects.
        warnings.simplefilter("ignore")
        found = problem.minimize(known_gain * start_factor)
    if found is None:
        raise RuntimeError("the start of a check is not admissible")
    record = {
        "start_factor": start_factor,
        "iterations": found.iterations,
        "converged": bool(found.converged),
        "known_bill": known_cost,
        "found_bill": found.leader_cost,
        "rule_digits": digits(found.K, known_gain),
        "bill_digits": digits(found.leader_cost, known_cost),
    }
    record["passed"] = bool(found.converged and record["rule_digits"] >= GAIN_DIGITS and record["bill_digits"] >= COST_DIGITS)
    return record


def known_answers(game: games.Game, sigma0: np.ndarray, start_factor: float = 0.8, penalty_factor: float = 4.0) -> dict:
    """Three problems with a known solution, solved by the descent for the committed gain.

    In each the leader may use every mode, and the descent starts at
    `start_factor` times the known gain.

    one_controller: the follower has no actuator. The committed gain is
        then the gain of the regulator of the leader alone.
    team: both players pay the sum of the two costs. The committed gain is
        then the leader's part of the gain that minimizes that sum.
    opponents: the follower pays the negative of the leader's cost, with a
        penalty on its effort of `penalty_factor` times the smallest one
        for which the game has a value. The committed gain is then the
        leader's gain at the saddle point, and the gradient of the leader's
        cost vanishes there; `slope_digits` counts the digits to which it
        does, relative to one plus the cost.
    """
    out = {"modes": game.n, "gain_digits_required": GAIN_DIGITS, "bill_digits_required": COST_DIGITS}

    alone = dataclasses.replace(game, B2=np.zeros_like(game.B2))
    regulator = games.single_controller(game)
    out["one_controller"] = _returned(CommittedProblem(alone, sigma0), regulator.K1, float(np.trace(regulator.P1 @ sigma0)), start_factor)

    central, value = games.team(game)
    out["team"] = _returned(CommittedProblem(games.team_version(game), sigma0), central.K1, float(np.trace(value @ sigma0)), start_factor)

    penalty = penalty_factor * riccati.smallest_penalty(game.A, game.B1, game.B2, game.Q1, game.r1)
    saddle = riccati.zero_sum_solution(game.A, game.B1, game.B2, game.Q1, game.r1, penalty)
    gain = game.B1.T @ saddle / game.r1
    problem = CommittedProblem(games.zero_sum_version(game, penalty), sigma0)
    at_saddle = problem.evaluate(gain)
    slope = problem.scaled_gradient_norm(at_saddle, problem.factor_at(gain)) / (1.0 + abs(at_saddle.leader_cost))
    record = _returned(problem, gain, float(np.trace(saddle @ sigma0)), start_factor)
    record["penalty"] = penalty
    record["slope_at_known_rule"] = slope
    record["slope_digits"] = min(15, max(0, int(np.floor(-np.log10(max(slope, 1e-300))))))
    record["passed"] = bool(record["passed"] and record["slope_digits"] >= COST_DIGITS)
    out["opponents"] = record
    return out


def build_method(linear: dict, cubic: dict, laws: sitedata.CubicLaws | None = None, sizes: tuple[int, ...] = (4, 8, 16, 32, 64)) -> dict:
    """Everything the page How it is computed shows, as plain lists and numbers.

    `linear` and `cubic` are the data of the interactive page for the two
    models, and `laws` the polynomial laws from which `cubic` was built.
    Without `laws` they are expanded again from the settings in the data.
    """
    game = page_game(linear)
    s, modes = linear["ensemble_exponent"], linear["leader_modes"]
    if laws is None:
        gain = np.array([linear["rules"]["committed"]["k1"]])
        laws = sitedata.cubic_laws(game.n, linear["model"]["weights"], cubic["model"]["kappa"], gain, cubic["degree"])
    sigma0 = galerkin.ensemble_covariance(game.n, s)
    descent = descent_record(game, sigma0, modes)
    if not np.allclose(descent["steps"][-1]["k1"], linear["rules"]["committed"]["k1"][:modes], rtol=1e-12, atol=0.0):
        raise RuntimeError("the recorded descent does not end at the committed gain of the interactive page")
    return {
        "ensemble_exponent": s,
        "weights": linear["model"]["weights"],
        "leader_interval": linear["model"]["leader_interval"],
        "follower_interval": linear["model"]["follower_interval"],
        "descent": descent,
        "refinement": refinement_record(linear["model"]["weights"], s, modes, sizes),
        "slice": value_slice(cubic, laws),
        "checks": known_answers(game, sigma0),
    }


# ---------------------------------------------------------------------- results
def _load(results: Path, name: str) -> dict:
    return json.loads((results / name).read_text(encoding="utf-8"))


def _bar(who: str, value: float | None, label: str | None = None, note: str | None = None) -> dict:
    bar: dict = {"who": who, "value": None if value is None else float(value)}
    if label is not None:
        bar["label"] = label
    if note is not None:
        bar["note"] = note
    return bar


def _pair(label: str, blue: float | None, orange: float | None, note: str | None = None) -> dict:
    """A group with the leader's bar and the follower's bar."""
    return {"label": label, "bars": [_bar("blue", blue, note=note), _bar("orange", orange, note=note)]}


def _bars(unit: str, groups: list[dict], reference: dict | None = None) -> dict:
    chart: dict = {"kind": "bars", "unit": unit, "groups": groups}
    if reference is not None:
        chart["reference"] = reference
    return chart


def _series(label: str, points: list[list[float]], who: str = "plain", dash: bool = False, guide: bool = False) -> dict:
    series: dict = {"label": label, "who": who, "dash": dash, "points": [[float(x), float(y)] for x, y in points]}
    if guide:
        series["guide"] = True
    return series


def _lines(x: tuple[str, bool], y: tuple[str, bool], series: list[dict]) -> dict:
    return {"kind": "lines", "x": {"label": x[0], "log": x[1]}, "y": {"label": y[0], "log": y[1]}, "series": series}


def resolved_gains(case: dict, degree: int, player: int) -> list[list[float]]:
    """Largest gain from deviating per size of the start, where the two highest degrees of the reply agree.

    The gain is computed from an expansion of the best reply. A value
    counts as resolved, as in the tables of the manuscript, when the two
    highest degrees of that expansion agree to within
    `paperfiles.GAIN_AGREEMENT`.
    """
    low, high = sorted(d for d in case["setting"]["reply_degrees"] if d > degree)[-2:]
    entry = next(e for e in case["summary"] if e["degree"] == degree and e["player"] == player)
    points = []
    for line in entry["radii"]:
        gain, other = line[f"largest_gain_{high}"], line[f"largest_gain_{low}"]
        if np.isfinite(gain) and np.isfinite(other) and gain > 0.0 and abs(gain - other) <= paperfiles.GAIN_AGREEMENT * gain:
            points.append([line["radius"], gain])
    return points


def _guide(points: list[list[float]], power: int) -> list[list[float]]:
    """A straight line of the given slope on logarithmic axes through the first point, over the range of the points."""
    (x0, y0), x1 = points[0], points[-1][0]
    return [[x0, y0], [x1, y0 * (x1 / x0) ** power]]


def nash_charts(results: Path) -> dict[str, dict]:
    """Charts for the findings of the manuscript on feedback Nash equilibria, by the name of the finding."""
    bound = _load(results, "nash/inverse_bound.json")["cases"]
    refinement = _load(results, "nash/refinement.json")["cases"]
    gain = {case["name"]: case for case in _load(results, "nash/gain.json")["cases"]}
    one = {case["weights"]: case for case in _load(results, "nash/onestate.json")["cases"]}
    expansion = _load(results, "nash/expansion_F.json")
    openloop_cases = {(case["weights"], case["n"]): case for case in _load(results, "nash/openloop_linear.json")["cases"]}
    charts: dict[str, dict] = {}

    # The case with the most degrees: equal effort prices and the fewest modes.
    count = min(case["n"] for case in bound if case["weights"] == "S")
    rows = sorted((case for case in bound if case["weights"] == "S" and case["n"] == count), key=lambda case: case["degree"])
    charts["solvability"] = {
        "look": "The measured size of the inverse stays below the proved bound at every degree, and both fall as the degree grows.",
        "caption": f"Size of the inverse of the linear operator at each degree, for the rod with {count} modes and equal effort prices.",
        "chart": _lines(
            ("degree", False),
            ("size of the inverse", False),
            [
                _series("measured", [[row["degree"], row["measured"]] for row in rows]),
                _series("proved bound", [[row["degree"], row["bound"]] for row in rows], dash=True),
            ],
        ),
    }

    by_weights = {w: sorted((case for case in refinement if case["weights"] == w), key=lambda case: case["n"]) for w in ("S", "L")}
    charts["ratio"] = {
        "look": "Both lines stop changing after the first few points, far below one.",
        "caption": "The ratio of the weak-coupling condition against the number of modes. The condition holds below one.",
        "chart": _lines(
            ("number of modes", True),
            ("ratio", False),
            [
                _series("equal effort prices", [[case["n"], case["ratio"]] for case in by_weights["S"]]),
                _series("expensive first player", [[case["n"], case["ratio"]] for case in by_weights["L"]], dash=True),
            ],
        ),
    }

    eight = gain["S_n8"]
    linear_laws = {player: resolved_gains(eight, 2, player) for player in (1, 2)}
    cubic_laws = {player: resolved_gains(eight, 4, player) for player in (1, 2)}
    charts["orders"] = {
        "look": "On these axes a power law is a straight line. The measured points follow the two predicted slopes while the start is small.",
        "caption": f"The most a player gains by deviating, against the size of the start, for the rod with {eight['setting']['n']} modes. Both axes are logarithmic.",
        "chart": _lines(
            ("size of the start", True),
            ("largest gain from deviating", True),
            [
                _series("linear laws, Blue", linear_laws[1], who="blue"),
                _series("linear laws, Orange", linear_laws[2], who="orange"),
                _series("cubic laws, Blue", cubic_laws[1], who="blue", dash=True),
                _series("cubic laws, Orange", cubic_laws[2], who="orange", dash=True),
                _series("predicted slope for linear laws", _guide(linear_laws[2], 6), guide=True),
                _series("predicted slope for cubic laws", _guide(cubic_laws[2], 10), guide=True),
            ],
        ),
    }

    case = one["S"]
    charts["convergence"] = {
        "look": "The guaranteed radius is smaller than the computed one, as it must be.",
        "caption": "Radius of convergence of the expansion in the game with one state and equal effort prices.",
        "chart": _bars(
            "radius",
            [
                {
                    "label": "Game with one state",
                    "bars": [
                        _bar("plain", case["exact_radius"]["radius"], label="computed"),
                        _bar("plain", case["best_majorant"]["radius"], label="guaranteed"),
                    ],
                }
            ],
        ),
    }

    charts["refinement"] = {
        "look": "The guaranteed radius keeps shrinking as modes are added and does not level off.",
        "caption": "The radius that the proof guarantees for the rod with equal effort prices, against the number of modes. Both axes are logarithmic.",
        "chart": _lines(
            ("number of modes", True),
            ("guaranteed radius", True),
            [_series("equal effort prices", [[case["n"], case["guaranteed_radius"]] for case in by_weights["S"]])],
        ),
    }

    count = 8
    first = next(report for report in expansion["reports"] if report["n"] == count)
    others = [other for other in expansion["other_equilibria"] if other["n"] == count]
    second = next(other for other in others if other["equilibrium"] == "alternating replies, other start")
    third = next(other for other in others if other is not second)
    charts["several"] = {
        "look": "Two bars are below the line at one and the third is far above it.",
        "caption": f"The ratio of the weak-coupling condition at the three equilibria found with an expensive second player, for {count} modes.",
        "chart": _bars(
            "ratio",
            [
                {"label": name, "bars": [_bar("plain", entry["weak_coupling"]["ratio"], label="ratio")]}
                for name, entry in (("First equilibrium", first), ("Second equilibrium", second), ("Third equilibrium", third))
            ],
            reference={"value": 1.0, "label": "one"},
        ),
    }

    case = openloop_cases[("S", 8)]
    charts["open-loop"] = {
        "look": "Both players pay a little less in the open-loop equilibrium than in the feedback equilibrium.",
        "caption": f"Both costs in the two kinds of equilibrium, for the rod with {case['n']} modes, equal effort prices and smooth random starts.",
        "chart": _bars(
            "average cost",
            [
                _pair("Open-loop equilibrium", case["open_loop_nash"]["cost_1"], case["open_loop_nash"]["cost_2"]),
                _pair("Feedback equilibrium", case["feedback_nash"][0]["cost_1"], case["feedback_nash"][0]["cost_2"]),
            ],
        ),
    }
    return charts


def _case(cases: list[dict], weights: str, ensemble: float) -> dict:
    return next(case for case in cases if case["weights"] == weights and case["ensemble_exponent"] == ensemble)


def _reached(case: dict) -> dict:
    """The committed rule that the descent reaches from the Nash gain."""
    return next(minimum for minimum in case["committed"] if minimum["from_nash"])


def commit_charts(results: Path) -> dict[str, dict]:
    """Charts for the findings of the manuscript on committed feedback, by the name of the finding."""
    scalar = _load(results, "commit/scalar_example.json")["weak_follower"]
    concepts = _load(results, "commit/concepts_n32_m4.json")["cases"]
    middle = _case(_load(results, "commit/disturbance_n32_m4.json")["cases"], "S", SMOOTH)
    far = _case(_load(results, "commit/disturbance_follower_n32_m4.json")["cases"], "S", SMOOTH)
    case, priced = _case(concepts, "S", SMOOTH), _case(concepts, "S1", SMOOTH)
    rivals, rule = case["feedback_nash"][0], _reached(case)
    charts: dict[str, dict] = {}

    def costs(entry: dict) -> tuple[float, float]:
        return entry["leader_cost"], entry["follower_cost"]

    def bumped(entry: dict) -> tuple[float, float]:
        return entry["leader_cost"] + entry["leader_cost_of_bump"], entry["follower_cost"] + entry["follower_cost_of_bump"]

    minima = sorted((point for point in scalar["stationary_points"] if point["minimum"]), key=lambda point: point["leader_gain"])
    away, toward = minima[0], minima[-1]
    p = scalar["parameters"]
    charts["one-state"] = {
        "look": "The rule that costs the leader least is the one that costs the follower most.",
        "caption": f"The two locally best rules in a game with one state, growth rate {p['a']:g} and a follower that weighs the state with {p['q2']:g}. Costs are from a start of size one.",
        "chart": _bars(
            "cost",
            [
                _pair("The leader pushes the state away from rest", *costs(away)),
                _pair("The leader stabilizes", *costs(toward)),
            ],
        ),
    }

    charts["no-price"] = {
        "look": "From rivals to the committed rule, Blue's bar gets a little shorter and Orange's a little longer.",
        "caption": "Average costs without a price on the follower's effort.",
        "chart": _bars(
            "average cost",
            [
                _pair("Rivals", *costs(rivals)),
                _pair("Team", *costs(case["team"])),
                _pair("Committed, reached from the rivals' rule", *costs(rule)),
            ],
        ),
    }

    found = sorted(case["committed"], key=lambda minimum: minimum["leader_cost"])
    groups = [_pair("Rivals", *costs(rivals))]
    for index, minimum in enumerate(found, start=1):
        label = f"Rule {index}" + (", reached from the rivals' rule" if minimum["from_nash"] else "")
        groups.append(_pair(label, *costs(minimum)))
    charts["withdrawal"] = {
        "look": "Among the rules, the shorter Blue's bar, the longer Orange's.",
        "caption": "Average costs under every locally best rule that the search found, in the order of the leader's cost.",
        "chart": _bars("average cost", groups),
    }

    charts["price"] = {
        "look": "The two groups are almost the same. Blue's bar is slightly shorter under the rule and Orange's slightly longer.",
        "caption": "Average costs when the leader pays for the follower's effort at the follower's own price.",
        "chart": _bars(
            "average cost",
            [
                _pair("Rivals", *costs(priced["feedback_nash"][0])),
                _pair("Committed, reached from the rivals' rule", *costs(_reached(priced))),
            ],
        ),
    }

    charts["schedules"] = {
        "look": "Under the plan Blue's bar is short and Orange's is very long. After a bump there is no bar, because the rod runs away.",
        "caption": "Average costs when the leader announces a plan and both controllers carry out their schedules.",
        "chart": _bars(
            "average cost",
            [
                _pair("Rivals", *costs(rivals)),
                _pair("Announced plan, nothing disturbs the rod", *costs(case["announced_plan"])),
                _pair("Announced plan, the rod is bumped once", None, None, note="runs away"),
            ],
        ),
    }
    if middle["announced_plan"]["bounded_after_bump"]:
        raise RuntimeError("the result file says that the rod stays bounded after the bump under the announced plan")

    charts["bump"] = {
        "look": "With the bump near Orange's end, Blue's bar under the committed rule is longer than its bar as a rival.",
        "caption": f"Average costs with one bump at time {middle['bump']['time']:g}, in the middle of the rod and near the follower's end.",
        "chart": _bars(
            "average cost",
            [
                _pair("Committed rule, no bump", *costs(_reached(middle))),
                _pair("Committed rule, bump in the middle", *bumped(_reached(middle))),
                _pair("Rivals, bump in the middle", *bumped(middle["feedback_nash"][0])),
                _pair("Committed rule, bump near Orange's end", *bumped(_reached(far))),
                _pair("Rivals, bump near Orange's end", *bumped(far["feedback_nash"][0])),
            ],
        ),
    }
    return charts


def build_results(results: Path) -> dict | None:
    """The findings of both manuscripts with their charts, for the Results page; None when a result file is missing.

    Each finding keeps the name, status and sentence that
    `textblocks.findings` gives it. `look` is one sentence on what the
    chart shows and `caption` says what is plotted.
    """
    found = textblocks.findings(results)
    if found is None:
        return None
    charts = {"nash": nash_charts(results), "commit": commit_charts(results)}
    papers = []
    for key in ("nash", "commit"):
        entries = []
        for finding in found:
            if finding["paper"] != key:
                continue
            entry = {"name": finding["name"], "status": finding["status"], "text": finding["text"]}
            entry.update(charts[key].get(finding["name"], {}))
            entries.append(entry)
        paper: dict = {"key": key, "findings": entries}
        settings = next((finding for finding in found if finding["paper"] == key and "modes" in finding), None)
        if settings is not None:
            paper["modes"], paper["leader_modes"] = settings["modes"], settings["leader_modes"]
        papers.append(paper)
    return {"papers": papers}
