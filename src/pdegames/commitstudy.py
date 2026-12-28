"""Experiments on committed feedback for the linear model.

Each function returns plain dictionaries that the task runner writes to
result files. Costs are averages over the ensemble of initial states with
covariance diag((1 + k^2 pi^2)^(-s)). Every entry that holds the leader's
cost holds the follower's cost next to it.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from . import galerkin, games, openfit, openloop
from .committed import CommittedProblem, Minimum
from .riccati import NoStabilizingSolution


def average(matrix: np.ndarray, covariance: np.ndarray) -> float:
    return float(np.trace(matrix @ covariance))


def minimum_record(minimum: Minimum, reference: tuple[float, float] | None = None, nash_gains: list[np.ndarray] | None = None) -> dict:
    """One local minimizer of the leader's problem as a plain record.

    `from_nash` says that the descent from the reference Nash gain ended
    here, and `from_nash_equilibria` lists every equilibrium, counted from
    one, from whose gain the descent ended here. With `nash_gains` the
    record holds the distance of the gain from each Nash gain, which is the
    distance of the kernels in L2.
    """
    reached = [1] if "nash" in minimum.labels else []
    reached += sorted(int(label.split("-")[1]) for label in minimum.labels if label.startswith("nash-"))
    out = {
        "leader_cost": minimum.leader_cost,
        "follower_cost": minimum.follower_cost,
        "kernel_norm": minimum.kernel_norm,
        "unstable_without_follower": minimum.unstable_without_follower,
        "hits": minimum.hits,
        "labels": list(minimum.labels),
        "from_nash": "nash" in minimum.labels,
        "from_nash_equilibria": reached,
        "gain": minimum.K.tolist(),
        "hessian_smallest": None if minimum.hessian_range is None else minimum.hessian_range[0],
        "hessian_largest": None if minimum.hessian_range is None else minimum.hessian_range[1],
        "converged": bool(minimum.converged),
        "stalled": bool(minimum.stalled),
        "gradient_norm": minimum.gradient_norm,
        "iterations": minimum.iterations,
    }
    if nash_gains:
        out["distance_from_nash"] = [float(np.linalg.norm(minimum.K - gain)) for gain in nash_gains]
    if reference is not None:
        out["leader_change_percent"] = 100.0 * (minimum.leader_cost - reference[0]) / reference[0]
        out["follower_change_percent"] = 100.0 * (minimum.follower_cost - reference[1]) / reference[1]
    return out


def nash_records(game: games.Game, covariance: np.ndarray, nash_start: np.ndarray | None = None) -> tuple[list[dict], list[games.Pair]]:
    """The feedback Nash pairs reached by alternating replies, first the one from the leader's regulator.

    With `nash_start`, the first pair is the one reached from that gain of
    the leader, which follows one equilibrium along a path of games.
    """
    pairs = openfit.reply_equilibria(game)
    if nash_start is not None:
        followed = games.nash_by_replies(game, k1=nash_start)[0]
        pairs = [followed] + [q for q in pairs if np.linalg.norm(q.K1 - followed.K1) > 1e-6 * (1.0 + np.linalg.norm(followed.K1))]
    records = [
        {
            "leader_cost": average(pair.P1, covariance),
            "follower_cost": average(pair.P2, covariance),
            "kernel_norm": float(np.linalg.norm(pair.K1)),
            "follower_kernel_norm": float(np.linalg.norm(pair.K2)),
            "unstable_without_follower": int(np.sum(np.linalg.eigvals(game.A - game.B1 @ pair.K1).real >= 0.0)),
            "unstable_without_leader": int(np.sum(np.linalg.eigvals(game.A - game.B2 @ pair.K2).real >= 0.0)),
        }
        for pair in pairs
    ]
    return records, pairs


def found_minima(
    game: games.Game,
    s: float,
    modes: int | None,
    random_starts: int = 24,
    extra_starts: list[tuple[str, np.ndarray]] | None = None,
    nash_start: np.ndarray | None = None,
    seed: int = 3003,
    center: str = "nash",
) -> tuple[dict, list[Minimum]]:
    """All local minimizers found by the fixed multistart protocol, with the Nash references."""
    covariance = galerkin.ensemble_covariance(game.n, s)
    nash, pairs = nash_records(game, covariance, nash_start)
    problem = CommittedProblem(game, covariance, modes=modes)
    extra = list(extra_starts or [])
    for index, pair in enumerate(pairs[1:], start=2):
        extra.append((f"nash-{index}", pair.K1))
    found = problem.multistart(random_starts=random_starts, seed=seed, extra_starts=extra, nash_gain=pairs[0].K1 if pairs else None, center=center)
    reference = (nash[0]["leader_cost"], nash[0]["follower_cost"]) if nash else None
    record = {
        "n": game.n,
        "ensemble_exponent": s,
        "leader_modes": modes,
        "feedback_nash": nash,
        "nash_gain": pairs[0].K1.tolist() if pairs else None,
        "minima": [minimum_record(m, reference, [pair.K1 for pair in pairs]) for m in found["minima"]],
        "starts": found["starts"],
        "rejected_random_draws": found["rejected_random_draws"],
        "inadmissible_starts": found["inadmissible_starts"],
        "not_converged": found["not_converged"],
        "end_states": found["end_states"],
        "seed": seed,
        "random_center": center,
        "riccati_solves": problem.riccati_solves,
        "lyapunov_solves": problem.lyapunov_solves,
    }
    return record, found["minima"]


# Classes of the leader's gain, in the order in which the search visits them.
LEADER_CLASSES = (2, 4, 8, 16)


def nested_minima(
    game: games.Game,
    s: float,
    classes: list[int | None],
    random_starts: int = 24,
    seed: int = 3003,
    center: str = "nash",
) -> list[tuple[dict, list[Minimum]]]:
    """The multistart search for a growing sequence of classes.

    The minimizers found in one class are added to the starting gains of
    the next one. A gain of a smaller class lies in the larger class, so
    the best point found cannot get worse when the class grows.
    """
    out: list[tuple[dict, list[Minimum]]] = []
    carried: list[tuple[str, np.ndarray]] = []
    for modes in classes:
        record, minima = found_minima(game, s, modes, random_starts, extra_starts=carried, seed=seed, center=center)
        out.append((record, minima))
        name = "all" if modes is None else str(modes)
        carried = [(f"class-{name}-{index}", minimum.K) for index, minimum in enumerate(minima)]
    return out


def classes_up_to(modes: int | None) -> list[int | None]:
    """The classes that the nested search visits before and including the given one."""
    if modes is None:
        return [*LEADER_CLASSES, None]
    return [c for c in LEADER_CLASSES if c < modes] + [modes]


def fixed_gain_rows(game: games.Game, covariance: np.ndarray) -> dict:
    """Costs of three gains of the leader that are not chosen by the search, each with the follower's best reply.

    The zero gain, the leader's own regulator gain for the case that the
    follower does nothing, and the gain that the descent reaches from the
    Nash gain when the leader may use all modes.
    """
    problem = CommittedProblem(game, covariance, modes=None)
    out: dict = {}

    def row(gain: np.ndarray) -> dict:
        evaluation = problem.evaluate(gain)
        if evaluation is None:
            return {"failed": "gain not admissible"}
        return {
            "leader_cost": evaluation.leader_cost,
            "follower_cost": evaluation.follower_cost,
            "kernel_norm": float(np.linalg.norm(gain)),
            "unstable_without_follower": problem.unstable_without_follower(gain),
        }

    out["zero_gain"] = row(np.zeros((game.B1.shape[1], game.n)))
    try:
        out["own_regulator"] = row(games.single_controller(game).K1)
    except (NoStabilizingSolution, np.linalg.LinAlgError, ValueError) as failure:
        out["own_regulator"] = {"failed": str(failure)}
    start = games.nash_by_replies(game)[0].K1
    problem.factor = problem.factor_at(start)
    result = problem.minimize(start)
    if result is None:
        out["committed_all_modes"] = {"failed": "start not admissible"}
    else:
        entry = row(result.K)
        entry["converged"] = bool(result.converged)
        entry["stalled"] = bool(result.stalled)
        out["committed_all_modes"] = entry
    return out


def concepts(game: games.Game, s: float, modes: int | None, random_starts: int = 24) -> dict:
    """Both players' averaged costs under every solution concept, for one game and one ensemble."""
    covariance = galerkin.ensemble_covariance(game.n, s)
    out: dict = {"n": game.n, "ensemble_exponent": s, "leader_modes": modes}
    team_pair, _ = games.team(game)
    out["team"] = {"leader_cost": average(team_pair.P1, covariance), "follower_cost": average(team_pair.P2, covariance)}
    record, _ = nested_minima(game, s, classes_up_to(modes), random_starts)[-1]
    out["feedback_nash"] = record["feedback_nash"]
    out["committed"] = record["minima"]
    out.update(fixed_gain_rows(game, covariance))
    try:
        open_loop = openloop.open_loop_nash(game)
        w1, w2 = openloop.plan_cost_matrices(game, open_loop.plan)
        out["open_loop_nash"] = {"leader_cost": average(w1, covariance), "follower_cost": average(w2, covariance), "stable_eigenvalues": open_loop.stable_eigenvalues}
    except NoStabilizingSolution as failure:
        out["open_loop_nash"] = {"failed": str(failure)}
    try:
        plan = openloop.announced_plan(game)
        l1, l2 = openloop.plan_cost_matrices(game, plan)
        out["announced_plan"] = {"leader_cost": average(l1, covariance), "follower_cost": average(l2, covariance)}
    except NoStabilizingSolution as failure:
        out["announced_plan"] = {"failed": str(failure)}
    return out


def bump_profile(n: int, center: float, width: float) -> np.ndarray:
    """Basis coefficients of a Gaussian profile with the given center and standard deviation, of unit norm in L2(0, 1)."""
    points = (np.arange(8192) + 0.5) / 8192
    values = np.exp(-0.5 * ((points - center) / width) ** 2)
    values /= np.sqrt(np.mean(values**2))
    return values @ galerkin.basis(n, points) / points.size


def costs_with_bump(
    generator: np.ndarray,
    cost_matrices: tuple[np.ndarray, np.ndarray],
    start: np.ndarray,
    time: float,
    bump: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Both costs along w' = generator w from w(0) = start, without and with the jump w -> w + bump at the given time.

    The costs are w' L_i w for the solutions L_i of the Lyapunov equations of
    the generator, so the cost of the motion after the jump is
    (w(time) + bump)' L_i (w(time) + bump).
    """
    from scipy.linalg import expm

    at_time = expm(generator * time) @ start
    without = [float(start @ m @ start) for m in cost_matrices]
    after = at_time + bump
    with_bump = [float(start @ m @ start - at_time @ m @ at_time + after @ m @ after) for m in cost_matrices]
    return without, with_bump


def disturbance_test(
    game: games.Game,
    s: float,
    modes: int | None,
    time: float = 1.0,
    center: float = 0.5,
    width: float = 0.05,
    size: float = 0.5,
    random_starts: int = 24,
) -> dict:
    """Both players' costs under each solution concept when the state is bumped once.

    At the given time the state receives size * |x0| * g, with g the unit
    Gaussian profile of `bump_profile`. Laws in feedback form keep acting on
    the bumped state. A control function of time is not changed by the bump.
    For each concept the record holds the averaged costs without the bump
    and the averaged extra cost of the bump, which is
    size^2 * trace(covariance) * g' L g because the term linear in the bump
    is odd in x0, and the costs from the four named profiles without and
    with the bump. For a pair of control functions of time the state after
    the bump follows the uncontrolled equation, so the cost is finite only
    if the bump has no component on a growing mode; the record then holds
    the size of that component.
    """
    n = game.n
    covariance = galerkin.ensemble_covariance(n, s)
    g = bump_profile(n, center, width)
    profiles = {name: galerkin.profile_coefficients(n, name) for name in ("one-hump", "two-humps", "tilt", "ripple")}
    total = float(np.trace(covariance))

    def record(generator: np.ndarray, matrices: tuple[np.ndarray, np.ndarray], lift: np.ndarray) -> dict:
        g_joint = np.concatenate([g, np.zeros(lift.shape[0] - n)])
        out = {
            "leader_cost": average(lift.T @ matrices[0] @ lift, covariance),
            "follower_cost": average(lift.T @ matrices[1] @ lift, covariance),
            "leader_cost_of_bump": size**2 * total * float(g_joint @ matrices[0] @ g_joint),
            "follower_cost_of_bump": size**2 * total * float(g_joint @ matrices[1] @ g_joint),
            "bounded_after_bump": True,
            "profiles": {},
        }
        for name, x0 in profiles.items():
            without, with_bump = costs_with_bump(generator, matrices, lift @ x0, time, size * float(np.linalg.norm(x0)) * g_joint)
            out["profiles"][name] = {"leader": [without[0], with_bump[0]], "follower": [without[1], with_bump[1]]}
        return out

    def feedback(k1: np.ndarray, k2: np.ndarray) -> dict:
        pair = games.cost_matrices(game, k1, k2)
        return record(pair.closed_loop(game), (pair.P1, pair.P2), np.eye(n))

    def plans_only(plan: openloop.Plan) -> dict:
        l1, l2 = openloop.plan_cost_matrices(game, plan)
        values, vectors = np.linalg.eig(game.A)
        growing = np.linalg.solve(vectors, g.astype(complex))[values.real >= 0]
        return {
            "leader_cost": average(l1, covariance),
            "follower_cost": average(l2, covariance),
            "bounded_after_bump": bool(np.all(np.abs(growing) < 1e-12)),
            "bump_on_growing_modes": float(np.linalg.norm(growing)),
            "largest_growth_rate": float(values.real.max()),
        }

    out: dict = {
        "n": n,
        "ensemble_exponent": s,
        "leader_modes": modes,
        "bump": {"time": time, "center": center, "standard_deviation": width, "size_over_norm_of_initial_state": size, "norm_in_the_basis": float(np.linalg.norm(g))},
    }
    team_pair, _ = games.team(game)
    out["team"] = feedback(team_pair.K1, team_pair.K2)
    found, minima = nested_minima(game, s, classes_up_to(modes), random_starts)[-1]
    nash_pairs = nash_records(game, covariance)[1]
    out["feedback_nash"] = [feedback(pair.K1, pair.K2) for pair in nash_pairs]
    problem = CommittedProblem(game, covariance, modes=modes)
    committed = []
    for minimum in minima:
        evaluation = problem.evaluate(minimum.K)
        entry = feedback(evaluation.K, evaluation.K2)
        entry["from_nash"] = "nash" in minimum.labels
        entry["labels"] = list(minimum.labels)
        entry["unstable_without_follower"] = minimum.unstable_without_follower
        committed.append(entry)
    out["committed"] = committed
    try:
        out["open_loop_nash"] = plans_only(openloop.open_loop_nash(game).plan)
    except NoStabilizingSolution as failure:
        out["open_loop_nash"] = {"failed": str(failure)}
    try:
        plan = openloop.announced_plan(game)
        out["announced_plan"] = plans_only(plan)
        reply = openloop.reply_to_plan(game, 2, plan.F, plan.c1)
        joint, l1, l2 = openloop.costs_of_plan_against_reply(game, plan.F, plan.c1, reply)
        out["announced_plan_follower_in_feedback_form"] = record(joint, (l1, l2), np.vstack([np.eye(n), plan.E]))
    except NoStabilizingSolution as failure:
        out["announced_plan"] = {"failed": str(failure)}
    return out


def follow(points: list[tuple[dict, dict]], n: int, weights: str, s: float, modes: int | None, random_starts: int = 12) -> list[dict]:
    """Minimizers along a list of games, each given by a label and the options of `games.model_game`.

    At each point the multistart protocol is run and the minimizers of the
    previous point are added as starts, so that each branch is followed for
    as long as it exists. The feedback Nash equilibrium is followed in the
    same way: alternating replies start from the leader's Nash gain of the
    previous point. An option "leader_weight" = (mode, weight) adds a weight
    on one mode to the leader's state cost.
    """
    previous: list[Minimum] = []
    nash_start: np.ndarray | None = None
    covariance = galerkin.ensemble_covariance(n, s)
    out = []
    for label, options in points:
        entry: dict = dict(label)
        options = dict(options)
        extra_weight = options.pop("leader_weight", None)
        try:
            game = games.model_game(n, weights=weights, **options)
            if extra_weight is not None:
                game = with_leader_weight(game, int(extra_weight[0]), float(extra_weight[1]))
            extra = [(f"previous-{index}", m.K) for index, m in enumerate(previous)]
            record, minima = found_minima(game, s, modes, random_starts, extra_starts=extra, nash_start=nash_start)
        except (NoStabilizingSolution, np.linalg.LinAlgError, ValueError) as failure:
            entry["failed"] = str(failure)[:100]
            out.append(entry)
            continue
        entry.update(record)
        try:
            team_pair, _ = games.team(game)
            entry["team"] = {"leader_cost": average(team_pair.P1, covariance), "follower_cost": average(team_pair.P2, covariance)}
        except (NoStabilizingSolution, np.linalg.LinAlgError, ValueError):
            entry["team"] = None
        entry["follower_input_on_unstable_modes"] = [float(v) for v in game.B2[np.diag(game.A) > 0, 0]]
        out.append(entry)
        previous = minima
        nash_start = np.array(entry.pop("nash_gain"))
    return out


def alignment_path(
    n: int,
    weights: str,
    s: float,
    modes: int | None,
    thetas: list[float],
    phis: list[float],
    random_starts: int = 12,
) -> list[dict]:
    """Minimizers along a path from the team (theta = 0) to the base game (theta = 1) and on to opposed interests (phi > 0)."""
    points = [({"theta": theta, "phi": 0.0}, {"theta": theta}) for theta in thetas]
    points += [({"theta": 1.0, "phi": phi}, {"phi": phi}) for phi in phis if phi > 0.0]
    return follow(points, n, weights, s, modes, random_starts)


def removal_path(kind: str, values: list[float], n: int, weights: str, s: float, modes: int | None, random_starts: int = 12, mode: int = 0) -> list[dict]:
    """Minimizers of the base game as one feature is changed step by step.

    kind = "effort_weight": the weight s1 on the follower's effort in the leader's cost.
    kind = "follower_position": the center of the follower's actuator, of fixed
    width 0.23; at the center 0.5 the follower does not act on the odd modes.
    kind = "leader_weight": an extra weight on the mode `mode` in the leader's state cost.
    """
    if kind == "effort_weight":
        points = [({"s1": v}, {"s1": v}) for v in values]
    elif kind == "follower_position":
        points = [({"follower_center": v}, {"follower_interval": (v - 0.115, v + 0.115)}) for v in values]
    elif kind == "leader_weight":
        points = [({"mode": mode, "extra_weight": v}, {"leader_weight": (mode, v)}) for v in values]
    else:
        raise ValueError(f"unknown kind {kind}")
    return follow(points, n, weights, s, modes, random_starts)


def with_leader_weight(game: games.Game, mode: int, weight: float) -> games.Game:
    """The game with an extra weight on one mode in the leader's state cost."""
    q1 = game.Q1.copy()
    q1[mode, mode] += weight
    return dataclasses.replace(game, Q1=q1)


def refinement(
    weights: str,
    s: float,
    modes: int | None,
    sizes: list[int],
    samples: int = 2001,
) -> list[dict]:
    """The committed gain reached from the Nash gain as the number of modes grows.

    The kernel of each gain is compared with that of the next size on a
    grid of the interval, in the L2 norm. `modes=None` lets the leader use
    all modes, which is the comparison without a restricted class.
    """
    x = (np.arange(samples) + 0.5) / samples
    rows = []
    previous_kernel = None
    for n in sizes:
        game = games.model_game(n, weights=weights)
        covariance = galerkin.ensemble_covariance(n, s)
        problem = CommittedProblem(game, covariance, modes=modes)
        pair = games.nash_by_replies(game)[0]
        start = problem.restrict(pair.K1)
        problem.factor = problem.factor_at(start)
        result = problem.minimize(start)
        row: dict = {"n": n, "leader_modes": modes if modes is not None else n}
        nash = (average(pair.P1, covariance), average(pair.P2, covariance))
        row["nash_leader_cost"], row["nash_follower_cost"] = nash
        row["nash_kernel_norm"] = float(np.linalg.norm(pair.K1))
        # How far the assumptions of the proved statements are from failing at this size.
        row["follower_state_weight_smallest_eigenvalue"] = float(np.linalg.eigvalsh(game.Q2)[0])
        unstable = np.flatnonzero(np.diag(game.A) > 0)
        row["follower_state_weight_on_unstable_modes"] = float(np.linalg.eigvalsh(game.Q2[np.ix_(unstable, unstable)])[0])
        row["smallest_variance"] = float(np.diag(covariance).min())
        if result is None:
            row["failed"] = "start not admissible"
            rows.append(row)
            continue
        row.update(minimum_record(result, nash))
        row["from_nash"] = True
        row.pop("gain", None)
        kernel = galerkin.kernel(result.K, x)[0]
        if previous_kernel is not None:
            row["kernel_change"] = float(np.sqrt(np.mean((kernel - previous_kernel) ** 2)) / np.sqrt(np.mean(kernel**2)))
        previous_kernel = kernel
        rows.append(row)
    return rows


# Exponents of the ensembles that the study uses: smooth, rough, and equal variances.
ENSEMBLE_EXPONENTS = (2.0, 1.0, 0.0)


def kernels(weights: str, s: float, modes: int | None, n: int, samples: int = 201) -> dict:
    """The committed gain reached from the Nash gain as a function on the interval.

    The record holds the kernels of the leader's gain and of the follower's
    reply at the minimum reached from the Nash gain, and the kernels of the
    two Nash gains, on an even grid of the interval. A kernel k belongs to
    the law u = -integral of k(x) y(x) dx.

    It also holds the eigenvalues of P_i(K) - P_i(Nash) for both players.
    A bump of the state by a profile g adds a multiple of g' P_i g to the
    averaged cost of player i, so the sign of g' (P_i(K) - P_i(Nash)) g
    says under which pair of laws the bump is cheaper, for every g. The
    eigenvectors of the three smallest and three largest eigenvalues of the
    leader's difference are stored as functions on the grid.
    """
    x = np.linspace(0.0, 1.0, samples)
    game = games.model_game(n, weights=weights)
    covariance = galerkin.ensemble_covariance(n, s)
    problem = CommittedProblem(game, covariance, modes=modes)
    pair = games.nash_by_replies(game)[0]
    start = problem.restrict(pair.K1)
    problem.factor = problem.factor_at(start)
    result = problem.minimize(start)
    out: dict = {
        "weights": weights,
        "ensemble_exponent": s,
        "leader_modes": modes if modes is not None else "all",
        "nash_leader_kernel": galerkin.kernel(pair.K1, x)[0].tolist(),
        "nash_follower_kernel": galerkin.kernel(pair.K2, x)[0].tolist(),
        "nash_leader_gain_by_mode": np.asarray(pair.K1)[0].tolist(),
        "variance_by_mode": np.diag(covariance).tolist(),
        "nash_leader_cost": average(pair.P1, covariance),
        "nash_follower_cost": average(pair.P2, covariance),
    }
    if result is None:
        out["failed"] = "start not admissible"
        return out
    evaluation = problem.evaluate(result.K)
    out.update(minimum_record(result, (out["nash_leader_cost"], out["nash_follower_cost"]), [pair.K1]))
    out["from_nash"] = True
    out["after_a_bump"] = {}
    for player, committed, nash in (("leader", evaluation.P1, pair.P1), ("follower", evaluation.P2, pair.P2)):
        values, vectors = np.linalg.eigh(0.5 * ((committed - nash) + (committed - nash).T))
        entry = {
            "eigenvalues": values.tolist(),
            "negative": int(np.sum(values < 0)),
            "positive": int(np.sum(values > 0)),
            "mean": float(np.mean(values)),
        }
        if player == "leader":
            entry["profiles_smallest"] = [galerkin.kernel(vectors[:, index][None, :], x)[0].tolist() for index in range(3)]
            entry["profiles_largest"] = [galerkin.kernel(vectors[:, -1 - index][None, :], x)[0].tolist() for index in range(3)]
            entry["modes_smallest"] = vectors[:, 0].tolist()
            entry["modes_largest"] = vectors[:, -1].tolist()
        out["after_a_bump"][player] = entry
    out["leader_kernel"] = galerkin.kernel(result.K, x)[0].tolist()
    out["follower_kernel"] = galerkin.kernel(evaluation.K2, x)[0].tolist()
    out["leader_gain_by_mode"] = np.asarray(result.K)[0].tolist()
    # The same pair of laws on the other ensembles: the laws do not change, the averages do.
    out["on_ensemble"] = {}
    for exponent in ENSEMBLE_EXPONENTS:
        other = galerkin.ensemble_covariance(n, exponent)
        out["on_ensemble"][f"{exponent:g}"] = {
            "leader_cost": average(evaluation.P1, other),
            "follower_cost": average(evaluation.P2, other),
            "nash_leader_cost": average(pair.P1, other),
            "nash_follower_cost": average(pair.P2, other),
        }
    return out


# ---------------------------------------------------------------------- one state, by hand


def scalar_stationary_points(a: float, b1: float, b2: float, q1: float, q2: float, r1: float, r2: float) -> list[dict]:
    """Stationary points of the leader's cost in the game with one state and no cross weights.

    With z = a - b1 K, the follower's reply gives the closed-loop rate
    -sqrt(z^2 + c), c = b2^2 q2 / r2, and for unit variance of the initial
    state

        J1(z) = (q1 + rho (a - z)^2) / (2 sqrt(z^2 + c)),   rho = r1 / b1^2,
        J2(z) = (r2 / b2^2) (z + sqrt(z^2 + c)).

    The stationary points of J1 are the real roots of
    z^3 + beta z - 2 a c = 0 with beta = 2 c - a^2 - q1 / rho.
    """
    rho = r1 / b1**2
    c = b2**2 * q2 / r2
    beta = 2.0 * c - a**2 - q1 / rho
    roots = np.roots([1.0, 0.0, beta, -2.0 * a * c])
    out = []
    for z in sorted(float(root.real) for root in roots if abs(root.imag) < 1e-9 * (1.0 + abs(root))):
        rate = np.sqrt(z * z + c)
        second = 3.0 * z * z + beta  # J1'' at a stationary point has the sign of the derivative of the cubic
        out.append(
            {
                "z": z,
                "leader_gain": (a - z) / b1,
                "follower_gain": (z + rate) / b2,
                "leader_cost": (q1 + rho * (a - z) ** 2) / (2.0 * rate),
                "follower_cost": (r2 / b2**2) * (z + rate),
                "minimum": bool(second > 0.0),
            }
        )
    return out


def scalar_leader_cost(z: np.ndarray, a: float, c: float, rho: float, q1: float, sigma: float = 0.0) -> np.ndarray:
    """Leader's cost in the game with one state, as a function of z = a - b1 K.

    sigma = s1 / b2^2 weighs the follower's effort in the leader's cost.
    """
    z = np.asarray(z, dtype=float)
    w = np.sqrt(z * z + c)
    return (q1 + rho * (a - z) ** 2 + sigma * (z + w) ** 2) / (2.0 * w)


def scalar_leader_slope(z: np.ndarray, a: float, c: float, rho: float, q1: float, sigma: float = 0.0) -> np.ndarray:
    """Derivative of scalar_leader_cost: (rho g(z) + sigma (z + w)^2 (2 w - z)) / (2 w^3)."""
    z = np.asarray(z, dtype=float)
    w = np.sqrt(z * z + c)
    beta = 2.0 * c - a * a - q1 / rho
    g = z**3 + beta * z - 2.0 * a * c
    return (rho * g + sigma * (z + w) ** 2 * (2.0 * w - z)) / (2.0 * w**3)


def scalar_effort_weight_bound(a: float, c: float, rho: float, q1: float) -> float:
    """Value of sigma above which the leader's cost has no stationary point with z >= 0 (sufficient)."""
    beta = 2.0 * c - a * a - q1 / rho
    largest = 2.0 * a * c + (2.0 * (-beta / 3.0) ** 1.5 if beta < 0.0 else 0.0)
    return rho * largest / c**1.5


def scalar_minima(a: float, c: float, rho: float, q1: float, sigma: float, span: float = 60.0, points: int = 240001) -> list[dict]:
    """Local minima of the leader's cost on a fine grid, refined by bisection of the slope."""
    grid = np.linspace(-span, span, points)
    slope = scalar_leader_slope(grid, a, c, rho, q1, sigma)
    out = []
    for i in np.nonzero((slope[:-1] < 0.0) & (slope[1:] >= 0.0))[0]:
        low, high = grid[i], grid[i + 1]
        for _ in range(80):
            middle = 0.5 * (low + high)
            if scalar_leader_slope(middle, a, c, rho, q1, sigma) < 0.0:
                low = middle
            else:
                high = middle
        z = 0.5 * (low + high)
        out.append({"z": float(z), "leader_cost": float(scalar_leader_cost(z, a, c, rho, q1, sigma))})
    return out


def scalar_example(a: float, b1: float, b2: float, q1: float, q2: float, r1: float, r2: float, weights: list[float]) -> dict:
    """The one-state example: stationary points without cross weight, and the minima as s1 grows."""
    rho = r1 / b1**2
    c = b2**2 * q2 / r2
    beta = 2.0 * c - a * a - q1 / rho
    sweep = []
    for s1 in weights:
        minima = scalar_minima(a, c, rho, q1, s1 / b2**2)
        for m in minima:
            m["leader_gain"] = (a - m["z"]) / b1
            m["follower_cost"] = (r2 / b2**2) * (m["z"] + np.sqrt(m["z"] ** 2 + c))
        sweep.append({"s1": s1, "minima": minima})
    return {
        "parameters": {"a": a, "b1": b1, "b2": b2, "q1": q1, "q2": q2, "r1": r1, "r2": r2},
        "c": c,
        "rho": rho,
        "beta": beta,
        "threshold_for_two_minima": -3.0 * (a * a * c * c) ** (1.0 / 3.0),
        "two_minima": bool(beta < -3.0 * (a * a * c * c) ** (1.0 / 3.0)),
        "stationary_points": scalar_stationary_points(a, b1, b2, q1, q2, r1, r2),
        "sufficient_s1": scalar_effort_weight_bound(a, c, rho, q1) * b2**2 if a >= 0.0 else None,
        "effort_weight_sweep": sweep,
    }


# ---------------------------------------------------------------------- controls on the search


def price_sweep(n: int, prices: list[float], s: float, modes: int, random_starts: int = 24) -> list[dict]:
    """The nested search for the weights S with a price s1 on the follower's effort in the leader's cost."""
    rows = []
    for price in prices:
        game = games.model_game(n, weights="S", s1=price)
        record, _ = nested_minima(game, s, classes_up_to(modes), random_starts)[-1]
        record["s1"] = price
        rows.append(record)
    return rows


def start_variants(weights: str, n: int, s: float, modes: int, seeds: list[int], random_starts: int = 24) -> dict:
    """The nested search repeated with other seeds and with random gains drawn around the zero gain.

    Each variant lists the points it found. `union` merges them by the
    distance of the gains, with the tolerance of the search, and records
    which variants found each point.
    """
    game = games.model_game(n, weights=weights)
    variants = []
    for seed in seeds:
        variants.append((f"seed-{seed}", seed, "nash"))
    variants.append((f"zero-{seeds[0]}", seeds[0], "zero"))
    out: dict = {"weights": weights, "n": n, "ensemble_exponent": s, "leader_modes": modes, "variants": []}
    union: list[dict] = []
    for name, seed, center in variants:
        record, _ = nested_minima(game, s, classes_up_to(modes), random_starts, seed=seed, center=center)[-1]
        record["variant"] = name
        out["variants"].append(record)
        for minimum in record["minima"]:
            gain = np.asarray(minimum["gain"])
            for known in union:
                if np.linalg.norm(np.asarray(known["gain"]) - gain) <= 1e-5 * max(np.linalg.norm(known["gain"]), 1e-300):
                    known["found_by"].append(name)
                    break
            else:
                union.append({**{k: minimum[k] for k in ("leader_cost", "follower_cost", "kernel_norm", "unstable_without_follower", "gain", "stalled", "hessian_smallest")}, "found_by": [name]})
    union.sort(key=lambda item: item["leader_cost"])
    out["union"] = union
    return out
