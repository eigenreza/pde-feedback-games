"""Experiments on the polynomial feedback Nash pair of the cubic model.

Three measurements, each returning plain dictionaries that the task runner
writes to result files:

* the block systems of the coupled Taylor expansion (size, conditioning,
  size of the forms, behavior when modes are added);
* the residuals of the two coupled equations at held-out states;
* the equilibrium test, which uses neither the expansion nor its equations:
  from held-out initial states each player re-optimizes by open-loop optimal
  control against the other's fixed polynomial law, and the gain from doing
  so is compared with the cost the player pays without deviating.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from . import galerkin, games, nashtaylor, trajectories, valuefn
from .poly import Poly, forms_of_degree

HELD_OUT_SEED = 2002


def cubic_drift(game: games.Game, kappa: float) -> list[Poly]:
    """The drift of the cubic model as polynomials in the mode coefficients."""
    cubic = valuefn.cubic_polynomials(game.n, kappa)
    return [Poly.linear(game.A[i]) + cubic[i] for i in range(game.n)]


@lru_cache(maxsize=16)
def polynomial_pair(n: int, weights: str, kappa: float, degree: int, conditioning: bool = False):
    """The game, its linear-quadratic Nash pair and the polynomial pair of the given degree."""
    game = games.model_game(n, weights=weights)
    pair = games.nash_by_replies(game)[0]
    solution = nashtaylor.taylor_nash(cubic_drift(game, kappa), game, pair.P1, pair.P2, degree, conditioning=conditioning)
    return game, pair, solution


@lru_cache(maxsize=16)
def reply_problem(n: int, weights: str, kappa: float, degree: int, player: int, decades: float):
    """Control problem of one player against the other's fixed polynomial law, with horizon and tail matrix."""
    game, pair, solution = polynomial_pair(n, weights, kappa, degree)
    model = galerkin.make_model(n, kappa=kappa)
    if player == 1:
        own = valuefn.model_problem(model, game.B1, game.Q1, game.r1)
        problem = valuefn.with_feedback(own, game.B2, solution.law2, weight_on_other=game.s1)
        tail, law, value = pair.P1, solution.law1, solution.V1
    else:
        own = valuefn.model_problem(model, game.B2, game.Q2, game.r2)
        problem = valuefn.with_feedback(own, game.B1, solution.law1, weight_on_other=game.s2)
        tail, law, value = pair.P2, solution.law2, solution.V2
    horizon = trajectories.horizon_for(problem, tail, decades=decades)
    return problem, tail, horizon, law, value


def held_out_directions(n: int, s: float, count: int, seed: int = HELD_OUT_SEED) -> np.ndarray:
    """States of unit ensemble norm: x = C^(1/2) z / |z| with z standard normal and C the ensemble covariance."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(count, n))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return z * np.sqrt(np.diag(galerkin.ensemble_covariance(n, s)))[None, :]


def defect_task(task: tuple) -> dict:
    """One re-optimization: player, initial state, cost without deviating and best cost."""
    n, weights, kappa, degree, player, radius, index, x0, tol, decades = task
    problem, tail, horizon, law, value = reply_problem(n, weights, kappa, degree, player, decades)
    x0 = np.asarray(x0)
    row = {"degree": degree, "player": player, "radius": radius, "state": index, "norm": float(np.linalg.norm(x0))}
    try:
        best = trajectories.solve_optimal(problem, x0, horizon, tail, tol=tol)
    except trajectories.TrajectoryFailure as failure:
        row["failed"] = str(failure)[:80]
        return row
    own = trajectories.closed_loop_cost(problem, lambda x: np.array([u(x) for u in law]), x0, horizon, tail)
    row.update(cost=own, best=best.value, polynomial=float(value(x0)), nodes=int(len(best.times)), collocation_residual=float(best.residual))
    return row


def guarded_defect_task(task: tuple) -> dict:
    """As defect_task in a worker process; a case that runs out of memory comes back marked instead of ending the run."""
    try:
        return defect_task(task)
    except MemoryError:
        return {"out_of_memory": True}


def repeat_marked(rows: list[dict], tasks: list[tuple], run=defect_task) -> int:
    """Repeat, one at a time, the cases that ran out of memory in a worker; returns how many there were.

    The sparse factorization of a large boundary value problem can need several
    gigabytes, and several workers can reach that at the same moment. The
    repetition happens after the workers have ended and have given their memory
    back. A case that fails again raises MemoryError.
    """
    marked = [i for i, row in enumerate(rows) if row.get("out_of_memory")]
    for i in marked:
        rows[i] = run(tasks[i])
    return len(marked)


def _order(radii: list[float], values: list[float]) -> float | None:
    """Slope of log value against log radius by least squares; None with fewer than two points."""
    if len(radii) < 2:
        return None
    return float(np.polyfit(np.log(radii), np.log(values), 1)[0])


def _local_orders(per_radius: list[dict], floor: float) -> list[dict]:
    """Slopes between neighboring radii at which no reference solution failed.

    The slope of the largest gain is reported only where the largest relative
    gain is ten floors up at both radii, so that it measures the pair and not
    the error of the reference.
    """
    whole = [p for p in per_radius if p.get("failed", 1) == 0]
    out = []
    for small, large in zip(whole[:-1], whole[1:]):
        step = np.log(large["radius"] / small["radius"])
        entry = {
            "from": small["radius"],
            "to": large["radius"],
            "value_error": float(np.log(large["max_absolute_value_error"] / small["max_absolute_value_error"]) / step),
            "largest_gain": None,
        }
        if min(small["max_relative_gain"], large["max_relative_gain"]) > 10.0 * floor:
            entry["largest_gain"] = float(np.log(large["max_gain"] / small["max_gain"]) / step)
        out.append(entry)
    return out


def summarize_defects(rows: list[dict], tol: float) -> list[dict]:
    """Maximum and median of the gain from deviating, per degree, player and radius.

    The relative gain is (J - J_best) / J. Values below ten times the
    collocation tolerance cannot be told from the error of the reference and
    are counted separately. Orders are fitted to the medians above that floor
    and, separately, to the largest gain over the states at the radii where
    no reference solution failed and the largest gain is ten floors up.
    """
    floor = 10.0 * tol
    out = []
    keys = sorted({(r["degree"], r["player"]) for r in rows})
    for degree, player in keys:
        per_radius = []
        for radius in sorted({r["radius"] for r in rows}):
            group = [r for r in rows if (r["degree"], r["player"], r["radius"]) == (degree, player, radius)]
            good = [r for r in group if "cost" in r and np.isfinite(r["cost"])]
            if not good:
                per_radius.append({"radius": radius, "states": len(group), "failed": len(group)})
                continue
            gain = np.array([r["cost"] - r["best"] for r in good])
            relative = gain / np.array([r["cost"] for r in good])
            value_error = np.array([abs(r["polynomial"] - r["best"]) / r["best"] for r in good])
            per_radius.append(
                {
                    "radius": radius,
                    "states": len(group),
                    "failed": len(group) - len(good),
                    "below_floor": int(np.sum(relative < floor)),
                    "max_relative_gain": float(relative.max()),
                    "median_relative_gain": float(np.median(relative)),
                    "median_gain": float(np.median(gain)),
                    "max_gain": float(gain.max()),
                    "median_cost": float(np.median([r["cost"] for r in good])),
                    "median_value_error": float(np.median(value_error)),
                    "max_value_error": float(value_error.max()),
                    "max_absolute_value_error": float(np.max([abs(r["polynomial"] - r["best"]) for r in good])),
                }
            )
        usable = [p for p in per_radius if p.get("median_relative_gain", 0.0) > floor]
        # The largest gain over the states rises above the floor at smaller radii than the median does.
        clean = [p for p in per_radius if p.get("failed", 1) == 0 and p.get("max_relative_gain", 0.0) > 10.0 * floor]
        out.append(
            {
                "degree": degree,
                "player": player,
                "radii": per_radius,
                "order_of_gain": _order([p["radius"] for p in usable], [p["median_gain"] for p in usable]),
                "order_of_value_error": _order(
                    [p["radius"] for p in per_radius if p.get("median_value_error", 0.0) > floor],
                    [p["median_value_error"] * p["median_cost"] for p in per_radius if p.get("median_value_error", 0.0) > floor],
                ),
                "radii_used_for_order": [p["radius"] for p in usable],
                "order_of_largest_gain": _order([p["radius"] for p in clean], [p["max_gain"] for p in clean]),
                "radii_used_for_largest": [p["radius"] for p in clean],
                "local_orders": _local_orders(per_radius, floor),
            }
        )
    return out


def equilibrium_test(
    n: int,
    weights: str = "S",
    kappa: float = 1.0,
    degrees: tuple[int, ...] = (2, 4),
    radii: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4),
    count: int = 64,
    s: float = 2.0,
    tol: float = 1e-10,
    decades: float = 8.0,
    workers: int = 4,
    progress=None,
) -> dict:
    """Each player re-optimizes against the other's fixed law from held-out states on ensemble spheres."""
    directions = held_out_directions(n, s, count)
    tasks = [
        (n, weights, kappa, degree, player, radius, index, tuple(radius * directions[index]), tol, decades)
        for degree in degrees
        for player in (1, 2)
        for radius in radii
        for index in range(count)
    ]
    rows = []
    if workers <= 1:
        for task in tasks:
            rows.append(defect_task(task))
            if progress:
                progress(len(rows), len(tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(guarded_defect_task, tasks, chunksize=4):
                rows.append(row)
                if progress:
                    progress(len(rows), len(tasks))
        repeated = repeat_marked(rows, tasks)
        if repeated:
            warnings.warn(f"{repeated} case(s) ran out of memory in a worker and were repeated one at a time", RuntimeWarning, stacklevel=2)
    return {
        "setting": {
            "n": n,
            "weights": weights,
            "kappa": kappa,
            "degrees": list(degrees),
            "radii": list(radii),
            "states": count,
            "ensemble_exponent": s,
            "seed": HELD_OUT_SEED,
            "collocation_tolerance": tol,
            "horizon_decades": decades,
            "relative_gain": "(J - J_best) / J",
            "floor": 10.0 * tol,
        },
        "summary": summarize_defects(rows, tol),
        "rows": rows,
    }


def _gauss_nodes(times: np.ndarray, order: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of a composite Gauss rule on the intervals between the given times."""
    x, w = np.polynomial.legendre.leggauss(order)
    left, right = times[:-1, None], times[1:, None]
    half = (right - left) / 2.0
    return (left + half * (x[None, :] + 1.0)).ravel(), (half * w[None, :]).ravel()


def _stacked(polys: list[Poly]) -> tuple[np.ndarray, np.ndarray]:
    """Common exponents of a list of polynomials and the matrix of their coefficients, one row per polynomial."""
    index: dict[tuple[int, ...], int] = {}
    for poly in polys:
        for exponent in poly.terms:
            index.setdefault(exponent, len(index))
    n = polys[0].n
    matrix = np.zeros((len(polys), len(index)))
    for row, poly in enumerate(polys):
        for exponent, value in poly.terms.items():
            matrix[row, index[exponent]] = value
    exponents = np.array(list(index), dtype=np.int64).reshape(len(index), n)
    return exponents, matrix


def _gain_task(task: tuple) -> dict:
    """One closed-loop trajectory of a polynomial pair and the integrals of the squared differences of laws along it."""
    from scipy.integrate import solve_ivp

    from .poly import monomial_values

    field_exponents, field_matrix, differences, x0, horizon, labels = task
    x0 = np.asarray(x0)

    def field(_, x):
        return field_matrix @ monomial_values(field_exponents, x[None, :])[0]

    path = solve_ivp(field, (0.0, horizon), x0, method="DOP853", rtol=1e-11, atol=1e-16 * float(np.linalg.norm(x0)), dense_output=True)
    nodes, node_weights = _gauss_nodes(path.t)
    states = path.sol(nodes).T
    row = {"norm": float(np.linalg.norm(x0))}
    for label, (exponents, matrix, weight) in zip(labels, differences):
        values = monomial_values(exponents, states) @ matrix.T
        row[label] = float(weight * np.sum(node_weights * np.sum(values**2, axis=1)))
    return row


def gain_by_reply_expansion(
    n: int,
    weights: str = "S",
    kappa: float = 1.0,
    degrees: tuple[int, ...] = (2, 4),
    reply_degrees: tuple[int, ...] = (6, 8),
    radii: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4),
    count: int = 64,
    s: float = 2.0,
    pair: games.Pair | None = None,
    label: str = "alternating replies",
    decades: float = 12.0,
    profile_modes: int | None = None,
    workers: int = 1,
) -> dict:
    """The gain from deviating, measured without subtracting two costs.

    By the cost identity the gain of player i from leaving the pair of
    degree k equals r_i times the integral of |mu_i - mu_W|^2 along the
    closed loop of the pair, where mu_i is the player's law in the pair and
    mu_W is its best reply to the other player's fixed law. The best reply
    is the feedback of a problem with one controller, and its value
    function W is expanded here to the degree d by the recursion for one
    controller. The forms of W up to the degree k are those of the pair, so
    the difference of the two laws is a polynomial without terms of degree
    below k, and only these terms are kept: nothing small is obtained as a
    difference of two large numbers. The largest coefficient that is
    dropped is recorded. With mu_W from the expansion of degree d the
    integral differs from the gain by a term of the order |x0|^(k + d + 2)
    for the odd model, against |x0|^(2k + 2) for the gain itself.

    The initial states are the sampled states of the model with
    `profile_modes` modes, cut to the first n coefficients, so that models
    with different numbers of modes start from the same profiles. Counted
    work: one linear solve per even degree up to d for each player and
    pair, and one closed-loop trajectory per pair and initial state.
    """
    game = games.model_game(n, weights=weights)
    if pair is None:
        pair = games.nash_by_replies(game)[0]
    model = galerkin.make_model(n, kappa=kappa)
    drift = cubic_drift(game, kappa)
    directions = held_out_directions(max(n, profile_modes or n), s, count)[:, :n]
    rate = -float(np.linalg.eigvals(pair.closed_loop(game)).real.max())
    horizon = decades * np.log(10.0) / rate
    rows = []
    dropped = 0.0
    for degree in degrees:
        solution = nashtaylor.taylor_nash(drift, game, pair.P1, pair.P2, degree, conditioning=False)
        closed = [drift[i] for i in range(n)]
        for column, law in enumerate(solution.law1):
            closed = [closed[i] + law * float(game.B1[i, column]) for i in range(n)]
        for column, law in enumerate(solution.law2):
            closed = [closed[i] + law * float(game.B2[i, column]) for i in range(n)]
        field_exponents, field_matrix = _stacked(closed)
        differences, labels = [], []
        for player in (1, 2):
            if player == 1:
                own = valuefn.model_problem(model, game.B1, game.Q1, game.r1)
                problem = valuefn.with_feedback(own, game.B2, solution.law2, weight_on_other=game.s1)
                law, weight = solution.law1, game.r1
            else:
                own = valuefn.model_problem(model, game.B2, game.Q2, game.r2)
                problem = valuefn.with_feedback(own, game.B1, solution.law1, weight_on_other=game.s2)
                law, weight = solution.law2, game.r2
            for d in reply_degrees:
                if d <= degree:
                    continue
                reply = valuefn.taylor_value(problem, d).law
                kept = []
                for mine, best in zip(law, reply):
                    difference = mine - best
                    low = difference.truncate(degree - 1)
                    dropped = max(dropped, low.max_abs() / max(mine.max_abs(), 1e-300))
                    kept.append(difference - low)
                exponents, matrix = _stacked(kept)
                differences.append((exponents, matrix, weight))
                labels.append(f"gain_{player}_{d}")
        tasks = [(field_exponents, field_matrix, differences, tuple(radius * directions[index]), horizon, labels) for radius in radii for index in range(count)]
        keys = [(radius, index) for radius in radii for index in range(count)]
        if workers <= 1:
            results = [_gain_task(task) for task in tasks]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_gain_task, tasks, chunksize=4))
        for (radius, index), result in zip(keys, results):
            for player in (1, 2):
                row = {"degree": degree, "player": player, "radius": radius, "state": index, "norm": result["norm"]}
                for d in reply_degrees:
                    if d > degree:
                        row[f"gain_{d}"] = result[f"gain_{player}_{d}"]
                rows.append(row)
    summary = []
    for degree in degrees:
        for player in (1, 2):
            entry = {"degree": degree, "player": player, "radii": []}
            previous = None
            for radius in radii:
                chosen = [r for r in rows if r["degree"] == degree and r["player"] == player and r["radius"] == radius]
                line = {"radius": radius}
                for d in reply_degrees:
                    if d > degree:
                        line[f"largest_gain_{d}"] = float(max(r[f"gain_{d}"] for r in chosen))
                        if previous is not None:
                            line[f"order_{d}"] = float(np.log(line[f"largest_gain_{d}"] / previous[f"largest_gain_{d}"]) / np.log(radius / previous["radius"]))
                entry["radii"].append(line)
                previous = line
            summary.append(entry)
    return {
        "setting": {
            "n": n,
            "weights": weights,
            "equilibrium": label,
            "kappa": kappa,
            "degrees": list(degrees),
            "reply_degrees": list(reply_degrees),
            "radii": list(radii),
            "states": count,
            "ensemble_exponent": s,
            "profile_modes": max(n, profile_modes or n),
            "seed": HELD_OUT_SEED,
            "largest_dropped_coefficient": dropped,
        },
        "summary": summary,
        "rows": rows,
    }


def compare_gains(identity: dict, reoptimized: dict) -> list[dict]:
    """The gain from the cost identity against the gain from re-optimization, state by state.

    Both results must use the same initial states. Only states at which
    the relative gain of the re-optimization is above ten times its floor
    are compared. Per degree, player and radius: the number of such states
    and the smallest, the median and the largest ratio of the two gains.
    """
    top = max(identity["setting"]["reply_degrees"])
    found = {(r["degree"], r["player"], r["radius"], r["state"]): r[f"gain_{top}"] for r in identity["rows"]}
    floor = 10.0 * reoptimized["setting"]["floor"]
    ratios: dict[tuple, list[float]] = {}
    for row in reoptimized["rows"]:
        key = (row["degree"], row["player"], row["radius"], row["state"])
        if "failed" in row or key not in found:
            continue
        gain = row["cost"] - row["best"]
        if gain > floor * row["cost"]:
            ratios.setdefault(key[:3], []).append(found[key] / gain)
    return [
        {"degree": degree, "player": player, "radius": radius, "states": len(values), "smallest": float(min(values)), "median": float(np.median(values)), "largest": float(max(values))}
        for (degree, player, radius), values in sorted(ratios.items())
    ]


def residuals_at(game: games.Game, kappa: float, solution: nashtaylor.PolynomialNash, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Values of the two coupled equations at the rows of `points`, and the two running costs there."""
    model = galerkin.make_model(game.n, kappa=kappa)
    drift = np.array([model.drift(x) for x in points])
    g1 = np.column_stack([component(points) for component in solution.V1.gradient()])
    g2 = np.column_stack([component(points) for component in solution.V2.gradient()])
    w11, w21, w12, w22 = g1 @ game.B1, g1 @ game.B2, g2 @ game.B1, g2 @ game.B2
    q1 = np.einsum("pi,ij,pj->p", points, game.Q1, points)
    q2 = np.einsum("pi,ij,pj->p", points, game.Q2, points)

    def square(w):
        return np.sum(w * w, axis=1)

    e1 = q1 + np.sum(g1 * drift, axis=1) - square(w11) / (4 * game.r1) - np.sum(w21 * w22, axis=1) / (2 * game.r2) + game.s1 * square(w22) / (4 * game.r2**2)
    e2 = q2 + np.sum(g2 * drift, axis=1) - square(w22) / (4 * game.r2) - np.sum(w12 * w11, axis=1) / (2 * game.r1) + game.s2 * square(w11) / (4 * game.r1**2)
    # Running costs under the two laws u_i = -B_i' grad V_i / (2 r_i): the scale against which a residual is read.
    effort1, effort2 = square(w11) / (4 * game.r1**2), square(w22) / (4 * game.r2**2)
    running1 = q1 + game.r1 * effort1 + game.s1 * effort2
    running2 = q2 + game.r2 * effort2 + game.s2 * effort1
    return e1, e2, running1, running2


def expansion_report(n: int, weights: str, kappa: float = 1.0, degree: int = 4, s: float = 2.0, radii: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4), count: int = 256, dense_limit: int = 8000, pair: games.Pair | None = None, label: str = "alternating replies") -> dict:
    """Block systems of the expansion and residuals of the coupled equations at held-out states.

    Without `pair` the report is for the equilibrium reached by alternating
    replies from the default start; with it, for the given stabilizing
    solution of the coupled Riccati equations.
    """
    game = games.model_game(n, weights=weights)
    if pair is None:
        pair = games.nash_by_replies(game)[0]
    closed, m12, m21 = nashtaylor.coupling_matrices(game, pair.P1, pair.P2)
    solution = nashtaylor.taylor_nash(cubic_drift(game, kappa), game, pair.P1, pair.P2, degree, conditioning=False)
    check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
    orders = []
    for k in range(2, degree + 1, 2):
        operator = nashtaylor.block_operator(game, pair.P1, pair.P2, k)
        low, high = nashtaylor.singular_value_range(operator, dense_limit=dense_limit)
        entry = {"degree": k, "unknowns": int(operator.shape[0]), "nonzeros": int(operator.nnz), "smallest_singular_value": low, "largest_singular_value": high}
        if operator.shape[0] <= dense_limit:
            scaled = nashtaylor.in_tensor_norm(operator.toarray(), forms_of_degree(n, k), blocks=2)
            values = np.linalg.svd(scaled, compute_uv=False)
            entry["smallest_singular_value_tensor_norm"] = float(values[-1])
            entry["largest_singular_value_tensor_norm"] = float(values[0])
            entry["inverse_bound"] = check.inverse_bound(k)
        if operator.shape[0] <= 2500:
            eigenvalues = np.linalg.eigvals(operator.toarray())
            entry["largest_real_part"] = float(eigenvalues.real.max())
        if operator.shape[0] <= 2500:
            entry["sign_of_determinant"] = float(np.linalg.slogdet(operator.toarray())[0])
            entry["reply_spectral_radius"] = reply_spectral_radius(game, pair.P1, pair.P2, k)
        if k > 2:
            entry["norm_V1"] = float(np.linalg.norm(solution.V1.part(k).arrays()[1]))
            entry["norm_V2"] = float(np.linalg.norm(solution.V2.part(k).arrays()[1]))
        orders.append(entry)
    directions = held_out_directions(n, s, count)
    residuals = []
    for k in range(2, degree + 1, 2):
        truncated = nashtaylor.PolynomialNash(solution.V1.truncate(k), solution.V2.truncate(k), [], [], pair.P1, pair.P2, k)
        per_radius = []
        for radius in radii:
            points = radius * directions
            e1, e2, scale1, scale2 = residuals_at(game, kappa, truncated, points)
            per_radius.append(
                {
                    "radius": radius,
                    "median_1": float(np.median(np.abs(e1))),
                    "median_2": float(np.median(np.abs(e2))),
                    "median_relative_1": float(np.median(np.abs(e1) / scale1)),
                    "median_relative_2": float(np.median(np.abs(e2) / scale2)),
                    "max_relative_1": float(np.max(np.abs(e1) / scale1)),
                    "max_relative_2": float(np.max(np.abs(e2) / scale2)),
                }
            )
        residuals.append(
            {
                "degree": k,
                "radii": per_radius,
                "order_1": _order([p["radius"] for p in per_radius], [p["median_1"] for p in per_radius]),
                "order_2": _order([p["radius"] for p in per_radius], [p["median_2"] for p in per_radius]),
            }
        )
    covariance = galerkin.ensemble_covariance(n, s)
    return {
        "n": n,
        "weights": weights,
        "kappa": kappa,
        "equilibrium": label,
        "cost_1": float(np.trace(pair.P1 @ covariance)),
        "cost_2": float(np.trace(pair.P2 @ covariance)),
        "unstable_left_by_1": int(np.sum(np.linalg.eigvals(game.A - game.B1 @ pair.K1).real > 0.0)),
        "unstable_left_by_2": int(np.sum(np.linalg.eigvals(game.A - game.B2 @ pair.K2).real > 0.0)),
        "r1": game.r1,
        "r2": game.r2,
        "stability_margin": float(-np.linalg.eigvals(closed).real.max()),
        "norm_M12": float(np.linalg.norm(m12, 2)),
        "norm_M21": float(np.linalg.norm(m21, 2)),
        "riccati_residual": games.residual_norm(game, pair.P1, pair.P2),
        "weak_coupling": {"ratio": check.ratio, "rate": check.rate, "norm_M12": check.norm_m12, "norm_M21": check.norm_m21, "holds": check.holds},
        "norm_P1": float(np.linalg.norm(pair.P1, 2)),
        "norm_P2": float(np.linalg.norm(pair.P2, 2)),
        "orders": orders,
        "residuals": residuals,
        "low_modes": low_mode_coefficients(solution, 4),
    }


def low_mode_coefficients(solution: nashtaylor.PolynomialNash, modes: int, degree: int = 4) -> dict:
    """Coefficients of the quartic forms on monomials in the first few modes, for comparison across n."""
    n = solution.V1.n
    padded = [tuple(int(e) for e in row) + (0,) * (n - modes) for row in forms_of_degree(modes, degree)]
    return {
        "modes": modes,
        "V1": [float(solution.V1.terms.get(key, 0.0)) for key in padded],
        "V2": [float(solution.V2.terms.get(key, 0.0)) for key in padded],
    }


def closed_loop_settling(
    n: int,
    weights: str,
    pair: games.Pair,
    label: str,
    kappa: float = 1.0,
    degrees: tuple[int, ...] = (2, 4),
    radii: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4),
    count: int = 64,
    s: float = 2.0,
    decades: float = 12.0,
    escape: float = 50.0,
) -> dict:
    """Whether the closed loop of a polynomial pair returns to the origin from the sampled states.

    For each degree and radius the closed loop is integrated from every
    sampled state up to the time in which the slowest mode of the
    linearization decays by `decades` decades, or until the Euclidean norm
    of the state exceeds `escape`. A state counts as returned when the
    final norm is below a thousandth of the initial one. The largest ratio
    of the norm along the trajectory to the initial norm is recorded for
    the returned states, together with the largest coefficient of the two
    laws. Counted work: one closed-loop trajectory per degree, radius and
    state.
    """
    from scipy.integrate import solve_ivp

    from .poly import monomial_values

    game = games.model_game(n, weights=weights)
    drift = cubic_drift(game, kappa)
    directions = held_out_directions(n, s, count)
    rate = -float(np.linalg.eigvals(pair.closed_loop(game)).real.max())
    horizon = decades * np.log(10.0) / rate
    rows = []
    for degree in degrees:
        solution = nashtaylor.taylor_nash(drift, game, pair.P1, pair.P2, degree, conditioning=False)
        closed = [drift[i] for i in range(n)]
        for column, law in enumerate(solution.law1):
            closed = [closed[i] + law * float(game.B1[i, column]) for i in range(n)]
        for column, law in enumerate(solution.law2):
            closed = [closed[i] + law * float(game.B2[i, column]) for i in range(n)]
        exponents, matrix = _stacked(closed)
        largest = max(law.max_abs() for law in list(solution.law1) + list(solution.law2))

        def field(_, x):
            return matrix @ monomial_values(exponents, x[None, :])[0]

        def far(_, x):
            return float(np.linalg.norm(x)) - escape

        far.terminal = True
        for radius in radii:
            returned, peak = 0, 0.0
            for direction in directions:
                x0 = radius * direction
                start = float(np.linalg.norm(x0))
                path = solve_ivp(field, (0.0, horizon), x0, method="LSODA", rtol=1e-9, atol=1e-14 * start, events=far)
                if path.status == 0 and float(np.linalg.norm(path.y[:, -1])) < 1e-3 * start:
                    returned += 1
                    peak = max(peak, float(np.linalg.norm(path.y, axis=0).max()) / start)
            rows.append({"degree": degree, "radius": radius, "states": count, "returned": returned, "largest_amplification": peak, "largest_law_coefficient": float(largest)})
    return {
        "setting": {"n": n, "weights": weights, "equilibrium": label, "kappa": kappa, "degrees": list(degrees), "radii": list(radii), "states": count, "ensemble_exponent": s, "decades": decades, "escape_norm": escape},
        "decay_rate": rate,
        "rows": rows,
    }


def stabilizing_equilibria(
    game: games.Game,
    random_starts: int = 40,
    seed: int = 4004,
    tol: float = 1e-6,
    smaller: list[tuple[str, games.Pair]] | None = None,
) -> list[tuple[str, games.Pair]]:
    """Distinct stabilizing solutions of the coupled Riccati equations, with a label for how each was found.

    The first entry is the limit of alternating replies from the default
    start. The others come from alternating replies with other starts and
    from Newton's method with many starts; they are ordered by the cost
    matrix of player 1. If the solutions of the same game with fewer modes
    are given, each of them, extended by zeros, is used as one more start
    of Newton's method. A solution found only in this way carries the label
    of the solution it continues.
    """
    from . import openfit

    found: list[tuple[str, games.Pair]] = []

    def add(label: str, pair: games.Pair) -> None:
        if all(np.linalg.norm(pair.K1 - other.K1) > tol * (1.0 + np.linalg.norm(other.K1)) for _, other in found):
            found.append((label, pair))

    for index, pair in enumerate(openfit.reply_equilibria(game)):
        add("alternating replies" if index == 0 else "alternating replies, other start", pair)
    solutions, _ = games.nash_search(game, random_starts=random_starts, seed=seed)
    others = [sol.pair for sol in solutions if sol.stabilizing]
    for pair in sorted(others, key=lambda q: float(np.trace(q.P1))):
        add("Newton search", pair)
    for label, pair in smaller or []:
        m = pair.P1.shape[0]
        if m >= game.n:
            continue
        p1, p2 = np.zeros((game.n, game.n)), np.zeros((game.n, game.n))
        p1[:m, :m], p2[:m, :m] = pair.P1, pair.P2
        p1, p2, _, residual = games.nash_newton(game, p1, p2)
        if residual > 1e-9:
            continue
        continued = games.cost_matrices(game, game.B1.T @ p1 / game.r1, game.B2.T @ p2 / game.r2)
        if np.max(np.linalg.eigvals(continued.closed_loop(game)).real) < 0.0:
            add(label, continued)
    return found


def growth_of_forms(n: int, weights: str, kappa: float = 1.0, degree: int = 20) -> dict:
    """Tensor norms of the forms of the coupled expansion up to a high degree, for a small number of modes.

    The ratio of the norms of successive even forms estimates the radius of
    convergence of the two series in the tensor norm: if the ratio tends to
    a limit q, the series converge for |x| < q^(-1/2).
    """
    game = games.model_game(n, weights=weights)
    pair = games.nash_by_replies(game)[0]
    solution = nashtaylor.taylor_nash(cubic_drift(game, kappa), game, pair.P1, pair.P2, degree, conditioning=False)
    check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
    rows = []
    previous = None
    for k in range(2, degree + 1, 2):
        exponents = forms_of_degree(n, k)
        weights_k = nashtaylor.tensor_weights(exponents)
        norms = []
        for value in (solution.V1, solution.V2):
            coefficients = {tuple(int(e) for e in key): c for key, c in value.part(k).terms.items()}
            vector = np.array([coefficients.get(tuple(int(e) for e in exponent), 0.0) for exponent in exponents])
            norms.append(float(np.linalg.norm(vector * weights_k)))
        row = {"degree": k, "norm_V1": norms[0], "norm_V2": norms[1]}
        if previous is not None:
            row["ratio_V1"] = norms[0] / previous[0]
            row["ratio_V2"] = norms[1] / previous[1]
        rows.append(row)
        previous = norms
    last = rows[-1]
    return {
        "n": n,
        "weights": weights,
        "kappa": kappa,
        "weak_coupling_ratio": check.ratio,
        "forms": rows,
        "radius_estimate_V1": last["ratio_V1"] ** -0.5,
        "radius_estimate_V2": last["ratio_V2"] ** -0.5,
    }


def coupling_under_refinement(n: int, weights: str, kappa: float = 1.0) -> dict:
    """The quantities of the weak-coupling condition for the model with n modes.

    Reported at the equilibrium that alternating replies reach: the ratio
    of the condition, the rate and the two coupling norms in the matrix H
    that gives the smallest ratio, the constant Lambda of the bound on the
    inverse block operators, the spectral abscissa of the closed loop, and
    the smallest eigenvalues of the matrices Q_i + s_i K_j' K_j that decide
    which deviations the equilibrium statements cover, the tensor norm of
    the cubic term and the radius in the state norm that the convergence
    proof guarantees for the cubic model.
    """
    game = games.model_game(n, weights=weights)
    pair = games.nash_by_replies(game)[0]
    check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
    closed = pair.closed_loop(game)
    k1 = game.B1.T @ pair.P1 / game.r1
    k2 = game.B2.T @ pair.P2 / game.r2
    return {
        "n": n,
        "weights": weights,
        "ratio": check.ratio,
        "rate": check.rate,
        "norm_m12": check.norm_m12,
        "norm_m21": check.norm_m21,
        "Lambda": check.inverse_bound(1),
        "spectral_abscissa": float(np.linalg.eigvals(closed).real.max()),
        "smallest_weight_1": float(np.linalg.eigvalsh(game.Q1 + game.s1 * k2.T @ k2).min()),
        "smallest_weight_2": float(np.linalg.eigvalsh(game.Q2 + game.s2 * k1.T @ k1).min()),
        **_guaranteed(game, pair, check, kappa),
    }


def _guaranteed(game: games.Game, pair: games.Pair, check: nashtaylor.CouplingCheck, kappa: float) -> dict:
    """Tensor norm of the cubic term and the radius that the convergence proof guarantees, plain and at the best scaling."""
    if not check.holds:
        return {"cubic_norm": float(abs(kappa) * np.sqrt((galerkin.quartic_tensor(game.n) ** 2).sum())), "guaranteed_radius": None, "best_guaranteed_radius": None, "best_factor": None, "best_Lambda": None}
    h = nashtaylor.weight_matrix(game, pair.P1, pair.P2, check)
    cubic = -kappa * galerkin.quartic_tensor(game.n)
    plain = nashtaylor.guaranteed_radius(game, pair.P1, pair.P2, cubic, h, check)
    best = nashtaylor.best_guaranteed_radius(game, pair.P1, pair.P2, cubic, h, check)
    return {
        "cubic_norm": float(abs(kappa) * np.sqrt((galerkin.quartic_tensor(game.n) ** 2).sum())),
        "cubic_norm_in_h": plain["cubic_norm"],
        "guaranteed_radius": plain["radius"],
        "best_guaranteed_radius": best["radius"],
        "best_factor": best["factor"],
        "best_Lambda": best["Lambda"],
    }


def refinement_of_forms(reports: list[dict]) -> list[dict]:
    """Relative change of the low-mode quartic coefficients between successive mode counts."""
    out = []
    ordered = sorted(reports, key=lambda r: r["n"])
    for coarse, fine in zip(ordered[:-1], ordered[1:]):
        entry = {"from": coarse["n"], "to": fine["n"]}
        for name in ("V1", "V2"):
            a, b = np.array(coarse["low_modes"][name]), np.array(fine["low_modes"][name])
            entry[name] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
        out.append(entry)
    return out


def reply_spectral_radius(game: games.Game, p1: np.ndarray, p2: np.ndarray, degree: int) -> float:
    """Spectral radius of the linearized best-reply sweep on forms of one degree.

    One sweep maps an error in player 1's form to L^(-1) L(M_12) L^(-1) L(M_21)
    times that error, with L = L(A_c). The block system of that degree is
    singular exactly when 1 is an eigenvalue of this map.
    """
    from .poly import lie_matrix

    closed, m12, m21 = nashtaylor.coupling_matrices(game, p1, p2)
    exponents = forms_of_degree(game.n, degree)
    own = lie_matrix(closed, exponents).toarray()
    sweep = np.linalg.solve(own, lie_matrix(m12, exponents).toarray()) @ np.linalg.solve(own, lie_matrix(m21, exponents).toarray())
    return float(np.abs(np.linalg.eigvals(sweep)).max())


def reply_iteration(n: int, weights: str, kappa: float = 1.0, degree: int = 4, sweeps: int = 12, perturbation: float = 0.2, seed: int = 4004) -> dict:
    """Alternating best replies on polynomial laws, each reply a one-controller Taylor expansion.

    Starts from the linear-quadratic Nash law of player 1 with a random
    relative perturbation of its gain and no nonlinear terms. After each
    sweep the forms of both players are compared with the solution of the
    coupled systems, degree by degree. Counted work: one Riccati solve and
    one linear solve per degree above two for each reply.
    """
    game, pair, target = polynomial_pair(n, weights, kappa, degree)
    model = galerkin.make_model(n, kappa=kappa)
    rng = np.random.default_rng(seed)
    gain = pair.K1 * (1.0 + perturbation * rng.standard_normal(pair.K1.shape))
    law1 = [Poly.linear(-gain[c]) for c in range(gain.shape[0])]
    own1 = valuefn.model_problem(model, game.B1, game.Q1, game.r1)
    own2 = valuefn.model_problem(model, game.B2, game.Q2, game.r2)
    history = []
    for sweep in range(1, sweeps + 1):
        reply2 = valuefn.taylor_value(valuefn.with_feedback(own2, game.B1, law1, weight_on_other=game.s2), degree)
        reply1 = valuefn.taylor_value(valuefn.with_feedback(own1, game.B2, reply2.law, weight_on_other=game.s1), degree)
        law1 = reply1.law
        entry = {"sweep": sweep}
        for k in range(2, degree + 1, 2):
            for name, found, exact in (("V1", reply1.V, target.V1), ("V2", reply2.V, target.V2)):
                difference = (found.part(k) - exact.part(k)).arrays()[1]
                reference = exact.part(k).arrays()[1]
                entry[f"{name}_degree_{k}"] = float(np.linalg.norm(difference) / np.linalg.norm(reference)) if len(difference) else 0.0
        history.append(entry)
    factors = {}
    for k in range(2, degree + 1, 2):
        errors = [h[f"V1_degree_{k}"] for h in history]
        usable = [(a, b) for a, b in zip(errors[:-1], errors[1:]) if a > 1e-10 and b > 1e-11]
        factors[f"degree_{k}"] = {
            "observed_factor": float(np.median([b / a for a, b in usable[-4:]])) if usable else None,
            "spectral_radius": reply_spectral_radius(game, pair.P1, pair.P2, k),
        }
    check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
    return {"n": n, "weights": weights, "degree": degree, "perturbation": perturbation, "history": history, "factors": factors, "weak_coupling_ratio": check.ratio}
