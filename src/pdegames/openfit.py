"""What value functions fitted to open-loop Nash data give.

Along the trajectories of one optimal control problem the costate is the
gradient of the value function, so costs and costates sampled along them
are data for a fit of that function. Along open-loop Nash trajectories of
a game with two different costs this is no longer so: the costate of each
player is not the gradient of the cost that player pays, and neither is
the gradient of a feedback Nash value function. This module measures the
difference: for the linear model in closed form, for the cubic model with
boundary value problems for the open-loop equilibrium and a least-squares
fit.

Scaling: here the costate p_i is half the gradient, so that
u_i = -B_i' p_i / r_i, as in the module for open-loop equilibria.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp

from . import galerkin, games, openloop
from .riccati import NoStabilizingSolution, care, is_stable


def reply_equilibria(game: games.Game, tol: float = 1e-6) -> list[games.Pair]:
    """Distinct feedback Nash pairs reached by alternating replies from several starting laws."""
    n = game.n
    starts: list[np.ndarray | None] = [None]
    try:
        swapped = games.nash_by_replies(game.swapped())[0]
        starts.append(swapped.K2)
    except (NoStabilizingSolution, np.linalg.LinAlgError):
        pass
    try:
        starts.append(games.team(game)[0].K1)
    except (NoStabilizingSolution, np.linalg.LinAlgError):
        pass
    starts.append(np.zeros((game.B1.shape[1], n)))
    found: list[games.Pair] = []
    for start in starts:
        try:
            pair = games.nash_by_replies(game, k1=start)[0]
        except (NoStabilizingSolution, np.linalg.LinAlgError, ValueError):
            continue
        if all(np.linalg.norm(pair.K1 - other.K1) > tol * (1 + np.linalg.norm(other.K1)) for other in found):
            found.append(pair)
    return found


def _feedback_pair_report(game: games.Game, k1: np.ndarray, k2: np.ndarray, covariance: np.ndarray) -> dict:
    """Averaged costs of a pair of linear laws and what each player gains by its best reply."""
    closed = game.A - game.B1 @ k1 - game.B2 @ k2
    if not is_stable(closed):
        return {"stable": False}
    pair = games.cost_matrices(game, k1, k2)
    j1, j2 = float(np.trace(pair.P1 @ covariance)), float(np.trace(pair.P2 @ covariance))
    out = {"stable": True, "cost_1": j1, "cost_2": j2}
    for player, own, other in ((1, j1, k2), (2, j2, k1)):
        try:
            best = float(np.trace(games.best_reply(game, player, other)[1] @ covariance))
            out[f"gain_from_deviating_{player}"] = (own - best) / own
        except (NoStabilizingSolution, np.linalg.LinAlgError):
            out[f"gain_from_deviating_{player}"] = None
    return out


def linear_comparison(game: games.Game, covariance: np.ndarray, equilibria: list[tuple[str, games.Pair]] | None = None) -> dict:
    """Open-loop Nash against the feedback Nash pairs of a linear-quadratic game.

    Three pairs of feedback laws are built from the open-loop equilibrium, as
    a fit of quadratic value functions to its data would build them: from
    costs only (the cost matrices along open-loop trajectories), from
    costates only (the symmetric part of the costate map, which is what a
    least-squares fit of a gradient returns), and the costate map itself
    used as a feedback. Each is reported with its costs, its distance to
    the nearest feedback Nash pair and the equilibrium test.

    `equilibria` lists the feedback Nash pairs to compare with, each with a
    label for how it was found. Without it, the pairs that alternating
    replies reach are used.
    """

    def average(matrix: np.ndarray) -> float:
        return float(np.trace(matrix @ covariance))

    if equilibria is None:
        equilibria = [("alternating replies" if index == 0 else "alternating replies, other start", pair) for index, pair in enumerate(reply_equilibria(game))]
    labels = [label for label, _ in equilibria]
    feedback = [pair for _, pair in equilibria]
    open_loop = openloop.open_loop_nash(game)
    w1, w2 = openloop.plan_cost_matrices(game, open_loop.plan)
    report = {
        "feedback_nash": [
            {
                "equilibrium": label,
                "cost_1": average(pair.P1),
                "cost_2": average(pair.P2),
                "norm_K1": float(np.linalg.norm(pair.K1)),
                "norm_K2": float(np.linalg.norm(pair.K2)),
                "stability_margin": float(-np.linalg.eigvals(pair.closed_loop(game)).real.max()),
                "unstable_left_by_1": int(np.sum(np.linalg.eigvals(game.A - game.B1 @ pair.K1).real > 0)),
                "unstable_left_by_2": int(np.sum(np.linalg.eigvals(game.A - game.B2 @ pair.K2).real > 0)),
            }
            for label, pair in zip(labels, feedback)
        ],
        "open_loop_nash": {
            "cost_1": average(w1),
            "cost_2": average(w2),
            "stable_eigenvalues": open_loop.stable_eigenvalues,
            "separation": open_loop.separation,
            "antisymmetric_part_1": float(np.linalg.norm(open_loop.P1 - open_loop.P1.T) / (2 * np.linalg.norm(open_loop.P1))),
            "antisymmetric_part_2": float(np.linalg.norm(open_loop.P2 - open_loop.P2.T) / (2 * np.linalg.norm(open_loop.P2))),
            "costs_against_costates_1": float(np.linalg.norm(w1 - (open_loop.P1 + open_loop.P1.T) / 2) / np.linalg.norm(w1)),
            "costs_against_costates_2": float(np.linalg.norm(w2 - (open_loop.P2 + open_loop.P2.T) / 2) / np.linalg.norm(w2)),
        },
        "fits": {},
    }
    fits = {
        "costs": (w1, w2),
        "costates": ((open_loop.P1 + open_loop.P1.T) / 2, (open_loop.P2 + open_loop.P2.T) / 2),
        "costate_map": (open_loop.P1, open_loop.P2),
    }
    for name, (v1, v2) in fits.items():
        k1, k2 = game.B1.T @ v1 / game.r1, game.B2.T @ v2 / game.r2
        entry = _feedback_pair_report(game, k1, k2, covariance)
        distances = [
            max(np.linalg.norm(k1 - pair.K1) / np.linalg.norm(pair.K1), np.linalg.norm(k2 - pair.K2) / np.linalg.norm(pair.K2))
            for pair in feedback
        ]
        entry["nearest_feedback_nash"] = int(np.argmin(distances))
        entry["relative_distance_of_gains"] = float(min(distances))
        report["fits"][name] = entry
    return report


# ---------------------------------------------------------------------- cubic model


def open_loop_trajectory(
    model: galerkin.Model,
    game: games.Game,
    open_loop: openloop.OpenLoopNash,
    tail_costs: tuple[np.ndarray, np.ndarray],
    x0: np.ndarray,
    horizon: float,
    tol: float = 1e-8,
    nodes: int = 81,
    max_nodes: int = 20000,
) -> dict:
    """Open-loop Nash trajectory of the cubic model from x0, with both costates and both costs to go.

    Necessary conditions on [0, T]:

        x'   = f(x) - S1 p1 - S2 p2,
        p_i' = -Q_i x - Df(x)' p_i,
        c_i' = -(x' Q_i x + r_i |u_i|^2 + s_i |u_j|^2),     u_i = -B_i' p_i / r_i,

    with x(0) = x0 and, at T, the conditions of the linear-quadratic
    open-loop equilibrium: p_i = P_i x and c_i = x' W_i x.
    """
    n = game.n
    phi = galerkin.basis(n, (np.arange(2 * n) + 0.5) / (2 * n))
    eigenvalues = np.asarray(model.eigenvalues, dtype=float)
    kappa = model.kappa
    s1m, s2m = game.S1, game.S2
    g1, g2 = game.B1 @ game.B1.T, game.B2 @ game.B2.T
    w1, w2 = tail_costs

    def drift_and_jacobians(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """f at the rows of x, and Df there, shape (rows, n, n)."""
        y = x @ phi.T
        f = x * eigenvalues[None, :] - kappa * (y**3) @ phi / (2 * n)
        jac = np.diag(eigenvalues)[None] - 3.0 * kappa * np.einsum("jq,mj,jr->mqr", phi, y**2, phi, optimize=True) / (2 * n)
        return f, jac

    def field(t, z):
        x, p1, p2 = z[:n].T, z[n : 2 * n].T, z[2 * n : 3 * n].T
        f, jac = drift_and_jacobians(x)
        dx = f - p1 @ s1m - p2 @ s2m
        dp1 = -x @ game.Q1 - np.einsum("mji,mj->mi", jac, p1)
        dp2 = -x @ game.Q2 - np.einsum("mji,mj->mi", jac, p2)
        e1 = np.einsum("mi,ij,mj->m", p1, g1, p1) / game.r1**2
        e2 = np.einsum("mi,ij,mj->m", p2, g2, p2) / game.r2**2
        dc1 = -(np.einsum("mi,ij,mj->m", x, game.Q1, x) + game.r1 * e1 + game.s1 * e2)
        dc2 = -(np.einsum("mi,ij,mj->m", x, game.Q2, x) + game.r2 * e2 + game.s2 * e1)
        return np.vstack([dx.T, dp1.T, dp2.T, dc1[None, :], dc2[None, :]])

    def boundary(za, zb):
        xb = zb[:n]
        return np.concatenate(
            [za[:n] - x0, zb[n : 2 * n] - open_loop.P1 @ xb, zb[2 * n : 3 * n] - open_loop.P2 @ xb, [zb[3 * n] - xb @ w1 @ xb, zb[3 * n + 1] - xb @ w2 @ xb]]
        )

    closed = open_loop.plan.F
    mesh = horizon * (np.expm1(6.0 * np.linspace(0.0, 1.0, nodes)) / np.expm1(6.0))
    mesh[-1] = horizon
    start = solve_ivp(lambda t, x: closed @ x, (0.0, horizon), x0, t_eval=mesh, method="LSODA", rtol=1e-9, atol=1e-12)
    xs = start.y
    guess = np.vstack([xs, open_loop.P1 @ xs, open_loop.P2 @ xs, np.einsum("im,ij,jm->m", xs, w1, xs)[None, :], np.einsum("im,ij,jm->m", xs, w2, xs)[None, :]])
    solution = solve_bvp(field, boundary, mesh, guess, tol=tol, max_nodes=max_nodes, verbose=0)
    if not solution.success:
        raise RuntimeError(f"open-loop boundary value problem failed: {solution.message}")
    return {
        "times": solution.x,
        "states": solution.y[:n].T,
        "costates_1": solution.y[n : 2 * n].T,
        "costates_2": solution.y[2 * n : 3 * n].T,
        "cost_1": solution.y[3 * n],
        "cost_2": solution.y[3 * n + 1],
        "residual": float(np.max(solution.rms_residuals)),
    }


def sample_states(n: int, s: float, radius: float, count: int, seed: int, inner: float = 0.4) -> np.ndarray:
    """Initial states with ensemble norm between inner * radius and radius, directions as in the held-out sets."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(count, n))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    scale = radius * (inner + (1.0 - inner) * rng.uniform(size=(count, 1)))
    return scale * z * np.sqrt(np.diag(galerkin.ensemble_covariance(n, s)))[None, :]


def compare_on_states(found, exact, law_found, law_exact, states: np.ndarray) -> dict:
    """Relative root-mean-square differences of two value polynomials and of their laws on given states."""
    v_found, v_exact = found(states), exact(states)
    u_found = np.column_stack([u(states) for u in law_found])
    u_exact = np.column_stack([u(states) for u in law_exact])
    return {
        "value": float(np.sqrt(np.mean((v_found - v_exact) ** 2) / np.mean(v_exact**2))),
        "law": float(np.sqrt(np.mean((u_found - u_exact) ** 2) / np.mean(u_exact**2))),
    }


def law_of(value, b: np.ndarray, r: float) -> list:
    """The feedback law -B' grad V / (2 r) of a polynomial V."""
    gradient = value.gradient()
    out = []
    for column in range(b.shape[1]):
        total = None
        for i in range(len(gradient)):
            term = gradient[i] * float(-b[i, column] / (2.0 * r))
            total = term if total is None else total + term
        out.append(total)
    return out


def cubic_open_loop_fits(
    n: int,
    weights: str = "S",
    kappa: float = 1.0,
    s: float = 2.0,
    radius: float = 0.4,
    count: int = 60,
    per_trajectory: int = 6,
    held_out: int = 64,
    tol: float = 1e-8,
    decades: float = 6.0,
    equilibrium_states: int = 8,
) -> dict:
    """Quartic value functions fitted to open-loop Nash data of the cubic model, against the feedback Nash expansion.

    Data: open-loop Nash trajectories from sampled initial states (seed
    1001), with both costs to go and both costates along them. Fits: costs
    only, costates only, both. Each fitted pair of laws is compared with
    the polynomial feedback Nash pair on held-out states (seed 2002) and by
    the equilibrium test on a few of them.
    """
    from . import nashstudy, trajectories, valuefn
    from .poly import even_degree_only, total_degree_set

    game, pair, target = nashstudy.polynomial_pair(n, weights, kappa, 4)
    model = galerkin.make_model(n, kappa=kappa)
    open_loop = openloop.open_loop_nash(game)
    tails = openloop.plan_cost_matrices(game, open_loop.plan)
    horizon = decades * np.log(10.0) / float(-np.linalg.eigvals(open_loop.plan.F).real.max())
    starts = sample_states(n, s, radius, count, seed=1001)
    points, values1, values2, costates1, costates2 = [], [], [], [], []
    failed = 0
    for x0 in starts:
        try:
            run = open_loop_trajectory(model, game, open_loop, tails, x0, horizon, tol=tol)
        except RuntimeError:
            failed += 1
            continue
        norms = np.linalg.norm(run["states"], axis=1)
        keep = np.flatnonzero(norms >= 0.1 * norms[0])
        keep = keep[np.unique(np.round(np.linspace(0, len(keep) - 1, per_trajectory)).astype(int))]
        points.append(run["states"][keep])
        values1.append(run["cost_1"][keep])
        values2.append(run["cost_2"][keep])
        costates1.append(2.0 * run["costates_1"][keep])
        costates2.append(2.0 * run["costates_2"][keep])
    points = np.vstack(points)
    data = {1: (np.concatenate(values1), np.vstack(costates1)), 2: (np.concatenate(values2), np.vstack(costates2))}
    exponents = even_degree_only(total_degree_set(n, 2, 4))
    test_states = radius * nashstudy.held_out_directions(n, s, held_out)
    exact = {1: (target.V1, target.law1), 2: (target.V2, target.law2)}
    report = {
        "setting": {"n": n, "weights": weights, "kappa": kappa, "ensemble_exponent": s, "radius": radius, "trajectories": count, "failed": failed, "points": int(len(points)), "unknowns": int(len(exponents)), "tolerance": tol},
        "fits": {},
    }
    for name, use_values, use_gradients in (("costs", True, False), ("costates", False, True), ("both", True, True)):
        fitted = {}
        entry: dict = {}
        for player in (1, 2):
            values, gradients = data[player]
            polynomial, info = valuefn.fit_value(points, values if use_values else None, gradients if use_gradients else None, exponents)
            b, r = (game.B1, game.r1) if player == 1 else (game.B2, game.r2)
            fitted[player] = (polynomial, law_of(polynomial, b, r))
            entry[f"player_{player}"] = {**compare_on_states(polynomial, exact[player][0], fitted[player][1], exact[player][1], test_states), "condition": float(info["condition"])}
        # Equilibrium test of the fitted pair on a few held-out states, if its linear parts stabilize.
        matrices = {player: valuefn.quadratic_matrix(fitted[player][0].part(2)) for player in (1, 2)}
        entry["linear_closed_loop_stable"] = bool(is_stable(game.A - game.S1 @ matrices[1] - game.S2 @ matrices[2]))
        if not entry["linear_closed_loop_stable"]:
            report["fits"][name] = entry
            continue
        gains = {1: [], 2: []}
        diverged = {1: 0, 2: 0}
        for player in (1, 2):
            own_b, own_q, own_r, own_s = (game.B1, game.Q1, game.r1, game.s1) if player == 1 else (game.B2, game.Q2, game.r2, game.s2)
            other_b = game.B2 if player == 1 else game.B1
            other_law = fitted[3 - player][1]
            own_law = fitted[player][1]
            problem = valuefn.with_feedback(valuefn.model_problem(model, own_b, own_q, own_r), other_b, other_law, weight_on_other=own_s)
            try:
                # Tail cost and horizon from the linearization of this reply problem.
                tail = care(problem.A(), problem.B, problem.Q(), problem.r)
                reply_horizon = trajectories.horizon_for(problem, tail, decades=decades)
            except (NoStabilizingSolution, np.linalg.LinAlgError, ValueError):
                gains[player] = None
                continue
            for x0 in test_states[:equilibrium_states]:
                with np.errstate(all="ignore"):
                    own = trajectories.closed_loop_cost(problem, lambda x: np.array([u(x) for u in own_law]), x0, reply_horizon, tail)
                if not np.isfinite(own) or own > 1e6 * float(x0 @ tail @ x0):
                    # The fitted laws do not bring this state to the origin.
                    diverged[player] += 1
                    continue
                try:
                    best = trajectories.solve_optimal(problem, x0, reply_horizon, tail, tol=tol).value
                except trajectories.TrajectoryFailure:
                    continue
                gains[player].append((own - best) / own)
        for player in (1, 2):
            entry[f"player_{player}"]["states_not_brought_to_the_origin"] = diverged[player]
            if gains[player]:
                entry[f"player_{player}"]["largest_gain_from_deviating"] = float(np.max(gains[player]))
                entry[f"player_{player}"]["median_gain_from_deviating"] = float(np.median(gains[player]))
        report["fits"][name] = entry
    return report
