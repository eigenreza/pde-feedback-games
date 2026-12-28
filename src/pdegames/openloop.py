"""Open-loop concepts on an infinite horizon: open-loop Nash and the announced plan.

Both produce control functions of time for a known initial state x0. They
are represented by a linear generator: a matrix F, a map E and readouts
c1, c2 such that

    zeta' = F zeta,  zeta(0) = E x0,  u_i(t) = c_i zeta(t),  x(t) = X zeta(t),

so the control functions can be evaluated for any x0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .games import Game
from .riccati import NoStabilizingSolution, care, is_stable, lyapunov, symmetrize
from .simulate import ExponentialStepper


@dataclass(frozen=True)
class Plan:
    F: np.ndarray
    E: np.ndarray
    c1: np.ndarray
    c2: np.ndarray
    X: np.ndarray

    def controls(self, x0: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Both control functions and the planned state at the given times."""
        zeta0 = self.E @ x0
        zetas = np.array([linalg.expm(self.F * t) @ zeta0 for t in np.atleast_1d(times)])
        return zetas @ self.c1.T, zetas @ self.c2.T, zetas @ self.X.T


def plan_cost_matrices(game: Game, plan: Plan) -> tuple[np.ndarray, np.ndarray]:
    """Matrices L_i with J_i = x0' L_i x0 when both players carry out the plan undisturbed."""
    out = []
    for q, r, s, own, other in (
        (game.Q1, game.r1, game.s1, plan.c1, plan.c2),
        (game.Q2, game.r2, game.s2, plan.c2, plan.c1),
    ):
        weight = plan.X.T @ q @ plan.X + r * own.T @ own + s * other.T @ other
        out.append(symmetrize(plan.E.T @ lyapunov(plan.F, weight) @ plan.E))
    return out[0], out[1]


# ---------------------------------------------------------------------- open-loop Nash
def open_loop_matrix(game: Game) -> np.ndarray:
    """Matrix of the necessary conditions x' = A x - S1 p1 - S2 p2, p_i' = -Q_i x - A' p_i."""
    n = game.n
    zero = np.zeros((n, n))
    return np.block([[game.A, -game.S1, -game.S2], [-game.Q1, -game.A.T, zero], [-game.Q2, zero, -game.A.T]])


@dataclass(frozen=True)
class OpenLoopNash:
    plan: Plan
    P1: np.ndarray
    P2: np.ndarray
    stable_eigenvalues: int
    separation: float
    residual: float


def open_loop_nash(game: Game) -> OpenLoopNash:
    """The open-loop Nash equilibrium selected by the finite-horizon limit.

    The necessary conditions have the matrix M of `open_loop_matrix`. An
    equilibrium on the infinite horizon corresponds to an n-dimensional
    invariant subspace of M of the form (I, P1, P2) on which M is stable;
    then p_i = P_i x and x' = (A - S1 P1 - S2 P2) x. When M has more than n
    stable eigenvalues there are several. This function takes the subspace
    of the n eigenvalues with the smallest real parts, which is the one that
    finite-horizon equilibria with zero terminal cost approach as the
    horizon grows, provided the n-th and (n+1)-th real parts are separated
    and the game is generic. A team is not: there both costates stay equal
    on every finite horizon, the limit is the team optimum, and this rule
    selects another solution. `finite_horizon_open_loop_nash` computes the
    limit from its definition and is the check to run next to this function.
    The count of stable eigenvalues and that separation are returned.
    """
    n = game.n
    m = open_loop_matrix(game)
    real_parts = np.sort(np.linalg.eigvals(m).real)
    separation = float(real_parts[n] - real_parts[n - 1])
    threshold = 0.5 * (real_parts[n] + real_parts[n - 1])
    _, u, dim = linalg.schur(m, output="real", sort=lambda re, im: re < threshold)
    if dim != n:
        raise NoStabilizingSolution("the n leftmost eigenvalues are not separated from the rest")
    u0 = u[:n, :n]
    if np.linalg.cond(u0) > 1e12:
        raise NoStabilizingSolution("the selected subspace is not a graph over the state")
    p1 = np.linalg.solve(u0.T, u[n : 2 * n, :n].T).T
    p2 = np.linalg.solve(u0.T, u[2 * n :, :n].T).T
    closed = game.A - game.S1 @ p1 - game.S2 @ p2
    if not is_stable(closed):
        raise NoStabilizingSolution("the selected open-loop equilibrium is not stable")
    residual = max(
        np.abs(game.A.T @ p + p @ game.A + q - p @ (game.S1 @ p1 + game.S2 @ p2)).max()
        for p, q in ((p1, game.Q1), (p2, game.Q2))
    )
    plan = Plan(F=closed, E=np.eye(n), c1=-game.B1.T @ p1 / game.r1, c2=-game.B2.T @ p2 / game.r2, X=np.eye(n))
    return OpenLoopNash(plan, p1, p2, int(np.sum(real_parts < 0)), separation, float(residual))


def finite_horizon_open_loop_nash(
    game: Game,
    horizons: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0, 80.0),
    window: float = 5.0,
    step: float = 0.005,
    sample: float = 0.05,
) -> dict:
    """Open-loop Nash equilibria with zero terminal cost on several horizons.

    For the horizon T the equilibrium is u_i(t) = -K_i(T - t) x(t) with
    K_i(tau) = B_i' Pi_i(tau) / r_i and

        Pi_i' = A' Pi_i + Pi_i A + Q_i - Pi_i (S1 Pi_1 + S2 Pi_2),  Pi_i(0) = 0,

    in the time to go tau. The cost matrices L_i(tau), with J_i = x0' L_i(T) x0,
    are integrated along. The matrix A must be diagonal, so that its part of
    the equations is integrated exactly. Returned for each horizon: the cost
    matrices, and the gains at times to go in [T - window, T], which are the
    gains used on the time window [0, window].
    """
    n = game.n
    lam = np.diag(game.A)
    if np.abs(game.A - np.diag(lam)).max() > 0:
        raise ValueError("the matrix A must be diagonal")
    pair_sum = (lam[:, None] + lam[None, :]).ravel()
    stepper = ExponentialStepper.build(np.tile(pair_sum, 4), step)
    s1, s2 = game.S1, game.S2
    size = n * n

    def g(_, y):
        pi1, pi2, l1, l2 = (y[i * size : (i + 1) * size].reshape(n, n) for i in range(4))
        coupling = s1 @ pi1 + s2 @ pi2
        e1, e2 = pi1.T @ s1 @ pi1, pi2.T @ s2 @ pi2
        w1 = game.Q1 + e1 + (game.s1 / game.r2) * e2
        w2 = game.Q2 + e2 + (game.s2 / game.r1) * e1
        return np.concatenate(
            [
                (game.Q1 - pi1 @ coupling).ravel(),
                (game.Q2 - pi2 @ coupling).ravel(),
                (w1 - coupling.T @ l1 - l1 @ coupling).ravel(),
                (w2 - coupling.T @ l2 - l2 @ coupling).ravel(),
            ]
        )

    every = max(1, int(round(sample / step)))
    steps_total = int(round(max(horizons) / step))
    wanted = {int(round(t / step)): t for t in horizons}
    y = np.zeros(4 * size)
    out: dict = {t: {"gains1": [], "gains2": [], "to_go": []} for t in horizons}
    for index in range(steps_total + 1):
        tau = index * step
        for horizon in horizons:
            start = int(round((horizon - window) / step))
            end = int(round(horizon / step))
            if start <= index <= end and (index - start) % every == 0:
                pi1 = y[:size].reshape(n, n)
                pi2 = y[size : 2 * size].reshape(n, n)
                out[horizon]["gains1"].append(game.B1.T @ pi1 / game.r1)
                out[horizon]["gains2"].append(game.B2.T @ pi2 / game.r2)
                out[horizon]["to_go"].append(tau)
        if index in wanted:
            out[wanted[index]]["L1"] = symmetrize(y[2 * size : 3 * size].reshape(n, n).copy())
            out[wanted[index]]["L2"] = symmetrize(y[3 * size :].reshape(n, n).copy())
        if index < steps_total:
            y = stepper.advance(g, tau, y)
            if not np.all(np.isfinite(y)):
                raise FloatingPointError("the backward integration diverged")
    for horizon in horizons:
        for key in ("gains1", "gains2", "to_go"):
            out[horizon][key] = np.array(out[horizon][key])
    return out


def horizon_convergence(result: dict) -> list[dict]:
    """Relative changes of costs and of the gains on the window between consecutive horizons."""
    horizons = sorted(result)
    rows = []
    for shorter, longer in zip(horizons[:-1], horizons[1:]):
        a, b = result[shorter], result[longer]
        cost = max(np.abs(a[k] - b[k]).max() / np.abs(b[k]).max() for k in ("L1", "L2"))
        gain = max(np.abs(a[k] - b[k]).max() / np.abs(b[k]).max() for k in ("gains1", "gains2"))
        rows.append({"from": shorter, "to": longer, "cost_change": float(cost), "gain_change": float(gain)})
    return rows


# ---------------------------------------------------------------------- reply to a plan
@dataclass(frozen=True)
class ReplyToPlan:
    """Optimal feedback of one player against a control function of the other.

    The other player's control is c zeta(t) with zeta' = F zeta. The reply is
    u = -(1/r) B' (P x + G zeta), where P is the replying player's own
    Riccati solution and G solves (A - S P)' G + G F + P B_other c = 0.
    """

    P: np.ndarray
    G: np.ndarray
    state_gain: np.ndarray
    plan_gain: np.ndarray


def reply_to_plan(game: Game, player: int, f: np.ndarray, c_other: np.ndarray) -> ReplyToPlan:
    g = game if player == 2 else game.swapped()
    p = care(g.A, g.B2, g.Q2, g.r2)
    closed = g.A - g.S2 @ p
    feedforward = linalg.solve_sylvester(closed.T, f, -p @ g.B1 @ c_other)
    return ReplyToPlan(p, feedforward, g.B2.T @ p / g.r2, g.B2.T @ feedforward / g.r2)


def costs_of_plan_against_reply(
    game: Game,
    f: np.ndarray,
    c1: np.ndarray,
    reply: ReplyToPlan,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leader follows the control function c1 zeta(t); the follower uses its reply in feedback form.

    Returns the generator of the joint state (x, zeta) and the two cost
    matrices on that joint state: J_i = w' L_i w with w = (x0, zeta(0)).
    """
    n, big = game.n, f.shape[0]
    joint = np.block(
        [
            [game.A - game.B2 @ reply.state_gain, game.B1 @ c1 - game.B2 @ reply.plan_gain],
            [np.zeros((big, n)), f],
        ]
    )
    if not is_stable(joint):
        raise NoStabilizingSolution("the plan is not a decaying function of time")
    state = np.hstack([np.eye(n), np.zeros((n, big))])
    u1 = np.hstack([np.zeros((c1.shape[0], n)), c1])
    u2 = -np.hstack([reply.state_gain, reply.plan_gain])
    l1 = lyapunov(joint, state.T @ game.Q1 @ state + game.r1 * u1.T @ u1 + game.s1 * u2.T @ u2)
    l2 = lyapunov(joint, state.T @ game.Q2 @ state + game.r2 * u2.T @ u2 + game.s2 * u1.T @ u1)
    return joint, symmetrize(l1), symmetrize(l2)


# ---------------------------------------------------------------------- announced plan
def announced_plan_matrix(game: Game) -> np.ndarray:
    """Matrix of the leader's optimality system in the variables (x, mu, lambda, p2).

    The follower's reply to a control function of the leader is described by
    its costate: u2 = -B2' p2 / r2 with p2' = -Q2 x - A' p2. The leader then
    solves an optimal control problem with the state (x, p2) and the
    multipliers (lambda, mu), u1 = -B1' lambda / r1:

        x'      =  A x - S1 lambda - S2 p2
        mu'     =  A mu + S2 lambda - (s1 / r2) S2 p2
        lambda' = -Q1 x + Q2 mu - A' lambda
        p2'     = -Q2 x - A' p2

    with x(0) = x0 and mu(0) = 0, since p2(0) is free.
    """
    n = game.n
    zero = np.zeros((n, n))
    a, s1, s2 = game.A, game.S1, game.S2
    return np.block(
        [
            [a, zero, -s1, -s2],
            [zero, a, s2, -(game.s1 / game.r2) * s2],
            [-game.Q1, game.Q2, -a.T, zero],
            [-game.Q2, zero, zero, -a.T],
        ]
    )


def announced_plan(game: Game) -> Plan:
    """The announced plan on the infinite horizon, from the stable subspace of the optimality system.

    The leader's cost is a convex function of its control function, because
    the state and the follower's control depend affinely on it and the cost
    is a sum of squares (for s1 >= 0). The optimality system is therefore
    sufficient. Its matrix must have exactly 2n stable eigenvalues and the
    stable subspace must be a graph over (x, mu); otherwise an exception is
    raised.
    """
    n = game.n
    m = announced_plan_matrix(game)
    t, u, dim = linalg.schur(m, output="real", sort="lhp")
    if dim != 2 * n:
        raise NoStabilizingSolution(f"the optimality system has {dim} stable eigenvalues instead of {2 * n}")
    top = u[: 2 * n, : 2 * n]
    if np.linalg.cond(top) > 1e12:
        raise NoStabilizingSolution("the stable subspace is not a graph over (x, mu)")
    generator = top @ np.linalg.solve(top.T, t[: 2 * n, : 2 * n].T).T
    graph = np.linalg.solve(top.T, u[2 * n :, : 2 * n].T).T
    return Plan(
        F=generator,
        E=np.vstack([np.eye(n), np.zeros((n, n))]),
        c1=-game.B1.T @ graph[:n] / game.r1,
        c2=-game.B2.T @ graph[n:] / game.r2,
        X=np.hstack([np.eye(n), np.zeros((n, n))]),
    )
