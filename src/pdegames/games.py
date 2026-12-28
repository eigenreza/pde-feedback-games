"""Two-player linear-quadratic games on an infinite horizon.

Dynamics x' = A x + B1 u1 + B2 u2. Player i pays the integral of

    x' Q_i x + r_i |u_i|^2 + s_i |u_j|^2,

where j is the other player. Player 1 is the leader, player 2 the follower.
With feedback laws u_i = -K_i x the cost of player i from the state x0 is
x0' P_i x0, where P_i solves a Lyapunov equation. S_i denotes B_i B_i' / r_i.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import galerkin
from .riccati import (
    NoStabilizingSolution,
    care,
    game_riccati,
    is_stable,
    lyapunov,
    symmetrize,
)


@dataclass(frozen=True)
class Game:
    A: np.ndarray
    B1: np.ndarray
    B2: np.ndarray
    Q1: np.ndarray
    Q2: np.ndarray
    r1: float
    r2: float
    s1: float = 0.0
    s2: float = 0.0

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def S1(self) -> np.ndarray:
        return self.B1 @ self.B1.T / self.r1

    @property
    def S2(self) -> np.ndarray:
        return self.B2 @ self.B2.T / self.r2

    def swapped(self) -> "Game":
        """The same game with the two players renamed."""
        return Game(self.A, self.B2, self.B1, self.Q2, self.Q1, self.r2, self.r1, self.s2, self.s1)


WEIGHT_SETS = {"S": (1.0, 1.0), "L": (10.0, 1.0), "F": (1.0, 10.0), "S1": (1.0, 1.0)}
# The leader's weight on the follower's effort in a named set. In the set S1 the leader prices the
# follower's effort as the follower does, s1 = r2. The other sets have no such weight.
LEADER_PRICE = {"S1": 1.0}


def model_game(
    n: int,
    weights: str | tuple[float, float] = "S",
    theta: float = 1.0,
    phi: float = 0.0,
    s1: float = 0.0,
    **model_options,
) -> Game:
    """The game on the reduced linear model.

    `weights` is one of the named sets "S", "L", "F", "S1" or a pair (r1, r2).
    `theta` moves the costs between the team (theta = 0), in which both
    players pay the sum of the two base costs, and the base game (theta = 1).
    `phi > 0` moves the follower's cost toward the negative of the leader's.
    `s1` adds a weight on the follower's effort to the leader's base cost.
    """
    model = galerkin.make_model(n, kappa=0.0, **model_options)
    q1, q2 = galerkin.state_weights(n)
    r1, r2 = WEIGHT_SETS[weights] if isinstance(weights, str) else weights
    s1 = s1 + (LEADER_PRICE.get(weights, 0.0) if isinstance(weights, str) else 0.0)
    mix = 1.0 - theta
    return Game(
        A=model.A,
        B1=model.B1,
        B2=model.B2,
        Q1=q1 + mix * q2,
        Q2=q2 + mix * q1 - phi * q1,
        r1=r1,
        r2=r2,
        s1=s1 + mix * r2,
        s2=mix * r1 - phi * r1,
    )


def team_version(game: Game) -> Game:
    """The game in which both players pay the sum of the two costs."""
    q = game.Q1 + game.Q2
    r1, r2 = game.r1 + game.s2, game.r2 + game.s1
    return Game(game.A, game.B1, game.B2, q, q, r1, r2, r2, r1)


def zero_sum_version(game: Game, penalty: float) -> Game:
    """The game in which player 2 pays the negative of player 1's cost.

    Player 1 pays x' Q1 x + r1 |u1|^2 - penalty |u2|^2.
    """
    return Game(game.A, game.B1, game.B2, game.Q1, -game.Q1, game.r1, penalty, -penalty, -game.r1)


@dataclass(frozen=True)
class Pair:
    """Two linear feedback laws with the cost matrices they produce."""

    K1: np.ndarray
    K2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray

    def closed_loop(self, game: Game) -> np.ndarray:
        return game.A - game.B1 @ self.K1 - game.B2 @ self.K2


def cost_matrices(game: Game, k1: np.ndarray, k2: np.ndarray) -> Pair:
    """Cost matrices of both players under the laws u_i = -K_i x."""
    closed = game.A - game.B1 @ k1 - game.B2 @ k2
    if not is_stable(closed):
        raise NoStabilizingSolution("the closed loop is not stable")
    p1 = lyapunov(closed, game.Q1 + game.r1 * k1.T @ k1 + game.s1 * k2.T @ k2)
    p2 = lyapunov(closed, game.Q2 + game.r2 * k2.T @ k2 + game.s2 * k1.T @ k1)
    return Pair(k1, k2, symmetrize(p1), symmetrize(p2))


def single_controller(game: Game) -> Pair:
    """Player 1 alone, u2 = 0: the classical regulator."""
    p = care(game.A, game.B1, game.Q1, game.r1)
    k1 = game.B1.T @ p / game.r1
    return cost_matrices(game, k1, np.zeros((game.B2.shape[1], game.n)))


def team(game: Game) -> tuple[Pair, np.ndarray]:
    """Both players minimize the sum of the two costs. Returns the laws and the common value matrix."""
    b = np.hstack([game.B1, game.B2])
    m1, m2 = game.B1.shape[1], game.B2.shape[1]
    r = np.diag([game.r1 + game.s2] * m1 + [game.r2 + game.s1] * m2)
    p = care(game.A, b, game.Q1 + game.Q2, r)
    gain = np.linalg.solve(r, b.T @ p)
    return cost_matrices(game, gain[:m1], gain[m1:]), p


def best_reply(game: Game, player: int, k_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Optimal feedback of one player against a fixed linear law of the other.

    Returns the gain and the value matrix of the replying player. The reply
    exists when the Riccati equation of the replying player, with the other
    law built into the dynamics, has a stabilizing solution.
    """
    g = game if player == 2 else game.swapped()
    a = g.A - g.B1 @ k_other
    q = g.Q2 + g.s2 * k_other.T @ k_other
    try:
        if np.linalg.eigvalsh(symmetrize(q)).min() >= -1e-12:
            p = care(a, g.B2, q, g.r2)
        else:
            p = game_riccati(a, g.S2, q)
    except (np.linalg.LinAlgError, ValueError) as error:
        raise NoStabilizingSolution(str(error)) from error
    gain = g.B2.T @ p / g.r2
    if not is_stable(a - g.B2 @ gain):
        raise NoStabilizingSolution("the reply does not stabilize")
    return gain, p


def nash_residuals(game: Game, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residuals of the coupled Riccati equations of feedback Nash.

    With K_i = B_i' P_i / r_i the equations state that P_i is the value
    matrix of player i against the other's law:

        (A - S_j P_j)' P_i + P_i (A - S_j P_j) - P_i S_i P_i + Q_i + (s_i / r_j) P_j S_j P_j = 0.
    """
    s1, s2 = game.S1, game.S2
    a1 = game.A - s2 @ p2
    a2 = game.A - s1 @ p1
    f1 = a1.T @ p1 + p1 @ a1 - p1 @ s1 @ p1 + game.Q1 + (game.s1 / game.r2) * p2 @ s2 @ p2
    f2 = a2.T @ p2 + p2 @ a2 - p2 @ s2 @ p2 + game.Q2 + (game.s2 / game.r1) * p1 @ s1 @ p1
    return f1, f2


def _pair_from_values(game: Game, p1: np.ndarray, p2: np.ndarray) -> Pair:
    return Pair(game.B1.T @ p1 / game.r1, game.B2.T @ p2 / game.r2, p1, p2)


def residual_norm(game: Game, p1: np.ndarray, p2: np.ndarray) -> float:
    f1, f2 = nash_residuals(game, p1, p2)
    scale = max(1.0, np.abs(game.Q1).max(), np.abs(game.Q2).max(), np.abs(game.A.T @ p1).max(), np.abs(game.A.T @ p2).max())
    return float(max(np.abs(f1).max(), np.abs(f2).max()) / scale)


def nash_by_replies(
    game: Game,
    k1: np.ndarray | None = None,
    tol: float = 1e-12,
    max_sweeps: int = 5000,
) -> tuple[Pair, int]:
    """Feedback Nash by alternating best replies. One sweep is two Riccati solves."""
    if k1 is None:
        k1 = single_controller(game).K1
    k2 = np.zeros((game.B2.shape[1], game.n))
    for sweep in range(1, max_sweeps + 1):
        k2_new, p2 = best_reply(game, 2, k1)
        k1_new, p1 = best_reply(game, 1, k2_new)
        change = max(np.abs(k1_new - k1).max(), np.abs(k2_new - k2).max())
        k1, k2 = k1_new, k2_new
        if change <= tol * max(1.0, np.abs(k1).max(), np.abs(k2).max()):
            p2 = best_reply(game, 2, k1)[1]
            return Pair(k1, k2, p1, p2), sweep
    raise NoStabilizingSolution("alternating replies did not converge")


def nash_by_lyapunov_iteration(
    game: Game,
    k1: np.ndarray,
    k2: np.ndarray,
    tol: float = 1e-12,
    max_iterations: int = 5000,
) -> tuple[Pair, int]:
    """Feedback Nash by Lyapunov iterations from a stabilizing pair of gains.

    Each iteration evaluates both players' cost matrices under the current
    pair (two Lyapunov solves) and replaces each gain by B_i' P_i / r_i.
    """
    for iteration in range(1, max_iterations + 1):
        pair = cost_matrices(game, k1, k2)
        k1_new = game.B1.T @ pair.P1 / game.r1
        k2_new = game.B2.T @ pair.P2 / game.r2
        change = max(np.abs(k1_new - k1).max(), np.abs(k2_new - k2).max())
        k1, k2 = k1_new, k2_new
        if change <= tol * max(1.0, np.abs(k1).max(), np.abs(k2).max()):
            return cost_matrices(game, k1, k2), iteration
    raise NoStabilizingSolution("Lyapunov iteration did not converge")


def nash_jacobian(game: Game, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Matrix of the linearized coupled Riccati equations in the unknowns (vec dP1, vec dP2).

    With A_c = A - S1 P1 - S2 P2, M12 = S2 (P1 - (s1/r2) P2) and
    M21 = S1 (P2 - (s2/r1) P1), the linearization is

        dF1 = A_c' dP1 + dP1 A_c - dP2 M12 - M12' dP2,
        dF2 = A_c' dP2 + dP2 A_c - dP1 M21 - M21' dP1.
    """
    n = game.n
    eye = np.eye(n)
    a_c = game.A - game.S1 @ p1 - game.S2 @ p2
    m12 = game.S2 @ (p1 - (game.s1 / game.r2) * p2)
    m21 = game.S1 @ (p2 - (game.s2 / game.r1) * p1)

    def lyapunov_operator(m: np.ndarray) -> np.ndarray:
        # Column-stacking vec: vec(M' X + X M) = (I kron M' + M' kron I) vec X.
        return np.kron(eye, m.T) + np.kron(m.T, eye)

    diagonal = lyapunov_operator(a_c)
    return np.block([[diagonal, -lyapunov_operator(m12)], [-lyapunov_operator(m21), diagonal]])


def nash_newton(
    game: Game,
    p1: np.ndarray,
    p2: np.ndarray,
    tol: float = 1e-12,
    max_iterations: int = 60,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Newton's method on the coupled Riccati equations.

    Returns the two matrices, the number of iterations and the final relative
    residual. The iterates are kept symmetric. No claim is made about which
    solution is reached: that depends on the starting point.
    """
    n = game.n
    if n > 32:
        raise ValueError("the dense Newton step is limited to n <= 32")
    for iteration in range(1, max_iterations + 1):
        f1, f2 = nash_residuals(game, p1, p2)
        if residual_norm(game, p1, p2) <= tol:
            return p1, p2, iteration - 1, residual_norm(game, p1, p2)
        jacobian = nash_jacobian(game, p1, p2)
        rhs = -np.concatenate([f1.ravel(order="F"), f2.ravel(order="F")])
        try:
            step = np.linalg.solve(jacobian, rhs)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(jacobian, rhs, rcond=None)[0]
        p1 = symmetrize(p1 + step[: n * n].reshape(n, n, order="F"))
        p2 = symmetrize(p2 + step[n * n:].reshape(n, n, order="F"))
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))) or max(np.abs(p1).max(), np.abs(p2).max()) > 1e12:
            break
    return p1, p2, max_iterations, residual_norm(game, p1, p2)


@dataclass(frozen=True)
class NashSolution:
    pair: Pair
    stabilizing: bool
    semidefinite: bool
    residual: float
    hits: int
    smallest_singular_value: float


def nash_search(game: Game, random_starts: int = 40, seed: int = 4004, tol: float = 1e-10) -> tuple[list[NashSolution], int]:
    """Solutions of the coupled Riccati equations reached by Newton's method from many starts.

    Starts: the limit of alternating replies when it exists, the pair of
    single-player Riccati solutions, the team value matrix for both, zero,
    and random symmetric matrices of several sizes. Returns the distinct
    solutions found, each with the number of starts that reached it, and the
    number of starts that did not converge.
    """
    n = game.n
    rng = np.random.default_rng(seed)
    starts: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        pair, _ = nash_by_replies(game)
        starts.append((pair.P1, pair.P2))
    except NoStabilizingSolution:
        pass
    try:
        starts.append((care(game.A, game.B1, game.Q1, game.r1), care(game.A, game.B2, game.Q2, game.r2)))
    except (np.linalg.LinAlgError, ValueError):
        pass
    try:
        p_team = team(game)[1]
        starts.append((p_team, p_team))
    except (np.linalg.LinAlgError, ValueError, NoStabilizingSolution):
        pass
    starts.append((np.zeros((n, n)), np.zeros((n, n))))
    reference = max(1.0, np.abs(starts[0][0]).max())
    for index in range(random_starts):
        size = reference * (0.3, 1.0, 3.0, 10.0)[index % 4]
        w1, w2 = rng.standard_normal((2, n, n))
        starts.append((size * symmetrize(w1), size * symmetrize(w2)))

    found: list[NashSolution] = []
    failures = 0
    for p1_start, p2_start in starts:
        p1, p2, _, residual = nash_newton(game, p1_start, p2_start)
        if not np.isfinite(residual) or residual > tol:
            failures += 1
            continue
        match = None
        for index, solution in enumerate(found):
            distance = max(np.abs(solution.pair.P1 - p1).max(), np.abs(solution.pair.P2 - p2).max())
            if distance <= 1e-6 * max(1.0, np.abs(p1).max(), np.abs(p2).max()):
                match = index
                break
        if match is not None:
            found[match] = replace(found[match], hits=found[match].hits + 1)
            continue
        pair = _pair_from_values(game, p1, p2)
        singular = float(np.linalg.svd(nash_jacobian(game, p1, p2), compute_uv=False)[-1])
        found.append(
            NashSolution(
                pair=pair,
                stabilizing=is_stable(pair.closed_loop(game)),
                semidefinite=bool(min(np.linalg.eigvalsh(p1).min(), np.linalg.eigvalsh(p2).min()) > -1e-8),
                residual=residual,
                hits=1,
                smallest_singular_value=singular,
            )
        )
    return found, failures
