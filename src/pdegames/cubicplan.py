"""The announced plan for the cubic model, and the follower's feedback around it.

The leader announces a control function of time for a known starting state
x0 and the follower replies optimally. The reduced model is

    x' = f(x) + B1 u1 + B2 u2,    f(x) = A x - kappa N(x),

with N the projection of the cube of the temperature. Costates are scaled
as in `openloop`: the follower's reply is u2 = -B2' p2 / r2 with

    p2' = -Q2 x - Df(x)' p2.

The leader minimizes its cost over u1 with the state (x, p2), where p2(0)
is free. With the multipliers lambda for the state equation and mu for the
costate equation, u1 = -B1' lambda / r1 and

    x'      =  f(x) - S1 lambda - S2 p2
    mu'     =  Df(x) mu + S2 lambda - (s1 / r2) S2 p2
    lambda' = -Q1 x + Q2 mu - Df(x)' lambda + W(x, p2) mu
    p2'     = -Q2 x - Df(x)' p2

where W(x, p) is the sum over l of p_l times the Hessian of f_l at x. The
boundary conditions are x(0) = x0, mu(0) = 0, and at the final time T the
pair (lambda, p2) lies on the graph over (x, mu) of the stable subspace of
the linearized system. For kappa = 0 the system is the one of
`openloop.announced_plan_matrix`.

All cubic terms are integrals of products of four cosine sums. They are
evaluated by the midpoint rule on 2n points, which is exact for them:

    N(x)        = proj(y^3)
    DN(x) v     = 3 proj(y^2 v),        DN(x) is symmetric
    W(x, p) mu  = -6 kappa proj(y y_p y_mu)

where y, y_p, y_mu are the functions with coefficients x, p, mu.

The follower's reply in feedback form around the plan is

    u2(t, x) = u2*(t) - (1 / r2) B2' Pi(t) (x - x*(t)),

where Pi is half the Hessian of the follower's value function along the
planned path. It solves, backward from the follower's own Riccati solution
at T,

    -Pi' = Q2 + Df(x*)' Pi + Pi Df(x*) - Pi S2 Pi + W(x*, p2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import linalg
from scipy.integrate import simpson, solve_bvp

from . import galerkin, openloop
from .games import Game
from .riccati import NoStabilizingSolution, care, symmetrize
from .simulate import ExponentialStepper
from .trajectories import default_mesh


class PlanFailure(Exception):
    """The boundary value problem of a plan or of a reply could not be solved."""


def _continue(attempt: Callable, mesh: np.ndarray, guess: np.ndarray, kappa: float, stages: int, max_halvings: int):
    """Solve a boundary value problem for kappa = 0 and raise kappa to its value, each solve starting from the last.

    `attempt(value, mesh, guess)` returns the result of the collocation
    solver. The increment is kappa / stages; an increment that fails is
    halved, at most `max_halvings` times in a row.
    """
    solution = attempt(0.0, mesh, guess)
    if not solution.success:
        raise PlanFailure(f"linear problem: {solution.message}")
    reached, halvings = 0.0, 0
    increment = kappa / max(1, stages)
    while reached < kappa:
        target = min(kappa, reached + increment)
        trial = attempt(target, solution.x, solution.y)
        if trial.success:
            solution, reached, halvings = trial, target, 0
            continue
        halvings += 1
        if halvings > max_halvings:
            raise PlanFailure(f"continuation stopped at kappa = {reached}: {trial.message}")
        increment /= 2.0
    return solution


class PlanSystem:
    """Right-hand side and Jacobian of the leader's optimality system in the variables (x, mu, lambda, p2)."""

    def __init__(self, game: Game, kappa: float):
        n = game.n
        self.game, self.kappa, self.n = game, float(kappa), n
        points = (np.arange(2 * n) + 0.5) / (2 * n)
        self.phi = galerkin.basis(n, points)
        self.project = self.phi.T / (2 * n)
        self.linear = openloop.announced_plan_matrix(game)

    def field(self, t, z: np.ndarray) -> np.ndarray:
        """The right-hand side at one point (vector) or at many (columns)."""
        n, kappa = self.n, self.kappa
        out = self.linear @ z
        if kappa != 0.0:
            x, mu, lam, p = (self.phi @ z[i * n : (i + 1) * n] for i in range(4))
            square = x * x
            out[:n] -= kappa * (self.project @ (square * x))
            out[n : 2 * n] -= 3.0 * kappa * (self.project @ (square * mu))
            out[2 * n : 3 * n] += 3.0 * kappa * (self.project @ (square * lam)) - 6.0 * kappa * (self.project @ (x * p * mu))
            out[3 * n :] += 3.0 * kappa * (self.project @ (square * p))
        return out

    def jacobian(self, t, z: np.ndarray) -> np.ndarray:
        """Derivative of the right-hand side, as an array of shape (4n, 4n, points)."""
        n, kappa = self.n, self.kappa
        z = z.reshape(4 * n, -1)
        out = np.repeat(self.linear[:, :, None], z.shape[1], axis=2)
        if kappa != 0.0:
            x, mu, lam, p = (self.phi @ z[i * n : (i + 1) * n] for i in range(4))

            def gram(weight: np.ndarray) -> np.ndarray:
                return np.einsum("aj,jm,jb->abm", self.project, weight, self.phi, optimize=True)

            g_xx, g_xmu, g_xp = gram(x * x), gram(x * mu), gram(x * p)
            s0, s1, s2, s3 = (slice(i * n, (i + 1) * n) for i in range(4))
            out[s0, s0] -= 3.0 * kappa * g_xx
            out[s1, s0] -= 6.0 * kappa * g_xmu
            out[s1, s1] -= 3.0 * kappa * g_xx
            out[s2, s0] += 6.0 * kappa * (gram(x * lam) - gram(p * mu))
            out[s2, s1] -= 6.0 * kappa * g_xp
            out[s2, s2] += 3.0 * kappa * g_xx
            out[s2, s3] -= 6.0 * kappa * g_xmu
            out[s3, s0] += 6.0 * kappa * g_xp
            out[s3, s3] += 3.0 * kappa * g_xx
        return out


def stable_graph(game: Game) -> tuple[np.ndarray, np.ndarray]:
    """Generator on (x, mu) and graph (lambda, p2) = graph @ (x, mu) of the stable subspace of the linear system.

    This is the subspace that `openloop.announced_plan` uses; the plan of the
    linear model is zeta' = generator @ zeta with zeta(0) = (x0, 0).
    """
    n = game.n
    t, u, dim = linalg.schur(openloop.announced_plan_matrix(game), output="real", sort="lhp")
    if dim != 2 * n:
        raise NoStabilizingSolution(f"the optimality system has {dim} stable eigenvalues instead of {2 * n}")
    top = u[: 2 * n, : 2 * n]
    if np.linalg.cond(top) > 1e12:
        raise NoStabilizingSolution("the stable subspace is not a graph over (x, mu)")
    generator = top @ np.linalg.solve(top.T, t[: 2 * n, : 2 * n].T).T
    graph = np.linalg.solve(top.T, u[2 * n :, : 2 * n].T).T
    return generator, graph


@dataclass(frozen=True)
class CubicPlan:
    """Solution of the leader's optimality system on [0, horizon]."""

    game: Game
    kappa: float
    x0: np.ndarray
    horizon: float
    mesh: np.ndarray
    interpolant: Callable
    residual: float
    graph: np.ndarray

    def unknowns(self, times: np.ndarray) -> np.ndarray:
        """Rows (x, mu, lambda, p2) at the given times."""
        return self.interpolant(np.atleast_1d(np.asarray(times, dtype=float))).T

    def states(self, times: np.ndarray) -> np.ndarray:
        return self.unknowns(times)[:, : self.game.n]

    def costates(self, times: np.ndarray) -> np.ndarray:
        """The follower's costate p2 at the given times."""
        return self.unknowns(times)[:, 3 * self.game.n :]

    def controls(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The control functions of the leader and of the follower, one row per time."""
        n, game = self.game.n, self.game
        z = self.unknowns(times)
        return -z[:, 2 * n : 3 * n] @ game.B1 / game.r1, -z[:, 3 * n :] @ game.B2 / game.r2

    def defect(self, times: np.ndarray) -> float:
        """Largest difference between the derivative of the solution and the right-hand side at the given times.

        Each component is divided by one plus the size of the right-hand
        side, as in the stopping test of the collocation solver.
        """
        times = np.atleast_1d(np.asarray(times, dtype=float))
        z = self.interpolant(times)
        field = PlanSystem(self.game, self.kappa).field(times, z)
        return float(np.max(np.abs(self.interpolant(times, 1) - field) / (1.0 + np.abs(field))))

    def boundary_defect(self) -> float:
        """Largest violation of the conditions at the two ends."""
        n = self.game.n
        start, end = self.unknowns(np.array([0.0, self.horizon]))
        return float(max(np.abs(start[:n] - self.x0).max(), np.abs(start[n : 2 * n]).max(), np.abs(end[2 * n :] - self.graph @ end[: 2 * n]).max()))


def solve_plan(
    game: Game,
    kappa: float,
    x0: np.ndarray,
    horizon: float,
    tol: float = 1e-8,
    stages: int = 2,
    nodes: int = 81,
    max_nodes: int = 6000,
    max_halvings: int = 5,
) -> CubicPlan:
    """The announced plan of the cubic model from x0, by collocation on [0, horizon].

    The first guess is the plan of the linear model. The coefficient of the
    cubic term is then raised to `kappa` in `stages` equal steps, each solve
    starting from the previous solution; a step that fails is halved, at most
    `max_halvings` times in a row. The horizon must be long enough for the
    planned state to be negligible at its end, because the terminal
    condition is the one of the linearized system.
    """
    n = game.n
    x0 = np.asarray(x0, dtype=float)
    generator, graph = stable_graph(game)
    mesh = default_mesh(horizon, nodes)
    start = np.concatenate([x0, np.zeros(n)])
    zeta = np.array([linalg.expm(generator * t) @ start for t in mesh]).T
    guess = np.vstack([zeta, graph @ zeta])

    def boundary(ya, yb):
        return np.concatenate([ya[:n] - x0, ya[n : 2 * n], yb[2 * n :] - graph @ yb[: 2 * n]])

    at_start = np.zeros((4 * n, 4 * n))
    at_start[: 2 * n, : 2 * n] = np.eye(2 * n)
    at_end = np.zeros((4 * n, 4 * n))
    at_end[2 * n :, : 2 * n] = -graph
    at_end[2 * n :, 2 * n :] = np.eye(2 * n)

    def attempt(value: float, mesh: np.ndarray, guess: np.ndarray):
        system = PlanSystem(game, value)
        return solve_bvp(system.field, boundary, mesh, guess, fun_jac=system.jacobian, bc_jac=lambda ya, yb: (at_start, at_end), tol=tol, max_nodes=max_nodes)

    solution = _continue(attempt, mesh, guess, float(kappa), stages, max_halvings)
    return CubicPlan(game, float(kappa), x0, float(horizon), solution.x, solution.sol, float(np.max(solution.rms_residuals)), graph)


def follower_hessians(plan: CubicPlan, step: float, every: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Half the Hessian of the follower's value function along the plan, at multiples of `every` steps.

    In the time to go s = T - t the equation is

        dPi/ds = A' Pi + Pi A + Q2 + W(x*, p2) - kappa (DN Pi + Pi DN) - Pi S2 Pi,

    with the follower's own Riccati solution at s = 0. The matrix A must be
    diagonal, so that its part is integrated exactly. Returns the times in
    increasing order and the matrices, shape (times, n, n).
    """
    game, kappa, n = plan.game, plan.kappa, plan.game.n
    lam = np.diag(game.A)
    if np.abs(game.A - np.diag(lam)).max() > 0:
        raise ValueError("the matrix A must be diagonal")
    steps = int(round(plan.horizon / step))
    if abs(steps * step - plan.horizon) > 1e-9 * plan.horizon or steps % every:
        raise ValueError("the horizon must be a multiple of the sampling interval")
    system = PlanSystem(game, kappa)
    phi, project = system.phi, system.project
    # Row j holds the plan at the time to go j * step / 2.
    along = plan.unknowns(plan.horizon - 0.5 * step * np.arange(2 * steps + 1))
    y_state = along[:, :n] @ phi.T
    y_costate = along[:, 3 * n :] @ phi.T
    s2, q2 = game.S2, game.Q2

    def g(s: float, flat: np.ndarray) -> np.ndarray:
        pi = flat.reshape(n, n)
        out = q2 - pi @ s2 @ pi
        if kappa != 0.0:
            j = int(round(2.0 * s / step))
            dn = 3.0 * (project * y_state[j] ** 2) @ phi
            out = out - 6.0 * kappa * (project * (y_state[j] * y_costate[j])) @ phi - kappa * (dn @ pi + pi @ dn)
        return symmetrize(out).ravel()

    stepper = ExponentialStepper.build((lam[:, None] + lam[None, :]).ravel(), step)
    flat = care(game.A, game.B2, game.Q2, game.r2).ravel()
    out = [flat.reshape(n, n).copy()]
    for index in range(steps):
        flat = stepper.advance(g, index * step, flat)
        if not np.all(np.isfinite(flat)):
            raise PlanFailure("the backward Riccati integration diverged")
        if (index + 1) % every == 0:
            out.append(flat.reshape(n, n).copy())
    times = plan.horizon - every * step * np.arange(len(out))
    return times[::-1].copy(), np.array(out[::-1])


@dataclass(frozen=True)
class FollowerReply:
    """The follower's optimal state and costate against a control function of the leader."""

    game: Game
    horizon: float
    mesh: np.ndarray
    interpolant: Callable
    residual: float

    def states(self, times: np.ndarray) -> np.ndarray:
        return self.interpolant(np.atleast_1d(np.asarray(times, dtype=float)))[: self.game.n].T

    def costates(self, times: np.ndarray) -> np.ndarray:
        return self.interpolant(np.atleast_1d(np.asarray(times, dtype=float)))[self.game.n :].T

    def controls(self, times: np.ndarray) -> np.ndarray:
        return -self.costates(times) @ self.game.B2 / self.game.r2


def reply_to_schedule(
    game: Game,
    kappa: float,
    schedule: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    horizon: float,
    tol: float = 1e-7,
    stages: int = 2,
    nodes: int = 81,
    max_nodes: int = 6000,
    max_halvings: int = 5,
) -> FollowerReply:
    """The follower's optimal reply to a given control function of the leader, by collocation.

    `schedule(times)` returns the leader's controls, one row per time. The
    follower minimizes its cost on [0, horizon] with the terminal cost
    x' P x of its own regulator, which is its cost to go when the leader is
    silent after the horizon and the state is small there. The problem is
    solved for the linear model first, and the coefficient of the cubic term
    is then raised to `kappa` as in `solve_plan`.
    """
    n = game.n
    x0 = np.asarray(x0, dtype=float)
    system = PlanSystem(game, 0.0)
    phi, project = system.phi, system.project
    p_end = care(game.A, game.B2, game.Q2, game.r2)
    a, s2, q2 = game.A, game.S2, game.Q2

    def forcing(t: np.ndarray) -> np.ndarray:
        return game.B1 @ np.atleast_2d(schedule(np.atleast_1d(t))).T

    def equations(value: float):
        def field(t, y):
            x, p = y[:n], y[n:]
            dx = a @ x - s2 @ p + forcing(t)
            dp = -q2 @ x - a.T @ p
            if value != 0.0:
                yx = phi @ x
                dx = dx - value * (project @ yx**3)
                dp = dp + 3.0 * value * (project @ (yx**2 * (phi @ p)))
            return np.vstack([dx, dp])

        def jacobian(t, y):
            out = np.zeros((2 * n, 2 * n, y.shape[1]))
            out[:n, :n] = a[:, :, None]
            out[:n, n:] = -s2[:, :, None]
            out[n:, :n] = -q2[:, :, None]
            out[n:, n:] = -a.T[:, :, None]
            if value != 0.0:
                yx, yp = phi @ y[:n], phi @ y[n:]
                g_xx = np.einsum("aj,jm,jb->abm", project, yx * yx, phi, optimize=True)
                out[:n, :n] -= 3.0 * value * g_xx
                out[n:, n:] += 3.0 * value * g_xx
                out[n:, :n] += 6.0 * value * np.einsum("aj,jm,jb->abm", project, yx * yp, phi, optimize=True)
            return out

        return field, jacobian

    def boundary(ya, yb):
        return np.concatenate([ya[:n] - x0, yb[n:] - p_end @ yb[:n]])

    at_start = np.zeros((2 * n, 2 * n))
    at_start[:n, :n] = np.eye(n)
    at_end = np.zeros((2 * n, 2 * n))
    at_end[n:, :n] = -p_end
    at_end[n:, n:] = np.eye(n)

    mesh = default_mesh(horizon, nodes)
    closed = a - s2 @ p_end
    states = np.array([linalg.expm(closed * t) @ x0 for t in mesh]).T

    def attempt(value: float, mesh: np.ndarray, guess: np.ndarray):
        field, jacobian = equations(value)
        return solve_bvp(field, boundary, mesh, guess, fun_jac=jacobian, bc_jac=lambda ya, yb: (at_start, at_end), tol=tol, max_nodes=max_nodes)

    solution = _continue(attempt, mesh, np.vstack([states, p_end @ states]), float(kappa), stages, max_halvings)
    return FollowerReply(game, float(horizon), solution.x, solution.sol, float(np.max(solution.rms_residuals)))


def path_costs(game: Game, states: np.ndarray, u1: np.ndarray, u2: np.ndarray, spacing: float) -> tuple[float, float]:
    """Both costs along a sampled path, by Simpson's rule on equally spaced samples (one row per time)."""
    state1 = np.einsum("ti,ij,tj->t", states, game.Q1, states)
    state2 = np.einsum("ti,ij,tj->t", states, game.Q2, states)
    effort1, effort2 = np.sum(u1 * u1, axis=1), np.sum(u2 * u2, axis=1)
    first = simpson(state1 + game.r1 * effort1 + game.s1 * effort2, dx=spacing)
    second = simpson(state2 + game.r2 * effort2 + game.s2 * effort1, dx=spacing)
    return float(first), float(second)
