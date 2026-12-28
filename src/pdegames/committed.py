"""Committed feedback: the leader announces a linear law, the follower replies optimally.

The leader announces u1 = -K x. The follower replies with its optimal
feedback u2 = -K2 x, K2 = B2' P2 / r2, where P2 is the stabilizing solution of

    (A - B1 K)' P2 + P2 (A - B1 K) - P2 S2 P2 + Q2 + s2 K' K = 0.

A gain K is admissible when this solution exists. The closed-loop matrix
A_c = A - B1 K - B2 K2 is then stable, and the leader's cost from x0 is
x0' P1 x0 with

    A_c' P1 + P1 A_c + Q1 + r1 K' K + s1 K2' K2 = 0.

The leader minimizes the average J(K) = trace(P1 Sigma0) over initial states
with second-moment matrix Sigma0. With X and Y defined by

    A_c X + X A_c' + Sigma0 = 0,
    A_c Y + Y A_c' + (W + W') / 2 = 0,   W = 2 (s1 X K2' - X P1 B2) B2' / r2,

the gradient is

    grad J(K) = 2 [ (r1 K - B1' P1) X + (s2 K - B1' P2) Y ].
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .games import Game, best_reply, nash_by_replies, single_controller, team
from .riccati import NoStabilizingSolution, is_stable, lyapunov, symmetrize


@dataclass(frozen=True)
class Evaluation:
    K: np.ndarray
    K2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    closed_loop: np.ndarray
    leader_cost: float
    follower_cost: float


@dataclass(frozen=True)
class Minimum:
    K: np.ndarray
    leader_cost: float
    follower_cost: float
    gradient_norm: float
    converged: bool
    iterations: int
    kernel_norm: float
    unstable_without_follower: int
    hits: int = 1
    labels: tuple[str, ...] = ()
    stalled: bool = False
    hessian_range: tuple[float, float] | None = None


@dataclass
class CommittedProblem:
    """The leader's problem for one game, one ensemble and one class of gains.

    `modes` restricts the leader's gain to the first `modes` state
    coordinates; the remaining entries are zero. With `modes=None` the gain
    is unrestricted.
    """

    game: Game
    sigma0: np.ndarray
    modes: int | None = None
    factor: np.ndarray | None = None
    riccati_solves: int = field(default=0, init=False)
    lyapunov_solves: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        n = self.game.n
        self.free = n if self.modes is None else int(self.modes)

    # ------------------------------------------------------------------ scaling
    def factor_at(self, gain: np.ndarray) -> np.ndarray:
        """Cholesky factor L of the closed-loop state covariance at a gain, on the free coordinates.

        The descent works in the variables Z = K L. The leader's effort
        contributes r1 * trace(K X K') to the averaged cost, where X is the
        state covariance, so in these variables that term has the Hessian
        2 r1 times the identity at the reference gain.
        """
        evaluation = self.evaluate(gain)
        if evaluation is None:
            raise NoStabilizingSolution("the reference gain is not admissible")
        x = symmetrize(lyapunov(evaluation.closed_loop.T, self.sigma0))[: self.free, : self.free]
        self.lyapunov_solves += 1
        ridge = 1e-14 * np.trace(x) / self.free
        return np.linalg.cholesky(x + ridge * np.eye(self.free))

    def scaled_gradient_norm(self, evaluation: Evaluation, factor: np.ndarray) -> float:
        """Norm of the gradient with respect to Z = K L on the free coordinates."""
        gradient = self.gradient(evaluation)[:, : self.free]
        return float(np.linalg.norm(np.linalg.solve(factor, gradient.T)))

    # ------------------------------------------------------------------ evaluation
    def restrict(self, gain: np.ndarray) -> np.ndarray:
        """Set the entries outside the leader's class to zero."""
        out = np.array(gain, dtype=float, copy=True).reshape(self.game.B1.shape[1], self.game.n)
        out[:, self.free:] = 0.0
        return out

    def evaluate(self, gain: np.ndarray) -> Evaluation | None:
        """Costs and matrices at a gain, or None when the gain is not admissible."""
        g = self.game
        k = np.asarray(gain, dtype=float).reshape(g.B1.shape[1], g.n)
        if not np.all(np.isfinite(k)):
            return None
        try:
            k2, p2 = best_reply(g, 2, k)
        except NoStabilizingSolution:
            return None
        self.riccati_solves += 1
        closed = g.A - g.B1 @ k - g.B2 @ k2
        if not is_stable(closed):
            return None
        p1 = symmetrize(lyapunov(closed, g.Q1 + g.r1 * k.T @ k + g.s1 * k2.T @ k2))
        self.lyapunov_solves += 1
        return Evaluation(k, k2, p1, p2, closed, float(np.trace(p1 @ self.sigma0)), float(np.trace(p2 @ self.sigma0)))

    def cost(self, gain: np.ndarray) -> float:
        evaluation = self.evaluate(gain)
        return np.inf if evaluation is None else evaluation.leader_cost

    def gradient(self, evaluation: Evaluation) -> np.ndarray:
        """Gradient of the averaged cost with respect to all entries of the gain."""
        g, e = self.game, evaluation
        x = lyapunov(e.closed_loop.T, self.sigma0)
        w = 2.0 * (g.s1 * x @ e.K2.T - x @ e.P1 @ g.B2) @ g.B2.T / g.r2
        y = lyapunov(e.closed_loop.T, symmetrize(w))
        self.lyapunov_solves += 2
        return 2.0 * ((g.r1 * e.K - g.B1.T @ e.P1) @ x + (g.s2 * e.K - g.B1.T @ e.P2) @ y)

    def unstable_without_follower(self, gain: np.ndarray) -> int:
        """Number of eigenvalues of A - B1 K in the closed right half plane."""
        return int(np.sum(np.linalg.eigvals(self.game.A - self.game.B1 @ gain).real >= 0.0))

    # ------------------------------------------------------------------ optimization
    def _gain(self, z: np.ndarray, factor: np.ndarray) -> np.ndarray:
        m1 = self.game.B1.shape[1]
        k = np.zeros((m1, self.game.n))
        k[:, : self.free] = np.linalg.solve(factor.T, z.reshape(m1, self.free).T).T
        return k

    def _scaled(self, z: np.ndarray, factor: np.ndarray) -> tuple[float, np.ndarray | None, Evaluation | None]:
        """Cost and gradient in the scaled variables Z = K L, on the free entries."""
        evaluation = self.evaluate(self._gain(z, factor))
        if evaluation is None:
            return np.inf, None, None
        gradient = np.linalg.solve(factor, self.gradient(evaluation)[:, : self.free].T).T
        return evaluation.leader_cost, gradient.ravel(), evaluation

    def minimize(
        self,
        start: np.ndarray,
        tol: float = 1e-8,
        max_iterations: int = 20000,
        memory: int = 30,
    ) -> Minimum | None:
        """Limited-memory quasi-Newton descent with a line search that accepts only admissible gains.

        Works in the scaled variables Z = K L, with L the problem's factor
        or, when none is set, the factor at the start. Stops when the norm of
        the scaled gradient on the free entries is at most tol * (1 + |J|).
        Also stops, with `stalled` set, when five accepted steps in a row
        lower the cost by less than its rounding level, or when no step is
        accepted: the cost is then resolved as far as the Riccati and
        Lyapunov solutions allow, and the gradient norm that was reached is
        reported. Returns None when the start is not admissible.
        """
        start = self.restrict(start)
        if self.evaluate(start) is None:
            return None
        factor = self.factor if self.factor is not None else self.factor_at(start)
        z = (start[:, : self.free] @ factor).ravel()
        f, g, evaluation = self._scaled(z, factor)
        pairs: list[tuple[np.ndarray, np.ndarray, float]] = []
        converged = False
        stalled = False
        flat_steps = 0
        iteration = 0
        for iteration in range(max_iterations + 1):
            gnorm = float(np.linalg.norm(g))
            if gnorm <= tol * (1.0 + abs(f)):
                converged = True
                break
            direction = -_two_loop(g, pairs)
            slope = float(g @ direction)
            if slope >= -1e-14 * gnorm * np.linalg.norm(direction):
                pairs.clear()
                direction, slope = -g, -gnorm * gnorm
            step = 1.0 if pairs else min(1.0, 1.0 / gnorm)
            accepted = False
            for _ in range(50):
                z_new = z + step * direction
                f_new, g_new, e_new = self._scaled(z_new, factor)
                if e_new is not None and f_new <= f + 1e-4 * step * slope:
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                if pairs:
                    pairs.clear()
                    continue
                stalled = True
                break
            flat_steps = flat_steps + 1 if f - f_new <= 1e-13 * (1.0 + abs(f)) else 0
            if flat_steps >= 5:
                stalled = True
                break
            s, y = z_new - z, g_new - g
            curvature = float(s @ y)
            if curvature > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
                pairs.append((s, y, 1.0 / curvature))
                if len(pairs) > memory:
                    pairs.pop(0)
            z, f, g, evaluation = z_new, f_new, g_new, e_new
        k = self._gain(z, factor)
        return Minimum(
            K=k,
            leader_cost=evaluation.leader_cost,
            follower_cost=evaluation.follower_cost,
            gradient_norm=float(np.linalg.norm(g)),
            converged=converged,
            iterations=iteration,
            kernel_norm=float(np.linalg.norm(k)),
            unstable_without_follower=self.unstable_without_follower(k),
            stalled=stalled,
        )

    def hessian_range(self, gain: np.ndarray, relative_step: float = 1e-5) -> tuple[float, float] | None:
        """Smallest and largest eigenvalue of the Hessian of the cost in the free scaled variables.

        The Hessian is formed from central differences of the scaled
        gradient and symmetrized. A point with a positive smallest
        eigenvalue is a strict local minimizer in its class. Returns None
        when a difference point is not admissible.
        """
        factor = self.factor if self.factor is not None else self.factor_at(gain)
        z = (self.restrict(gain)[:, : self.free] @ factor).ravel()
        step = relative_step * (1.0 + float(np.linalg.norm(z)))
        hessian = np.zeros((z.size, z.size))
        for index in range(z.size):
            shift = np.zeros(z.size)
            shift[index] = step
            _, plus, e_plus = self._scaled(z + shift, factor)
            _, minus, e_minus = self._scaled(z - shift, factor)
            if e_plus is None or e_minus is None:
                return None
            hessian[:, index] = (plus - minus) / (2.0 * step)
        values = np.linalg.eigvalsh(0.5 * (hessian + hessian.T))
        return float(values[0]), float(values[-1])

    # ------------------------------------------------------------------ starts
    def starts(
        self,
        random_starts: int = 24,
        seed: int = 3003,
        nash_gain: np.ndarray | None = None,
        center: str = "nash",
    ) -> tuple[list[tuple[str, np.ndarray]], int]:
        """Starting gains of the fixed protocol, with labels, and the number of rejected random draws.

        In order: the leader's feedback Nash gain; zero; the leader's part of
        the team gain; the leader's regulator gain; the Nash gain with its
        entries on each nonempty subset of the unstable modes set to zero;
        random perturbations of the Nash gain in the scaled variables, of
        relative size 0.5 and 2. The problem's factor is set to the factor at
        the Nash gain if it has not been set.

        `nash_gain` names the leader's Nash gain to use when the game has
        several feedback Nash equilibria or when alternating replies from
        the default start do not converge. The team gain and the regulator
        gain are left out when they do not exist. With `center="zero"` the
        random gains are drawn around the zero gain, with the same sizes
        relative to the Nash gain.
        """
        game = self.game
        nash_gain = self.restrict(nash_by_replies(game)[0].K1 if nash_gain is None else nash_gain)
        if self.factor is None:
            self.factor = self.factor_at(nash_gain)
        out: list[tuple[str, np.ndarray]] = [("nash", nash_gain), ("zero", np.zeros_like(nash_gain))]
        for label, build in (("team", lambda: team(game)[0].K1), ("regulator", lambda: single_controller(game).K1)):
            try:
                out.append((label, self.restrict(build())))
            except (NoStabilizingSolution, np.linalg.LinAlgError, ValueError):
                pass
        unstable = [int(i) for i in np.flatnonzero(np.diag(game.A) > 0) if i < self.free]
        for size in range(1, len(unstable) + 1):
            for subset in combinations(unstable, size):
                gain = nash_gain.copy()
                gain[:, list(subset)] = 0.0
                out.append(("withdraw-" + "-".join(str(i) for i in subset), gain))
        rng = np.random.default_rng(seed)
        z_nash = nash_gain[:, : self.free] @ self.factor
        size = np.linalg.norm(z_nash)
        rejected = 0
        for index in range(random_starts):
            sigma = 0.5 if index < random_starts // 2 else 2.0
            for _ in range(20):
                xi = rng.standard_normal(z_nash.shape) / np.sqrt(z_nash.size)
                offset = z_nash if center == "nash" else np.zeros_like(z_nash)
                gain = self._gain((offset + sigma * size * xi).ravel(), self.factor)
                if self.evaluate(gain) is not None:
                    out.append((f"random-{sigma}-{index}", gain))
                    break
            else:
                rejected += 1
        return out, rejected

    def multistart(
        self,
        random_starts: int = 24,
        seed: int = 3003,
        same_tol: float = 1e-5,
        stall_tol: float = 1e-5,
        extra_starts: list[tuple[str, np.ndarray]] | None = None,
        nash_gain: np.ndarray | None = None,
        center: str = "nash",
    ) -> dict:
        """Run the descent from every start of the protocol and collect the distinct minimizers.

        `extra_starts` are labeled gains tried after those of the protocol,
        for example the minimizers of a neighboring parameter value.

        A run that stalled at the rounding level of the cost counts as a
        minimizer when its scaled gradient is at most stall_tol * (1 + |J|);
        it keeps its `stalled` mark and its gradient norm. The end state of
        every other run that did not converge is kept under `end_states`.
        """
        starts, rejected = self.starts(random_starts, seed, nash_gain=nash_gain, center=center)
        for label, gain in extra_starts or []:
            starts.append((label, self.restrict(gain)))
        minima: list[Minimum] = []
        inadmissible: list[str] = []
        not_converged: list[str] = []
        end_states: list[dict] = []
        for label, gain in starts:
            result = self.minimize(gain)
            if result is None:
                inadmissible.append(label)
                continue
            at_rounding_level = result.stalled and result.gradient_norm <= stall_tol * (1.0 + abs(result.leader_cost))
            if not result.converged and not at_rounding_level:
                not_converged.append(label)
                end_states.append(
                    {
                        "label": label,
                        "leader_cost": result.leader_cost,
                        "follower_cost": result.follower_cost,
                        "kernel_norm": result.kernel_norm,
                        "gradient_norm": result.gradient_norm,
                        "unstable_without_follower": result.unstable_without_follower,
                        "stalled": bool(result.stalled),
                        "iterations": result.iterations,
                    }
                )
                continue
            for index, known in enumerate(minima):
                if np.linalg.norm(known.K - result.K) <= same_tol * max(np.linalg.norm(known.K), 1e-300):
                    minima[index] = Minimum(**{**known.__dict__, "hits": known.hits + 1, "labels": known.labels + (label,)})
                    break
            else:
                minima.append(Minimum(**{**result.__dict__, "labels": (label,)}))
        minima.sort(key=lambda item: item.leader_cost)
        minima = [Minimum(**{**item.__dict__, "hessian_range": self.hessian_range(item.K)}) for item in minima]
        return {
            "minima": minima,
            "starts": len(starts),
            "rejected_random_draws": rejected,
            "inadmissible_starts": inadmissible,
            "not_converged": not_converged,
            "end_states": end_states,
        }


def _two_loop(gradient: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray, float]]) -> np.ndarray:
    """Product of the limited-memory inverse Hessian approximation with a vector."""
    q = gradient.copy()
    alphas = []
    for s, y, rho in reversed(pairs):
        alpha = rho * float(s @ q)
        alphas.append(alpha)
        q -= alpha * y
    if pairs:
        s, y, _ = pairs[-1]
        q *= float(s @ y) / float(y @ y)
    for (s, y, rho), alpha in zip(pairs, reversed(alphas)):
        beta = rho * float(y @ q)
        q += (alpha - beta) * s
    return q
