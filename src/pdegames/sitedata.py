"""Data for the interactive page on the linear and on the cubic model.

The page simulates the reduced model in the browser under five sets of
rules. This module computes everything the page needs (gains, polynomial
laws, the announced plans, the coefficients of the time stepper, starting
profiles) and reference simulations, written the way the page performs
them, against which the page's own integrator is tested.

Rules:
    none       no control
    team       both players minimize the sum of the two costs
    rivals     feedback Nash equilibrium
    plan       the leader follows the control function it announced for the
               starting profile; the follower uses its optimal reply in
               feedback form, so it still reacts to disturbances
    committed  the leader uses a constant gain chosen for its average cost
               over an ensemble of initial states; the follower replies
               optimally to that gain

The cubic model
---------------
`build_play_cubic` returns the data of the cubic model. The entries
`model`, `step`, `stepper`, `cost_stepper` and `profiles` have the layout
of the linear data; `model.kappa` is the coefficient of the cubic term and
`model.cubic_points` the number M of quadrature points.

The state of a run is the vector of n mode coefficients x followed by four
accumulated bills (leader: state part, effort part; follower: state part,
effort part). One step is the exponential Runge-Kutta step of
`simulate.ExponentialStepper` with the rates

    x part:  b1 u1 + b2 u2 - kappa N(x)
    bills:   x.x,   r1 u1^2 + s1 u2^2,   x.Q2 x,   r2 u2^2 + s2 u1^2

where N(x) is the projection of the cube of the temperature, by the
midpoint rule on the M points z_j = (j + 1/2) / M:

    y_j = sum_k phi_k(z_j) x_k,    N_k = (1 / M) sum_j phi_k(z_j) y_j^3,

with phi_0 = 1 and phi_k(z) = sqrt(2) cos(k pi z). The rule is exact for
2 M > 4 (n - 1). The controls are evaluated at every stage of the step
from the state of that stage.

Polynomial laws. A law is stored as {"monomials": [...], "coefficients":
[...]}. Entry m of `monomials` is a list of mode indices (starting at 0,
in increasing order, repeated for powers), and the law is

    u(x) = sum_m coefficients[m] * product of x[i] over i in monomials[m].

A list with one index is a linear term, so the coefficients of the linear
terms are the negatives of the gain of a law u = -k x. Coefficients below
1e-13 of the largest one are not stored. `rules.team`, `rules.rivals` and
`rules.committed` each hold the laws `u1` and `u2`.

The announced plan, `rules.plan`, exists for the preset profiles only. Its
entry `schedules[profile]` holds, on the time grid t_i = i * grid_every *
step, i = 0, ..., steps / grid_every:

    u1[i]            the leader's control
    u2[i]            the follower's control along the plan
    path[i]          the planned state (n numbers)
    gain_change[i]   the row k(t_i) - gain of the follower's feedback; rows
                     after the last stored one are zero

At stage number s of a run (s = 2 * step index at the start of a step, one
more at its middle, two more at its end) every quantity is interpolated
linearly: with i = s div (2 * grid_every) and
w = (s mod (2 * grid_every)) / (2 * grid_every), the value is
(1 - w) * v[i] + w * v[i + 1], and v[i] when w = 0. The controls are

    u1 = u1(s),
    u2 = u2(s) - sum_j (gain[j] + gain_change(s)[j]) * (x[j] - path(s)[j]).

The plan covers the first `steps` steps. In every later step the leader's
control is zero and the follower uses the linear law
u2 = -sum_j gain[j] * x[j], which is what the formula above turns into
when the scheduled quantities have decayed to zero. A step uses one of the
two for all of its stages, and the controls shown at a step boundary are
those of the step that starts there. A bump of the state does not change
the plan.

`trusted.radius` is the Euclidean norm of x up to which the polynomial
laws of the rules team, rivals and committed are trusted, and
`trusted.pause_radius` the norm beyond which the page stops a run under
these rules; the entry records the test that determined them. The laws
under a plan are affine in the state, and with the cubic term the state
then stays bounded from every start, so no radius is attached to them;
`trusted.plan` records how far the state goes after a bump of the trusted
size.

`bills[rule][profile]` holds the leader's and the follower's bill from the
preset profile, taken from the reference simulation at the time
`bill_time`, after which they no longer change; `bill_parts` holds the
four parts. There is no entry without control, where the bills grow
without bound.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from . import cubiclaw, cubicplan, galerkin, games, nashstudy, nashtaylor, openloop, trajectories, valuefn
from .committed import CommittedProblem
from .poly import Poly, monomial_gradients
from .riccati import care
from .simulate import ExponentialStepper

RULES = ("none", "team", "rivals", "plan", "committed")
PROFILES = ("one-hump", "two-humps", "tilt", "ripple")


def bump_coefficients(n: int, center: float, width: float, amplitude: float) -> np.ndarray:
    """Basis coefficients of the bump amplitude * exp(-((x - center) / width)^2)."""
    points = (np.arange(4096) + 0.5) / 4096
    values = amplitude * np.exp(-(((points - center) / width) ** 2))
    return values @ galerkin.basis(n, points) / points.size


def committed_search(game: games.Game, sigma0: np.ndarray, leader_modes: int, random_starts: int = 24):
    """The search for the leader's committed gain, and the minimizer reached from the Nash gain.

    Both models of the page use this gain for the leader.
    """
    problem = CommittedProblem(game, sigma0, modes=leader_modes)
    search = problem.multistart(random_starts=random_starts)
    from_nash = [minimum for minimum in search["minima"] if "nash" in minimum.labels]
    if not from_nash:
        raise RuntimeError("the descent from the Nash gain did not converge")
    return search, from_nash[0]


def build_play_linear(
    n: int = 16,
    leader_modes: int = 4,
    s: float = 1.0,
    step: float = 0.005,
    weights: str = "S",
    random_starts: int = 24,
) -> dict:
    """Everything the page needs for the linear model, as plain lists and numbers."""
    game = games.model_game(n, weights=weights)
    model = galerkin.make_model(n)
    sigma0 = galerkin.ensemble_covariance(n, s)
    if not np.allclose(game.Q1, np.eye(n)):
        raise ValueError("the page assumes that the leader weighs the whole rod equally")

    team_pair, _ = games.team(game)
    nash_pair = games.nash_by_replies(game)[0]
    solutions, not_converged = games.nash_search(game)

    search, chosen = committed_search(game, sigma0, leader_modes, random_starts)
    reply_gain, _ = games.best_reply(game, 2, chosen.K)
    committed_pair = games.cost_matrices(game, chosen.K, reply_gain)

    plan = openloop.announced_plan(game)
    reply = openloop.reply_to_plan(game, 2, plan.F, plan.c1)
    plan_costs = openloop.plan_cost_matrices(game, plan)

    stepper = ExponentialStepper.build(model.eigenvalues, step)
    flat = ExponentialStepper.build(np.zeros(1), step)

    profiles = {name: galerkin.profile_coefficients(n, name) for name in PROFILES}
    pairs = {"team": team_pair, "rivals": nash_pair, "committed": committed_pair}
    bills: dict[str, dict[str, list[float] | None]] = {rule: {} for rule in RULES}
    for name, x0 in profiles.items():
        bills["none"][name] = None
        for rule, pair in pairs.items():
            bills[rule][name] = [float(x0 @ pair.P1 @ x0), float(x0 @ pair.P2 @ x0)]
        bills["plan"][name] = [float(x0 @ plan_costs[0] @ x0), float(x0 @ plan_costs[1] @ x0)]

    # The page opens on the first preset for which the leader's bill under its
    # committed gain is not above its bill at the Nash equilibrium.
    default = next((name for name in PROFILES if bills["committed"][name][0] <= bills["rivals"][name][0]), None)
    if default is None:
        raise RuntimeError("no preset profile has a committed bill at or below the Nash bill for the leader")

    def trace_costs(pair: games.Pair) -> list[float]:
        return [float(np.trace(pair.P1 @ sigma0)), float(np.trace(pair.P2 @ sigma0))]

    return {
        "model": {
            "modes": n,
            "nu": model.nu,
            "gamma": model.gamma,
            "kappa": 0.0,
            "leader_interval": [0.08, 0.38],
            "follower_interval": [0.68, 0.91],
            "follower_region": [0.5, 1.0],
            "tau": 0.002,
            "eigenvalues": model.eigenvalues.tolist(),
            "b1": game.B1[:, 0].tolist(),
            "b2": game.B2[:, 0].tolist(),
            "q2": game.Q2.tolist(),
            "r1": game.r1,
            "r2": game.r2,
            "s1": game.s1,
            "s2": game.s2,
            "weights": weights,
        },
        "ensemble_exponent": s,
        "leader_modes": leader_modes,
        "step": step,
        "stepper": {
            "e_full": stepper.e_full.tolist(),
            "e_half": stepper.e_half.tolist(),
            "q": stepper.q.tolist(),
            "f1": stepper.f1.tolist(),
            "f2": stepper.f2.tolist(),
            "f3": stepper.f3.tolist(),
        },
        "cost_stepper": {"q": float(flat.q[0]), "f1": float(flat.f1[0]), "f2": float(flat.f2[0]), "f3": float(flat.f3[0])},
        "rules": {
            "team": {"k1": team_pair.K1[0].tolist(), "k2": team_pair.K2[0].tolist()},
            "rivals": {"k1": nash_pair.K1[0].tolist(), "k2": nash_pair.K2[0].tolist()},
            "committed": {"k1": chosen.K[0].tolist(), "k2": reply_gain[0].tolist()},
            "plan": {
                "half_step": linalg.expm(plan.F * step / 2).tolist(),
                "c1": plan.c1[0].tolist(),
                "state_gain": reply.state_gain[0].tolist(),
                "plan_gain": reply.plan_gain[0].tolist(),
            },
        },
        "profiles": {name: values.tolist() for name, values in profiles.items()},
        "bills": bills,
        "default_profile": default,
        "average_costs": {
            "team": trace_costs(team_pair),
            "rivals": trace_costs(nash_pair),
            "committed": trace_costs(committed_pair),
        },
        "nash_search": {
            "solutions": len(solutions),
            "starts_not_converged": not_converged,
            "stabilizing": [bool(solution.stabilizing) for solution in solutions],
        },
        "committed_search": {
            "starts": search["starts"],
            "rejected_random_draws": search["rejected_random_draws"],
            "inadmissible_starts": search["inadmissible_starts"],
            "not_converged": search["not_converged"],
            "chosen": "reached from the Nash gain",
            "minima": [
                {
                    "leader_cost": minimum.leader_cost,
                    "follower_cost": minimum.follower_cost,
                    "kernel_norm": minimum.kernel_norm,
                    "hits": minimum.hits,
                    "unstable_without_follower": minimum.unstable_without_follower,
                    "from_nash": "nash" in minimum.labels,
                    "gradient_norm": minimum.gradient_norm,
                    "stalled_at_rounding_level": bool(minimum.stalled and not minimum.converged),
                }
                for minimum in search["minima"]
            ],
        },
    }


def simulate_rule(data: dict, rule: str, x0: np.ndarray, t_end: float, kick: tuple[float, np.ndarray] | None = None, record_every: int = 0) -> dict:
    """Reference simulation of one rule, step for step as the page performs it.

    The state is extended by four accumulated quantities: the leader's state
    cost and effort cost, then the follower's. A kick adds a vector to the
    state at the first step boundary at or after its time; an announced plan
    is not changed by it.
    """
    model = data["model"]
    n = model["modes"]
    h = data["step"]
    b1, b2 = np.array(model["b1"]), np.array(model["b2"])
    q2 = np.array(model["q2"])
    r1, r2, s1, s2 = model["r1"], model["r2"], model["s1"], model["s2"]
    coefficients = data["stepper"]
    costs = data["cost_stepper"]

    def extend(name: str) -> np.ndarray:
        return np.concatenate([np.array(coefficients[name]), np.full(4, 1.0 if name.startswith("e_") else costs[name])])

    stepper = ExponentialStepper(h, extend("e_full"), extend("e_half"), extend("q"), extend("f1"), extend("f2"), extend("f3"))
    x0 = np.asarray(x0, dtype=float)
    if rule == "plan":
        entry = data["rules"]["plan"]
        half = np.array(entry["half_step"])
        c1, state_gain, plan_gain = np.array(entry["c1"]), np.array(entry["state_gain"]), np.array(entry["plan_gain"])
        zeta = [np.concatenate([x0, np.zeros(n)])]
    elif rule != "none":
        k1, k2 = np.array(data["rules"][rule]["k1"]), np.array(data["rules"][rule]["k2"])

    def controls(stage: int, x: np.ndarray) -> tuple[float, float]:
        if rule == "none":
            return 0.0, 0.0
        if rule == "plan":
            while len(zeta) <= stage:
                zeta.append(half @ zeta[-1])
            return float(c1 @ zeta[stage]), float(-state_gain @ x - plan_gain @ zeta[stage])
        return float(-k1 @ x), float(-k2 @ x)

    steps = int(round(t_end / h))
    z = np.concatenate([x0, np.zeros(4)])
    kicked = kick is None
    frames = []
    for index in range(steps):
        if not kicked and index * h >= kick[0] - 1e-12:
            z[:n] += kick[1]
            kicked = True

        def g(t: float, y: np.ndarray, index: int = index) -> np.ndarray:
            stage = int(round(2 * t / h))
            x = y[:n]
            u1, u2 = controls(stage, x)
            return np.concatenate(
                [b1 * u1 + b2 * u2, [x @ x, r1 * u1 * u1 + s1 * u2 * u2, x @ q2 @ x, r2 * u2 * u2 + s2 * u1 * u1]]
            )

        z = stepper.advance(g, index * h, z)
        if record_every and (index + 1) % record_every == 0:
            frames.append(z.copy())
    u1, u2 = controls(2 * steps, z[:n])
    return {"state": z[:n], "bills": z[n:], "controls": (u1, u2), "frames": np.array(frames)}


def build_parity(data: dict) -> dict:
    """Reference runs for the test of the page's integrator: every rule from two profiles, with a bump."""
    n = data["model"]["modes"]
    bump = bump_coefficients(n, 0.3, 0.05, 0.5)
    cases = []
    for rule in RULES:
        for profile in ("one-hump", "ripple"):
            x0 = np.array(data["profiles"][profile])
            run = simulate_rule(data, rule, x0, 2.0, kick=(0.5, bump), record_every=100)
            cases.append(
                {
                    "rule": rule,
                    "profile": profile,
                    "t_end": 2.0,
                    "kick_time": 0.5,
                    "record_every": 100,
                    "frames": run["frames"].tolist(),
                    "final_controls": list(run["controls"]),
                }
            )
    return {"bump": {"center": 0.3, "width": 0.05, "amplitude": 0.5, "coefficients": bump.tolist()}, "cases": cases}


# ---------------------------------------------------------------------- cubic model
CUBIC_POINTS = 64
FEEDBACK_RULES = ("team", "rivals", "committed")


@dataclass(frozen=True)
class CubicLaws:
    """Polynomial value functions and laws of the cubic model under the feedback rules.

    The team is one controller with both actuators and the sum of the two
    costs; its problem is written with the controls sqrt(rho_i) u_i, where
    rho_1 = r1 + s2 and rho_2 = r2 + s1 are the weights of the two efforts in
    the sum, so that it has one effort weight. `follower_problem` is the
    follower's problem with the leader's committed linear law built into
    the dynamics, and `regulator` the follower's problem with a silent
    leader. The page does not use the regulator of degree three; it is
    kept for the record of the trusted range.
    """

    game: games.Game
    model: galerkin.Model
    committed_gain: np.ndarray
    team_problem: valuefn.ControlProblem
    team: valuefn.PolynomialValue
    rivals: nashtaylor.PolynomialNash
    follower_problem: valuefn.ControlProblem
    committed: cubiclaw.LeaderExpansion
    regulator_problem: valuefn.ControlProblem
    regulator: valuefn.PolynomialValue

    def pairs(self) -> dict[str, tuple[Poly, Poly]]:
        """The laws u1 and u2 of each feedback rule."""
        game = self.game
        scale1, scale2 = 1.0 / np.sqrt(game.r1 + game.s2), 1.0 / np.sqrt(game.r2 + game.s1)
        return {
            "team": (self.team.law[0] * scale1, self.team.law[1] * scale2),
            "rivals": (self.rivals.law1[0], self.rivals.law2[0]),
            "committed": (self.committed.law1[0], self.committed.law2[0]),
        }

    def reply_problems(self) -> dict[str, list[tuple[valuefn.ControlProblem, np.ndarray, tuple[int, ...]]]]:
        """For each feedback rule, the problems in which one side re-optimizes against the other's fixed law.

        Each entry is the control problem, the matrix of the quadratic part
        of its value function, and the positions of the bills that make up
        the cost of that side. For the team the one controller pays all
        four bills. Under the committed rule only the follower replies.
        """
        game, model = self.game, self.model
        leader = valuefn.with_feedback(valuefn.model_problem(model, game.B1, game.Q1, game.r1), game.B2, self.rivals.law2, weight_on_other=game.s1)
        follower = valuefn.with_feedback(self.regulator_problem, game.B1, self.rivals.law1, weight_on_other=game.s2)
        return {
            "team": [(self.team_problem, self.team.P, (0, 1, 2, 3))],
            "rivals": [(leader, self.rivals.P1, (0, 1)), (follower, self.rivals.P2, (2, 3))],
            "committed": [(self.follower_problem, valuefn.quadratic_matrix(self.committed.V2), (2, 3))],
        }

    def relative_residuals(self, points: np.ndarray) -> dict[str, np.ndarray]:
        """Residuals of the Hamilton-Jacobi equations of each rule at the rows of `points`.

        Each residual is divided by the running cost of the player it
        belongs to under the laws. For the rivals the larger of the two
        players' numbers is returned. Under the committed rule only the
        follower solves an equation.
        """
        e1, e2, running1, running2 = nashstudy.residuals_at(self.game, self.model.kappa, self.rivals, points)
        return {
            "team": hjb_relative_residual(self.team_problem, self.team.V, points),
            "rivals": np.maximum(np.abs(e1) / running1, np.abs(e2) / running2),
            "committed": hjb_relative_residual(self.follower_problem, self.committed.V2, points),
            "regulator": hjb_relative_residual(self.regulator_problem, self.regulator.V, points),
        }


def hjb_relative_residual(problem: valuefn.ControlProblem, value: Poly, points: np.ndarray) -> np.ndarray:
    """Size of q + grad V . f - |B' grad V|^2 / (4 r) at the rows of `points`, over the running cost under the law."""
    points = np.atleast_2d(points)
    exponents, coefficients = value.arrays()
    gradient = np.einsum("pvm,m->pv", monomial_gradients(exponents, points), coefficients)
    effort = np.sum((gradient @ problem.B) ** 2, axis=1) / (4.0 * problem.r)
    cost = problem.state_cost(points)
    return np.abs(cost + np.sum(gradient * problem.drift(points), axis=1) - effort) / (cost + effort)


def cubic_laws(n: int, weights: str, kappa: float, committed_gain: np.ndarray, degree: int = 4) -> CubicLaws:
    """Taylor expansions to the given degree of the value functions behind the feedback rules.

    The rivals are expanded at the linear-quadratic equilibrium that
    alternating replies reach. The leader's committed law is the linear law
    with the given gain; the follower's reply to it is expanded for the
    cubic model with that law built into the dynamics.
    """
    game, _, rivals = nashstudy.polynomial_pair(n, weights, float(kappa), degree)
    if game.B1.shape[1] != 1 or game.B2.shape[1] != 1:
        raise ValueError("the page assumes one actuator per player")
    model = galerkin.make_model(n, kappa=kappa)
    rho1, rho2 = game.r1 + game.s2, game.r2 + game.s1
    actuators = np.hstack([game.B1 / np.sqrt(rho1), game.B2 / np.sqrt(rho2)])
    team_problem = valuefn.model_problem(model, actuators, game.Q1 + game.Q2, 1.0)
    regulator_problem = valuefn.model_problem(model, game.B2, game.Q2, game.r2)
    law1 = cubiclaw.linear_law(np.atleast_2d(committed_gain))
    return CubicLaws(
        game=game,
        model=model,
        committed_gain=np.atleast_2d(np.asarray(committed_gain, dtype=float)),
        team_problem=team_problem,
        team=valuefn.taylor_value(team_problem, degree),
        rivals=rivals,
        follower_problem=valuefn.with_feedback(regulator_problem, game.B1, law1, weight_on_other=game.s2),
        committed=cubiclaw.leader_expansion(nashstudy.cubic_drift(game, kappa), game, law1, degree),
        regulator_problem=regulator_problem,
        regulator=valuefn.taylor_value(regulator_problem, degree),
    )


def law_entry(law: Poly, drop: float = 1e-13) -> dict:
    """A polynomial law in the stored form: lists of mode indices and their coefficients, by degree."""
    largest = law.max_abs()
    terms = []
    for exponent, value in law.terms.items():
        if value == 0.0 or abs(value) <= drop * largest:
            continue
        terms.append(([index for index, power in enumerate(exponent) for _ in range(power)], float(value)))
    terms.sort(key=lambda term: (len(term[0]), term[0]))
    return {"monomials": [indices for indices, _ in terms], "coefficients": [value for _, value in terms]}


class StoredLaw:
    """Evaluates a stored polynomial law at one state or at the rows of an array."""

    def __init__(self, entry: dict):
        by_degree: dict[int, tuple[list, list]] = {}
        for indices, value in zip(entry["monomials"], entry["coefficients"]):
            group = by_degree.setdefault(len(indices), ([], []))
            group[0].append(indices)
            group[1].append(value)
        self.groups = [(np.array(indices, dtype=int).reshape(-1, degree), np.array(values)) for degree, (indices, values) in sorted(by_degree.items())]

    def __call__(self, x: np.ndarray):
        total = 0.0
        for indices, coefficients in self.groups:
            total = total + np.prod(x[..., indices], axis=-1) @ coefficients
        return total


class MidpointCube:
    """Projection of the cube of the temperature by the midpoint rule, as the page evaluates it.

    With `count` points the rule integrates every cosine of frequency below
    2 * count exactly, and the integrand has frequencies up to 4 (n - 1).
    """

    def __init__(self, n: int, count: int):
        self.count = count
        self.phi = galerkin.basis(n, (np.arange(count) + 0.5) / count)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = x @ self.phi.T
        return (y * y * y) @ self.phi / self.count


class _CubicRod:
    """Stepper and stage rates of the cubic model, as the page evaluates them."""

    def __init__(self, data: dict):
        model = data["model"]
        self.n = model["modes"]
        self.step = data["step"]
        self.kappa = model["kappa"]
        self.cubic = MidpointCube(self.n, model["cubic_points"])
        self.b1, self.b2 = np.array(model["b1"]), np.array(model["b2"])
        self.q2 = np.array(model["q2"])
        self.r1, self.r2, self.s1, self.s2 = model["r1"], model["r2"], model["s1"], model["s2"]
        coefficients, costs = data["stepper"], data["cost_stepper"]

        def extend(name: str) -> np.ndarray:
            return np.concatenate([np.array(coefficients[name]), np.full(4, 1.0 if name.startswith("e_") else costs[name])])

        self.stepper = ExponentialStepper(self.step, extend("e_full"), extend("e_half"), extend("q"), extend("f1"), extend("f2"), extend("f3"))

    def rate(self, x: np.ndarray, u1, u2) -> np.ndarray:
        u1, u2 = np.asarray(u1, dtype=float), np.asarray(u2, dtype=float)
        state = self.b1 * u1[..., None] + self.b2 * u2[..., None] - self.kappa * self.cubic(x)
        bills = np.stack(
            [
                np.sum(x * x, axis=-1),
                self.r1 * u1 * u1 + self.s1 * u2 * u2,
                np.sum(x * (x @ self.q2), axis=-1),
                self.r2 * u2 * u2 + self.s2 * u1 * u1,
            ],
            axis=-1,
        )
        return np.concatenate([state, bills], axis=-1)

    def advance(self, controls, index: int, z: np.ndarray) -> np.ndarray:
        """One step; `controls(index, stage, x)` returns the two controls at a stage of step `index`."""
        n, h = self.n, self.step

        def g(t: float, y: np.ndarray) -> np.ndarray:
            x = y[..., :n]
            u1, u2 = controls(index, int(round(2 * t / h)), x)
            return self.rate(x, u1, u2)

        return self.stepper.advance(g, index * h, z)


class _PlanControls:
    """The controls under an announced plan: the stored schedule, then the follower's linear law alone."""

    def __init__(self, data: dict, profile: str):
        entry = data["rules"]["plan"]
        if not entry.get("available"):
            raise ValueError("no plan is stored for the cubic model")
        schedule = entry["schedules"][profile]
        self.steps = entry["steps"]
        self.span = 2 * entry["grid_every"]
        self.u1, self.u2, self.path = np.array(schedule["u1"]), np.array(schedule["u2"]), np.array(schedule["path"])
        self.change = np.zeros_like(self.path)
        stored = np.array(schedule["gain_change"])
        self.change[: len(stored)] = stored
        self.gain = np.array(entry["gain"])

    def __call__(self, index: int, stage: int, x: np.ndarray):
        if index >= self.steps:
            return np.zeros(x.shape[:-1]), -(x @ self.gain)
        i, rest = divmod(stage, self.span)
        if rest == 0:
            u1, u2, path, change = self.u1[i], self.u2[i], self.path[i], self.change[i]
        else:
            w = rest / self.span
            u1 = (1 - w) * self.u1[i] + w * self.u1[i + 1]
            u2 = (1 - w) * self.u2[i] + w * self.u2[i + 1]
            path = (1 - w) * self.path[i] + w * self.path[i + 1]
            change = (1 - w) * self.change[i] + w * self.change[i + 1]
        return u1 + np.zeros(x.shape[:-1]), u2 - (x - path) @ (self.gain + change)


def _cubic_controls(data: dict, rule: str, profile: str | None = None):
    """The function (step index, stage, state) -> (u1, u2) of one rule on the cubic model."""
    if rule == "none":
        return lambda index, stage, x: (np.zeros(x.shape[:-1]), np.zeros(x.shape[:-1]))
    if rule == "plan":
        return _PlanControls(data, profile)
    law1, law2 = StoredLaw(data["rules"][rule]["u1"]), StoredLaw(data["rules"][rule]["u2"])
    return lambda index, stage, x: (law1(x), law2(x))


def simulate_rule_cubic(
    data: dict,
    rule: str,
    x0: np.ndarray | None,
    t_end: float,
    kick: tuple[float, np.ndarray] | None = None,
    record_every: int = 0,
    profile: str | None = None,
) -> dict:
    """Reference simulation of one rule on the cubic model, step for step as the page performs it.

    The layout is that of `simulate_rule`. `x0` is one state, or an array
    with one start per row. Under the rule "plan" the preset `profile`
    selects the stored plan, and the run starts from that preset unless
    `x0` is given.
    """
    rod = _CubicRod(data)
    n, h = rod.n, rod.step
    if rule == "plan" and profile is None:
        raise ValueError("a plan needs the name of its preset profile")
    x0 = np.array(data["profiles"][profile] if x0 is None else x0, dtype=float)
    controls = _cubic_controls(data, rule, profile)
    steps = int(round(t_end / h))
    z = np.concatenate([x0, np.zeros(x0.shape[:-1] + (4,))], axis=-1)
    kicked = kick is None
    frames = []
    for index in range(steps):
        if not kicked and index * h >= kick[0] - 1e-12:
            z[..., :n] += kick[1]
            kicked = True
        z = rod.advance(controls, index, z)
        if record_every and (index + 1) % record_every == 0:
            frames.append(z.copy())
    u1, u2 = controls(steps, 2 * steps, z[..., :n])
    if z.ndim == 1:
        u1, u2 = float(u1), float(u2)
    return {"state": z[..., :n], "bills": z[..., n:], "controls": (u1, u2), "frames": np.array(frames)}


def closed_loop_check(data: dict, controls, starts: np.ndarray, t_end: float, settle: float, kick: tuple[float, np.ndarray] | None = None) -> dict:
    """Run the closed loop from every row of `starts` and report how far the state went and when it settled.

    Returns, per start: the largest norm of the state over the run; the
    same divided by the norm of the start, or of the bump when a kick is
    given; the first time, counted from the bump when there is one, at
    which the norm is below `settle` times that reference (infinite if that
    never happens); and the four bills at the end. A run whose state grows
    beyond a thousand times the reference is stopped and counts as
    unbounded.
    """
    rod = _CubicRod(data)
    n, h = rod.n, rod.step
    starts = np.atleast_2d(np.asarray(starts, dtype=float))
    reference = np.linalg.norm(starts, axis=1) if kick is None else np.linalg.norm(np.atleast_2d(kick[1]), axis=1)
    z = np.concatenate([starts, np.zeros((len(starts), 4))], axis=1)
    largest = np.linalg.norm(starts, axis=1)
    settled = np.full(len(starts), np.inf)
    kicked = kick is None
    since = 0.0
    with np.errstate(all="ignore"):
        for index in range(int(round(t_end / h))):
            if not kicked and index * h >= kick[0] - 1e-12:
                z[:, :n] += kick[1]
                kicked, since = True, index * h
                largest = np.maximum(largest, np.linalg.norm(z[:, :n], axis=1))
            z = rod.advance(controls, index, z)
            norms = np.linalg.norm(z[:, :n], axis=1)
            lost = ~np.isfinite(norms) | (norms > 1e3 * reference)
            if lost.any():
                z[lost] = 0.0
                norms[lost] = np.inf
            largest = np.maximum(largest, norms)
            now = kicked & (norms < settle * reference) & np.isinf(settled) & np.isfinite(largest)
            settled = np.where(now, (index + 1) * h - since, settled)
    return {"largest_norm": largest, "growth": largest / reference, "settle_time": settled, "bills": z[:, n:]}


def reoptimization_gains(data: dict, laws: CubicLaws, starts: np.ndarray, bill_time: float = 30.0, decades: float = 6.0, tol: float = 1e-5) -> dict[str, np.ndarray]:
    """How much of its bill a side could save by re-optimizing against the other's fixed law, per rule and start.

    The bill J of a side comes from the reference simulation of the closed
    loop. The best bill is the optimal cost of the side's control problem
    with the other law built into the dynamics, from the boundary value
    problem of the optimal trajectory. The returned number is
    (J - J_best) / J, the largest over the sides that reply under the rule;
    it is infinite when the closed loop is unbounded and not a number when
    the boundary value problem could not be solved.
    """
    starts = np.atleast_2d(starts)
    out = {}
    for rule, problems in laws.reply_problems().items():
        bills = closed_loop_check(data, _cubic_controls(data, rule), starts, bill_time, 0.0)["bills"]
        gains = np.zeros(len(starts))
        for problem, tail, positions in problems:
            horizon = trajectories.horizon_for(problem, tail, decades=decades)
            own = bills[:, list(positions)].sum(axis=1)
            for index, x0 in enumerate(starts):
                if not np.all(np.isfinite(bills[index])) or not np.any(bills[index]):
                    gains[index] = np.inf
                    continue
                try:
                    best = trajectories.solve_optimal(problem, x0, horizon, tail, tol=tol).value
                except trajectories.TrajectoryFailure:
                    gains[index] = np.nan
                    continue
                gains[index] = max(gains[index], (own[index] - best) / own[index])
        out[rule] = gains
    return out


def trusted_range(
    data: dict,
    laws: CubicLaws,
    s: float,
    radii: tuple[float, ...] = (0.25, 0.5, 0.625, 0.75, 0.875, 1.0),
    directions: int = 32,
    reoptimized: int = 4,
    seed: int = 2002,
    t_end: float = 12.0,
    settle: float = 1e-3,
    growth: float = 2.0,
    gain_limit: float = 0.01,
    margin: float = 1.2,
) -> dict:
    """The radius up to which the polynomial laws are trusted, with the numbers that determine it.

    The starts are `directions` draws from the Gaussian ensemble with
    covariance (I - Laplacian)^(-s), each scaled to the Euclidean norm of
    a radius. A radius behaves when, from every start and under each of
    the rules team, rivals and committed, the state falls below `settle`
    times its start within the time `t_end` and never exceeds `growth`
    times its start. The pause radius is the largest radius such that it
    and all smaller ones behave.

    A radius passes when every tested radius up to `margin` times it
    behaves and, from each of the first `reoptimized` starts, no side can
    save more than the fraction `gain_limit` of its bill by re-optimizing
    against the other's law (see `reoptimization_gains`). The trusted
    radius is the largest radius such that it and all smaller ones pass.
    The margin leaves room for a bump before the state reaches a radius
    at which the laws were not seen to behave.

    The relative residuals of the Hamilton-Jacobi equations at the starts
    are recorded but do not decide: they measure the error of the equation
    at a point, and the bill reacts to that error only at second order.
    Also recorded is the closed loop of the follower's own regulator of
    degree three with a silent leader, which the page does not use.
    """
    n = data["model"]["modes"]
    rng = np.random.default_rng(seed)
    draws = rng.normal(size=(directions, n)) * np.sqrt(np.diag(galerkin.ensemble_covariance(n, s)))
    units = draws / np.linalg.norm(draws, axis=1, keepdims=True)
    regulator = StoredLaw(law_entry(laws.regulator.law[0]))

    def alone(index: int, stage: int, x: np.ndarray):
        return np.zeros(x.shape[:-1]), regulator(x)

    def finite(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None

    rows = []
    for radius in radii:
        starts = radius * units
        residuals = laws.relative_residuals(starts)
        entry = {"radius": float(radius), "rules": {}}
        for rule in FEEDBACK_RULES:
            run = closed_loop_check(data, _cubic_controls(data, rule), starts, t_end, settle)
            largest, slowest = run["growth"].max(), run["settle_time"].max()
            entry["rules"][rule] = {
                "largest_growth": finite(largest),
                "slowest_settle_time": finite(slowest),
                "largest_residual": float(residuals[rule].max()),
                "largest_reoptimization_gain": None,
                "behaves": bool(np.isfinite(slowest) and largest <= growth),
            }
        entry["behaves"] = all(rule["behaves"] for rule in entry["rules"].values())
        entry["passes"] = False
        run = closed_loop_check(data, alone, starts, t_end, settle)
        entry["regulator_of_degree_three"] = {
            "largest_growth": finite(run["growth"].max()),
            "slowest_settle_time": finite(run["settle_time"].max()),
            "largest_residual": float(residuals["regulator"].max()),
        }
        rows.append(entry)
    # The re-optimization is the costly part; it stops at the first radius that fails.
    for entry in rows:
        if not all(other["behaves"] for other in rows if other["radius"] <= margin * entry["radius"] + 1e-12):
            break
        gains = reoptimization_gains(data, laws, entry["radius"] * units[:reoptimized])
        for rule in FEEDBACK_RULES:
            entry["rules"][rule]["largest_reoptimization_gain"] = float(np.max(gains[rule])) if np.all(np.isfinite(gains[rule])) else None
        entry["passes"] = all(rule["largest_reoptimization_gain"] is not None and rule["largest_reoptimization_gain"] < gain_limit for rule in entry["rules"].values())
        if not entry["passes"]:
            break

    def leading(flag: str) -> float | None:
        reached = None
        for entry in rows:
            if not entry[flag]:
                break
            reached = entry["radius"]
        return reached

    radius = leading("passes")
    if radius is None:
        raise RuntimeError("the polynomial laws fail the test at the smallest radius")
    pause = leading("behaves")
    return {
        "radius": radius,
        "pause_radius": pause,
        "pause_multiple": pause / radius,
        "rules": list(FEEDBACK_RULES),
        "norm": "Euclidean norm of the mode coefficients, which is the L2 norm of the temperature profile",
        "test": {
            "radii": [float(r) for r in radii],
            "directions": directions,
            "reoptimized_directions": reoptimized,
            "seed": seed,
            "ensemble_exponent": s,
            "time": t_end,
            "settle_factor": settle,
            "growth_limit": growth,
            "reoptimization_gain_limit": gain_limit,
            "margin": margin,
        },
        "results": rows,
    }


def plan_bump_test(data: dict, s: float, radius: float, directions: int = 8, seed: int = 2002, t_after: float = 12.0, settle: float = 1e-3) -> dict:
    """How far the state goes under each stored plan after a bump of the trusted size.

    From every preset the run is bumped once, by each of `directions` draws
    of the ensemble scaled to `radius`, early in the plan, shortly before
    its end and after its end. Reported are the largest norm the state
    reaches and the longest time after the bump until the norm is below
    `settle` times the size of the bump.
    """
    plan = data["rules"]["plan"]
    n = data["model"]["modes"]
    rng = np.random.default_rng(seed)
    draws = rng.normal(size=(directions, n)) * np.sqrt(np.diag(galerkin.ensemble_covariance(n, s)))
    bumps = radius * draws / np.linalg.norm(draws, axis=1, keepdims=True)
    times = [0.5, plan["horizon"] - 0.5, plan["horizon"] + 0.5]
    largest, slowest = 0.0, 0.0
    for name in plan["schedules"]:
        starts = np.tile(np.array(data["profiles"][name]), (directions, 1))
        for time in times:
            run = closed_loop_check(data, _PlanControls(data, name), starts, time + t_after, settle, kick=(time, bumps))
            largest, slowest = max(largest, float(run["largest_norm"].max())), max(slowest, float(run["settle_time"].max()))
    return {
        "bump_norm": float(radius),
        "bump_times": times,
        "directions": directions,
        "seed": seed,
        "time_after_bump": t_after,
        "settle_factor": settle,
        "largest_norm": largest if np.isfinite(largest) else None,
        "slowest_settle_time": slowest if np.isfinite(slowest) else None,
    }


def build_plan_cubic(
    game: games.Game,
    kappa: float,
    profiles: dict[str, np.ndarray],
    step: float,
    horizon: float,
    every: int,
    tol: float,
    decimals: int,
) -> tuple[dict, dict]:
    """The stored plans of the preset profiles for the cubic model, and the checks of each.

    Each plan is sampled every `every` steps and rounded to `decimals`
    decimals; the page and the reference simulation interpolate these
    numbers linearly. The checks compare the stored schedule with the
    solution of the boundary value problem at every half step.
    """
    n = game.n
    steps = int(round(horizon / step))
    if abs(steps * step - horizon) > 1e-9 * horizon or steps % every:
        raise ValueError("the horizon must be a multiple of the grid interval")
    grid = every * step * np.arange(steps // every + 1)
    fine = 0.5 * step * np.arange(2 * steps + 1)
    weights = (np.arange(2 * steps + 1) % (2 * every)) / (2 * every)
    left = np.minimum(np.arange(2 * steps + 1) // (2 * every), len(grid) - 2)
    weights[-1] = 1.0
    gain = (game.B2.T @ care(game.A, game.B2, game.Q2, game.r2) / game.r2)[0]

    def interpolate(values: np.ndarray) -> np.ndarray:
        w = weights if values.ndim == 1 else weights[:, None]
        return (1 - w) * values[left] + w * values[left + 1]

    schedules, checks = {}, {}
    for name, x0 in profiles.items():
        plan = cubicplan.solve_plan(game, kappa, x0, horizon, tol=tol)
        # Adding zero turns a rounded negative zero into zero.
        u1, u2 = (np.round(u[:, 0], decimals) + 0.0 for u in plan.controls(grid))
        path = np.round(plan.states(grid), decimals) + 0.0
        _, hessians = cubicplan.follower_hessians(plan, step, every)
        _, halved = cubicplan.follower_hessians(plan, step / 2, 2 * every)
        change = np.round((hessians @ game.B2)[:, :, 0] / game.r2 - gain, decimals) + 0.0
        used = np.flatnonzero(np.abs(change).max(axis=1) > 0)
        change = change[: (used[-1] + 1 if used.size else 1)]
        schedules[name] = {"u1": u1.tolist(), "u2": u2.tolist(), "path": path.tolist(), "gain_change": change.tolist()}

        exact1, exact2 = plan.controls(fine)
        exact_path = plan.states(fine)
        reply = cubicplan.reply_to_schedule(game, kappa, lambda t: plan.controls(t)[0], x0, horizon, tol=10 * tol)
        cost1, cost2 = cubicplan.path_costs(game, exact_path, exact1, exact2, 0.5 * step)
        checks[name] = {
            "mesh_nodes": int(plan.mesh.size),
            "collocation_residual": plan.residual,
            "defect_between_nodes": plan.defect(fine[1:-1]),
            "boundary_defect": plan.boundary_defect(),
            "state_at_horizon": float(np.linalg.norm(exact_path[-1]) / np.linalg.norm(x0)),
            "follower_resolve_difference": float(np.abs(reply.controls(grid) - plan.controls(grid)[1]).max() / np.abs(exact2).max()),
            "hessian_change_on_halving_the_step": float(np.abs(hessians - halved).max() / np.abs(hessians).max()),
            "interpolation_error_u1": float(np.abs(interpolate(u1) - exact1[:, 0]).max() / np.abs(exact1).max()),
            "interpolation_error_u2": float(np.abs(interpolate(u2) - exact2[:, 0]).max() / np.abs(exact2).max()),
            "interpolation_error_path": float(np.abs(interpolate(path) - exact_path).max() / np.abs(exact_path).max()),
            "costs_by_quadrature": [cost1, cost2],
        }
    entry = {
        "available": True,
        "horizon": float(horizon),
        "steps": steps,
        "grid_every": every,
        "decimals": decimals,
        "gain": gain.tolist(),
        "schedules": schedules,
    }
    return entry, checks


def build_play_cubic(
    n: int = 16,
    leader_modes: int = 4,
    s: float = 1.0,
    step: float = 0.005,
    weights: str = "S",
    kappa: float = 1.0,
    random_starts: int = 24,
    linear: dict | None = None,
    degree: int = 4,
    horizon: float = 16.0,
    plan_every: int = 4,
    plan_tol: float = 1e-8,
    plan_decimals: int = 9,
    radii: tuple[float, ...] = (0.25, 0.5, 0.625, 0.75, 0.875, 1.0),
    directions: int = 32,
    reoptimized: int = 4,
    bump_directions: int = 8,
    seed: int = 2002,
    bill_time: float = 30.0,
) -> dict:
    """Everything the page needs for the cubic model, as plain lists and numbers.

    `linear` is the data of `build_play_linear` for the same settings; the
    leader's committed gain is taken from it. Without it the search for
    that gain is run here. The layout is described at the top of the
    module. With `bump_directions = 0` the bump test of the plans is left
    out.
    """
    if linear is None:
        game = games.model_game(n, weights=weights)
        committed_gain = committed_search(game, galerkin.ensemble_covariance(n, s), leader_modes, random_starts)[1].K
    else:
        expected = {"modes": n, "weights": weights}
        if any(linear["model"][key] != value for key, value in expected.items()) or linear["step"] != step:
            raise ValueError("the linear data were built with other settings")
        if linear["ensemble_exponent"] != s or linear["leader_modes"] != leader_modes:
            raise ValueError("the linear data were built with other settings")
        committed_gain = np.array([linear["rules"]["committed"]["k1"]])
    laws = cubic_laws(n, weights, kappa, committed_gain, degree)
    game, model = laws.game, laws.model
    stepper = ExponentialStepper.build(model.eigenvalues, step)
    flat = ExponentialStepper.build(np.zeros(1), step)
    profiles = {name: galerkin.profile_coefficients(n, name) for name in PROFILES}

    data = {
        "model": {
            "modes": n,
            "nu": model.nu,
            "gamma": model.gamma,
            "kappa": float(kappa),
            "cubic_points": CUBIC_POINTS,
            "leader_interval": [0.08, 0.38],
            "follower_interval": [0.68, 0.91],
            "follower_region": [0.5, 1.0],
            "tau": 0.002,
            "eigenvalues": model.eigenvalues.tolist(),
            "b1": game.B1[:, 0].tolist(),
            "b2": game.B2[:, 0].tolist(),
            "q2": game.Q2.tolist(),
            "r1": game.r1,
            "r2": game.r2,
            "s1": game.s1,
            "s2": game.s2,
            "weights": weights,
        },
        "ensemble_exponent": s,
        "leader_modes": leader_modes,
        "degree": degree,
        "step": step,
        "stepper": {name: getattr(stepper, name).tolist() for name in ("e_full", "e_half", "q", "f1", "f2", "f3")},
        "cost_stepper": {name: float(getattr(flat, name)[0]) for name in ("q", "f1", "f2", "f3")},
        "rules": {rule: {"u1": law_entry(u1), "u2": law_entry(u2)} for rule, (u1, u2) in laws.pairs().items()},
        "profiles": {name: values.tolist() for name, values in profiles.items()},
    }
    if 2 * CUBIC_POINTS <= 4 * (n - 1):
        raise ValueError("too few quadrature points for the cubic term")

    try:
        data["rules"]["plan"], data["plan_checks"] = build_plan_cubic(game, kappa, profiles, step, horizon, plan_every, plan_tol, plan_decimals)
    except cubicplan.PlanFailure as failure:
        data["rules"]["plan"] = {"available": False, "reason": str(failure)}
        data["plan_checks"] = {}
    planned = data["rules"]["plan"]["available"]

    data["trusted"] = trusted = trusted_range(data, laws, s, radii=radii, directions=directions, reoptimized=reoptimized, seed=seed)
    norms = {name: float(np.linalg.norm(values)) for name, values in profiles.items()}
    trusted["profile_norms"] = norms
    if max(norms.values()) > trusted["radius"]:
        raise RuntimeError("a preset profile lies outside the trusted range")
    trusted["plan"] = plan_bump_test(data, s, trusted["radius"], directions=bump_directions, seed=seed) if planned and bump_directions else None

    # Bills of the preset profiles from the reference simulation, run until the remainder is negligible.
    bills: dict[str, dict[str, list[float] | None]] = {rule: {} for rule in RULES}
    parts: dict[str, dict[str, list[float] | None]] = {rule: {} for rule in RULES}
    starts = np.array([profiles[name] for name in PROFILES])
    remainder = 0.0
    for rule in RULES:
        if rule == "none" or (rule == "plan" and not planned):
            for name in PROFILES:
                bills[rule][name] = parts[rule][name] = None
            continue
        if rule == "plan":
            runs = [simulate_rule_cubic(data, rule, None, bill_time, profile=name) for name in PROFILES]
            states, totals = np.array([run["state"] for run in runs]), np.array([run["bills"] for run in runs])
        else:
            run = simulate_rule_cubic(data, rule, starts, bill_time)
            states, totals = run["state"], run["bills"]
        remainder = max(remainder, float((np.linalg.norm(states, axis=1) / np.linalg.norm(starts, axis=1)).max()))
        for name, row in zip(PROFILES, totals):
            parts[rule][name] = row.tolist()
            bills[rule][name] = [float(row[0] + row[1]), float(row[2] + row[3])]
    if remainder > 1e-8:
        raise RuntimeError("the runs for the bills have not settled")
    data["bills"] = bills
    data["bill_parts"] = parts
    data["bill_time"] = bill_time
    data["state_left_at_bill_time"] = remainder
    # The stored plan is sampled and interpolated; its bills are compared with the costs of the plan itself.
    for name, checks in data["plan_checks"].items():
        checks["bills_against_costs"] = [abs(bill - cost) / cost for bill, cost in zip(bills["plan"][name], checks["costs_by_quadrature"])]

    default = next((name for name in PROFILES if bills["committed"][name][0] <= bills["rivals"][name][0]), None)
    data["default_profile"] = default if default is not None else PROFILES[0]
    data["default_profile_favors_commitment"] = default is not None
    return data


def build_parity_cubic(data: dict) -> dict:
    """Reference runs on the cubic model for the test of the page's integrator.

    Every rule from two profiles with a bump, and one run under a plan that
    is bumped shortly before the plan ends and continues past its end.
    """
    n = data["model"]["modes"]
    bump = bump_coefficients(n, 0.3, 0.05, 0.5)
    plan = data["rules"]["plan"]
    runs = [(rule, profile, 2.0, 0.5) for rule in RULES for profile in ("one-hump", "ripple") if rule != "plan" or plan["available"]]
    if plan["available"]:
        runs.append(("plan", "two-humps", plan["horizon"] + 1.0, plan["horizon"] - 0.5))
    cases = []
    for rule, profile, t_end, kick_time in runs:
        run = simulate_rule_cubic(data, rule, np.array(data["profiles"][profile]), t_end, kick=(kick_time, bump), record_every=100, profile=profile)
        cases.append(
            {
                "rule": rule,
                "profile": profile,
                "t_end": t_end,
                "kick_time": kick_time,
                "record_every": 100,
                "frames": run["frames"].tolist(),
                "final_controls": list(run["controls"]),
            }
        )
    return {"bump": {"center": 0.3, "width": 0.05, "amplitude": 0.5, "coefficients": bump.tolist()}, "cases": cases}
