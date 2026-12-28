"""Committed feedback with cubic terms in the leader's law: costs by Taylor expansion.

The leader announces a polynomial law u1 = -K x + c(x) with c homogeneous
of degree three. The follower's reply is the Taylor polynomial of its
optimal feedback for the system with the leader's law built in. Under the
two laws the leader's cost from x0 is a function V1 with

    grad V1 . F + q1 + r1 |u1|^2 + s1 |u2|^2 = 0,

where F is the closed-loop vector field. Its forms solve, degree by degree,
a linear equation with the Lie derivative along the stable closed-loop
matrix. The average of a form over a centered Gaussian ensemble is a sum of
its coefficients times moments.

At degree four V1 depends affinely on the coefficients of c, with a slope
that involves only the quadratic forms of the linear-quadratic game. The
cubic term of the drift does not enter that slope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import splu

from .games import Game
from .poly import Poly, coefficients_on, dot, forms_of_degree, lie_matrix
from .valuefn import ControlProblem, taylor_value, with_feedback


@dataclass(frozen=True)
class LeaderExpansion:
    """Taylor polynomials of the leader's cost and of the follower's value under a committed polynomial law."""

    V1: Poly
    V2: Poly
    law1: list[Poly]
    law2: list[Poly]
    closed_loop: np.ndarray
    degree: int


def linear_law(gain: np.ndarray) -> list[Poly]:
    """The law u = -K x as polynomials, one per row of K."""
    return [Poly.linear(-np.asarray(row, dtype=float)) for row in np.atleast_2d(gain)]


def cubic_monomials(n: int, modes: int, variances: np.ndarray | None = None) -> list[Poly]:
    """All monomials of degree three in the first `modes` variables, as polynomials in n variables.

    With `variances` each variable is divided by its standard deviation, so
    that the monomials have comparable size on the ensemble.
    """
    out = []
    for exponent in forms_of_degree(modes, 3):
        full = [0] * n
        full[:modes] = [int(e) for e in exponent]
        scale = 1.0
        if variances is not None:
            scale = float(np.prod([variances[i] ** (-0.5 * e) for i, e in enumerate(full) if e]))
        out.append(Poly(n, {tuple(full): scale}))
    return out


def leader_expansion(drift: list[Poly], game: Game, law1: list[Poly], degree: int = 4) -> LeaderExpansion:
    """Expand the follower's reply and the leader's cost under the leader's polynomial law.

    `drift` is the uncontrolled vector field as polynomials. The linear part
    of `law1` must be an admissible gain: the follower's Riccati equation
    for the system with that gain needs its stabilizing solution.
    """
    n = game.n
    base = ControlProblem(f=list(drift), B=np.asarray(game.B2, dtype=float), q=Poly.quadratic(game.Q2), r=game.r2)
    follower = with_feedback(base, game.B1, law1, weight_on_other=game.s2)
    reply = taylor_value(follower, degree)
    field = []
    for i in range(n):
        component = follower.f[i]
        for column, u in enumerate(reply.law):
            if game.B2[i, column] != 0.0:
                component = component + u * float(game.B2[i, column])
        field.append(component.truncate(degree - 1))
    running = Poly.quadratic(game.Q1) + dot(law1, law1) * game.r1
    if game.s1 != 0.0:
        running = running + dot(reply.law, reply.law) * game.s1
    closed = np.zeros((n, n))
    for i, component in enumerate(field):
        for key, coefficient in component.part(1).terms.items():
            closed[i, key.index(1)] = coefficient
    value = Poly(n)
    for k in range(2, degree + 1):
        rhs = running.part(k)
        for j in range(2, k):
            gradient = value.part(j).gradient()
            if any(g.terms for g in gradient):
                rhs = rhs + dot(gradient, [component.part(k - j + 1) for component in field])
        rhs = rhs.cleaned()
        if not rhs.terms:
            continue
        exponents = forms_of_degree(n, k)
        operator = lie_matrix(closed, exponents).tocsc()
        value = value + Poly.from_arrays(exponents, splu(operator).solve(-coefficients_on(rhs, exponents)))
    return LeaderExpansion(V1=value, V2=reply.V, law1=list(law1), law2=reply.law, closed_loop=closed, degree=degree)


def _moment(order: int, variance: float, cut: float = np.inf) -> float:
    """E[x^order] for a centered normal variable, restricted to |x| <= cut standard deviations.

    For the restricted variable in units of its standard deviation,
    m_k = (k - 1) m_(k-2) - cut^(k-1) * 2 phi(cut) / (2 Phi(cut) - 1).
    """
    if order % 2:
        return 0.0
    if not np.isfinite(cut):
        out = 1.0
        for factor in range(order - 1, 0, -2):
            out *= factor * variance
        return out
    from scipy.stats import norm

    edge = 2.0 * norm.pdf(cut) / (2.0 * norm.cdf(cut) - 1.0)
    moment = 1.0
    for k in range(2, order + 1, 2):
        moment = (k - 1) * moment - cut ** (k - 1) * edge
    return moment * variance ** (order // 2)


def restricted_variances(variances: np.ndarray, cuts: np.ndarray | None) -> np.ndarray:
    """Second moments of the coordinates after the restriction."""
    if cuts is None:
        return np.asarray(variances, dtype=float)
    return np.array([_moment(2, float(v), float(c)) for v, c in zip(variances, cuts)])


def gaussian_mean(poly: Poly, variances: np.ndarray, cuts: np.ndarray | None = None) -> float:
    """Mean of a polynomial over independent centered normal coordinates with the given variances.

    `cuts[i]` restricts coordinate i to that many standard deviations.
    """
    total = 0.0
    for exponent, coefficient in poly.terms.items():
        term = coefficient
        for index, order in enumerate(exponent):
            if order:
                term *= _moment(order, float(variances[index]), np.inf if cuts is None else float(cuts[index]))
                if term == 0.0:
                    break
        total += term
    return float(total)


def cubic_sensitivity(drift: list[Poly], game: Game, gain: np.ndarray, variances: np.ndarray, monomials: list[Poly]) -> np.ndarray:
    """Derivative of the leader's averaged cost with respect to the coefficients of cubic terms in its law.

    Fourth-order part: the average of V1 of degree four is affine in the
    coefficients, so one expansion per monomial gives the exact slope. The
    leader has one actuator.
    """
    base = gaussian_mean(leader_expansion(drift, game, linear_law(gain), 4).V1.part(4), variances)
    slopes = []
    for monomial in monomials:
        law = [linear_law(gain)[0] + monomial]
        slopes.append(gaussian_mean(leader_expansion(drift, game, law, 4).V1.part(4), variances) - base)
    return np.array(slopes)


def averaged_parts(poly: Poly, variances: np.ndarray, degree: int, cuts: np.ndarray | None = None) -> dict[int, float]:
    """Averages of the even forms of a polynomial for unit ensemble scale; the form of degree k scales with eps^k."""
    return {k: gaussian_mean(poly.part(k), variances, cuts) for k in range(2, degree + 1, 2)}


@dataclass(frozen=True)
class CubicModel:
    """Leader's averaged cost to sixth order as a function of the cubic coefficients c, for ensemble scale eps:

        J(c, eps) = eps^2 j2 + eps^4 (j4 + g . c) + eps^6 (j6 + h . c + c' H c).
    """

    j2: float
    j4: float
    j6: float
    g: np.ndarray
    h: np.ndarray
    H: np.ndarray

    def cost(self, c: np.ndarray, eps: float) -> float:
        return float(eps**2 * self.j2 + eps**4 * (self.j4 + self.g @ c) + eps**6 * (self.j6 + self.h @ c + c @ self.H @ c))

    def best(self, eps: float) -> np.ndarray:
        """Minimizer over c; requires H positive definite."""
        return -0.5 * np.linalg.solve(self.H, self.g / eps**2 + self.h)


def cubic_model(drift: list[Poly], game: Game, gain: np.ndarray, variances: np.ndarray, monomials: list[Poly], cuts: np.ndarray | None = None) -> CubicModel:
    """Build the sixth-order model of the leader's averaged cost from expansions at unit coefficients.

    The fourth-order average is affine and the sixth-order average is
    quadratic in the coefficients, so the expansions at 0, at plus and
    minus each unit vector and at each sum of two unit vectors determine
    the model exactly. The leader has one actuator.
    """
    linear = linear_law(gain)[0]

    def averages(coefficients: dict[int, float]) -> dict[int, float]:
        law = linear
        for index, value in coefficients.items():
            law = law + monomials[index] * value
        return averaged_parts(leader_expansion(drift, game, [law], 6).V1, variances, 6, cuts)

    count = len(monomials)
    base = averages({})
    plus = [averages({a: 1.0}) for a in range(count)]
    minus = [averages({a: -1.0}) for a in range(count)]
    g = np.array([plus[a][4] - base[4] for a in range(count)])
    h = np.array([0.5 * (plus[a][6] - minus[a][6]) for a in range(count)])
    hessian = np.zeros((count, count))
    for a in range(count):
        hessian[a, a] = 0.5 * (plus[a][6] + minus[a][6]) - base[6]
    for a in range(count):
        for b in range(a + 1, count):
            both = averages({a: 1.0, b: 1.0})
            hessian[a, b] = hessian[b, a] = 0.5 * (both[6] - plus[a][6] - plus[b][6] + base[6])
    return CubicModel(j2=base[2], j4=base[4], j6=base[6], g=g, h=h, H=hessian)


def relative_size(gain: np.ndarray, coefficients: np.ndarray, monomials: list[Poly], variances: np.ndarray, eps: float, cuts: np.ndarray | None = None) -> float:
    """Root mean square of the cubic term over that of the linear term, on the ensemble of scale eps."""
    cubic = Poly(len(variances))
    for value, monomial in zip(coefficients, monomials):
        cubic = cubic + monomial * float(value)
    scaled = np.asarray(variances) * eps**2
    linear = linear_law(gain)[0]
    return float(np.sqrt(gaussian_mean(cubic * cubic, scaled, cuts) / gaussian_mean(linear * linear, scaled, cuts)))


def simulation_check(
    model,
    game: Game,
    expansion: LeaderExpansion,
    states: np.ndarray,
    replies: int = 8,
    decades: float = 8.0,
    tol: float = 1e-9,
) -> dict:
    """Costs of the two polynomial laws by simulation, against the polynomials of the expansion.

    The leader's cost is integrated along the closed loop from each state.
    For the first `replies` states the follower's problem against the
    leader's law is also solved as an optimal control problem, which gives
    what the follower could gain over its polynomial law.
    """
    from . import trajectories, valuefn

    tail1 = valuefn.quadratic_matrix(expansion.V1.part(2))
    tail2 = valuefn.quadratic_matrix(expansion.V2.part(2))
    leader = valuefn.with_feedback(valuefn.model_problem(model, game.B1, game.Q1, game.r1), game.B2, expansion.law2, weight_on_other=game.s1)
    follower = valuefn.with_feedback(valuefn.model_problem(model, game.B2, game.Q2, game.r2), game.B1, expansion.law1, weight_on_other=game.s2)
    horizon = decades * np.log(10.0) / float(-np.linalg.eigvals(expansion.closed_loop).real.max())
    simulated = np.array([trajectories.closed_loop_cost(leader, lambda x: np.array([u(x) for u in expansion.law1]), x0, horizon, tail1) for x0 in states])
    predicted = np.asarray(expansion.V1(states), dtype=float)
    gains = []
    for x0 in states[:replies]:
        own = trajectories.closed_loop_cost(follower, lambda x: np.array([u(x) for u in expansion.law2]), x0, horizon, tail2)
        try:
            best = trajectories.solve_optimal(follower, x0, horizon, tail2, tol=tol)
            gains.append((own - best.value) / own)
        except trajectories.TrajectoryFailure:
            gains.append(float("nan"))
    return {
        "simulated": simulated,
        "predicted": predicted,
        "follower_relative_gain_from_deviating": gains,
        "follower_predicted": np.asarray(expansion.V2(states), dtype=float),
    }


def enrichment_report(
    n: int,
    weights: str,
    s: float,
    modes: int,
    kappa: float,
    scales: tuple[float, ...] = (0.1, 0.2, 0.4),
    cubic_modes: int = 2,
    cut: float = 2.0,
    samples: int = 128,
    seed: int = 2003,
) -> dict:
    """What cubic terms in the leader's committed law change, to sixth order, with a check by simulation.

    The ensemble is the centered normal one with covariance eps^2 Sigma0,
    with the first `cubic_modes` coordinates restricted to `cut` standard
    deviations: a polynomial law with cubic terms is valid on a bounded
    region only. The linear part of the law is the committed gain
    reached from the Nash gain for this ensemble, in the class of the
    first `modes` coordinates. The cubic part uses all monomials of degree
    three in the first `cubic_modes` coordinates. For each scale eps the
    coefficients minimize the sixth-order model of the leader's averaged
    cost; the model is then compared with the closed-loop simulation from
    sampled initial states of the same ensemble.
    """
    from . import galerkin, games, nashstudy
    from .committed import CommittedProblem

    game = games.model_game(n, weights=weights)
    variances = np.diag(galerkin.ensemble_covariance(n, s)).copy()
    cuts = np.full(n, np.inf)
    cuts[:cubic_modes] = cut
    covariance = np.diag(restricted_variances(variances, cuts))
    problem = CommittedProblem(game, covariance, modes=modes)
    nash = games.nash_by_replies(game)[0]
    best = problem.minimize(problem.restrict(nash.K1))
    drift = nashstudy.cubic_drift(game, kappa)
    monomials = cubic_monomials(n, cubic_modes, variances)
    model6 = cubic_model(drift, game, best.K, variances, monomials, cuts)
    eigenvalues = np.linalg.eigvalsh(model6.H)
    base = leader_expansion(drift, game, linear_law(best.K), 6)
    follower_base = averaged_parts(base.V2, variances, 6, cuts)
    galerkin_model = galerkin.make_model(n, kappa=kappa)
    rng = np.random.default_rng(seed)
    draws = np.empty((0, n))
    while len(draws) < samples:
        batch = rng.normal(size=(4 * samples, n))
        draws = np.vstack([draws, batch[np.all(np.abs(batch[:, :cubic_modes]) <= cut, axis=1)]])
    draws = draws[:samples] * np.sqrt(variances)[None, :]
    out = {
        "n": n,
        "weights": weights,
        "ensemble_exponent": s,
        "leader_modes": modes,
        "cubic_modes": cubic_modes,
        "cut_in_standard_deviations": cut,
        "kappa": kappa,
        "nash": {"leader_cost": float(np.trace(nash.P1 @ covariance)), "follower_cost": float(np.trace(nash.P2 @ covariance))},
        "linear_law": {"leader_cost": best.leader_cost, "follower_cost": best.follower_cost},
        "model": {"j2": model6.j2, "j4": model6.j4, "j6": model6.j6, "g": model6.g.tolist(), "h": model6.h.tolist(), "H": model6.H.tolist(), "eigenvalues_of_H": eigenvalues.tolist()},
        "follower_base": {str(k): v for k, v in follower_base.items()},
        "scales": [],
    }
    if eigenvalues.min() <= 0.0:
        out["note"] = "the sixth-order model is not bounded below in the cubic coefficients"
        return out
    for eps in scales:
        c = model6.best(eps)
        law = linear_law(best.K)[0]
        for value, monomial in zip(c, monomials):
            law = law + monomial * float(value)
        enriched = leader_expansion(drift, game, [law], 6)
        follower = averaged_parts(enriched.V2, variances, 6, cuts)
        cost_linear = model6.cost(np.zeros(len(c)), eps)
        cost_cubic = model6.cost(c, eps)
        follower_linear = sum(eps**k * v for k, v in follower_base.items())
        follower_cubic = sum(eps**k * v for k, v in follower.items())
        states = eps * draws
        check_linear = simulation_check(galerkin_model, game, base, states)
        check_cubic = simulation_check(galerkin_model, game, enriched, states)
        finite = np.isfinite(check_cubic["simulated"]) & np.isfinite(check_linear["simulated"])
        entry = {
            "eps": eps,
            "coefficients": c.tolist(),
            "size_of_cubic_over_linear": relative_size(best.K, c, monomials, variances, eps, cuts),
            "model_leader_cost_linear": cost_linear,
            "model_leader_cost_cubic": cost_cubic,
            "model_leader_change_percent": 100.0 * (cost_cubic - cost_linear) / cost_linear,
            "model_follower_cost_linear": follower_linear,
            "model_follower_cost_cubic": follower_cubic,
            "model_follower_change_percent": 100.0 * (follower_cubic - follower_linear) / follower_linear,
            "samples": samples,
            "samples_from_which_the_cubic_law_does_not_stabilize": int(np.sum(~np.isfinite(check_cubic["simulated"]))),
            "follower_gain_from_deviating_linear": [float(v) for v in check_linear["follower_relative_gain_from_deviating"]],
            "follower_gain_from_deviating_cubic": [float(v) for v in check_cubic["follower_relative_gain_from_deviating"]],
        }
        if finite.any():
            linear_cost = check_linear["simulated"][finite]
            difference = check_cubic["simulated"][finite] - linear_cost
            entry.update(
                {
                    "simulated_leader_cost_linear": float(linear_cost.mean()),
                    "simulated_leader_cost_cubic": float(check_cubic["simulated"][finite].mean()),
                    "simulated_leader_change_percent": 100.0 * float(difference.mean() / linear_cost.mean()),
                    "standard_error_of_change_percent": 100.0 * float(difference.std(ddof=1) / np.sqrt(finite.sum()) / linear_cost.mean()),
                    "polynomial_on_samples_change_percent": 100.0 * float((check_cubic["predicted"][finite] - check_linear["predicted"][finite]).mean() / check_linear["predicted"][finite].mean()),
                    "largest_polynomial_error_linear": float(np.max(np.abs(check_linear["predicted"][finite] - linear_cost) / linear_cost)),
                    "largest_polynomial_error_cubic": float(np.max(np.abs(check_cubic["predicted"][finite] - check_cubic["simulated"][finite]) / check_cubic["simulated"][finite])),
                }
            )
        out["scales"].append(entry)
    return out
