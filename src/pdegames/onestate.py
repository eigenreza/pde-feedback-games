"""The game with one state, where the feedback Nash equilibrium is known exactly.

One state x follows x' = a x - kappa x^3 + b1 u1 + b2 u2 and player i pays
the integral of q_i x^2 + r_i u_i^2 + s_i u_j^2. With one state the coupled
equations for the two value functions contain V_1'(x) and V_2'(x) but no
other derivative, so they are two algebraic equations at every x. Writing
V_i'(x) = 2 x h_i and dividing by x^2 gives

    2 alpha h_1 - S_1 h_1^2 - 2 S_2 h_1 h_2 + q_1 + (s_1 / r_2) S_2 h_2^2 = 0,
    2 alpha h_2 - S_2 h_2^2 - 2 S_1 h_1 h_2 + q_2 + (s_2 / r_1) S_1 h_1^2 = 0,

with S_i = b_i^2 / r_i and alpha = a - kappa x^2. These are the coupled
Riccati equations of the linear game with the drift alpha. Hence

    V_i'(x) = 2 x p_i(a - kappa x^2),

where alpha -> (p_1, p_2)(alpha) is the branch of solutions of the coupled
Riccati equations that passes through the chosen equilibrium at alpha = a.

Three things follow and are computed here: the Taylor coefficients of the
value functions to any degree, the exact gain of a player who leaves a
truncated law (the best reply against a fixed law is a regulator problem
with one state, which has a closed form), and the exact radius of
convergence of the expansion, which is set by the nearest point in the
complex plane of the drift at which the branch stops being analytic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import quad

from . import games


@dataclass(frozen=True)
class OneState:
    """Data of the game with one state, and one stabilizing solution (p1, p2) of its Riccati equations."""

    a: float
    kappa: float
    b1: float
    b2: float
    q1: float
    q2: float
    r1: float
    r2: float
    s1: float
    s2: float
    p1: float
    p2: float

    @property
    def S1(self) -> float:
        return self.b1**2 / self.r1

    @property
    def S2(self) -> float:
        return self.b2**2 / self.r2

    @property
    def closed_loop(self) -> float:
        return self.a - self.S1 * self.p1 - self.S2 * self.p2

    @property
    def m12(self) -> float:
        return self.S2 * (self.p1 - self.s1 / self.r2 * self.p2)

    @property
    def m21(self) -> float:
        return self.S1 * (self.p2 - self.s2 / self.r1 * self.p1)

    @property
    def determinant(self) -> float:
        """Determinant of the block operator of degree k, divided by k^2."""
        return self.closed_loop**2 - self.m12 * self.m21

    def swapped(self) -> "OneState":
        """The same game with the two players renamed."""
        return OneState(self.a, self.kappa, self.b2, self.b1, self.q2, self.q1, self.r2, self.r1, self.s2, self.s1, self.p2, self.p1)


def from_model(weights: str = "S", kappa: float = 1.0) -> OneState:
    """The model problem reduced to its first cosine coefficient, at the equilibrium that alternating replies reach."""
    game = games.model_game(1, weights=weights)
    pair = games.nash_by_replies(game)[0]
    return OneState(
        a=float(game.A[0, 0]),
        kappa=float(kappa),
        b1=float(game.B1[0, 0]),
        b2=float(game.B2[0, 0]),
        q1=float(game.Q1[0, 0]),
        q2=float(game.Q2[0, 0]),
        r1=float(game.r1),
        r2=float(game.r2),
        s1=float(game.s1),
        s2=float(game.s2),
        p1=float(pair.P1[0, 0]),
        p2=float(pair.P2[0, 0]),
    )


def riccati_residuals(g: OneState, alpha, p1, p2):
    """Left-hand sides of the two coupled Riccati equations with the drift alpha."""
    e1 = 2 * alpha * p1 - g.S1 * p1**2 - 2 * g.S2 * p1 * p2 + g.q1 + g.s1 / g.r2 * g.S2 * p2**2
    e2 = 2 * alpha * p2 - g.S2 * p2**2 - 2 * g.S1 * p1 * p2 + g.q2 + g.s2 / g.r1 * g.S1 * p1**2
    return e1, e2


def _jacobian(g: OneState, alpha, p1, p2) -> np.ndarray:
    """Derivative of the two residuals with respect to (p1, p2): twice the block operator of the drift alpha."""
    closed = alpha - g.S1 * p1 - g.S2 * p2
    m12 = g.S2 * (p1 - g.s1 / g.r2 * p2)
    m21 = g.S1 * (p2 - g.s2 / g.r1 * p1)
    return 2 * np.array([[closed, -m12], [-m21, closed]])


def branch_determinant(g: OneState, alpha, p1, p2):
    """a_c^2 - m12 m21 at a solution with the drift alpha; the branch is analytic where this is not zero."""
    jac = _jacobian(g, alpha, p1, p2) / 2
    return jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]


def _newton(g: OneState, alpha, p1, p2, steps: int = 30):
    for _ in range(steps):
        e = np.array(riccati_residuals(g, alpha, p1, p2))
        delta = np.linalg.solve(_jacobian(g, alpha, p1, p2), -e)
        p1, p2 = p1 + delta[0], p2 + delta[1]
        if np.abs(delta).max() <= 1e-15 * max(1.0, abs(p1), abs(p2)):
            break
    return p1, p2


def follow_branch(g: OneState, alpha, steps: int = 400):
    """(p1, p2) at the drift alpha, real or complex, by continuation along the segment from a to alpha.

    The start is the stored equilibrium at the drift a. Each step predicts
    with the derivative of the branch and corrects by Newton's method. The
    step is halved whenever the determinant of the block operator changes by
    more than half its size, so the path cannot jump to another solution
    where two solutions meet. If the branch ends on the way, a ValueError
    is raised.
    """
    complex_path = np.iscomplexobj(alpha)
    p1 = complex(g.p1) if complex_path else g.p1
    p2 = complex(g.p2) if complex_path else g.p2
    current = complex(g.a) if complex_path else g.a
    determinant = branch_determinant(g, current, p1, p2)
    position, step = 0.0, 1.0 / steps
    while position < 1.0:
        step = min(step, 1.0 - position)
        target = g.a + (alpha - g.a) * (position + step)
        slope = np.linalg.solve(_jacobian(g, current, p1, p2), -2 * np.array([p1, p2]))
        try:
            trial = _newton(g, target, p1 + slope[0] * (target - current), p2 + slope[1] * (target - current))
            moved = branch_determinant(g, target, *trial)
            accepted = bool(np.isfinite(moved)) and abs(moved - determinant) <= 0.5 * abs(determinant)
        except np.linalg.LinAlgError:
            accepted = False
        if not accepted:
            # A jump of the determinant means that the corrector left the branch; retry with half the step.
            step /= 2.0
            if step < 1e-13:
                raise ValueError("the branch of solutions ends before the requested drift")
            continue
        (p1, p2), determinant, current = trial, moved, target
        position += step
        step = min(2.0 * step, 1.0 / steps)
    return p1, p2


def exact_gradients(g: OneState, x: float) -> tuple[float, float]:
    """V_1'(x) and V_2'(x) of the feedback Nash equilibrium of the game with the cubic term.

    Raises a ValueError if the branch of equilibria ends before the drift
    a - kappa x^2 is reached.
    """
    p1, p2 = follow_branch(g, g.a - g.kappa * x * x, steps=max(50, int(400 * g.kappa * x * x)))
    return 2 * x * p1, 2 * x * p2


def drift_series(g: OneState, terms: int) -> np.ndarray:
    """Taylor coefficients of p_1 and p_2 in powers of (alpha - a), as an array of shape (2, terms).

    The coefficient of order m solves the 2 x 2 system with the matrix
    [[a_c, -m12], [-m21, a_c]], which is the block operator of every degree
    up to the factor k, and a right-hand side made of lower coefficients.
    """
    c = np.zeros((2, terms))
    c[:, 0] = g.p1, g.p2
    matrix = np.array([[g.closed_loop, -g.m12], [-g.m21, g.closed_loop]])
    sigma1, sigma2 = g.s1 / g.r2, g.s2 / g.r1
    for m in range(1, terms):
        inner = slice(1, m)
        back = slice(m - 1, 0, -1)
        c11 = float(c[0, inner] @ c[0, back])
        c12 = float(c[0, inner] @ c[1, back])
        c22 = float(c[1, inner] @ c[1, back])
        right = np.array(
            [
                -c[0, m - 1] + 0.5 * (g.S1 * c11 + 2 * g.S2 * c12 - sigma1 * g.S2 * c22),
                -c[1, m - 1] + 0.5 * (g.S2 * c22 + 2 * g.S1 * c12 - sigma2 * g.S1 * c11),
            ]
        )
        c[:, m] = np.linalg.solve(matrix, right)
    return c


def value_coefficients(g: OneState, degree: int) -> np.ndarray:
    """Coefficients v[i, k] of x^k in V_i up to the given degree; the odd ones vanish."""
    terms = degree // 2
    c = drift_series(g, terms)
    v = np.zeros((2, degree + 1))
    for m in range(terms):
        # V_i'(x) = 2 x sum_m c_m (-kappa x^2)^m, integrated term by term.
        v[:, 2 * m + 2] = c[:, m] * (-g.kappa) ** m / (m + 1)
    return v


def truncated_laws(g: OneState, degree: int):
    """The polynomial laws mu_1, mu_2 of the pair truncated at the given even degree, as functions of x."""
    v = value_coefficients(g, degree)
    powers = np.arange(degree + 1)

    def gradient(i: int, x: float) -> float:
        return float(np.sum(powers[1:] * v[i, 1:] * x ** (powers[1:] - 1)))

    def law1(x: float) -> float:
        return -g.b1 / (2 * g.r1) * gradient(0, x)

    def law2(x: float) -> float:
        return -g.b2 / (2 * g.r2) * gradient(1, x)

    return law1, law2


def best_reply_gradient(g: OneState, other_law, x: float) -> float:
    """W'(x) for player 1's optimal control problem against a fixed law of player 2, x > 0.

    W solves q_1 x^2 + s_1 mu_2^2 + W' d - S_1 W'^2 / 4 = 0 with the drift
    d(x) = a x - kappa x^3 + b_2 mu_2(x). The root with a stable closed loop
    is W' = (2 / S_1) (d + sqrt(d^2 + S_1 c)), c = q_1 x^2 + s_1 mu_2^2,
    written without cancellation when d is negative.
    """
    u2 = other_law(x)
    d = g.a * x - g.kappa * x**3 + g.b2 * u2
    c = g.q1 * x * x + g.s1 * u2 * u2
    root = np.sqrt(d * d + g.S1 * c)
    if d >= 0:
        return 2 / g.S1 * (d + root)
    return 2 * c / (root - d)


def deviation_gain(g: OneState, degree: int, player: int, x0: float) -> dict:
    """Exact gain of one player from leaving the truncated pair of the given degree, started at x0 > 0.

    By the cost identity with the value function W of the reply problem,
    whose residual is zero, the cost under the truncated pair exceeds W(x0)
    by r_i times the integral of (mu_i - mu_i^W)^2 along the closed loop.
    With one state the time integral is an integral over x from 0 to x0
    with the weight 1 / (-G(x)), G the closed-loop field.
    """
    game = g if player == 1 else g.swapped()
    laws = truncated_laws(game, degree)
    own, other = laws

    def field(x: float) -> float:
        return game.a * x - game.kappa * x**3 + game.b1 * own(x) + game.b2 * other(x)

    def reply(x: float) -> float:
        return -game.b1 / (2 * game.r1) * best_reply_gradient(game, other, x)

    def squared_error(x: float) -> float:
        if x <= 0.0:
            return 0.0
        return game.r1 * (own(x) - reply(x)) ** 2 / (-field(x))

    def running(x: float) -> float:
        if x <= 0.0:
            return 0.0
        return (game.q1 * x * x + game.r1 * own(x) ** 2 + game.s1 * other(x) ** 2) / (-field(x))

    grid = np.linspace(x0 / 200, x0, 200)
    if max(field(x) for x in grid) >= 0.0:
        raise ValueError("the closed loop of the truncated pair does not reach the origin from x0")
    gain = quad(squared_error, 0.0, x0, epsabs=0.0, epsrel=1e-12, limit=200)[0]
    cost = quad(running, 0.0, x0, epsabs=0.0, epsrel=1e-12, limit=200)[0]
    reply_cost = quad(lambda x: best_reply_gradient(game, other, x) if x > 0 else 0.0, 0.0, x0, epsabs=0.0, epsrel=1e-12, limit=200)[0]
    v = value_coefficients(game, degree)[0]
    polynomial = float(np.sum(v * x0 ** np.arange(degree + 1)))
    return {"x0": x0, "gain": gain, "cost": cost, "reply_cost": reply_cost, "polynomial": polynomial}


def leading_gain_degree_two(g: OneState, player: int = 1) -> float:
    """Coefficient of x0^6 in the gain from leaving the linear laws: S_i kappa^2 p_i^2 / (6 |a_c|^3)."""
    game = g if player == 1 else g.swapped()
    return game.S1 * game.kappa**2 * game.p1**2 / (6 * abs(game.closed_loop) ** 3)


def leading_cost_excess_degree_two(g: OneState, player: int = 1) -> float:
    """Coefficient of x0^4 in J_i - V_i for the linear laws: -kappa p_i / (2 |a_c|)."""
    game = g if player == 1 else g.swapped()
    return -game.kappa * game.p1 / (2 * abs(game.closed_loop))


def singular_drifts(g: OneState, starts: int = 600, seed: int = 4004) -> list[dict]:
    """Complex drifts at which some solution of the coupled Riccati equations has a singular block operator.

    These are the solutions (alpha, p1, p2) of the two Riccati equations
    together with a_c^2 - m12 m21 = 0, found by Newton's method from random
    complex starts. At most eight exist. The three equations do not change
    when (alpha, p1, p2) is replaced by its negative, so the mirror image of
    every solution found is added.
    """
    rng = np.random.default_rng(seed)
    scale = max(1.0, abs(g.a), abs(g.p1), abs(g.p2))
    found: list[np.ndarray] = []
    # The eight points lie on different scales, so the starts are spread over five of them.
    spreads = (0.03, 0.3, 3.0, 30.0, 300.0)

    def system(z: np.ndarray) -> np.ndarray:
        e1, e2 = riccati_residuals(g, z[0], z[1], z[2])
        return np.array([e1, e2, branch_determinant(g, z[0], z[1], z[2])])

    for start in range(starts):
        z = spreads[start % len(spreads)] * (rng.standard_normal(3) + 1j * rng.standard_normal(3))
        converged = False
        for _ in range(80):
            value = system(z)
            jac = np.empty((3, 3), dtype=complex)
            for column in range(3):
                step = 1e-7 * max(1.0, abs(z[column]))
                shifted = z.copy()
                shifted[column] += step
                jac[:, column] = (system(shifted) - value) / step
            try:
                delta = np.linalg.solve(jac, -value)
            except np.linalg.LinAlgError:
                break
            z = z + delta
            if not np.all(np.isfinite(z)) or np.abs(z).max() > 1e8:
                break
            if np.abs(delta).max() <= 1e-12 * max(1.0, np.abs(z).max()):
                converged = True
                break
        if not converged or np.abs(system(z)).max() > 1e-8 * scale**2:
            continue
        for point in (z, -z):
            if all(np.abs(point - other).max() > 1e-6 * scale for other in found):
                found.append(point)
    found.sort(key=lambda z: abs(z[0] - g.a))
    return [{"alpha": complex(z[0]), "p1": complex(z[1]), "p2": complex(z[2]), "distance": float(abs(z[0] - g.a))} for z in found]


def exact_radius(g: OneState, points: list[dict] | None = None) -> dict:
    """Radius of convergence of the expansion in x, from the nearest singular drift on the branch of the equilibrium.

    The points are visited in the order of their distance from a. The
    branch is continued along the segment from a toward the point; if
    its determinant tends to zero there, the point is a singular point
    of the branch and p_i(alpha) is analytic exactly in the disc of that
    radius around a. The series in x then converges for kappa x^2 below the
    radius of the disc.
    """
    points = singular_drifts(g) if points is None else points
    reference = abs(g.determinant)
    for point in points:
        alpha = point["alpha"]
        near = g.a + (alpha - g.a) * (1 - 1e-6)
        try:
            p1, p2 = follow_branch(g, near, steps=4000)
        except (np.linalg.LinAlgError, ValueError):
            continue
        if abs(branch_determinant(g, near, p1, p2)) <= 1e-2 * reference and abs(p1 - point["p1"]) + abs(p2 - point["p2"]) <= 1e-2 * (abs(p1) + abs(p2)):
            return {"drift": alpha, "drift_radius": point["distance"], "radius": float(np.sqrt(point["distance"] / abs(g.kappa)))}
    raise ValueError("no singular drift on the branch was found")


def riccati_solutions(g: OneState) -> list[tuple[complex, complex]]:
    """All solutions (p1, p2) of the two coupled Riccati equations, real and complex.

    Both equations are quadratic in p2 with coefficients that are polynomials
    in p1. Their resultant is a polynomial of degree four in p1. For each of
    its roots the common root p2 follows from the two equations, and Newton's
    method removes the rounding error. At most four solutions exist.
    """
    P = np.polynomial.Polynomial
    sigma1, sigma2 = g.s1 / g.r2 * g.S2, g.s2 / g.r1 * g.S1
    first = (P([g.q1, 2 * g.a, -g.S1]), P([0.0, -2 * g.S2]), P([sigma1]))
    second = (P([g.q2, 0.0, sigma2]), P([2 * g.a, -2 * g.S1]), P([-g.S2]))
    cross20 = first[2] * second[0] - first[0] * second[2]
    cross21 = first[2] * second[1] - first[1] * second[2]
    cross10 = first[1] * second[0] - first[0] * second[1]
    resultant = cross20 * cross20 - cross21 * cross10
    found: list[tuple[complex, complex]] = []
    for p1 in resultant.roots():
        denominator = cross21(p1)
        if abs(denominator) <= 1e-12 * max(1.0, abs(p1)):
            continue
        p1, p2 = _newton(g, complex(g.a), complex(p1), complex(-cross20(p1) / denominator), steps=40)
        size = max(1.0, abs(p1), abs(p2))
        if max(abs(e) for e in riccati_residuals(g, g.a, p1, p2)) <= 1e-9 * size**2 and all(abs(p1 - q1) + abs(p2 - q2) > 1e-7 * size for q1, q2 in found):
            found.append((complex(p1), complex(p2)))
    return sorted(found, key=lambda pair: (pair[0].real, pair[0].imag))


def stabilizing_solutions(g: OneState) -> list[OneState]:
    """The game with each of its real solutions whose closed loop is stable, in the order of p1."""
    out = []
    for p1, p2 in riccati_solutions(g):
        if abs(p1.imag) + abs(p2.imag) > 1e-9 * max(1.0, abs(p1), abs(p2)):
            continue
        solution = replace(g, p1=float(p1.real), p2=float(p2.real))
        if solution.closed_loop < 0.0:
            out.append(solution)
    return out


def rescaled(g: OneState, c: float) -> OneState:
    """The same game with the cost of player 2 multiplied by c > 0. Laws and closed loop do not change."""
    return replace(g, q2=c * g.q2, r2=c * g.r2, s2=c * g.s2, p2=c * g.p2)


def best_majorant_radius(g: OneState) -> dict:
    """The largest radius that the majorant guarantees when the cost of player 2 is multiplied by a constant."""
    from scipy.optimize import minimize_scalar

    found = minimize_scalar(lambda log_c: -majorant_radius(rescaled(g, float(np.exp(log_c))))["radius"], bounds=(-12.0, 12.0), method="bounded", options={"xatol": 1e-10})
    c = float(np.exp(found.x))
    return {"factor": c, **majorant_radius(rescaled(g, c))}


def growth_estimates(g: OneState, degrees: list[int]) -> list[dict]:
    """Radius of convergence suggested by the coefficients up to each of the given even degrees.

    Two estimates per degree: from the ratio of the last two even
    coefficients, and from the k-th root of the last coefficient.
    """
    top = max(degrees)
    v = np.abs(value_coefficients(g, top))
    rows = []
    for degree in degrees:
        row = {"degree": degree}
        for index, name in enumerate(("V1", "V2")):
            row[f"ratio_{name}"] = float((v[index, degree] / v[index, degree - 2]) ** -0.5)
            row[f"root_{name}"] = float(v[index, degree] ** (-1.0 / degree))
        rows.append(row)
    return rows


def majorant_radius(g: OneState) -> dict:
    """The radius that the majorant of the convergence proof guarantees, for one state and H = 1.

    With one state the inverse of the block operator of degree k has the
    norm Lambda / k with Lambda = (|a_c| + max(|m12|, |m21|)) / |det|. The
    drift has one nonlinear term of norm kappa and the state costs are
    quadratic, so the generating function of the majorant solves
    beta Lambda Y^2 - (1 - Lambda kappa t^2) Y + Lambda a_2 kappa t^2 = 0
    with a_2 = 2 max(|p1|, |p2|), and it is analytic up to the smallest
    positive zero of the discriminant.
    """
    lam = (abs(g.closed_loop) + max(abs(g.m12), abs(g.m21))) / abs(g.determinant)
    beta = max(
        g.b1**2 / (4 * g.r1) + g.b2**2 / (2 * g.r2) + abs(g.s1) * g.b2**2 / (4 * g.r2**2),
        g.b2**2 / (4 * g.r2) + g.b1**2 / (2 * g.r1) + abs(g.s2) * g.b1**2 / (4 * g.r1**2),
    )
    a2 = 2 * max(abs(g.p1), abs(g.p2))
    kappa = abs(g.kappa)
    # (1 - lam kappa t^2)^2 = 4 beta lam^2 a2 kappa t^2 with 1 - lam kappa t^2 > 0.
    half = lam * np.sqrt(beta * a2 * kappa)
    radius = (-half + np.sqrt(half * half + lam * kappa)) / (lam * kappa)
    return {"Lambda": float(lam), "beta": float(beta), "a2": float(a2), "radius": float(radius)}


def report(weights: str = "S", kappa: float = 1.0, starts: tuple[float, ...] = (0.1, 0.2, 0.4, 0.8), degrees: tuple[int, ...] = (2, 4, 6), growth_degrees: tuple[int, ...] = (10, 20, 40, 80)) -> dict:
    """Everything the worked case with one state reports, for one set of weights."""
    g = from_model(weights, kappa)
    gains = []
    for degree in degrees:
        for player in (1, 2):
            rows = [deviation_gain(g, degree, player, x0) for x0 in starts]
            for previous, row in zip([None] + rows[:-1], rows):
                row["degree"], row["player"] = degree, player
                row["cost_excess"] = row["cost"] - row["polynomial"]
                if previous is not None:
                    step = np.log(row["x0"] / previous["x0"])
                    row["gain_order"] = float(np.log(row["gain"] / previous["gain"]) / step)
                    row["cost_excess_order"] = float(np.log(abs(row["cost_excess"]) / abs(previous["cost_excess"])) / step)
            gains.extend(rows)
    points = singular_drifts(g)
    radius = exact_radius(g, points)
    return {
        "weights": weights,
        "game": {name: getattr(g, name) for name in ("a", "kappa", "b1", "b2", "q1", "q2", "r1", "r2", "s1", "s2", "p1", "p2")},
        "closed_loop": g.closed_loop,
        "m12": g.m12,
        "m21": g.m21,
        "determinant": g.determinant,
        "reply_factor": g.m12 * g.m21 / g.closed_loop**2,
        "leading_gain_degree_two": [leading_gain_degree_two(g, 1), leading_gain_degree_two(g, 2)],
        "leading_cost_excess_degree_two": [leading_cost_excess_degree_two(g, 1), leading_cost_excess_degree_two(g, 2)],
        "gains": gains,
        "singular_drifts": [{"real": c["alpha"].real, "imag": c["alpha"].imag, "distance": c["distance"]} for c in points],
        "exact_radius": {"drift_real": radius["drift"].real, "drift_imag": radius["drift"].imag, "drift_radius": radius["drift_radius"], "radius": radius["radius"]},
        "growth": growth_estimates(g, list(growth_degrees)),
        "majorant": majorant_radius(g),
        "best_majorant": best_majorant_radius(g),
        "solutions": [solution_summary(other, g) for other in stabilizing_solutions(g)],
    }


def solution_summary(g: OneState, selected: OneState | None = None) -> dict:
    """One stabilizing solution: its closed loop, the factor of the weak-coupling condition and its radius.

    The radius is missing when the factor equals one, where the solution
    is degenerate and has no expansion.
    """
    row = {
        "p1": g.p1,
        "p2": g.p2,
        "closed_loop": g.closed_loop,
        "reply_factor": g.m12 * g.m21 / g.closed_loop**2,
        "selected": bool(selected is not None and abs(g.p1 - selected.p1) + abs(g.p2 - selected.p2) <= 1e-8 * (abs(g.p1) + abs(g.p2))),
    }
    try:
        radius = exact_radius(g)
        row.update(drift_real=radius["drift"].real, drift_imag=radius["drift"].imag, radius=radius["radius"])
    except ValueError:
        row.update(drift_real=None, drift_imag=None, radius=None)
    if abs(g.determinant) > 1e-12 * g.closed_loop**2:
        row.update(guaranteed=majorant_radius(g)["radius"], best_guaranteed=best_majorant_radius(g)["radius"])
    return row
