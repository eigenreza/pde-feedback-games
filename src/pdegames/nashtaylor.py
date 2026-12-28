"""Taylor expansion of a feedback Nash equilibrium at a linear-quadratic one.

Two players control x' = f(x) + B1 u1 + B2 u2 with f polynomial, f(0) = 0.
Player i pays the integral of q_i(x) + r_i |u_i|^2 + s_i |u_j|^2. With
g_i the gradient of player i's value function and u_i = -B_i' g_i / (2 r_i),
the two value functions satisfy the coupled equations

    E_1 = q_1 + g_1 . f - |B_1' g_1|^2 / (4 r_1) - (B_2' g_1) . (B_2' g_2) / (2 r_2) + s_1 |B_2' g_2|^2 / (4 r_2^2) = 0,
    E_2 = q_2 + g_2 . f - |B_2' g_2|^2 / (4 r_2) - (B_1' g_2) . (B_1' g_1) / (2 r_1) + s_2 |B_1' g_1|^2 / (4 r_1^2) = 0.

At degree two these are the coupled algebraic Riccati equations for
V_i = x' P_i x. With S_i = B_i B_i' / r_i and the closed-loop matrix
A_c = A - S_1 P_1 - S_2 P_2, the forms of degree k >= 3 solve the linear
system

    L(A_c) V_1 - L(M_12) V_2 = -N_1,     M_12 = S_2 (P_1 - (s_1 / r_2) P_2),
    L(A_c) V_2 - L(M_21) V_1 = -N_2,     M_21 = S_1 (P_2 - (s_2 / r_1) P_1),

where L(M) p (x) = grad p(x) . (M x) and N_i is the part of degree k of
E_i evaluated with the forms of lower degree. The two unknowns of one
degree are coupled, because each player's equation contains the other
player's feedback of the same order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .games import Game
from .poly import Poly, coefficients_on, forms_of_degree, lie_matrix
from .riccati import is_stable


@dataclass(frozen=True)
class OrderReport:
    """Size and conditioning of the block system of one degree."""

    degree: int
    unknowns: int
    smallest_singular_value: float | None
    largest_singular_value: float | None
    right_side_norm: float
    solution_norm: float
    residual_after: float


@dataclass(frozen=True)
class PolynomialNash:
    """Polynomial value functions and feedback laws of the two players."""

    V1: Poly
    V2: Poly
    law1: list[Poly]
    law2: list[Poly]
    P1: np.ndarray
    P2: np.ndarray
    degree: int
    orders: list[OrderReport] = field(default_factory=list)

    def controls(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.atleast_2d(points)
        return np.column_stack([u(points) for u in self.law1]), np.column_stack([u(points) for u in self.law2])


def _projected(b: np.ndarray, gradient: list[Poly]) -> list[Poly]:
    """The polynomials B' grad V, one per control component."""
    n = len(gradient)
    out = []
    for column in range(b.shape[1]):
        total = Poly(n)
        for i in range(n):
            if b[i, column] != 0.0 and gradient[i].terms:
                total = total + gradient[i] * float(b[i, column])
        out.append(total)
    return out


def _dot_part(first: list[Poly], second: list[Poly], degree: int | None) -> Poly:
    """Sum of products of two lists of polynomials; with a degree, only the part of that degree."""
    n = first[0].n
    out = Poly(n)
    if degree is None:
        for p, q in zip(first, second):
            if p.terms and q.terms:
                out = out + p * q
        return out
    for p, q in zip(first, second):
        if not p.terms or not q.terms:
            continue
        q_parts = q.parts()
        for d, part in p.parts().items():
            other = q_parts.get(degree - d)
            if other is not None:
                out = out + part * other
    return out


def nash_residuals(f: list[Poly], game: Game, q1: Poly, q2: Poly, v1: Poly, v2: Poly, degree: int | None = None) -> tuple[Poly, Poly]:
    """The two expressions E_1 and E_2; with a degree, only their parts of that degree."""
    g1, g2 = v1.gradient(), v2.gradient()
    w11, w21 = _projected(game.B1, g1), _projected(game.B2, g1)
    w12, w22 = _projected(game.B1, g2), _projected(game.B2, g2)
    r1, r2, s1, s2 = game.r1, game.r2, game.s1, game.s2

    def state_cost(q: Poly) -> Poly:
        return q if degree is None else q.part(degree)

    e1 = state_cost(q1) + _dot_part(g1, f, degree) - _dot_part(w11, w11, degree) * (1.0 / (4.0 * r1)) - _dot_part(w21, w22, degree) * (1.0 / (2.0 * r2))
    e2 = state_cost(q2) + _dot_part(g2, f, degree) - _dot_part(w22, w22, degree) * (1.0 / (4.0 * r2)) - _dot_part(w12, w11, degree) * (1.0 / (2.0 * r1))
    if s1 != 0.0:
        e1 = e1 + _dot_part(w22, w22, degree) * (s1 / (4.0 * r2 * r2))
    if s2 != 0.0:
        e2 = e2 + _dot_part(w11, w11, degree) * (s2 / (4.0 * r1 * r1))
    return e1, e2


def coupling_matrices(game: Game, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The closed-loop matrix A_c and the coupling matrices M_12 and M_21."""
    closed = game.A - game.S1 @ p1 - game.S2 @ p2
    m12 = game.S2 @ (p1 - (game.s1 / game.r2) * p2)
    m21 = game.S1 @ (p2 - (game.s2 / game.r1) * p1)
    return closed, m12, m21


def block_operator(game: Game, p1: np.ndarray, p2: np.ndarray, degree: int) -> sparse.csc_matrix:
    """Matrix of the coupled system on pairs of forms of the given degree."""
    closed, m12, m21 = coupling_matrices(game, p1, p2)
    exponents = forms_of_degree(game.n, degree)
    own = lie_matrix(closed, exponents)
    return sparse.bmat([[own, -lie_matrix(m12, exponents)], [-lie_matrix(m21, exponents), own]], format="csc")


def singular_value_range(matrix: sparse.spmatrix, dense_limit: int = 2500) -> tuple[float | None, float | None]:
    """Smallest and largest singular value; None when the matrix is too large for a dense computation."""
    if matrix.shape[0] > dense_limit:
        return None, None
    values = np.linalg.svd(matrix.toarray(), compute_uv=False)
    return float(values[-1]), float(values[0])


def taylor_nash(
    f: list[Poly],
    game: Game,
    p1: np.ndarray,
    p2: np.ndarray,
    degree: int,
    q1: Poly | None = None,
    q2: Poly | None = None,
    conditioning: bool = True,
) -> PolynomialNash:
    """Taylor polynomials of the two value functions up to the given degree.

    P1 and P2 must be a stabilizing solution of the coupled Riccati
    equations of the linearization. Each further degree costs one sparse
    linear solve of twice the number of forms of that degree. The report of
    each degree holds the singular values of the block system when it is
    small enough for a dense computation.
    """
    n = game.n
    closed, _, _ = coupling_matrices(game, p1, p2)
    if not is_stable(closed):
        raise ValueError("the linear-quadratic pair does not stabilize the linearization")
    q1 = Poly.quadratic(game.Q1) if q1 is None else q1
    q2 = Poly.quadratic(game.Q2) if q2 is None else q2
    v1, v2 = Poly.quadratic(p1), Poly.quadratic(p2)
    reports = []
    for k in range(3, degree + 1):
        n1, n2 = nash_residuals(f, game, q1, q2, v1, v2, degree=k)
        n1, n2 = n1.cleaned(), n2.cleaned()
        if not n1.terms and not n2.terms:
            continue
        exponents = forms_of_degree(n, k)
        count = len(exponents)
        operator = block_operator(game, p1, p2, k)
        rhs = -np.concatenate([coefficients_on(n1, exponents), coefficients_on(n2, exponents)])
        solution = splu(operator).solve(rhs)
        v1 = v1 + Poly.from_arrays(exponents, solution[:count])
        v2 = v2 + Poly.from_arrays(exponents, solution[count:])
        low, high = singular_value_range(operator) if conditioning else (None, None)
        reports.append(
            OrderReport(
                degree=k,
                unknowns=2 * count,
                smallest_singular_value=low,
                largest_singular_value=high,
                right_side_norm=float(np.linalg.norm(rhs)),
                solution_norm=float(np.linalg.norm(solution)),
                residual_after=float(np.linalg.norm(operator @ solution - rhs)),
            )
        )
    law1 = [w * (-1.0 / (2.0 * game.r1)) for w in _projected(game.B1, v1.gradient())]
    law2 = [w * (-1.0 / (2.0 * game.r2)) for w in _projected(game.B2, v2.gradient())]
    return PolynomialNash(V1=v1, V2=v2, law1=law1, law2=law2, P1=p1, P2=p2, degree=degree, orders=reports)


def tensor_weights(exponents: np.ndarray) -> np.ndarray:
    """Square roots of alpha! / k! for the monomials x^alpha of degree k.

    The form with coefficients c on the monomials equals <T, x (x) ... (x) x>
    for one symmetric tensor T, and the Frobenius norm of T is the Euclidean
    norm of these weights times c.
    """
    from math import factorial, prod

    exponents = np.asarray(exponents)
    degree = int(exponents[0].sum())
    # Exact integer arithmetic: the factorials overflow machine integers from degree 21 on.
    return np.sqrt(np.array([prod(factorial(int(e)) for e in row) / factorial(degree) for row in exponents]))


def in_tensor_norm(matrix: np.ndarray, exponents: np.ndarray, blocks: int = 1) -> np.ndarray:
    """The matrix of an operator on forms, with the tensor norm on both sides."""
    weights = np.tile(tensor_weights(exponents), blocks)
    return weights[:, None] * np.asarray(matrix) / weights[None, :]


@dataclass(frozen=True)
class CouplingCheck:
    """A sufficient condition for solvability of the block systems at every degree.

    For a positive definite H with H A_c + A_c' H <= -2 rate H, the forms of
    degree k satisfy |L(A_c)^(-1)| <= 1 / (k rate) and |L(M)| <= k |M| in the
    tensor norm of the coordinates z = H^(1/2) x. Hence the block system of
    degree k is invertible for every k when ratio = |M_12| |M_21| / rate^2
    is below one.
    """

    ratio: float
    rate: float
    norm_m12: float
    norm_m21: float
    shift: float | None

    @property
    def holds(self) -> bool:
        return self.ratio < 1.0

    def inverse_bound(self, degree: int) -> float | None:
        """Bound on the inverse of the block system of the given degree (largest of the two components)."""
        if not self.holds:
            return None
        return (1.0 + max(self.norm_m12, self.norm_m21) / self.rate) / ((1.0 - self.ratio) * degree * self.rate)


def _coupling_in(h: np.ndarray, closed: np.ndarray, m12: np.ndarray, m21: np.ndarray) -> tuple[float, float, float]:
    values, vectors = np.linalg.eigh(h)
    root = (vectors * np.sqrt(values)) @ vectors.T
    inverse_root = (vectors / np.sqrt(values)) @ vectors.T
    moved = root @ closed @ inverse_root
    rate = -float(np.linalg.eigvalsh((moved + moved.T) / 2.0).max())
    return rate, float(np.linalg.norm(root @ m12 @ inverse_root, 2)), float(np.linalg.norm(root @ m21 @ inverse_root, 2))


def coupling_check(game: Game, p1: np.ndarray, p2: np.ndarray, shifts: int = 12) -> CouplingCheck:
    """The best ratio over the identity and the solutions H of (A_c + shift)' H + H (A_c + shift) = -I."""
    from scipy.linalg import solve_continuous_lyapunov

    closed, m12, m21 = coupling_matrices(game, p1, p2)
    margin = -float(np.linalg.eigvals(closed).real.max())
    n = game.n
    best = None
    trials: list[tuple[float | None, np.ndarray]] = [(None, np.eye(n))]
    for shift in np.linspace(0.0, 0.98 * margin, shifts):
        shifted = closed + shift * np.eye(n)
        trials.append((float(shift), solve_continuous_lyapunov(shifted.T, -np.eye(n))))
    for shift, h in trials:
        h = (h + h.T) / 2.0
        if np.linalg.eigvalsh(h).min() <= 0.0:
            continue
        rate, a, b = _coupling_in(h, closed, m12, m21)
        if rate <= 0.0:
            continue
        ratio = a * b / rate**2
        if best is None or ratio < best.ratio:
            best = CouplingCheck(ratio=ratio, rate=rate, norm_m12=a, norm_m21=b, shift=shift)
    if best is None:
        raise ValueError("no admissible norm found; the closed loop is not stable")
    return best


def weight_matrix(game: Game, p1: np.ndarray, p2: np.ndarray, check: CouplingCheck) -> np.ndarray:
    """The matrix H in which the coupling check measured its rate and norms."""
    from scipy.linalg import solve_continuous_lyapunov

    if check.shift is None:
        return np.eye(game.n)
    closed = coupling_matrices(game, p1, p2)[0]
    h = solve_continuous_lyapunov((closed + check.shift * np.eye(game.n)).T, -np.eye(game.n))
    return (h + h.T) / 2.0


def guaranteed_radius(game: Game, p1: np.ndarray, p2: np.ndarray, cubic: np.ndarray, h: np.ndarray, check: CouplingCheck, factor: float = 1.0) -> dict:
    """The radius that the majorant of the convergence proof guarantees for a drift A x + N(x, x, x).

    `cubic[l, i, j, k]` is the symmetric array of the cubic term of the
    drift and the state costs are quadratic. In the coordinates z = H^(1/2) x
    the majorant has the generating function of the game with one state,
    with the size of the cubic coefficient replaced by the tensor norm of
    the cubic term, and it is analytic for |z| below the smallest positive
    zero of its discriminant. The cost of player 2 is multiplied by
    `factor`, which changes neither the laws nor the ratio of the
    weak-coupling condition. The radius is returned in the norm of z and
    as the radius of the largest ball in x inside that set.
    """
    values, vectors = np.linalg.eigh(h)
    root = (vectors * np.sqrt(values)) @ vectors.T
    inverse_root = (vectors / np.sqrt(values)) @ vectors.T
    moved = np.einsum("la,aijk,ib,jc,kd->lbcd", root, cubic, inverse_root, inverse_root, inverse_root, optimize=True)
    cubic_norm = float(np.sqrt((moved**2).sum()))
    lam = (1.0 + max(check.norm_m12 / factor, factor * check.norm_m21) / check.rate) / ((1.0 - check.ratio) * check.rate)
    b1 = float((root @ game.B1).__pow__(2).sum())
    b2 = float((root @ game.B2).__pow__(2).sum())
    r2, s2 = factor * game.r2, factor * game.s2
    beta = max(b1 / (4 * game.r1) + b2 / (2 * r2) + abs(game.s1) * b2 / (4 * r2**2), b2 / (4 * r2) + b1 / (2 * game.r1) + abs(s2) * b1 / (4 * game.r1**2))
    a2 = 2.0 * max(float(np.linalg.norm(inverse_root @ p1 @ inverse_root)), factor * float(np.linalg.norm(inverse_root @ p2 @ inverse_root)))
    # (1 - lam F t^2)^2 = 4 beta lam^2 a2 F t^2 with 1 - lam F t^2 > 0.
    half = lam * np.sqrt(beta * a2 * cubic_norm)
    radius = (-half + np.sqrt(half * half + lam * cubic_norm)) / (lam * cubic_norm)
    return {"factor": float(factor), "Lambda": float(lam), "beta": float(beta), "a2": float(a2), "cubic_norm": cubic_norm, "radius_z": float(radius), "radius": float(radius / np.sqrt(values.max()))}


def best_guaranteed_radius(game: Game, p1: np.ndarray, p2: np.ndarray, cubic: np.ndarray, h: np.ndarray, check: CouplingCheck) -> dict:
    """The largest guaranteed radius over the factor by which the cost of player 2 is multiplied."""
    from scipy.optimize import minimize_scalar

    found = minimize_scalar(lambda log_c: -guaranteed_radius(game, p1, p2, cubic, h, check, float(np.exp(log_c)))["radius"], bounds=(-12.0, 12.0), method="bounded", options={"xatol": 1e-10})
    return guaranteed_radius(game, p1, p2, cubic, h, check, float(np.exp(found.x)))


def inverse_norm(game: Game, p1: np.ndarray, p2: np.ndarray, degree: int, h: np.ndarray) -> float:
    """Norm of the inverse of the block system of one degree, in the tensor norm of z = H^(1/2) x.

    A pair of forms is measured by the larger of the two tensor norms on the
    side of the result and by the same on the side of the data, so the
    returned number is the largest of the two row sums of block norms; it is
    an upper bound of the induced norm and is what the proof of the bound
    estimates.
    """
    values, vectors = np.linalg.eigh(h)
    root = (vectors * np.sqrt(values)) @ vectors.T
    inverse_root = (vectors / np.sqrt(values)) @ vectors.T
    moved = Game(
        root @ game.A @ inverse_root,
        root @ game.B1,
        root @ game.B2,
        inverse_root @ game.Q1 @ inverse_root,
        inverse_root @ game.Q2 @ inverse_root,
        game.r1,
        game.r2,
        game.s1,
        game.s2,
    )
    exponents = forms_of_degree(game.n, degree)
    operator = in_tensor_norm(block_operator(moved, inverse_root @ p1 @ inverse_root, inverse_root @ p2 @ inverse_root, degree).toarray(), exponents, blocks=2)
    inverse = np.linalg.inv(operator)
    size = len(exponents)
    blocks = [[np.linalg.norm(inverse[i * size : (i + 1) * size, j * size : (j + 1) * size], 2) for j in range(2)] for i in range(2)]
    return float(max(sum(row) for row in blocks))
