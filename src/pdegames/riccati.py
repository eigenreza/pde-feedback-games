"""Lyapunov and algebraic Riccati equations.

Conventions. Costs carry no factor one half: a value function is x' P x and
the optimal feedback is u = -R^{-1} B' P x. The Riccati equation reads

    A' P + P A - P B R^{-1} B' P + Q = 0.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import linalg


class NoStabilizingSolution(np.linalg.LinAlgError):
    """Raised when a Riccati equation has no stabilizing solution of the required kind."""


def symmetrize(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.T)


def spectral_abscissa(matrix: np.ndarray) -> float:
    """Largest real part of the eigenvalues."""
    return float(np.max(np.linalg.eigvals(matrix).real))


def is_stable(matrix: np.ndarray) -> bool:
    """True when every eigenvalue lies to the left of the imaginary axis by a rounding margin.

    The margin, 1e-10 times the largest entry of the matrix, rejects closed
    loops whose stability cannot be told from rounding errors.
    """
    return spectral_abscissa(matrix) < -1e-10 * max(1.0, float(np.abs(matrix).max()))


def lyapunov(a: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Solve A' P + P A + Q = 0."""
    return linalg.solve_continuous_lyapunov(a.T, -q)


def _control_weight(b: np.ndarray, r: np.ndarray | float) -> np.ndarray:
    r = np.atleast_2d(np.asarray(r, dtype=float))
    if r.shape[0] != b.shape[1]:
        r = r[0, 0] * np.eye(b.shape[1])
    return r


def care_library(a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray | float) -> np.ndarray:
    """Riccati solution by the library routine alone (invariant subspace of the Hamiltonian pencil)."""
    return symmetrize(linalg.solve_continuous_are(a, b, q, _control_weight(b, r)))


def care(a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray | float) -> np.ndarray:
    """Stabilizing solution of the Riccati equation for a positive semidefinite Q.

    The library routine gives a first solution, which Newton's method in
    Kleinman's form then refines. The refinement matters when the spectrum
    of A is widely spread, as for many modes of a diffusion operator: there
    the invariant-subspace computation loses accuracy or fails, while each
    Newton step is a Lyapunov equation solved stably. When the library
    result is missing or not stabilizing, the iteration starts from a gain
    that stabilizes the unstable part of A.
    """
    r = _control_weight(b, r)
    gain = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first = symmetrize(linalg.solve_continuous_are(a, b, q, r))
        if np.all(np.isfinite(first)):
            trial = np.linalg.solve(r, b.T @ first)
            if is_stable(a - b @ trial):
                gain = trial
    except (np.linalg.LinAlgError, ValueError):
        gain = None
    if gain is None:
        gain = stabilizing_gain(a, b)
    return newton_kleinman(a, b, q, r, gain=gain)[0]


def riccati_residual(a, b, q, r, p) -> float:
    """Largest entry of the Riccati residual, relative to the size of its terms."""
    r = _control_weight(b, r)
    residual = a.T @ p + p @ a - p @ b @ np.linalg.solve(r, b.T @ p) + q
    scale = max(1.0, np.abs(q).max(), np.abs(a.T @ p).max())
    return float(np.abs(residual).max() / scale)


def stabilizing_gain(a: np.ndarray, b: np.ndarray, shift: float = 0.1) -> np.ndarray:
    """A gain K such that A - B K is stable, acting on the unstable part only.

    The matrix is brought to real Schur form with the stable block first. On
    the unstable block the gain is B_u' Z^{-1}, where Z solves the Lyapunov
    equation (A_u + shift I) Z + Z (A_u + shift I)' = 2 B_u B_u' (the method
    of Bass). The stable block is left alone.
    """
    n = a.shape[0]
    t, u, stable_dim = linalg.schur(a, output="real", sort="lhp")
    if stable_dim == n:
        return np.zeros((b.shape[1], n))
    basis = u[:, stable_dim:]
    a_u = t[stable_dim:, stable_dim:] + shift * np.eye(n - stable_dim)
    b_u = basis.T @ b
    z = linalg.solve_continuous_lyapunov(a_u, 2.0 * b_u @ b_u.T)
    gain = np.linalg.solve(z, b_u).T @ basis.T
    if not is_stable(a - b @ gain):
        raise NoStabilizingSolution("the pair (A, B) is not stabilizable to working accuracy")
    return gain


def newton_kleinman(
    a: np.ndarray,
    b: np.ndarray,
    q: np.ndarray,
    r: np.ndarray | float,
    gain: np.ndarray | None = None,
    tol: float = 1e-13,
    max_iterations: int = 100,
) -> tuple[np.ndarray, int]:
    """Stabilizing Riccati solution by Newton's method in Kleinman's form.

    Each step solves one Lyapunov equation for the cost of the current gain
    and then improves the gain. The iteration stops when the change falls
    below the tolerance, or when it has reached the level of rounding
    errors and no longer decreases. Returns the solution and the number of
    Lyapunov solves.
    """
    r = _control_weight(b, r)
    if gain is None:
        gain = stabilizing_gain(a, b)
    previous = None
    last_change = np.inf
    for iteration in range(1, max_iterations + 1):
        closed = a - b @ gain
        try:
            p = symmetrize(lyapunov(closed, q + gain.T @ r @ gain))
        except (np.linalg.LinAlgError, ValueError) as error:
            raise NoStabilizingSolution(str(error)) from error
        if not np.all(np.isfinite(p)):
            raise NoStabilizingSolution("the Lyapunov equation of the Newton step has no finite solution")
        gain = np.linalg.solve(r, b.T @ p)
        if previous is not None:
            change = float(np.abs(p - previous).max() / max(1.0, np.abs(p).max()))
            if change <= tol or (change <= 1e-9 and change >= 0.5 * last_change):
                return p, iteration
            last_change = change
        previous = p
    raise NoStabilizingSolution("Newton-Kleinman iteration did not converge")


def game_riccati(a: np.ndarray, s: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Stabilizing solution of A' P + P A - P S P + Q = 0 for a symmetric, possibly indefinite S.

    Computed from the stable invariant subspace of the Hamiltonian matrix.
    Raises NoStabilizingSolution when that subspace does not have dimension n
    or is not a graph over the state.
    """
    n = a.shape[0]
    hamiltonian = np.block([[a, -s], [-q, -a.T]])
    _, u, stable_dim = linalg.schur(hamiltonian, output="real", sort="lhp")
    if stable_dim != n:
        raise NoStabilizingSolution("the Hamiltonian matrix has eigenvalues on the imaginary axis")
    u11, u21 = u[:n, :n], u[n:, :n]
    if np.linalg.cond(u11) > 1e12:
        raise NoStabilizingSolution("the stable subspace is not a graph over the state")
    p = symmetrize(np.linalg.solve(u11.T, u21.T).T)
    if not is_stable(a - s @ p):
        raise NoStabilizingSolution("the computed solution is not stabilizing")
    return _newton_refine(a, s, q, p)


def _newton_refine(a: np.ndarray, s: np.ndarray, q: np.ndarray, p: np.ndarray, steps: int = 4) -> np.ndarray:
    """A few Newton steps on A' P + P A - P S P + Q = 0 from a stabilizing solution.

    Each step solves (A - S P)' X + X (A - S P) + P S P + Q = 0. A step is
    kept only if it lowers the residual and leaves the closed loop stable.
    """

    def residual(matrix: np.ndarray) -> float:
        return float(np.abs(a.T @ matrix + matrix @ a - matrix @ s @ matrix + q).max())

    best = residual(p)
    for _ in range(steps):
        closed = a - s @ p
        try:
            trial = symmetrize(lyapunov(closed, p @ s @ p + q))
        except (np.linalg.LinAlgError, ValueError):
            break
        if not np.all(np.isfinite(trial)) or not is_stable(a - s @ trial):
            break
        value = residual(trial)
        if value >= best:
            break
        p, best = trial, value
    return p


def zero_sum_solution(a, b1, b2, q, r1: float, penalty: float) -> np.ndarray:
    """Saddle-point matrix of the zero-sum game.

    Player 1 minimizes and player 2 maximizes the integral of
    x' Q x + r1 |u1|^2 - penalty |u2|^2. The matrix must be positive
    semidefinite and stabilizing, and player 1's law alone must stabilize.
    """
    s = b1 @ b1.T / r1 - b2 @ b2.T / penalty
    p = game_riccati(a, s, q)
    if np.linalg.eigvalsh(p).min() < -1e-9 * max(1.0, np.abs(p).max()):
        raise NoStabilizingSolution("the solution is not positive semidefinite")
    if not is_stable(a - b1 @ b1.T @ p / r1):
        raise NoStabilizingSolution("the minimizer's law does not stabilize on its own")
    return p


def smallest_penalty(a, b1, b2, q, r1: float, upper: float = 1e6, rel_tol: float = 1e-6) -> float:
    """Smallest penalty on the maximizer's effort for which the zero-sum game has a solution.

    Found by bisection on a logarithmic scale between a failing and a working
    value. The returned value is admissible, and the value smaller by the
    factor (1 - rel_tol) is not.
    """

    def works(penalty: float) -> bool:
        try:
            zero_sum_solution(a, b1, b2, q, r1, penalty)
            return True
        except (NoStabilizingSolution, np.linalg.LinAlgError, ValueError):
            return False

    if not works(upper):
        raise NoStabilizingSolution("no admissible penalty below the upper limit")
    low, high = 1e-8, upper
    if works(low):
        return low
    while high / low > 1.0 + rel_tol:
        middle = np.sqrt(low * high)
        if works(middle):
            high = middle
        else:
            low = middle
    return high
