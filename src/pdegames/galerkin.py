"""Spectral Galerkin model of the controlled reaction-diffusion equation.

The equation is

    y_t = nu * y_xx + gamma * y - kappa * y**3 + b1(x) u1(t) + b2(x) u2(t)

on the interval (0, 1) with homogeneous Neumann conditions. The state is
expanded in the orthonormal cosine basis

    phi_0(x) = 1,    phi_k(x) = sqrt(2) cos(k pi x),  k >= 1,

which diagonalizes the linear part. With the first n basis functions the
reduced state x in R^n obeys

    x' = A x - kappa * N(x) + B1 u1 + B2 u2,

where A is diagonal with entries gamma - nu (k pi)^2 and N(x) is the exact
L2 projection of y**3. All integrals of products of basis functions are
evaluated in closed form.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

SQRT2 = np.sqrt(2.0)


def basis(n: int, x: np.ndarray) -> np.ndarray:
    """Values phi_k(x_j) as an array of shape (len(x), n)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    k = np.arange(n)
    values = SQRT2 * np.cos(np.pi * np.outer(x, k))
    values[:, 0] = 1.0
    return values


def linear_eigenvalues(n: int, nu: float, gamma: float) -> np.ndarray:
    """Eigenvalues gamma - nu (k pi)^2 of the linearized uncontrolled equation."""
    k = np.arange(n)
    return gamma - nu * (np.pi * k) ** 2


def _cosine_integral(m: np.ndarray, a: float, b: float) -> np.ndarray:
    """Integral of cos(m pi x) over (a, b) for integer m (m = 0 allowed)."""
    m = np.asarray(m, dtype=float)
    safe = np.where(m == 0, 1.0, m)
    value = (np.sin(np.pi * safe * b) - np.sin(np.pi * safe * a)) / (np.pi * safe)
    return np.where(m == 0, b - a, value)


def indicator_coefficients(n: int, a: float, b: float, tau: float = 0.0) -> np.ndarray:
    """Basis coefficients of the indicator function of (a, b), smoothed by the heat flow.

    The k-th coefficient of the indicator is multiplied by exp(-tau (k pi)^2),
    which is the action of the Neumann heat semigroup at time tau. With
    tau = 0 the plain indicator is returned.
    """
    k = np.arange(n)
    scale = np.where(k == 0, 1.0, SQRT2)
    coefficients = scale * _cosine_integral(k, a, b)
    return coefficients * np.exp(-tau * (np.pi * k) ** 2)


def gram_on_interval(n: int, a: float, b: float) -> np.ndarray:
    """Matrix of the integrals of phi_i * phi_j over (a, b)."""
    k = np.arange(n)
    scale = np.where(k == 0, 1.0, SQRT2)
    i, j = np.meshgrid(k, k, indexing="ij")
    gram = 0.5 * (_cosine_integral(i - j, a, b) + _cosine_integral(i + j, a, b))
    return gram * np.outer(scale, scale)


@lru_cache(maxsize=8)
def quartic_tensor(n: int) -> np.ndarray:
    """Tensor T[l, i, j, k] of the integrals of phi_l phi_i phi_j phi_k over (0, 1).

    A product of four cosines is a sum of eight cosines whose frequencies are
    l +- i +- j +- k. Over (0, 1) only a zero frequency contributes, so the
    integral counts the sign patterns with l +- i +- j +- k = 0.
    """
    k = np.arange(n)
    scale = np.where(k == 0, 1.0, SQRT2)
    l_, i_, j_, k_ = np.meshgrid(k, k, k, k, indexing="ij", sparse=True)
    count = np.zeros((n, n, n, n))
    for s1, s2, s3 in product((1, -1), repeat=3):
        count += (l_ + s1 * i_ + s2 * j_ + s3 * k_) == 0
    weights = np.einsum("l,i,j,k->lijk", scale, scale, scale, scale)
    return count * weights / 8.0


def cubic_projection(x: np.ndarray) -> np.ndarray:
    """Coefficients of the L2 projection of y**3, where y has coefficients x.

    The function is evaluated at 2n midpoints, cubed, and projected with the
    midpoint rule. With 2n points the rule is exact for every cosine that
    occurs, so the result equals the contraction with `quartic_tensor`.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    points = (np.arange(2 * n) + 0.5) / (2 * n)
    values = basis(n, points)
    y = x @ values.T
    return (y**3) @ values / (2 * n)


@dataclass(frozen=True)
class Model:
    """Reduced model x' = A x - kappa N(x) + B1 u1 + B2 u2 with n cosine modes."""

    n: int
    nu: float
    gamma: float
    kappa: float
    eigenvalues: np.ndarray
    B1: np.ndarray
    B2: np.ndarray

    @property
    def A(self) -> np.ndarray:
        return np.diag(self.eigenvalues)

    def drift(self, x: np.ndarray) -> np.ndarray:
        """Uncontrolled right-hand side A x - kappa N(x)."""
        out = self.eigenvalues * x
        if self.kappa != 0.0:
            out = out - self.kappa * cubic_projection(x)
        return out

    def unstable_modes(self) -> np.ndarray:
        return np.flatnonzero(self.eigenvalues > 0)


def make_model(
    n: int,
    nu: float = 0.1,
    gamma: float = 2.0,
    kappa: float = 0.0,
    leader_interval: tuple[float, float] = (0.08, 0.38),
    follower_interval: tuple[float, float] = (0.68, 0.91),
    tau: float = 0.002,
) -> Model:
    """Build the reduced model with one actuator per player.

    The leader acts on `leader_interval`, the follower on `follower_interval`.
    Each actuator shape is the indicator of its interval smoothed by the heat
    flow for the time `tau`.
    """
    b1 = indicator_coefficients(n, *leader_interval, tau=tau)
    b2 = indicator_coefficients(n, *follower_interval, tau=tau)
    return Model(
        n=n,
        nu=nu,
        gamma=gamma,
        kappa=kappa,
        eigenvalues=linear_eigenvalues(n, nu, gamma),
        B1=b1.reshape(n, 1),
        B2=b2.reshape(n, 1),
    )


def state_weights(n: int, follower_region: tuple[float, float] = (0.5, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """State weight matrices of the two players.

    The leader weighs the whole interval, which gives the identity. The
    follower weighs `follower_region`, which gives the Gram matrix of the
    basis on that region.
    """
    return np.eye(n), gram_on_interval(n, *follower_region)


def ensemble_covariance(n: int, s: float) -> np.ndarray:
    """Covariance (I - Laplacian)^(-s) of the initial state in the cosine basis."""
    k = np.arange(n)
    return np.diag((1.0 + (np.pi * k) ** 2) ** (-float(s)))


def kernel(gain: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate the kernel k(x) of a feedback u = -integral of k(x) y(x) dx.

    `gain` has shape (m, n) and acts on the reduced state. Row r of the
    result holds the kernel of control component r at the points x. Since the
    basis is orthonormal, the L2 norm of a kernel is the Euclidean norm of
    its row of the gain.
    """
    gain = np.atleast_2d(gain)
    return gain @ basis(gain.shape[1], x).T


def profile_coefficients(n: int, name: str) -> np.ndarray:
    """Basis coefficients of the named starting profiles.

    one-hump:  exp(-((x - 0.5) / 0.15)^2)
    two-humps: exp(-((x - 0.25) / 0.1)^2) - exp(-((x - 0.75) / 0.1)^2)
    tilt:      x - 0.5
    ripple:    0.5 cos(5 pi x)
    """
    points = (np.arange(4096) + 0.5) / 4096
    if name == "one-hump":
        values = np.exp(-(((points - 0.5) / 0.15) ** 2))
    elif name == "two-humps":
        values = np.exp(-(((points - 0.25) / 0.1) ** 2)) - np.exp(-(((points - 0.75) / 0.1) ** 2))
    elif name == "tilt":
        values = points - 0.5
    elif name == "ripple":
        values = 0.5 * np.cos(5 * np.pi * points)
    else:
        raise ValueError(f"unknown profile: {name}")
    return values @ basis(n, points) / points.size
