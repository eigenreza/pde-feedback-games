"""Multivariate polynomials in the reduced coordinates.

A polynomial is stored as a mapping from exponent tuples to coefficients.
The class supports the operations needed to expand Hamilton-Jacobi
equations order by order: sums, products, gradients, homogeneous parts and
evaluation at many points. Index sets of total-degree and hyperbolic-cross
type are provided for least-squares fits.
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Iterable

import numpy as np
from scipy import sparse


class Poly:
    """A polynomial in n variables with real coefficients."""

    __slots__ = ("n", "terms")

    def __init__(self, n: int, terms: dict[tuple[int, ...], float] | None = None):
        self.n = n
        self.terms = {} if terms is None else terms

    # ------------------------------------------------------------------ constructors
    @staticmethod
    def variable(n: int, index: int) -> "Poly":
        exponent = [0] * n
        exponent[index] = 1
        return Poly(n, {tuple(exponent): 1.0})

    @staticmethod
    def linear(vector: np.ndarray) -> "Poly":
        """The linear form x -> vector . x."""
        n = len(vector)
        out = Poly(n)
        for index, value in enumerate(vector):
            if value != 0.0:
                exponent = [0] * n
                exponent[index] = 1
                out.terms[tuple(exponent)] = float(value)
        return out

    @staticmethod
    def quadratic(matrix: np.ndarray) -> "Poly":
        """The quadratic form x -> x' M x."""
        n = matrix.shape[0]
        out = Poly(n)
        for i in range(n):
            for j in range(n):
                value = float(matrix[i, j])
                if value != 0.0:
                    exponent = [0] * n
                    exponent[i] += 1
                    exponent[j] += 1
                    key = tuple(exponent)
                    out.terms[key] = out.terms.get(key, 0.0) + value
        return out

    @staticmethod
    def from_arrays(exponents: np.ndarray, coefficients: np.ndarray) -> "Poly":
        n = exponents.shape[1]
        out = Poly(n)
        for exponent, value in zip(exponents, coefficients):
            if value != 0.0:
                out.terms[tuple(int(e) for e in exponent)] = float(value)
        return out

    # ------------------------------------------------------------------ algebra
    def copy(self) -> "Poly":
        return Poly(self.n, dict(self.terms))

    def __add__(self, other: "Poly | float") -> "Poly":
        out = self.copy()
        if not isinstance(other, Poly):
            other = Poly(self.n, {(0,) * self.n: float(other)})
        for key, value in other.terms.items():
            out.terms[key] = out.terms.get(key, 0.0) + value
        return out

    __radd__ = __add__

    def __neg__(self) -> "Poly":
        return Poly(self.n, {key: -value for key, value in self.terms.items()})

    def __sub__(self, other: "Poly | float") -> "Poly":
        return self + (-other if isinstance(other, Poly) else -float(other))

    def __mul__(self, other: "Poly | float") -> "Poly":
        if not isinstance(other, Poly):
            factor = float(other)
            return Poly(self.n, {key: factor * value for key, value in self.terms.items()})
        out: dict[tuple[int, ...], float] = {}
        small, large = (self, other) if len(self.terms) <= len(other.terms) else (other, self)
        if not small.terms or not large.terms:
            return Poly(self.n)
        keys = np.array(list(large.terms.keys()), dtype=np.int64)
        values = np.array(list(large.terms.values()))
        for key, value in small.terms.items():
            shifted = keys + np.array(key, dtype=np.int64)
            for exponent, coefficient in zip(map(tuple, shifted.tolist()), (value * values).tolist()):
                out[exponent] = out.get(exponent, 0.0) + coefficient
        return Poly(self.n, out)

    __rmul__ = __mul__

    # ------------------------------------------------------------------ structure
    def degree(self) -> int:
        return max((sum(key) for key in self.terms), default=0)

    def part(self, degree: int) -> "Poly":
        """Homogeneous part of the given degree."""
        return Poly(self.n, {key: value for key, value in self.terms.items() if sum(key) == degree})

    def truncate(self, degree: int) -> "Poly":
        return Poly(self.n, {key: value for key, value in self.terms.items() if sum(key) <= degree})

    def parts(self) -> dict[int, "Poly"]:
        out: dict[int, Poly] = {}
        for key, value in self.terms.items():
            out.setdefault(sum(key), Poly(self.n)).terms[key] = value
        return out

    def cleaned(self, tol: float = 0.0) -> "Poly":
        return Poly(self.n, {key: value for key, value in self.terms.items() if abs(value) > tol})

    def derivative(self, index: int) -> "Poly":
        out: dict[tuple[int, ...], float] = {}
        for key, value in self.terms.items():
            power = key[index]
            if power:
                lowered = key[:index] + (power - 1,) + key[index + 1 :]
                out[lowered] = out.get(lowered, 0.0) + power * value
        return Poly(self.n, out)

    def gradient(self) -> list["Poly"]:
        return [self.derivative(index) for index in range(self.n)]

    def max_abs(self) -> float:
        return max((abs(value) for value in self.terms.values()), default=0.0)

    # ------------------------------------------------------------------ evaluation
    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.terms:
            return np.zeros((0, self.n), dtype=np.int64), np.zeros(0)
        return np.array(list(self.terms.keys()), dtype=np.int64), np.array(list(self.terms.values()))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Values at the rows of `points` (or at one point)."""
        points = np.asarray(points, dtype=float)
        single = points.ndim == 1
        points = np.atleast_2d(points)
        exponents, coefficients = self.arrays()
        values = monomial_values(exponents, points) @ coefficients if len(coefficients) else np.zeros(len(points))
        return values[0] if single else values


def dot(polys: Iterable[Poly], others: Iterable[Poly]) -> Poly:
    """Sum of products of two lists of polynomials."""
    polys, others = list(polys), list(others)
    out = Poly(polys[0].n)
    for p, q in zip(polys, others):
        if p.terms and q.terms:
            out = out + p * q
    return out


def product_part(p: Poly, q: Poly, degree: int) -> Poly:
    """Homogeneous part of the given degree of the product p * q, without forming the other parts."""
    out = Poly(p.n)
    p_parts, q_parts = p.parts(), q.parts()
    for d1, a in p_parts.items():
        b = q_parts.get(degree - d1)
        if b is not None:
            out = out + a * b
    return out


def monomial_values(exponents: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Matrix of monomial values: rows are points, columns are monomials."""
    count, n = exponents.shape
    out = np.ones((points.shape[0], count))
    if count == 0:
        return out
    top = int(exponents.max())
    for variable in range(n):
        column = exponents[:, variable]
        if not column.any():
            continue
        powers = points[:, variable : variable + 1] ** np.arange(top + 1)
        out *= powers[:, column]
    return out


def monomial_gradients(exponents: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Array of shape (points, variables, monomials) with the partial derivatives of every monomial."""
    count, n = exponents.shape
    out = np.zeros((points.shape[0], n, count))
    for variable in range(n):
        power = exponents[:, variable]
        active = power > 0
        if not active.any():
            continue
        lowered = exponents[active].copy()
        lowered[:, variable] -= 1
        out[:, variable, active] = monomial_values(lowered, points) * power[active]
    return out


# ---------------------------------------------------------------------- index sets
def forms_of_degree(n: int, degree: int) -> np.ndarray:
    """Exponents of all monomials of exactly the given degree, one per row."""
    rows = []
    for combination in combinations_with_replacement(range(n), degree):
        exponent = [0] * n
        for index in combination:
            exponent[index] += 1
        rows.append(exponent)
    return np.array(rows, dtype=np.int64).reshape(-1, n)


def total_degree_set(n: int, low: int, high: int) -> np.ndarray:
    """Exponents with total degree between low and high."""
    return np.vstack([forms_of_degree(n, degree) for degree in range(low, high + 1)])


def hyperbolic_cross_set(n: int, low: int, high: int, level: int | None = None) -> np.ndarray:
    """Exponents with total degree between low and high and product of (exponent + 1) at most level + 1.

    The level controls how many variables may interact in one monomial. The
    default is the smallest level that keeps every monomial in at most two
    variables: for degree 4 it is 8, which keeps all monomials up to degree
    three and drops the quartic monomials in three or four distinct
    variables. A level of 2^high - 1 gives the full total-degree set. All monomials of degree two are always kept, so that
    the quadratic part of a value function is never restricted.
    """
    if level is None:
        level = (high // 2 + 1) * (high - high // 2 + 1) - 1
    full = total_degree_set(n, low, high)
    keep = (np.prod(full + 1, axis=1) <= level + 1) | (full.sum(axis=1) <= 2)
    return full[keep]


def even_degree_only(exponents: np.ndarray) -> np.ndarray:
    return exponents[exponents.sum(axis=1) % 2 == 0]


# ---------------------------------------------------------------------- linear operators on forms
def lie_matrix(matrix: np.ndarray, exponents: np.ndarray) -> sparse.csr_matrix:
    """Matrix of p -> grad p(x) . (M x) on the forms spanned by the given monomials of one degree.

    For a monomial x^a the image is the sum over i, j of a_i M_ij x^(a - e_i + e_j),
    which is again a form of the same degree.
    """
    count, n = exponents.shape
    index = {tuple(row): position for position, row in enumerate(exponents.tolist())}
    rows, cols, values = [], [], []
    nonzero = [(i, j, float(matrix[i, j])) for i in range(n) for j in range(n) if matrix[i, j] != 0.0]
    for column, exponent in enumerate(exponents.tolist()):
        for i, j, m_ij in nonzero:
            power = exponent[i]
            if power == 0:
                continue
            image = list(exponent)
            image[i] -= 1
            image[j] += 1
            rows.append(index[tuple(image)])
            cols.append(column)
            values.append(power * m_ij)
    return sparse.csr_matrix((values, (rows, cols)), shape=(count, count))


def coefficients_on(poly: Poly, exponents: np.ndarray) -> np.ndarray:
    """Coefficient vector of a polynomial on the given monomials; other terms must be absent."""
    index = {tuple(row): position for position, row in enumerate(exponents.tolist())}
    out = np.zeros(len(exponents))
    for key, value in poly.terms.items():
        out[index[key]] = value
    return out
