"""Polynomial value functions for one controller.

Problem: minimize the integral of q(x) + r |u|^2 subject to x' = f(x) + B u,
where f and q are polynomials, f(0) = 0, and q starts with a quadratic form.
The value function V solves

    q(x) + grad V(x) . f(x) - |B' grad V(x)|^2 / (4 r) = 0,

and the optimal feedback is u = -B' grad V / (2 r). Two routes to a
polynomial approximation are provided: the Taylor expansion at the origin,
computed order by order by linear solves, and a least-squares fit to values
and gradients sampled along optimal trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.sparse.linalg import splu

from . import galerkin
from .poly import (
    Poly,
    coefficients_on,
    dot,
    forms_of_degree,
    lie_matrix,
    monomial_gradients,
    monomial_values,
    product_part,
)
from .riccati import care, symmetrize


@dataclass
class ControlProblem:
    """Polynomial data of one controller's problem, with optional fast evaluators.

    `drift_fn(X)` returns f at the rows of X, `jacobian_fn(x)` the Jacobian
    of f at one point, and `curvature_fn(x, p)` the matrix sum over l of
    p_l times the Hessian of f_l at x. When they are absent the polynomials
    are evaluated.
    """

    f: list[Poly]
    B: np.ndarray
    q: Poly
    r: float
    drift_fn: Callable[[np.ndarray], np.ndarray] | None = None
    jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None
    curvature_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    jacobians_fn: Callable[[np.ndarray], np.ndarray] | None = None
    curvatures_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        return self.B.shape[0]

    def A(self) -> np.ndarray:
        """Matrix of the linear part of the drift."""
        n = self.n
        out = np.zeros((n, n))
        for i, component in enumerate(self.f):
            for key, value in component.part(1).terms.items():
                out[i, key.index(1)] = value
        return out

    def Q(self) -> np.ndarray:
        """Symmetric matrix of the quadratic part of the state cost."""
        n = self.n
        out = np.zeros((n, n))
        for key, value in self.q.part(2).terms.items():
            indices = [i for i, power in enumerate(key) for _ in range(power)]
            i, j = indices
            if i == j:
                out[i, i] += value
            else:
                out[i, j] += 0.5 * value
                out[j, i] += 0.5 * value
        return out

    def drift(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        if self.drift_fn is not None:
            return self.drift_fn(points)
        return np.column_stack([component(points) for component in self.f])

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        if self.jacobian_fn is not None:
            return self.jacobian_fn(x)
        if "df" not in self._cache:
            self._cache["df"] = [[component.derivative(j) for j in range(self.n)] for component in self.f]
        return np.array([[entry(x) for entry in row] for row in self._cache["df"]])

    def curvature(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        if self.curvature_fn is not None:
            return self.curvature_fn(x, p)
        return poly_hessian(dot([Poly(self.n, {(0,) * self.n: float(value)}) for value in p], self.f), x)

    def state_cost_hessian(self, x: np.ndarray) -> np.ndarray:
        if self.q.degree() <= 2:
            if "q2" not in self._cache:
                self._cache["q2"] = 2.0 * self.Q()
            return self._cache["q2"]
        return poly_hessian(self.q, x)

    def jacobians(self, points: np.ndarray) -> np.ndarray:
        """Jacobians of f at the rows of `points`, as an array of shape (points, n, n)."""
        if self.jacobians_fn is not None:
            return self.jacobians_fn(points)
        return np.array([self.jacobian(x) for x in points])

    def curvatures(self, points: np.ndarray, costates: np.ndarray) -> np.ndarray:
        """The matrices of `curvature` for rows of points and costates, shape (points, n, n)."""
        if self.curvatures_fn is not None:
            return self.curvatures_fn(points, costates)
        return np.array([self.curvature(x, p) for x, p in zip(points, costates)])

    def state_cost_hessians(self, points: np.ndarray) -> np.ndarray:
        if self.q.degree() <= 2:
            return np.broadcast_to(self.state_cost_hessian(points[0]), (len(points), self.n, self.n))
        return poly_hessians(self.q, points)

    def state_cost(self, points: np.ndarray) -> np.ndarray:
        return self.q(np.atleast_2d(points))

    def state_cost_gradient(self, points: np.ndarray) -> np.ndarray:
        if "dq" not in self._cache:
            self._cache["dq"] = self.q.gradient()
        points = np.atleast_2d(points)
        return np.column_stack([component(points) for component in self._cache["dq"]])


def poly_hessian(poly: Poly, x: np.ndarray) -> np.ndarray:
    """Matrix of second derivatives of a polynomial at one point."""
    n = poly.n
    out = np.zeros((n, n))
    gradient = poly.gradient()
    for i in range(n):
        for j in range(i, n):
            second = gradient[i].derivative(j)
            if second.terms:
                out[i, j] = out[j, i] = float(second(x))
    return out


def poly_hessians(poly: Poly, points: np.ndarray) -> np.ndarray:
    """Matrices of second derivatives of a polynomial at the rows of `points`, shape (points, n, n)."""
    n = poly.n
    points = np.atleast_2d(points)
    out = np.zeros((points.shape[0], n, n))
    gradient = poly.gradient()
    for i in range(n):
        for j in range(i, n):
            second = gradient[i].derivative(j)
            if second.terms:
                out[:, i, j] = out[:, j, i] = second(points)
    return out


def cubic_polynomials(n: int, kappa: float) -> list[Poly]:
    """The polynomials -kappa * N_l(x), where N is the projection of the cube of the state."""
    tensor = galerkin.quartic_tensor(n)
    out = []
    for l in range(n):
        poly = Poly(n)
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    # Each unordered triple collects all orderings of the symmetric tensor.
                    orderings = len({(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)})
                    value = -kappa * orderings * tensor[l, i, j, k]
                    if value != 0.0:
                        exponent = [0] * n
                        for index in (i, j, k):
                            exponent[index] += 1
                        poly.terms[tuple(exponent)] = float(value)
        out.append(poly)
    return out


def model_problem(model: galerkin.Model, b: np.ndarray, q_matrix: np.ndarray, r: float) -> ControlProblem:
    """One controller with actuator b on the reduced reaction-diffusion model."""
    n = model.n
    drift = [Poly.linear(model.A[i]) for i in range(n)]
    if model.kappa != 0.0:
        drift = [linear + cubic for linear, cubic in zip(drift, cubic_polynomials(n, model.kappa))]
    points = (np.arange(2 * n) + 0.5) / (2 * n)
    phi = galerkin.basis(n, points)

    def drift_fn(x: np.ndarray) -> np.ndarray:
        out = x * model.eigenvalues
        if model.kappa != 0.0:
            out = out - model.kappa * galerkin.cubic_projection(x)
        return out

    def jacobian_fn(x: np.ndarray) -> np.ndarray:
        out = np.diag(model.eigenvalues).astype(float)
        if model.kappa != 0.0:
            y = phi @ x
            out = out - 3.0 * model.kappa * (phi.T * y**2) @ phi / (2 * n)
        return out

    def curvature_fn(x: np.ndarray, p: np.ndarray) -> np.ndarray:
        if model.kappa == 0.0:
            return np.zeros((n, n))
        return -6.0 * model.kappa * (phi.T * ((phi @ x) * (phi @ p))) @ phi / (2 * n)

    linear = np.diag(model.eigenvalues).astype(float)

    def jacobians_fn(points: np.ndarray) -> np.ndarray:
        if model.kappa == 0.0:
            return np.broadcast_to(linear, (len(points), n, n)).copy()
        y = points @ phi.T
        return linear[None] - 3.0 * model.kappa * np.einsum("jq,mj,jr->mqr", phi, y**2, phi, optimize=True) / (2 * n)

    def curvatures_fn(points: np.ndarray, costates: np.ndarray) -> np.ndarray:
        if model.kappa == 0.0:
            return np.zeros((len(points), n, n))
        weights = (points @ phi.T) * (costates @ phi.T)
        return -6.0 * model.kappa * np.einsum("jq,mj,jr->mqr", phi, weights, phi, optimize=True) / (2 * n)

    return ControlProblem(
        f=drift,
        B=np.asarray(b, dtype=float).reshape(n, -1),
        q=Poly.quadratic(q_matrix),
        r=r,
        drift_fn=drift_fn,
        jacobian_fn=jacobian_fn,
        curvature_fn=curvature_fn,
        jacobians_fn=jacobians_fn,
        curvatures_fn=curvatures_fn,
    )


def with_feedback(problem: ControlProblem, b_other: np.ndarray, law: list[Poly], weight_on_other: float = 0.0) -> ControlProblem:
    """The problem of one player when the other player's polynomial law is built into the dynamics.

    The drift becomes f(x) + B_other u_other(x), and the state cost gains
    weight_on_other * |u_other(x)|^2.
    """
    n = problem.n
    b_other = np.asarray(b_other, dtype=float).reshape(n, -1)
    drift = []
    for i in range(n):
        component = problem.f[i]
        for column, u in enumerate(law):
            if b_other[i, column] != 0.0:
                component = component + u * float(b_other[i, column])
        drift.append(component)
    q = problem.q
    if weight_on_other != 0.0:
        q = q + dot(law, law) * weight_on_other
    exps = [u.arrays() for u in law]
    grads = [[du.arrays() for du in u.gradient()] for u in law]
    base_drift, base_jac, base_curvature = problem.drift, problem.jacobian, problem.curvature

    def law_values(points: np.ndarray) -> np.ndarray:
        return np.column_stack([monomial_values(e, points) @ c for e, c in exps])

    def drift_fn(points: np.ndarray) -> np.ndarray:
        return base_drift(points) + law_values(points) @ b_other.T

    def jacobian_fn(x: np.ndarray) -> np.ndarray:
        point = np.atleast_2d(x)
        du = np.array([[float((monomial_values(e, point) @ c)[0]) if len(c) else 0.0 for e, c in row] for row in grads])
        return base_jac(x) + b_other @ du

    def curvature_fn(x: np.ndarray, p: np.ndarray) -> np.ndarray:
        out = base_curvature(x, p)
        for weight, u in zip(b_other.T @ p, law):
            if weight != 0.0 and u.degree() >= 2:
                out = out + weight * poly_hessian(u, x)
        return out

    base_jacobians, base_curvatures = problem.jacobians, problem.curvatures
    seconds = []
    for u in law:
        first = u.gradient()
        entries = []
        for i in range(n):
            for j in range(i, n):
                second = first[i].derivative(j)
                if second.terms:
                    entries.append((i, j, *second.arrays()))
        seconds.append(entries)

    def law_gradients(points: np.ndarray) -> np.ndarray:
        """Gradients of the law's components, shape (points, controls, n)."""
        out = np.zeros((len(points), len(law), n))
        for c, (exponents, coefficients) in enumerate(exps):
            if len(coefficients):
                out[:, c, :] = np.einsum("pvm,m->pv", monomial_gradients(exponents, points), coefficients)
        return out

    def jacobians_fn(points: np.ndarray) -> np.ndarray:
        return base_jacobians(points) + np.einsum("ic,mcj->mij", b_other, law_gradients(points))

    def curvatures_fn(points: np.ndarray, costates: np.ndarray) -> np.ndarray:
        out = base_curvatures(points, costates).copy()
        weights = costates @ b_other
        for c, entries in enumerate(seconds):
            for i, j, exponents, coefficients in entries:
                values = weights[:, c] * (monomial_values(exponents, points) @ coefficients)
                out[:, i, j] += values
                if i != j:
                    out[:, j, i] += values
        return out

    return ControlProblem(
        f=drift,
        B=problem.B,
        q=q,
        r=problem.r,
        drift_fn=drift_fn,
        jacobian_fn=jacobian_fn,
        curvature_fn=curvature_fn,
        jacobians_fn=jacobians_fn,
        curvatures_fn=curvatures_fn,
    )


# ---------------------------------------------------------------------- Taylor expansion
@dataclass(frozen=True)
class PolynomialValue:
    """A polynomial value function with its feedback law."""

    V: Poly
    law: list[Poly]
    P: np.ndarray
    degree: int

    def value(self, points: np.ndarray) -> np.ndarray:
        return self.V(points)

    def gradient(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        exponents, coefficients = self.V.arrays()
        return np.einsum("pvm,m->pv", monomial_gradients(exponents, points), coefficients)

    def control(self, points: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(points)
        return np.column_stack([u(points) for u in self.law])


def feedback_from_value(problem: ControlProblem, value: Poly) -> list[Poly]:
    """The law u = -B' grad V / (2 r) as polynomials."""
    gradient = value.gradient()
    law = []
    for column in range(problem.B.shape[1]):
        u = Poly(problem.n)
        for i in range(problem.n):
            weight = problem.B[i, column]
            if weight != 0.0 and gradient[i].terms:
                u = u + gradient[i] * float(-weight / (2.0 * problem.r))
        law.append(u)
    return law


def hjb_residual(problem: ControlProblem, value: Poly) -> Poly:
    """The polynomial q + grad V . f - |B' grad V|^2 / (4 r)."""
    gradient = value.gradient()
    out = problem.q + dot(gradient, problem.f)
    for column in range(problem.B.shape[1]):
        projected = Poly(problem.n)
        for i in range(problem.n):
            if problem.B[i, column] != 0.0:
                projected = projected + gradient[i] * float(problem.B[i, column])
        out = out - projected * projected * (1.0 / (4.0 * problem.r))
    return out


def taylor_value(problem: ControlProblem, degree: int) -> PolynomialValue:
    """Taylor polynomial of the value function at the origin, up to the given degree.

    Degree two is the Riccati solution. The form of degree k >= 3 solves

        grad V_k(x) . (A_c x) = -R_k(x),   A_c = A - B B' P / r,

    where R_k is the part of degree k of the Hamilton-Jacobi expression
    evaluated with the forms of lower degree. The operator on the left has
    the sums of k eigenvalues of A_c as eigenvalues, so it is invertible
    when A_c is stable.
    """
    n = problem.n
    a, q2 = problem.A(), problem.Q()
    p = care(a, problem.B, q2, problem.r)
    closed = a - problem.B @ problem.B.T @ p / problem.r
    value = Poly.quadratic(p)
    f_parts = [component.parts() for component in problem.f]
    max_f = max((max(parts) for parts in f_parts if parts), default=1)
    q_parts = problem.q.parts()
    for k in range(3, degree + 1):
        rhs = q_parts.get(k, Poly(n)).copy()
        v_parts = value.parts()
        gradients = {j: part.gradient() for j, part in v_parts.items()}
        for j, grad in gradients.items():
            m = k - j + 1
            if 2 <= m <= max_f:
                rhs = rhs + dot(grad, [parts.get(m, Poly(n)) for parts in f_parts])
        projected = {}
        for j, grad in gradients.items():
            if j >= 3:
                projected[j] = []
                for column in range(problem.B.shape[1]):
                    u = Poly(n)
                    for i in range(n):
                        if problem.B[i, column] != 0.0 and grad[i].terms:
                            u = u + grad[i] * float(problem.B[i, column])
                    projected[j].append(u)
        for i_deg, first in projected.items():
            j_deg = k + 2 - i_deg
            if j_deg in projected:
                rhs = rhs - dot(first, projected[j_deg]) * (1.0 / (4.0 * problem.r))
        rhs = rhs.cleaned()
        if not rhs.terms:
            continue
        exponents = forms_of_degree(n, k)
        operator = lie_matrix(closed, exponents).tocsc()
        solution = splu(operator).solve(-coefficients_on(rhs, exponents))
        value = value + Poly.from_arrays(exponents, solution)
    return PolynomialValue(V=value, law=feedback_from_value(problem, value), P=p, degree=degree)


# ---------------------------------------------------------------------- least squares
def fit_value(
    points: np.ndarray,
    values: np.ndarray | None,
    gradients: np.ndarray | None,
    exponents: np.ndarray,
    value_weight: float = 1.0,
    gradient_weight: float = 1.0,
    hessians: np.ndarray | None = None,
    hessian_weight: float = 1.0,
) -> tuple[Poly, dict]:
    """Least-squares fit of a polynomial on the given monomials to values, gradients and Hessians.

    Rows are scaled so that each kind of data has unit root-mean-square size,
    and columns by their norms. Returns the polynomial and the fit's
    relative residuals and condition number.
    """
    blocks, targets, kinds = [], [], []
    if values is not None:
        scale = value_weight / max(np.sqrt(np.mean(values**2)), 1e-300)
        blocks.append(scale * monomial_values(exponents, points))
        targets.append(scale * values)
        kinds.append(("values", len(values)))
    if gradients is not None:
        scale = gradient_weight / max(np.sqrt(np.mean(gradients**2)), 1e-300)
        design = monomial_gradients(exponents, points)
        blocks.append(scale * design.reshape(-1, len(exponents)))
        targets.append(scale * gradients.ravel())
        kinds.append(("gradients", gradients.size))
    if hessians is not None:
        scale = hessian_weight / max(np.sqrt(np.mean(hessians**2)), 1e-300)
        n = points.shape[1]
        design = np.zeros((points.shape[0], n, n, len(exponents)))
        for variable in range(n):
            power = exponents[:, variable]
            active = power > 0
            if active.any():
                lowered = exponents[active].copy()
                lowered[:, variable] -= 1
                design[:, variable][:, :, active] = monomial_gradients(lowered, points) * power[active]
        blocks.append(scale * design.reshape(-1, len(exponents)))
        targets.append(scale * hessians.ravel())
        kinds.append(("hessians", hessians.size))
    matrix = np.vstack(blocks)
    target = np.concatenate(targets)
    norms = np.linalg.norm(matrix, axis=0)
    norms[norms == 0.0] = 1.0
    solution, _, rank, singular = np.linalg.lstsq(matrix / norms, target, rcond=None)
    coefficients = solution / norms
    residual = matrix @ coefficients - target
    info = {"rank": int(rank), "unknowns": len(exponents), "condition": float(singular[0] / singular[-1]), "rows": matrix.shape[0]}
    start = 0
    for kind, count in kinds:
        piece = slice(start, start + count)
        info[f"relative_residual_{kind}"] = float(np.linalg.norm(residual[piece]) / max(np.linalg.norm(target[piece]), 1e-300))
        start += count
    return Poly.from_arrays(exponents, coefficients), info


def quadratic_matrix(value: Poly) -> np.ndarray:
    """Symmetric matrix P of the quadratic part x' P x of a polynomial."""
    n = value.n
    out = np.zeros((n, n))
    for key, coefficient in value.part(2).terms.items():
        indices = [i for i, power in enumerate(key) for _ in range(power)]
        i, j = indices
        if i == j:
            out[i, i] = coefficient
        else:
            out[i, j] = out[j, i] = 0.5 * coefficient
    return symmetrize(out)
