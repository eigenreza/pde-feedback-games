"""Optimal trajectories of one controller on the infinite horizon.

For the problem of `valuefn.ControlProblem` the Hamiltonian is

    H(x, p) = q(x) + p . f(x) - |B' p|^2 / (4 r),

an optimal trajectory satisfies x' = H_p, p' = -H_x, and along it the
costate p equals the gradient of the value function. Two routes to such
trajectories are provided: a two-point boundary value problem on a long
horizon with the Riccati terminal cost, and backward integration from the
linear approximation of the stable manifold near the origin. The second
derivative of the value function along a trajectory is obtained from the
matrix Riccati equation of the linearized Hamiltonian system.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp

from .riccati import care, symmetrize
from .valuefn import ControlProblem


class TrajectoryFailure(Exception):
    """The boundary value solver did not reach its tolerance."""


@dataclass(frozen=True)
class OptimalTrajectory:
    """Samples of an optimal trajectory: times, states, costates and cost to go."""

    times: np.ndarray
    states: np.ndarray
    costates: np.ndarray
    cost_to_go: np.ndarray
    controls: np.ndarray
    residual: float
    interpolant: object = None

    @property
    def value(self) -> float:
        return float(self.cost_to_go[0])

    @property
    def gradient(self) -> np.ndarray:
        return self.costates[0]


def _hamiltonian_field(problem: ControlProblem):
    n = problem.n
    s = problem.B @ problem.B.T / (2.0 * problem.r)

    def field(t, y):
        single = y.ndim == 1
        y2 = y.reshape(y.shape[0], -1)
        x, p = y2[:n].T, y2[n : 2 * n].T
        dx = problem.drift(x) - p @ s
        dp = -problem.state_cost_gradient(x) - np.einsum("kji,kj->ki", problem.jacobians(x), p)
        dc = -(problem.state_cost(x) + 0.5 * np.einsum("ki,ij,kj->k", p, s, p))
        out = np.vstack([dx.T, dp.T, dc[None, :]])
        return out[:, 0] if single else out

    def jacobian(t, y):
        y2 = y.reshape(y.shape[0], -1)
        m = y2.shape[1]
        out = np.zeros((2 * n + 1, 2 * n + 1, m))
        x, p = y2[:n].T, y2[n : 2 * n].T
        grad_q = problem.state_cost_gradient(x)
        df = problem.jacobians(x)
        out[:n, :n, :] = np.moveaxis(df, 0, 2)
        out[:n, n : 2 * n, :] = -s[:, :, None]
        out[n : 2 * n, :n, :] = -np.moveaxis(problem.state_cost_hessians(x) + problem.curvatures(x, p), 0, 2)
        out[n : 2 * n, n : 2 * n, :] = -np.moveaxis(df.transpose(0, 2, 1), 0, 2)
        out[2 * n, :n, :] = -grad_q.T
        out[2 * n, n : 2 * n, :] = -(p @ s).T
        return out

    return field, jacobian


def _linear_guess(problem: ControlProblem, p_matrix: np.ndarray, x0: np.ndarray, horizon: float, mesh: np.ndarray):
    """States under the linear Riccati feedback, as a first guess for the boundary value problem."""
    gain = problem.B.T @ p_matrix / problem.r

    def closed(t, x):
        return problem.drift(x[None, :])[0] - problem.B @ (gain @ x)

    def closed_jacobian(t, x):
        return problem.jacobian(x) - problem.B @ gain

    run = solve_ivp(closed, (0.0, horizon), x0, method="Radau", jac=closed_jacobian, t_eval=mesh, rtol=1e-8, atol=1e-12)
    if not run.success or run.y.shape[1] != len(mesh):
        raise TrajectoryFailure("the linear feedback does not carry this initial state to the horizon")
    return run.y


def default_mesh(horizon: float, nodes: int = 61, grading: float = 6.0) -> np.ndarray:
    """Mesh on [0, horizon] that is fine near time zero, where the fast modes decay."""
    s = np.linspace(0.0, 1.0, nodes)
    mesh = horizon * np.expm1(grading * s) / np.expm1(grading)
    mesh[-1] = horizon
    return mesh


def solve_optimal(
    problem: ControlProblem,
    x0: np.ndarray,
    horizon: float,
    p_matrix: np.ndarray | None = None,
    tol: float = 1e-8,
    nodes: int = 61,
    max_nodes: int = 20000,
    guess: tuple[np.ndarray, np.ndarray] | None = None,
) -> OptimalTrajectory:
    """Optimal trajectory from x0 on [0, horizon] with terminal cost x' P x.

    P is the Riccati solution of the linearization unless given. The cost to
    go is carried as an extra unknown with the terminal condition
    c(T) = x(T)' P x(T), so that the value at every mesh point comes with the
    accuracy of the collocation.
    """
    n = problem.n
    if p_matrix is None:
        p_matrix = care(problem.A(), problem.B, problem.Q(), problem.r)
    x0 = np.asarray(x0, dtype=float)
    field, jacobian = _hamiltonian_field(problem)

    def boundary(ya, yb):
        xb = yb[:n]
        return np.concatenate([ya[:n] - x0, yb[n : 2 * n] - 2.0 * p_matrix @ xb, [yb[2 * n] - xb @ p_matrix @ xb]])

    def boundary_jacobian(ya, yb):
        da = np.zeros((2 * n + 1, 2 * n + 1))
        db = np.zeros((2 * n + 1, 2 * n + 1))
        da[:n, :n] = np.eye(n)
        db[n : 2 * n, :n] = -2.0 * p_matrix
        db[n : 2 * n, n : 2 * n] = np.eye(n)
        db[2 * n, :n] = -2.0 * p_matrix @ yb[:n]
        db[2 * n, 2 * n] = 1.0
        return da, db

    if guess is None:
        mesh = default_mesh(horizon, nodes)
        states = _linear_guess(problem, p_matrix, x0, horizon, mesh)
    else:
        mesh, states = guess
    costates = 2.0 * p_matrix @ states
    cost = np.einsum("ik,ik->k", states, p_matrix @ states)
    start = np.vstack([states, costates, cost[None, :]])
    solution = solve_bvp(field, boundary, mesh, start, fun_jac=jacobian, bc_jac=boundary_jacobian, tol=tol, max_nodes=max_nodes)
    if not solution.success:
        raise TrajectoryFailure(solution.message)
    x = solution.y[:n].T
    p = solution.y[n : 2 * n].T
    return OptimalTrajectory(
        times=solution.x,
        states=x,
        costates=p,
        cost_to_go=solution.y[2 * n],
        controls=-p @ problem.B / (2.0 * problem.r),
        residual=float(np.max(solution.rms_residuals)),
        interpolant=solution.sol,
    )


def horizon_for(problem: ControlProblem, p_matrix: np.ndarray, decades: float = 6.0) -> float:
    """Horizon after which the slowest closed-loop mode of the linearization has decayed by the given decades."""
    closed = problem.A() - problem.B @ problem.B.T @ p_matrix / problem.r
    rate = -np.max(np.linalg.eigvals(closed).real)
    return float(decades * np.log(10.0) / rate)


def value_hessians(problem: ControlProblem, trajectory: OptimalTrajectory, p_matrix: np.ndarray, at: np.ndarray | None = None) -> np.ndarray:
    """Second derivative of the value function at points of an optimal trajectory.

    With W the Hessian of the value function along the trajectory and s the
    time to go,

        dW/ds = q_xx + sum_l p_l f_l,xx + Df' W + W Df - W B B' W / (2 r),

    with W = 2 P at s = 0. The equation is stable in this direction.
    """
    n = problem.n
    horizon = trajectory.times[-1]
    times = trajectory.times if at is None else np.asarray(at, dtype=float)
    s_matrix = problem.B @ problem.B.T / (2.0 * problem.r)

    def rhs(s, w_flat):
        w = w_flat.reshape(n, n)
        y = trajectory.interpolant(horizon - s)
        x, p = y[:n], y[n : 2 * n]
        df = problem.jacobian(x)
        out = problem.state_cost_hessian(x) + problem.curvature(x, p) + df.T @ w + w @ df - w @ s_matrix @ w
        return symmetrize(out).ravel()

    to_go = horizon - times
    order = np.argsort(to_go)
    run = solve_ivp(rhs, (0.0, horizon), (2.0 * p_matrix).ravel(), method="LSODA", t_eval=to_go[order], rtol=1e-9, atol=1e-11)
    if not run.success:
        raise TrajectoryFailure(run.message)
    out = np.empty((len(times), n, n))
    out[order] = run.y.T.reshape(-1, n, n)
    return out


def backward_from_manifold(
    problem: ControlProblem,
    p_matrix: np.ndarray,
    endpoint: np.ndarray,
    radius: float,
    max_time: float = 50.0,
    samples: int = 200,
) -> OptimalTrajectory:
    """Trajectory on the stable manifold that ends at a small state, integrated backward in time.

    The endpoint must be small enough for the linear approximation p = 2 P x
    of the manifold to hold there. Integration stops when the state leaves
    the ball of the given radius or at max_time. The returned samples are
    ordered forward in time.
    """
    n = problem.n
    field, jacobian = _hamiltonian_field(problem)
    endpoint = np.asarray(endpoint, dtype=float)
    start = np.concatenate([endpoint, 2.0 * p_matrix @ endpoint, [endpoint @ p_matrix @ endpoint]])

    def reversed_field(s, y):
        return -field(s, y)

    def reversed_jacobian(s, y):
        return -jacobian(s, y)[:, :, 0]

    def leaves(s, y):
        return np.linalg.norm(y[:n]) - radius

    leaves.terminal = True
    run = solve_ivp(reversed_field, (0.0, max_time), start, method="Radau", jac=reversed_jacobian, events=leaves, dense_output=True, rtol=1e-10, atol=1e-13)
    if run.status < 0:
        raise TrajectoryFailure(run.message)
    span = run.t[-1]
    back = np.linspace(span, 0.0, samples)
    y = run.sol(back)
    x, p = y[:n].T, y[n : 2 * n].T
    return OptimalTrajectory(
        times=span - back,
        states=x,
        costates=p,
        cost_to_go=y[2 * n],
        controls=-p @ problem.B / (2.0 * problem.r),
        residual=float("nan"),
    )


def collect(
    problem: ControlProblem,
    initial_states: np.ndarray,
    horizon: float,
    p_matrix: np.ndarray | None = None,
    min_norm: float = 0.0,
    per_trajectory: int | None = None,
    tol: float = 1e-8,
) -> dict:
    """Values and gradients of the value function along optimal trajectories from the given initial states.

    Returns the sample points with their values and gradients, the values
    and gradients at the initial states alone, and the list of initial
    states for which the solver failed. Points with norm below `min_norm`
    are left out, and `per_trajectory` limits the points taken from one
    trajectory (spread evenly over its mesh).
    """
    if p_matrix is None:
        p_matrix = care(problem.A(), problem.B, problem.Q(), problem.r)
    points, values, gradients, first_values, first_gradients, done, failed = [], [], [], [], [], [], []
    for index, x0 in enumerate(np.atleast_2d(initial_states)):
        try:
            trajectory = solve_optimal(problem, x0, horizon, p_matrix, tol=tol)
        except TrajectoryFailure:
            failed.append(index)
            continue
        keep = np.flatnonzero(np.linalg.norm(trajectory.states, axis=1) >= min_norm)
        if per_trajectory is not None and len(keep) > per_trajectory:
            keep = keep[np.unique(np.round(np.linspace(0, len(keep) - 1, per_trajectory)).astype(int))]
        points.append(trajectory.states[keep])
        values.append(trajectory.cost_to_go[keep])
        gradients.append(trajectory.costates[keep])
        first_values.append(trajectory.value)
        first_gradients.append(trajectory.gradient)
        done.append(index)
    return {
        "points": np.vstack(points),
        "values": np.concatenate(values),
        "gradients": np.vstack(gradients),
        "initial_values": np.array(first_values),
        "initial_gradients": np.array(first_gradients),
        "solved": np.array(done, dtype=int),
        "failed": np.array(failed, dtype=int),
    }


def closed_loop_cost(
    problem: ControlProblem,
    law,
    x0: np.ndarray,
    horizon: float,
    p_matrix: np.ndarray | None = None,
    escape_radius: float = 1e3,
) -> float:
    """Cost of a feedback law from x0: the integral up to the horizon plus the quadratic tail x(T)' P x(T).

    `law(x)` returns the control vector at one state. Returns infinity when
    the state leaves the ball of the given radius, which is how a law that
    does not stabilize from x0 shows.
    """
    n = problem.n
    if p_matrix is None:
        p_matrix = care(problem.A(), problem.B, problem.Q(), problem.r)

    def field(t, z):
        x = z[:n]
        u = np.atleast_1d(law(x))
        dx = problem.drift(x[None, :])[0] + problem.B @ u
        return np.concatenate([dx, [problem.state_cost(x[None, :])[0] + problem.r * float(u @ u)]])

    def escapes(t, z):
        return np.linalg.norm(z[:n]) - escape_radius

    escapes.terminal = True
    run = solve_ivp(field, (0.0, horizon), np.concatenate([np.asarray(x0, dtype=float), [0.0]]), method="LSODA", events=escapes, rtol=1e-10, atol=1e-13)
    if run.status != 0:
        return float("inf")
    end = run.y[:n, -1]
    return float(run.y[n, -1] + end @ p_matrix @ end)


def polynomial_errors(problem: ControlProblem, value, states: np.ndarray, horizon: float, p_matrix: np.ndarray | None = None, tol: float = 1e-8) -> dict:
    """Relative errors of a polynomial value function and of its gradient at the given states.

    The reference is the optimal trajectory from each state. This is the
    measurement behind every statement about the region on which a
    polynomial is trusted: the states are drawn at a stated scale and the
    largest errors are reported.
    """
    if p_matrix is None:
        p_matrix = care(problem.A(), problem.B, problem.Q(), problem.r)
    gradient = value.gradient()
    value_errors, gradient_errors = [], []
    for x in np.atleast_2d(states):
        reference = solve_optimal(problem, x, horizon, p_matrix, tol=tol)
        value_errors.append(abs(float(value(x)) - reference.value) / reference.value)
        estimate = np.array([float(component(x)) for component in gradient])
        gradient_errors.append(np.linalg.norm(estimate - reference.gradient) / np.linalg.norm(reference.gradient))
    return {"value": np.array(value_errors), "gradient": np.array(gradient_errors)}
