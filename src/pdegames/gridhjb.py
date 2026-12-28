"""Grid solver for the Hamilton-Jacobi-Bellman equation of one controller in two or three states.

The stationary equation q + grad V . (f + B u) + r |u|^2 = 0 with
u = -B' grad V / (2 r) is solved on a box by policy iteration. For a fixed
feedback the linear transport equation is discretized with first-order
upwind differences, which gives a sparse system with a monotone matrix;
the feedback is then updated from central differences of the value. The
value is pinned to zero at the origin, which is a grid node. The scheme is
first order in the mesh width, so two grids can be combined by Richardson
extrapolation.

This solver shares no code with the Taylor expansion or with the
trajectory solver and serves as an independent check on small models.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

from .riccati import care
from .valuefn import ControlProblem


@dataclass(frozen=True)
class GridValue:
    """Value function on a tensor grid."""

    axis: np.ndarray
    values: np.ndarray
    iterations: int
    last_change: float
    clipped_nodes: int

    def __call__(self, points: np.ndarray) -> np.ndarray:
        d = self.values.ndim
        interpolant = RegularGridInterpolator((self.axis,) * d, self.values, method="cubic" if d == 2 else "linear")
        return interpolant(np.atleast_2d(points))


def _gradient(values: np.ndarray, h: float) -> np.ndarray:
    """Central differences in the interior and one-sided differences on the boundary; last axis indexes the direction."""
    return np.stack(np.gradient(values, h, edge_order=2), axis=-1)


def solve_on_grid(
    problem: ControlProblem,
    half_width: float,
    cells_per_side: int,
    max_iterations: int = 60,
    tol: float = 1e-9,
    damping: float = 1.0,
    start: np.ndarray | None = None,
) -> GridValue:
    """Solve the equation on the box [-half_width, half_width]^d with 2 * cells_per_side + 1 nodes per axis."""
    d = problem.n
    if d not in (2, 3):
        raise ValueError("the grid solver is meant for two or three states")
    count = 2 * cells_per_side + 1
    axis = np.linspace(-half_width, half_width, count)
    h = axis[1] - axis[0]
    mesh = np.stack(np.meshgrid(*([axis] * d), indexing="ij"), axis=-1)
    points = mesh.reshape(-1, d)
    total = points.shape[0]
    drift = problem.drift(points)
    state_cost = problem.state_cost(points)
    shape = (count,) * d
    index = np.arange(total).reshape(shape)
    origin = int(index[(cells_per_side,) * d])
    strides = [int(np.prod(shape[axis_index + 1 :])) for axis_index in range(d)]
    coordinates = np.stack(np.unravel_index(np.arange(total), shape), axis=-1)

    if start is None:
        p_matrix = care(problem.A(), problem.B, problem.Q(), problem.r)
        control = -(points @ p_matrix) @ problem.B / problem.r
    else:
        control = start.reshape(total, -1)

    values = np.zeros(total)
    change = np.inf
    clipped = 0
    for iteration in range(1, max_iterations + 1):
        field = drift + control @ problem.B.T
        cost = state_cost + problem.r * np.sum(control**2, axis=1)
        rows, cols, entries = [], [], []
        diagonal = np.zeros(total)
        clipped = 0
        for axis_index in range(d):
            speed = field[:, axis_index]
            forward = speed > 0
            neighbor = np.arange(total) + np.where(forward, strides[axis_index], -strides[axis_index])
            outside = np.where(forward, coordinates[:, axis_index] == count - 1, coordinates[:, axis_index] == 0) & (speed != 0)
            clipped += int(outside.sum())
            weight = np.abs(speed) / h
            weight[outside] = 0.0
            active = weight > 0
            diagonal += weight
            rows.append(np.flatnonzero(active))
            cols.append(neighbor[active])
            entries.append(-weight[active])
        rows.append(np.arange(total))
        cols.append(np.arange(total))
        entries.append(diagonal)
        matrix = sparse.csr_matrix((np.concatenate(entries), (np.concatenate(rows), np.concatenate(cols))), shape=(total, total)).tolil()
        matrix.rows[origin] = [origin]
        matrix.data[origin] = [1.0]
        rhs = cost.copy()
        rhs[origin] = 0.0
        new_values = spsolve(matrix.tocsc(), rhs)
        change = float(np.max(np.abs(new_values - values)) / max(np.max(np.abs(new_values)), 1e-300))
        values = new_values
        gradient = _gradient(values.reshape(shape), h).reshape(total, d)
        update = -gradient @ problem.B / (2.0 * problem.r)
        control = (1.0 - damping) * control + damping * update
        if change < tol:
            break
    return GridValue(axis=axis, values=values.reshape(shape), iterations=iteration, last_change=change, clipped_nodes=clipped)


def extrapolated(coarse: GridValue, fine: GridValue, points: np.ndarray) -> np.ndarray:
    """Richardson extrapolation of two first-order solutions whose mesh widths differ by a factor of two."""
    return 2.0 * fine(points) - coarse(points)
