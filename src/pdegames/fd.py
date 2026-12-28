"""Finite-volume model of the linear equation, independent of the cosine basis.

The interval (0, 1) is divided into N cells of width h = 1 / N. The unknowns
are the cell averages of y, scaled by sqrt(h) so that the Euclidean inner
product of two state vectors approximates the L2 inner product of the two
functions. The Neumann condition is imposed by a zero flux through the two
end faces. This model serves as a cross-check of the spectral model: gains
from both are compared as kernels along the interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class GridModel:
    """Linear model z' = A z + B1 u1 + B2 u2 on N cells, with z = sqrt(h) * cell averages."""

    cells: int
    A: np.ndarray
    B1: np.ndarray
    B2: np.ndarray
    Q1: np.ndarray
    Q2: np.ndarray

    @property
    def centers(self) -> np.ndarray:
        return (np.arange(self.cells) + 0.5) / self.cells

    def kernel(self, gain: np.ndarray) -> np.ndarray:
        """Kernel values at the cell centers of a gain that acts on z."""
        return np.atleast_2d(gain) * np.sqrt(self.cells)


def neumann_laplacian(cells: int) -> np.ndarray:
    """Second-difference matrix with zero flux at both ends, for cell averages."""
    h = 1.0 / cells
    lap = -2.0 * np.eye(cells) + np.eye(cells, k=1) + np.eye(cells, k=-1)
    lap[0, 0] = -1.0
    lap[-1, -1] = -1.0
    return lap / h**2


def _cell_fraction(cells: int, a: float, b: float) -> np.ndarray:
    """Fraction of each cell that lies inside (a, b)."""
    edges = np.arange(cells + 1) / cells
    overlap = np.minimum(edges[1:], b) - np.maximum(edges[:-1], a)
    return np.clip(overlap, 0.0, None) * cells


def make_grid_model(
    cells: int,
    nu: float = 0.1,
    gamma: float = 2.0,
    leader_interval: tuple[float, float] = (0.08, 0.38),
    follower_interval: tuple[float, float] = (0.68, 0.91),
    tau: float = 0.002,
    follower_region: tuple[float, float] = (0.5, 1.0),
) -> GridModel:
    """Build the grid model with the same data as the spectral model."""
    lap = neumann_laplacian(cells)
    smoother = expm(tau * lap) if tau > 0 else np.eye(cells)
    h = 1.0 / cells
    b1 = smoother @ _cell_fraction(cells, *leader_interval)
    b2 = smoother @ _cell_fraction(cells, *follower_interval)
    return GridModel(
        cells=cells,
        A=nu * lap + gamma * np.eye(cells),
        B1=(np.sqrt(h) * b1).reshape(cells, 1),
        B2=(np.sqrt(h) * b2).reshape(cells, 1),
        Q1=np.eye(cells),
        Q2=np.diag(_cell_fraction(cells, *follower_region)),
    )
