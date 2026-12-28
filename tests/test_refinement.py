"""Refinement of the linear model: feedback gains as kernels, and the grid cross-check.

The gains of one controller and of the team are computed for increasing
numbers of modes and compared as kernels in L2. Because the basis is
orthonormal, the L2 distance of two kernels is the Euclidean distance of
their gain rows after padding with zeros. The same gains are computed on a
finite-volume grid, which shares no basis with the spectral model.
"""

import numpy as np
import pytest

from pdegames import fd, galerkin, games, riccati


def anchor_gains(game):
    pair, _ = games.team(game)
    return {"regulator": games.single_controller(game).K1, "team leader": pair.K1, "team follower": pair.K2}


def padded(gain, n):
    out = np.zeros((gain.shape[0], n))
    out[:, : gain.shape[1]] = gain
    return out


@pytest.fixture(scope="module")
def spectral():
    return {n: anchor_gains(games.model_game(n, weights="S")) for n in (4, 8, 16, 32, 64, 128)}


@pytest.mark.parametrize("n", [64, 128])
def test_riccati_solver_stays_accurate_for_many_modes(n):
    game = games.model_game(n, weights="S")
    for b, q in ((game.B1, game.Q1), (game.B2, game.Q2), (np.hstack([game.B1, game.B2]), game.Q1 + game.Q2)):
        p = riccati.care(game.A, b, q, 1.0)
        assert riccati.riccati_residual(game.A, b, q, 1.0, p) < 1e-10
        assert riccati.is_stable(game.A - b @ b.T @ p)
        assert np.linalg.eigvalsh(p).min() > -1e-10


def test_gains_converge_as_kernels(spectral):
    reference = spectral[128]
    errors = {
        name: np.array([np.linalg.norm(padded(spectral[n][name], 128) - reference[name]) / np.linalg.norm(reference[name]) for n in (4, 8, 16, 32, 64)])
        for name in reference
    }
    # State weight equal to the identity: the kernel is smooth and the error falls faster than any power seen here.
    assert errors["regulator"][2] < 1e-6 and errors["regulator"][3] < 1e-9
    # The team weighs the state on half of the domain. The jump of that weight limits the rate to about 5/2.
    for name in ("team leader", "team follower"):
        assert np.all(np.diff(errors[name]) < 0)
        rate = np.log2(errors[name][2] / errors[name][3])
        assert 2.0 < rate < 3.3
        assert errors[name][4] < 1e-6


@pytest.mark.parametrize("name", ["regulator", "team leader", "team follower"])
def test_grid_model_gives_the_same_kernels(spectral, name):
    errors = []
    for cells in (64, 128):
        grid = fd.make_grid_model(cells)
        game = games.Game(grid.A, grid.B1, grid.B2, grid.Q1, grid.Q2, 1.0, 1.0, 0.0, 0.0)
        on_grid = grid.kernel(anchor_gains(game)[name])[0]
        centers = (np.arange(cells) + 0.5) / cells
        exact = galerkin.kernel(spectral[128][name], centers)[0]
        errors.append(np.sqrt(np.mean((on_grid - exact) ** 2) / np.mean(exact**2)))
    assert errors[0] < 1e-3
    # Second order in the cell width, or slightly better: halving the cells divides the error by four to six.
    assert 3.3 < errors[0] / errors[1] < 6.5
