"""Checks of the spectral model, the grid model and the time integrator."""

import numpy as np
import pytest
from scipy.integrate import quad

from pdegames import fd, galerkin, simulate


def test_basis_is_orthonormal():
    points = (np.arange(4000) + 0.5) / 4000
    values = galerkin.basis(12, points)
    assert np.allclose(values.T @ values / points.size, np.eye(12), atol=1e-12)


def test_eigenvalues_match_the_differential_operator():
    n, nu, gamma = 10, 0.1, 2.0
    eigenvalues = galerkin.linear_eigenvalues(n, nu, gamma)
    x = np.linspace(0.05, 0.95, 7)
    step = 1e-4
    for k in range(n):
        phi = lambda s: galerkin.basis(n, s)[:, k]
        second = (phi(x + step) - 2 * phi(x) + phi(x - step)) / step**2
        assert np.allclose(nu * second + gamma * phi(x), eigenvalues[k] * phi(x), atol=1e-3)
    assert np.allclose(eigenvalues[:4], [2.0, 2.0 - 0.1 * np.pi**2, 2.0 - 0.4 * np.pi**2, 2.0 - 0.9 * np.pi**2], atol=1e-12)
    assert np.sum(eigenvalues > 0) == 2


def test_indicator_coefficients_against_quadrature():
    n, a, b = 9, 0.08, 0.38
    coefficients = galerkin.indicator_coefficients(n, a, b)
    for k in range(n):
        reference, _ = quad(lambda s: galerkin.basis(n, s)[0, k], a, b, epsabs=1e-13)
        assert abs(coefficients[k] - reference) < 1e-11


def test_gram_matrix_against_quadrature():
    n, a, b = 6, 0.5, 1.0
    gram = galerkin.gram_on_interval(n, a, b)
    for i in range(n):
        for j in range(n):
            reference, _ = quad(lambda s: galerkin.basis(n, s)[0, i] * galerkin.basis(n, s)[0, j], a, b, epsabs=1e-13)
            assert abs(gram[i, j] - reference) < 1e-11
    assert np.allclose(galerkin.gram_on_interval(n, 0.0, 1.0), np.eye(n), atol=1e-13)


def test_quartic_tensor_against_quadrature_and_fast_projection():
    n = 5
    tensor = galerkin.quartic_tensor(n)
    rng = np.random.default_rng(4004)
    for _ in range(12):
        l, i, j, k = rng.integers(0, n, size=4)
        reference, _ = quad(lambda s: np.prod(galerkin.basis(n, s)[0, [l, i, j, k]]), 0, 1, epsabs=1e-13)
        assert abs(tensor[l, i, j, k] - reference) < 1e-10
    x = rng.standard_normal(n)
    by_tensor = np.einsum("lijk,i,j,k->l", tensor, x, x, x)
    assert np.allclose(galerkin.cubic_projection(x), by_tensor, atol=1e-12)


def test_every_low_mode_is_reached_by_both_actuators():
    """Neither interval is placed where a low mode integrates to zero."""
    k = np.arange(1, 16)
    envelope = np.sqrt(2.0) / (np.pi * k)
    for interval in ((0.08, 0.38), (0.68, 0.91)):
        coefficients = galerkin.indicator_coefficients(16, *interval)
        assert abs(coefficients[0]) > 0.2
        assert np.min(np.abs(coefficients[1:]) / envelope) > 0.1
    model = galerkin.make_model(16)
    assert np.all(model.B1 != 0) and np.all(model.B2 != 0)
    assert list(model.unstable_modes()) == [0, 1]


def test_integrator_reproduces_a_manufactured_solution():
    """The cubic model with a forcing chosen so that the exact solution is known."""
    n = 6
    model = galerkin.make_model(n, kappa=1.0)
    k = np.arange(n)

    def exact(t):
        return np.sin(t + k) / (1.0 + k) ** 2

    def forcing(t):
        derivative = np.cos(t + k) / (1.0 + k) ** 2
        return derivative - model.eigenvalues * exact(t) + galerkin.cubic_projection(exact(t))

    def g(t, x):
        return -galerkin.cubic_projection(x) + forcing(t)

    errors = []
    for step in (0.04, 0.02, 0.01):
        end = simulate.integrate(model.eigenvalues, g, exact(0.0), 1.0, step)
        errors.append(np.linalg.norm(end - exact(1.0)) / np.linalg.norm(exact(1.0)))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert errors[-1] < 1e-8
    assert np.all(orders > 3.5)


def test_integrator_matches_matrix_exponential_for_a_linear_closed_loop():
    n = 8
    model = galerkin.make_model(n)
    gain = np.full((1, n), 0.5) / (1 + np.arange(n))
    gain[0, :2] = 6.0
    closed = model.A - model.B1 @ gain
    x0 = galerkin.profile_coefficients(n, "one-hump")
    reference = simulate.linear_flow(closed, x0, np.array([0.0, 2.0]))[-1]
    end = simulate.integrate(model.eigenvalues, lambda t, x: -(model.B1 @ (gain @ x)), x0, 2.0, 0.01)
    assert np.linalg.norm(end - reference) < 1e-8 * max(1.0, np.linalg.norm(reference))


def test_grid_model_spectrum_converges_to_the_spectral_one():
    exact = galerkin.linear_eigenvalues(4, 0.1, 2.0)
    errors = []
    for cells in (64, 128):
        grid = fd.make_grid_model(cells)
        eigenvalues = np.sort(np.linalg.eigvalsh(grid.A))[::-1][:4]
        errors.append(np.max(np.abs(eigenvalues - exact)))
    assert errors[1] < errors[0] / 3.5
    assert errors[1] < 5e-3


def test_profiles_exist():
    for name in ("one-hump", "two-humps", "tilt", "ripple"):
        assert np.all(np.isfinite(galerkin.profile_coefficients(8, name)))
    with pytest.raises(ValueError):
        galerkin.profile_coefficients(8, "other")
