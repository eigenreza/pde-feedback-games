"""Time integration of the reduced model.

The stiff part of the reduced model is diagonal, so it is integrated exactly
and only the remaining terms are approximated. The scheme is the fourth-order
exponential Runge-Kutta method of Cox and Matthews, with the coefficient
functions evaluated by contour integrals as proposed by Kassam and Trefethen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class ExponentialStepper:
    """Fourth-order exponential Runge-Kutta step for x' = lam * x + g(t, x), lam diagonal."""

    step: float
    e_full: np.ndarray
    e_half: np.ndarray
    q: np.ndarray
    f1: np.ndarray
    f2: np.ndarray
    f3: np.ndarray

    @staticmethod
    def build(lam: np.ndarray, step: float, contour_points: int = 32) -> "ExponentialStepper":
        lam = np.asarray(lam, dtype=float)
        z = step * lam
        roots = np.exp(1j * np.pi * (np.arange(contour_points) + 0.5) / contour_points)
        zr = z[:, None] + roots[None, :]
        q = step * np.real(np.mean((np.exp(zr / 2) - 1) / zr, axis=1))
        f1 = step * np.real(np.mean((-4 - zr + np.exp(zr) * (4 - 3 * zr + zr**2)) / zr**3, axis=1))
        f2 = step * np.real(np.mean((2 + zr + np.exp(zr) * (-2 + zr)) / zr**3, axis=1))
        f3 = step * np.real(np.mean((-4 - 3 * zr - zr**2 + np.exp(zr) * (4 - zr)) / zr**3, axis=1))
        return ExponentialStepper(step, np.exp(z), np.exp(z / 2), q, f1, f2, f3)

    def advance(self, g: Callable[[float, np.ndarray], np.ndarray], t: float, x: np.ndarray) -> np.ndarray:
        h = self.step
        g1 = g(t, x)
        a = self.e_half * x + self.q * g1
        g2 = g(t + h / 2, a)
        b = self.e_half * x + self.q * g2
        g3 = g(t + h / 2, b)
        c = self.e_half * a + self.q * (2 * g3 - g1)
        g4 = g(t + h, c)
        return self.e_full * x + self.f1 * g1 + 2 * self.f2 * (g2 + g3) + self.f3 * g4


def integrate(
    lam: np.ndarray,
    g: Callable[[float, np.ndarray], np.ndarray],
    x0: np.ndarray,
    t_end: float,
    step: float,
    record: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Integrate x' = lam * x + g(t, x) from 0 to t_end with a fixed step.

    The number of steps is rounded so that the last step ends at t_end.
    With `record` the times and all states are returned.
    """
    steps = max(1, int(round(t_end / step)))
    stepper = ExponentialStepper.build(lam, t_end / steps)
    x = np.array(x0, dtype=float)
    if record:
        states = np.empty((steps + 1, x.size))
        states[0] = x
    t = 0.0
    for index in range(steps):
        x = stepper.advance(g, t, x)
        t = (index + 1) * stepper.step
        if record:
            states[index + 1] = x
    if record:
        return np.linspace(0.0, t_end, steps + 1), states
    return x


def closed_loop_costs(
    model,
    law1: Callable[[float, np.ndarray], np.ndarray],
    law2: Callable[[float, np.ndarray], np.ndarray],
    running_costs: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    x0: np.ndarray,
    t_end: float,
    step: float,
    kick: tuple[float, np.ndarray] | None = None,
    record: bool = False,
):
    """Simulate the reduced model under two control laws and accumulate both costs.

    `law1(t, x)` and `law2(t, x)` return the control vectors of the players.
    `running_costs(x, u1, u2)` returns the two integrands. The accumulated
    costs are carried as two extra state components, so they are integrated
    with the same order as the state. An optional `kick = (time, vector)`
    adds the vector to the state at the first step boundary at or after the
    given time.
    """
    n = model.n
    lam = np.concatenate([model.eigenvalues, np.zeros(2)])

    def g(t: float, z: np.ndarray) -> np.ndarray:
        x = z[:n]
        u1 = np.atleast_1d(law1(t, x))
        u2 = np.atleast_1d(law2(t, x))
        dx = model.B1 @ u1 + model.B2 @ u2
        if model.kappa != 0.0:
            dx = dx - model.kappa * _cubic(x)
        return np.concatenate([dx, running_costs(x, u1, u2)])

    from .galerkin import cubic_projection as _cubic

    steps = max(1, int(round(t_end / step)))
    stepper = ExponentialStepper.build(lam, t_end / steps)
    z = np.concatenate([np.asarray(x0, dtype=float), np.zeros(2)])
    kicked = kick is None
    history = [z.copy()] if record else None
    for index in range(steps):
        t = index * stepper.step
        if not kicked and t >= kick[0] - 1e-12:
            z[:n] = z[:n] + kick[1]
            kicked = True
        z = stepper.advance(g, t, z)
        if record:
            history.append(z.copy())
    if record:
        return np.linspace(0.0, t_end, steps + 1), np.array(history)
    return z[:n], z[n:]


def linear_flow(matrix: np.ndarray, x0: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Exact solution of x' = matrix @ x at equally spaced times, by the matrix exponential."""
    times = np.asarray(times, dtype=float)
    out = np.empty((times.size, x0.size))
    out[0] = expm(matrix * times[0]) @ x0
    if times.size > 1:
        propagator = expm(matrix * (times[1] - times[0]))
        for index in range(1, times.size):
            out[index] = propagator @ out[index - 1]
    return out
