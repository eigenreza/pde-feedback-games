# Setting

This page states the model, the costs and the discretization once. Both papers and the live site use it unchanged.

## The equation

The state is a temperature y(ξ, t) along a rod, 0 < ξ < 1, t > 0. It obeys

    y_t = d y_ξξ + γ y - κ y³ + b1(ξ) u1(t) + b2(ξ) u2(t),

with no heat flow through the two ends (homogeneous Neumann conditions) and a given starting profile y(ξ, 0) = y0(ξ).

| Symbol | Meaning | Value |
|---|---|---|
| d | diffusion coefficient (`nu` in the code) | 0.1 |
| γ | growth rate of the reaction term | 2 |
| κ | strength of the cubic term | 0 (linear model) or 1 (cubic model) |
| b1 | shape of the first player's actuator | smoothed indicator of (0.08, 0.38) |
| b2 | shape of the second player's actuator | smoothed indicator of (0.68, 0.91) |

The rod heats itself where it is warm. Without control, the cosine mode k grows or decays at the rate γ - d k² π². With the values above the rates are 2.00, 1.01, -1.95 and -6.88 for k = 0, 1, 2, 3, so two modes are unstable and the rest decay. The cubic term opposes large temperatures. With κ = 1 a warm rod does not grow without bound, and the uniform temperatures √2 and -√2 are stable rest states.

Each player has one scalar control and pushes on a stretch of the rod. Player 1 acts on the left and player 2 on the right. The two stretches are disjoint and are not mirror images of each other. Neither is centered at a zero of a low cosine mode, so each player acts on each of the first 16 modes. A test checks this. The edges of the indicator functions are smoothed by letting the heat equation act on them for the time τ = 0.002, which multiplies the k-th cosine coefficient by exp(-τ k² π²). Actuators that act on a stretch of the rod give bounded control operators. Control through the ends of the rod is not treated.

## The players and their costs

Player 1 is the leader where a leader exists, and Blue on the live site. Player 2 is the follower, and Orange on the live site. For i = 1, 2 and j the other player, player i pays

    J_i = ∫ ( ‖C_i y(t)‖² + r_i u_i(t)² + s_i u_j(t)² ) dt,

integrated over all t > 0. Costs carry no factor one half.

- C_1 is the identity, so player 1 pays for the temperature on the whole rod.
- C_2 restricts to the right half (1/2, 1), so player 2 pays for the temperature there and nowhere else.
- r_i is the price of player i's own effort.
- s_i lets player i pay for the other player's effort. It is zero unless a page or a table says otherwise.

Three sets of effort prices are fixed for all computations.

| Name | r1 | r2 | In words |
|---|---|---|---|
| S | 1 | 1 | equal effort prices |
| L | 10 | 1 | effort is expensive for player 1 |
| F | 1 | 10 | effort is expensive for player 2 |

The study of commitment uses a fourth set, S1. It is S with s_1 = 1, so the leader pays for the follower's effort at the follower's own price.

## The reduced model

The temperature is expanded in the cosine functions

    φ_0(ξ) = 1,   φ_k(ξ) = √2 cos(k π ξ),  k ≥ 1,

which are orthonormal in L²(0, 1) and diagonalize the linear part of the equation. With the first n of them, the vector x of coefficients obeys

    x' = A x - κ N(x) + B1 u1 + B2 u2.

A is diagonal with the entries γ - d k² π². N(x) is the exact projection of y³ onto the first n functions. Integrals of products of four cosines are known in closed form, so the reduced model is a system of polynomial differential equations with no quadrature error. B_i holds the cosine coefficients of b_i. The costs become

    J_i = ∫ ( xᵀ Q_i x + r_i u_i² + s_i u_j² ) dt,

with Q_1 the identity and Q_2 the matrix of the integrals of φ_i φ_j over (1/2, 1). Q_2 is positive definite but close to singular. Its smallest eigenvalue falls quickly as n grows, since a function can be small on the right half without being small on the rod.

Every statement in the papers is about these reduced models. The number of modes goes up to 64 for the linear model and up to 16 for the cubic model with polynomial value functions. How results behave as n grows is reported as observed.

## A second discretization as a check

For the linear model there is a finite-volume discretization on N equal cells that shares no code with the cosine basis. Feedback gains from the two models are compared as kernels, that is as functions k(ξ) with u = -∫ k(ξ) y(ξ) dξ, in the norm of L²(0, 1).

## Random and fixed starting profiles

Averages are taken over starting profiles drawn from a Gaussian distribution with mean zero and independent cosine coefficients. The variance of coefficient k is (1 + k² π²)^(-s).

| Name | s | In words |
|---|---|---|
| smooth | 2 | nearly all variance in the first two modes |
| rough | 1 | variance decays slowly with k |
| white | 0 | the same variance on every mode |

Four fixed profiles serve the tables and the live site.

| Name | Profile |
|---|---|
| One hump | exp(-((ξ - 0.5) / 0.15)²) |
| Two humps | exp(-((ξ - 0.25) / 0.1)²) - exp(-((ξ - 0.75) / 0.1)²) |
| Tilt | ξ - 0.5 |
| Ripple | 0.5 cos(5 π ξ) |

## Where this lives in the code

| File | Content |
|---|---|
| `src/pdegames/galerkin.py` | cosine basis, actuator shapes, the exact cubic term, state weights, starting profiles |
| `src/pdegames/fd.py` | the finite-volume model |
| `src/pdegames/simulate.py` | time integration that treats the linear part exactly |
| `tests/test_discretization.py` | eigenvalues, the exact cubic term, a manufactured solution in time, both players acting on every low mode |
| `tests/test_refinement.py` | gains as kernels as n grows, and against the finite-volume model |
