# Value functions as polynomials

For the cubic model the value functions are no longer quadratic. The project approximates them by polynomials in the reduced coordinates, by two independent routes, and validates both on problems with one controller before any game is computed.

## The problem with one controller

Minimize ∫ ( q(x) + r u² ) dt subject to x' = f(x) + B u, where f and q are polynomials, f(0) = 0 and q starts with a quadratic form. The value function V solves the Hamilton-Jacobi-Bellman equation

    q(x) + ∇V(x) · f(x) - |Bᵀ ∇V(x)|² / (4 r) = 0,

and the optimal feedback is u = -Bᵀ ∇V / (2 r). The problem of one player in a game is of this kind once the other player's polynomial law is built into f.

## Route 1: Taylor expansion

Write V as a sum of homogeneous polynomials V² + V³ + V⁴ + ... The quadratic part is xᵀ P x with P from the Riccati equation. Collecting the terms of degree k in the equation gives, for each k ≥ 3, a linear equation for Vᵏ,

    ∇Vᵏ(x) · A_c x = known terms of degree k,

with A_c the stable closed-loop matrix of the linearization. The operator on the left is the derivative along the linear vector field A_c x. It is invertible on polynomials of every degree because A_c is stable, so each degree costs one sparse linear solve. This is the classical expansion for nonlinear regulators.

For a game the same steps give, at each degree, one linear system for the pair of forms of the two players. Its operator has the two derivatives along A_c on the diagonal and two coupling terms off the diagonal. Whether it is invertible is no longer automatic. The first paper is about this system.

## Route 2: least squares on optimal trajectories

Along an optimal trajectory the costate of Pontryagin's principle equals the gradient of V, and the cost to go equals V. The second derivative of V along the trajectory comes from a matrix Riccati equation for the linearized Hamiltonian system. Sampling many optimal trajectories therefore gives values, gradients and, where wanted, second derivatives of V at many points, and a polynomial is fitted to them by least squares.

Two ways to compute optimal trajectories on the infinite horizon are implemented.

- A two-point boundary value problem on a long horizon, with the Riccati value as the terminal cost.
- Backward integration from a point on the stable manifold of the Hamiltonian system near the origin, where the manifold is known from the Riccati solution.

The basis is the set of monomials of a total degree in a range, or a hyperbolic cross, which keeps the high degrees for few variables at a time.

## A third, independent check in two or three states

A grid solver for the Hamilton-Jacobi-Bellman equation, by policy iteration with upwind differences and Richardson extrapolation of two grids, shares no code with the two routes. It is used on reduced models with two or three states.

## Validation

All of these are tests.

| Statement | Where |
|---|---|
| degree 2 reproduces the Riccati solution of the linear model to rounding | `tests/test_value_function.py` |
| the Taylor polynomial solves the equation up to its degree | `tests/test_value_function.py` |
| costates are gradients and the Riccati sweep gives second derivatives | `tests/test_value_function.py` |
| the two ways to compute optimal trajectories agree | `tests/test_value_function.py` |
| regression and Taylor coefficients agree near the origin for the cubic model | `tests/test_value_function.py` |
| the grid solver agrees with both routes on a stated region | `tests/test_value_function.py` |
| the closed-loop cost of the fitted law is close to the optimal cost from the same starts | `tests/test_value_function.py` |

## Where a polynomial is trusted

A polynomial value function is a local object. Each result states the radius up to which it was tested and how. For the polynomial laws of a feedback Nash pair the test is the equilibrium test of [evaluation.md](evaluation.md). From held-out starts on spheres of several radii, each player re-optimizes by open-loop optimal control against the other player's fixed law, and the possible gain is reported. For the game with one state the exact radius of convergence of the expansion is known and is compared with the radius that the theory guarantees.

## Where this lives in the code

| File | Content |
|---|---|
| `src/pdegames/poly.py` | sparse polynomials, index sets, the derivative along a linear field as a matrix |
| `src/pdegames/valuefn.py` | Taylor expansion and least-squares fits for one controller |
| `src/pdegames/trajectories.py` | optimal trajectories by both routes, second derivatives along them |
| `src/pdegames/gridhjb.py` | the grid solver |
| `src/pdegames/nashtaylor.py` | the coupled expansion for two players, the norm and the weak-coupling condition |
| `src/pdegames/onestate.py` | the game with one state: exact solution, exact radius, guaranteed radius |
