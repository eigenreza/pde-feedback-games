# Evaluation rules

The rules on this page were fixed before any result for a game with two different costs was read. They say what is measured, on which data, and what the words in the result statements mean. A rule that was changed later is listed at the end with the reason.

## Fixed in advance

**Model and weights.** The parameters, the actuators and the three sets of effort prices S, L and F of [setting.md](setting.md).

**Dimensions and degrees.** Linear model: n = 4, 8, 16, 32, 64 cosine modes, with results quoted at n = 32 unless a refinement study is shown. Finite-volume check with 64, 128 and 256 cells. Cubic model: n = 4, 8, 12, 16, value functions of degree 4 and laws of degree 3, with degree 6 for small n in the checks of orders.

**Random starts.** Gaussian with variance (1 + k² π²)^(-s) on mode k. Smooth: s = 2. Rough: s = 1. White: s = 0.

**The leader's class of rules.** Gains whose kernel lies in the span of the first m cosine functions, m = 2, 4, 8, 16. The number m stays fixed while n grows. Gains without restriction are the comparison.

**Seeds.** 1001 for training data, 2002 for held-out starts, 3003 for the random starts of a minimization, 4004 for random matrices in tests.

**Held-out starts.** 256 draws from the stated distribution for averages, and 64 for the equilibrium test. A sample average is given with a 95 percent confidence interval, the mean plus or minus 1.96 standard errors.

## Measurements

- Costs come from closed-loop simulation over a horizon long enough that the remaining cost, bounded by the quadratic value of the final state, is below 10⁻¹⁰ of the accumulated cost. For linear feedback laws on the linear model the costs are exact, from Lyapunov equations.
- Residuals of the Hamilton-Jacobi equations are evaluated on held-out points.
- Distances between gains are measured between their kernels in L²(0, 1).
- The work of iterative methods is counted in Riccati solves, Lyapunov solves, trajectories and unknowns. Seconds are not reported as results.

## What the words mean

**"Commitment gains X percent."** X = 100 (J_1 as rival - J_1 committed) / J_1 as rival, for costs averaged over the stated random starts, at a minimizer that met the convergence criterion. The follower's change, 100 (J_2 committed - J_2 as rival) / J_2 as rival, is given next to it every time.

**"A minimizer."** A point where the scaled projected gradient of the leader's averaged cost is at most 10⁻⁸ (1 + |J|). Two minimizers count as the same when their kernels differ by less than 10⁻⁵ in relative L² norm. Starts are those of the protocol in [linear-quadratic.md](linear-quadratic.md). Every distinct minimizer found is reported.

**"The two routes agree."** Taylor and regression coefficients of the same value function differ by at most 10⁻³ in the coefficient norm weighted with the stated radius. In addition the closed-loop costs of the two laws from held-out starts differ by at most one percent of the difference to the quadratic law.

**"An equilibrium to within ε at radius ρ."** For each held-out start x0 on the sphere of radius ρ and each player i,

    ( J_i(pair; x0) - J_i,best(x0) ) / J_i(pair; x0) ≤ ε,

where J_i,best is the cost after player i re-optimizes by open-loop optimal control against the other player's fixed law. The maximum and the median over the starts are reported for several radii, with the fitted power of ρ. The re-optimization does not use the expansion or the regression, so the test does not rely on either route.

**"Open-loop Nash."** The limit of equilibria on finite horizons with zero terminal cost. The horizon is doubled from 5 until both costs and the controls on the first 5 time units change by less than 10⁻⁶ in relative size.

**"The disturbance."** At time 1 the state is bumped by a Gaussian profile centered at ξ = 0.5 with standard deviation 0.05, scaled to half the norm of the starting profile. Costs are compared with and without the bump under each solution concept.

**"All solutions found."** For coupled Riccati equations and for the leader's minimization the number of solutions is not known in advance. A table that says "found" lists every solution the stated search produced. It does not claim that there are no others.

## Tolerances of the tests

| Check | Tolerance |
|---|---|
| eigenvalues of the discretization | 10⁻¹² |
| manufactured solution in time | 10⁻⁸ relative |
| Riccati and Lyapunov residuals | 10⁻⁹ relative |
| Newton iteration against the library solver | 10⁻⁸ relative |
| anchors reproduced by the general code paths | gains 10⁻⁷, costs 10⁻⁸ relative |
| gradients against central differences | 10⁻⁶ relative |
| degree 2 against the Riccati solution | 10⁻⁸ relative |
| integrator of the live site against the Python reference | 10⁻⁹ relative |

## Three kinds of statement

Every claim in the papers and in the README is labeled.

- Proved. A complete proof is in the paper, and every identity or inequality in it has a test on random instances.
- Observed. A computation on the stated models, with the settings given. Nothing is claimed beyond them.
- Conjectured. Stated as open, with the evidence for it.

## Changes after results were seen

- The radii of the equilibrium test were extended from 0.05 to 0.4 up to 1.0 for eight modes and up to 1.6 for four modes. At the small radii the gain from deviating for the laws of degree 3 is below the accuracy of the reference solution, so the fitted power could not be read there.
- The table that compares open-loop and feedback Nash equilibria lists every feedback equilibrium the search found for the weights F, and no longer only the two that alternating replies reach.
- A second measurement of the gain from deviating was added. By the cost identity the gain equals the player's effort price times the integral of the squared difference between its law and its best reply in feedback form, along the closed loop of the pair. The best reply is expanded as the value function of a problem with one controller. No difference of two costs is formed, so gains far below the accuracy of the first measurement are resolved. This measurement relies on an expansion, unlike the first one. It is reported only where two degrees of the reply expansion agree to within 5 percent, and the two measurements are compared start by start where both are available.
- The equilibrium test was extended from the weights S to the three equilibria found for the weights F, and the model with four modes was also started from the profiles of the model with eight modes, because the radius of a start does not mean the same size for different numbers of modes.
- For each polynomial pair at the equilibria for the weights F it is recorded from how many of the 64 starts the closed loop returns to rest.
- A fourth set of weights, S1, was added to the study of commitment. It is S with the price s_1 = 1 on the follower's effort in the leader's cost. A sweep over this price with 16 modes had been seen before the set was added. At s_1 = 1 it showed a change of about 0.7 percent for the leader and 1.8 percent for the follower. The set goes through the same searches, tables and disturbances as S, L and F.
- A second disturbance was added, the same bump centered at ξ = 0.795, the middle of the follower's actuator. It was fixed before any result with it was read.
- The leader's laws are also compared as kernels and mode by mode, and each committed law is evaluated on the ensembles for which it was not chosen. This involves no search and no choice of settings. It was added after the results for S1 had been seen.
- The search for local minimizers of the leader's cost was changed after a first set of lists had been seen. The classes of the leader's law are now searched in growing order, and every point found in one class is one more start in the next class. In the first lists the lowest cost found was not monotone in the class, which cannot be true for nested classes. The change was fixed before the new lists were read. The costs of the points found before are reproduced.
- Every listed minimizer is now checked to second order with a Hessian from differences of the gradient. The end states of runs that met neither stopping rule are stored and counted.
- The descent for the leader's cost has a third outcome besides convergence. It stops when five accepted steps in a row lower the cost by less than 10⁻¹³ (1 + |J|), or when no step is accepted. Such a point is listed as a minimizer only if its scaled gradient is at most 10⁻⁵ (1 + |J|), and it keeps a mark in every table. It is a point where the cost could not be lowered further in floating-point arithmetic. It is not a verified stationary point. This rule was written after such runs had been seen and before a table was made from them. In the tables, rows whose two costs agree to a relative difference of 5 · 10⁻⁵ are joined.
- Three controls were added after the first lists had been seen. The price on the follower's effort is varied with 32 modes (`commit-price`). The search is repeated with two other seeds and with random starts around the zero gain (`commit-starts`). The eigenvalues of the difference between the cost matrices of the committed pair and of the Nash pair are computed, which decides the comparison under a bump of every shape.
- The table of solutions has three more rows: the leader does nothing, the leader uses its own regulator gain, and the committed gain reached from the Nash gain when the leader may use all modes.
