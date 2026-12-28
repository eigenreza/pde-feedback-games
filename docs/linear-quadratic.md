# The linear-quadratic layer

For the linear model every solution concept reduces to matrix equations. This page lists them, the algorithms used, and the checks. Conventions: a value function is xᵀ P x with no factor one half, a feedback law is u_i = -K_i x, and S_i = B_i B_iᵀ / r_i.

## One controller

The regulator solves the algebraic Riccati equation

    Aᵀ P + P A - P S P + Q = 0

for the stabilizing solution, with the gain K = Bᵀ P / r. Two solvers are used and compared: the library routine of SciPy, and a Newton iteration in Kleinman's form that needs a stabilizing start, which is built from the unstable modes alone. The cost of a given stabilizing gain comes from a Lyapunov equation.

## Team and zero-sum

A team is one controller with two inputs and the cost J_1 + J_2. The zero-sum game leads to a Riccati equation with an indefinite quadratic term,

    Aᵀ P + P A - P ( S_1 - B_2 B_2ᵀ / λ ) P + Q_1 = 0,

where λ is the penalty on the maximizer's effort. A stabilizing positive semidefinite solution exists only for λ above a threshold, which is found by bisection.

## Feedback Nash

Two feedback laws form an equilibrium when the matrices P_1, P_2 solve the coupled algebraic Riccati equations

    A_cᵀ P_i + P_i A_c + Q_i + P_i S_i P_i + (s_i / r_j) P_j S_j P_j = 0,   A_c = A - S_1 P_1 - S_2 P_2,

for i = 1, 2 and j the other player, with A_c stable. With s_i = 0 the equation of player i is the Riccati equation of a regulator for the system in which the other player's law is built in. Three routes are implemented.

- Alternating best replies. Each player in turn solves its own Riccati equation against the other's current law. One sweep is two Riccati solves.
- Lyapunov iterations from a stabilizing pair of gains.
- Newton's method on the coupled system in the unknowns (P_1, P_2), from many random starts.

The three agree where they converge. The coupled equations can have several stabilizing solutions. The search reports every one it finds, says how each was found, and each result names the solution it uses. For the weights S and L the search finds one. For F it finds three, and alternating replies reach two of them, depending on who starts.

## Open-loop Nash

The necessary conditions for two control functions of time are the linear system

    x' = A x - S_1 p_1 - S_2 p_2,   p_i' = -Q_i x - Aᵀ p_i.

An equilibrium on the infinite horizon corresponds to an invariant subspace of this system on which it is stable. There can be more than one. The project uses the one that the equilibria on finite horizons with zero terminal cost approach as the horizon grows. It computes it directly from the eigenvalues and checks it against the definition by doubling the horizon. The result is a small linear system that maps a starting state to the two control functions, so the functions can be evaluated for any start.

## The announced plan

The leader minimizes its cost over its control function, with the follower's optimality conditions as constraints. The optimality system is linear in the state, the follower's costate and two multipliers. Its stable subspace gives the plan. The leader's cost is convex in its control function when s_1 ≥ 0, so the conditions are sufficient.

## Committed feedback

The leader announces u1 = -K x. The follower's best reply is the regulator for the system A - B_1 K, with the matrix P_2 from

    (A - B_1 K)ᵀ P_2 + P_2 (A - B_1 K) - P_2 S_2 P_2 + Q_2 + s_2 Kᵀ K = 0.

A gain K is admissible when this equation has a stabilizing solution. The closed loop is then stable even if the leader's own loop A - B_1 K is not. The leader's cost from x0 is x0ᵀ P_1 x0 with P_1 from a Lyapunov equation, and its average over random starts with second-moment matrix Σ is J(K) = trace(P_1 Σ).

The gradient of J is available in closed form from two more Lyapunov equations. It is checked against central differences. The minimization uses a quasi-Newton method with a line search that accepts admissible points only. The set of admissible gains is open and the cost has several local minima, so the starts are fixed in advance by a protocol. They are the leader's feedback Nash gain, the zero gain where admissible, the leader's part of the team gain and the regulator gain. To these come the Nash gain with its components on unstable modes removed, and random starts. Every local minimizer found is reported with both players' costs and with the number of starts that reached it. Two of them have names in the tables.

| Name | Meaning |
|---|---|
| the committed gain reached from the Nash gain | the minimizer at which the descent ends when it starts from the leader's feedback Nash gain. The name says how the point was computed and nothing about distance. |
| the best committed gain found | the minimizer with the lowest cost for the leader |

The leader may be restricted to gains whose kernel lies in the span of the first m cosine functions. The restriction keeps the leader's rule fixed in kind while the number of modes of the model grows.

## Checks

| Check | Where |
|---|---|
| the two Riccati solvers agree | `tests/test_linear_quadratic.py` |
| the three routes to feedback Nash agree | `tests/test_linear_quadratic.py` |
| team and zero-sum games are reproduced by every code path for general games | `tests/test_linear_quadratic.py`, `tests/test_nash_taylor.py` |
| the gradient of the leader's cost against central differences | `tests/test_linear_quadratic.py` |
| a published one-state example of committed feedback | `tests/test_linear_quadratic.py` |
| open-loop Nash is a pair of mutual best replies, and the limit of finite horizons | `tests/test_open_loop.py` |
| the announced plan satisfies its optimality system and beats open-loop Nash for the leader | `tests/test_open_loop.py` |
| gains converge as kernels when modes are added, and agree with the finite-volume model | `tests/test_refinement.py` |

## Where this lives in the code

`src/pdegames/riccati.py`, `games.py`, `openloop.py`, `committed.py`, and the experiments in `commitstudy.py` and `nashstudy.py`.
