# Solution concepts

A solution concept says what each player knows, what each player may announce, and in which sense the outcome is the best for each. This page gives the seven concepts the project computes, each with its public name, its meaning, and the smallest example.

The names are used in the same sense in the code, the papers and the live site.

## The concepts

| Public name | On the live site | Meaning |
|---|---|---|
| single controller | | player 1 alone, u2 = 0. The classical regulator. |
| team | Team | both players minimize one common cost, the sum J_1 + J_2 |
| zero-sum | | player 2 maximizes player 1's cost and pays a penalty on its own effort |
| open-loop Nash | | each player fixes a control function of time for a known starting state, and each function is optimal against the other |
| feedback Nash | Rivals | each player uses a feedback law, a rule that maps the current state to a control, and each law is optimal against the other |
| announced plan | Blue announces a plan | the leader announces a control function of time for a known starting state, and the follower replies optimally. This is the open-loop Stackelberg solution of the textbooks. |
| committed feedback | Blue commits to a rule | the leader announces a feedback law from a stated class, the follower replies with its optimal feedback law, and the leader minimizes its cost averaged over random starting states |

The first three have one decision maker or one value function, and their answers are classical. They are the anchors. Every method for the general case is first required to reproduce them.

## What separates the concepts

**A function of time or a rule.** An open-loop strategy is a schedule that is fixed at time zero. A feedback law reads the state. Both give the same trajectory as long as nothing unforeseen happens. After a disturbance a schedule goes on as planned and a law reacts. The linear rod grows when it is not held, so two schedules that no longer fit the state give unbounded costs.

**Simultaneous or with a leader.** In the two Nash concepts the players are on equal footing. In the last two concepts one player moves first and the other adapts to what was announced.

**What the leader gains and what it gives up.** A leader can never do worse than in the matching Nash equilibrium of the same kind, since it could announce its Nash strategy. Its announced strategy is in general not what it would choose if it could decide again later. Committed feedback is optimal on average over the random starts, it depends on their distribution, and it is not time consistent.

**The name "feedback Stackelberg" is not used here.** In the textbooks that name belongs to a stagewise concept, in which the leader has an advantage at each instant only. For dynamics and running costs that are sums of terms in u1 and in u2, as in this project, that concept gives the feedback Nash equilibrium. Committed feedback is a different object. The second paper cites the work on linear systems with a quadratic cost in which it was first studied.

## Feedback Nash equilibria and the coupled equations

For feedback laws u_i = μ_i(x) with value functions V_i, a feedback Nash equilibrium satisfies two coupled Hamilton-Jacobi equations. With the reduced model x' = f(x) + B1 u1 + B2 u2 and s_1 = s_2 = 0 they read

    μ_i(x) = -B_iᵀ ∇V_i(x) / (2 r_i),
    0 = xᵀ Q_i x + ∇V_i · ( f + B1 μ_1 + B2 μ_2 ) + r_i μ_i².

Each equation is the Hamilton-Jacobi-Bellman equation of one player with the other player's law built into the dynamics. For the linear model the value functions are quadratic, V_i = xᵀ P_i x, and the two equations become the coupled algebraic Riccati equations. These can have several stabilizing solutions, and the project reports all it finds.

For the cubic model the first paper expands V_1 and V_2 in homogeneous polynomials around a linear-quadratic equilibrium. It shows when this is possible, how close the truncated laws are to an equilibrium, and where the expansion converges.

## The smallest example

One state, x' = a x + b1 u1 + b2 u2, and player i pays ∫ ( q_i x² + r_i u_i² ) dt. The numbers are a = 1, b1 = b2 = 1, q1 = 1, q2 = 1/2, r1 = r2 = 1. The plant is unstable, and player 2 cares half as much about the state as player 1. All costs are for the start x0 = 1. Under every concept the state decays like exp(-rate · t), except under the announced plan, where it is a sum of two such terms.

<!-- example:start -->
| Solution concept | Rate of decay | Cost of player 1 | Cost of player 2 | Remark |
|---|---|---|---|---|
| single controller | 1.414 | 2.414 |  | player 2 does nothing; player 1 pays for all the control |
| team | 2.000 | 0.812 | 0.688 | both minimize the sum of the two costs |
| zero-sum | 1.225 | 4.449 | -4.449 | player 2 maximizes player 1's cost and pays 2 per unit of squared effort |
| open-loop Nash | 1.581 | 1.253 | 0.392 | two control functions of time, each optimal against the other |
| feedback Nash | 1.271 | 2.057 | 0.215 | two feedback laws, each optimal against the other |
| announced plan | 1.065 | 0.363 | 2.176 | the leader announces a control function of time; the rate is that of the slowest part |
| committed feedback | 1.502 | 0.368 | 2.826 | the leader announces u1 = 0.325 x, which pushes the state away from rest |
<!-- example:end -->

The table is computed by `python tasks.py text-blocks` with the same functions that produce the results of the papers, and a test compares it with closed forms.

How to read it:

- Single controller. The Riccati equation 2 a p - (b1²/r1) p² + q1 = 0 gives p = 1 + √2. The law is u1 = -p x and the cost is p.
- Team. One Riccati equation for the sum of the costs. Both push equally hard and the state decays fastest. No pair of strategies gives a smaller sum of the two costs.
- Zero-sum. Player 2 pushes the state away from rest. The saddle point exists only when the penalty on its effort is large enough, here larger than 1.
- Open-loop Nash. The two schedules are u_i(t) = -π_i exp(-w t) with w² = a² + q1 b1²/r1 + q2 b2²/r2.
- Feedback Nash. The coupled Riccati equations 2 (a - S_j p_j) p_i - S_i p_i² + q_i = 0 with S_i = b_i²/r_i. Player 1 cares more and does most of the work. Both pay a different amount than in the open-loop equilibrium, although the game is the same.
- Announced plan. The leader plans to let the follower do the work. Its cost falls to less than a fifth of its feedback Nash cost and the follower's cost rises tenfold.
- Committed feedback. With the rule u1 = -K x the follower's best reply makes the closed loop decay at the rate √(z² + b2² q2/r2), where z = a - b1 K. The leader's best K is negative. It pushes the state away from rest, the follower has to stabilize harder, and the leader pays little. The second paper proves that with one state this happens for every unstable plant with a positive state cost for the leader, and studies what limits it.

## Where this lives in the code

| File | Content |
|---|---|
| `src/pdegames/games.py` | single controller, team, zero-sum, feedback Nash for linear models |
| `src/pdegames/openloop.py` | open-loop Nash and the announced plan |
| `src/pdegames/committed.py` | committed feedback for linear models |
| `src/pdegames/nashtaylor.py` | the coupled expansion for the cubic model |
| `src/pdegames/textblocks.py` | the example on this page |
