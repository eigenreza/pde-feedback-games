# pde-feedback-games

Two controllers act on the same unstable reaction-diffusion equation, each with its own cost and its own feedback rule. This project computes such rules as polynomials, proves when that works and how good the result is, and measures what committing to a rule in advance gains one controller and costs the other.

The live site is at <https://eigenreza.github.io/pde-feedback-games/>. You pick the rules of the game there, bump the rod and watch what each controller pays.

![The Play page of the live site: the rod, the two controllers and both bills](docs/play-page.png)

## The two papers

- [Taylor expansions of feedback Nash equilibria near a linear-quadratic equilibrium](paper/feedback-nash.pdf)
- [A leader that commits to a feedback law: what the leader gains and what the follower pays](paper/committed-feedback.pdf)

## The questions in plain words

A rod heats itself where it is already warm, so left alone it runs away from rest. Two controllers can each warm or cool one stretch of it. The first wants the whole rod at rest. The second cares about the right half only. Each pays for the distance of the rod from where it wants it and for its own effort.

1. Rules for rivals. If neither controller can commit to anything, each ends up with a rule that is the best answer to the other's rule. For a linear rod these rules are known. For a rod with a cubic reaction term they are not. Can they be computed term by term as polynomials, when does that work, and how far from an equilibrium is the result if the computation stops after a few terms?
2. A rule announced in advance. Suppose the first controller announces its rule and the second adapts to it. What does the first gain, what happens to the second, and how does this compare with announcing a fixed schedule that cannot react to a disturbance?

## Main findings

<!-- findings:start -->
Costs are averages over random starting profiles unless a start is named. Each statement says whether it is proved or observed.

**Taylor expansions of feedback Nash equilibria**

- Proved: the two value functions of a feedback Nash equilibrium can be expanded degree by degree around a linear-quadratic equilibrium exactly when one linear operator per degree is invertible. Under a condition called weak coupling, a ratio below one, every degree is solvable and the inverse at degree k is bounded by a constant divided by k.
- Proved: a stable closed loop is not enough. In an explicit game with two states the equations of degree three have no solution, and in a second one every degree is solvable while the inverses do not decay.
- Observed: for the rod with equal effort prices the ratio is 0.127 and it does not change between 8 and 64 cosine modes. With an expensive first player it is 0.131.
- Proved: cutting the expansion at degree k gives a pair of polynomial laws from which neither player can gain more than a constant times the 2k-th power of the size of the start, among deviations that keep the state in a small ball. Where the next term of the expansion vanishes, as it does for the rod, the power is 2k + 2. When the running costs are nonnegative and the state costs positive definite, the bound also covers deviations that leave the ball, for smaller starts.
- Observed: on the rod with 8 modes the gain for the linear laws grows with a fitted power between 5.98 and 5.99, where 6 is predicted, and for the cubic laws between 9.96 and 9.99, where 10 is predicted. At a start of size one a player gains up to 5.24 percent of its cost by deviating from the linear laws and at most 6.1e-5 of its cost by deviating from the cubic laws.
- Proved: under weak coupling the expansion converges in a ball around the rest state. In the game with one state the computed radius is 1.379 and the guaranteed one is 0.416.
- Observed: for the rod the guaranteed radius shrinks as modes are added, from 0.0016 with 8 modes to 1.5e-5 with 64. Nothing is proved for the equation itself.
- Observed: with an expensive second player the search finds three equilibria. Their ratios are 0.21, 0.13 and 6.9, so the condition fails for one of them. At two of the three the cubic laws are worse than the linear ones away from the rest state. Under them the rod does not come back to rest from 27 and 28 of 64 starts of moderate size.
- Observed: open-loop and feedback Nash equilibria differ. With equal effort prices the two players pay 12.37 and 17.63 in the open-loop equilibrium and 12.67 and 17.91 in the feedback equilibrium.

**A leader that commits to a feedback law**

The observed numbers in this part are for 32 modes, equal effort prices and smooth random starts, with a leader's rule that uses the first 4 modes.

- Proved: in the game with one state and an unstable system, the rule that is best for the leader pushes the state away from rest. The follower then has to stabilize harder, and it pays more than under the rule with which the leader stabilizes.
- Proved: the leader's cost grows without bound when its rule approaches a rule against which the follower cannot stabilize. If the leader's cost contains a price on the follower's effort, a best rule exists. Without that price this is open for more than one state.
- Observed: without a price on the follower's effort, as rivals the leader pays 12.67 and the follower 17.91, and as a team they would pay 12.97 and 16.88. When the leader commits to the rule that the search reaches from its rival rule, it pays 12.33, which is 2.7 percent less, and the follower pays 18.58, which is 3.7 percent more.
- Observed: the search finds 4 locally best rules. Under the best of them the leader pays 7.84 and the follower 143.6. With that rule alone the rod has 3 directions that grow, against 1 with the leader's rival rule alone, and the follower has to stabilize them.
- Observed: when the leader pays for the follower's effort at the follower's own price, the rivals pay 29.99 and 16.47. The best rule found is the one that the search reaches from the rival rule. Under it the leader pays 29.77, which is 0.7 percent less, and the follower pays 16.77, which is 1.8 percent more.
- Observed: a plan announced in advance gives the leader 7.27 and the follower 134.4 without the price, as long as nothing disturbs the rod. If both controllers carry out their schedules and the rod is bumped once at time 1, nobody reacts to the bump. A part of it, 0.42 of its size, lies on the modes that grow, so the rod runs away and both costs are unbounded.
- Observed: the same bump in the middle of the rod raises the costs under the committed rule from 12.33 and 18.58 to 12.96 and 19.35, and between rivals to 13.27 and 18.73. A bump near the follower's end raises the leader's cost under the committed rule to 17.37, above the 12.74 that it pays as a rival with the same bump. A rule chosen for smooth starts can lose its advantage under a disturbance of another shape.
<!-- findings:end -->

## How it works

1. The rod as a few numbers. The temperature is written as a sum of cosine shapes. The linear part of the equation is then diagonal and the cubic term is projected exactly, so the reduced model is a polynomial system of ordinary differential equations. See [docs/setting.md](docs/setting.md).
2. Seven ways to play. One controller, a team, a zero-sum game, two kinds of Nash equilibrium and two kinds of leadership. The classical cases have known answers and serve as anchors that every general method must reproduce. See [docs/solution-concepts.md](docs/solution-concepts.md).
3. The linear rod. All seven reduce to matrix equations. See [docs/linear-quadratic.md](docs/linear-quadratic.md).
4. The cubic rod. Value functions are approximated by polynomials, by a Taylor expansion and by least squares on optimal trajectories. The two routes are checked against each other and against a grid solver. See [docs/value-functions.md](docs/value-functions.md).
5. Rules of evaluation. What is measured, on which data, and what "an equilibrium to within ε" or "commitment gains X percent" means is laid down in [docs/evaluation.md](docs/evaluation.md).
6. The live site. A visitor picks the rules of the game, bumps the rod and watches both bills. Everything is computed in the browser from small data files that come from the result files. See [docs/site.md](docs/site.md).

## Reproduce

Python 3.11 or later, and Node.js for the site. On Windows, in PowerShell:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python tasks.py test
    .venv\Scripts\python tasks.py reproduce

On Linux:

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python tasks.py test
    .venv/bin/python tasks.py reproduce

`reproduce` recomputes every result file, table, figure and data file of the site. The steps and the site commands are in [docs/reproduction.md](docs/reproduction.md).

## Layout

| Path | Content |
|---|---|
| `src/pdegames/` | the model, the solvers and the experiments |
| `tasks.py` | one command per computation, plus tests and checks |
| `tests/` | unit tests, the anchors, and a test for each identity used in a proof |
| `results/` | result files, and the tables, figures and numbers generated from them |
| `paper/` | the two papers as PDF |
| `docs/` | the setting, the solution concepts, the methods, the evaluation rules, reproduction |
| `site/` | the live site: TypeScript sources, tests and data |
| `tools/` | the check of the tree before it is shared |
| `.github/workflows/` | the workflow that publishes the live site |

## License

MIT, see [LICENSE](LICENSE).

Developed by Reza Azad Gholami.
