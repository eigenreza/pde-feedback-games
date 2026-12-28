# The live site

The live site lets a visitor watch the rod of [setting.md](setting.md) under five sets of rules, bump it, and read what each player pays. This page says what the site shows, which files it loads, what it computes in the browser, and how it is tested.

The site is a set of static files. There is no server behind it. Everything a visitor sees is computed on the visitor's device from data files that the site serves itself.

## What the site shows

The site has five pages. The header of every page links to all of them, in this order.

**Play** shows one of two rods. It opens on the linear model, which the site calls the simple rod. A switch named Rod changes to the cubic model, which the site calls the rod that fights back, and starts a run from the beginning.

The temperature is drawn as a curve over a colored bar, with a strip above it that shows the last moments. Under the rod are the two stretches on which the players push, each with an arrow whose length follows the strength of the push. The first player is called Blue and the second Orange. The visitor chooses the rules of the game and a starting shape, starts and stops the run, and bumps the rod by dragging on it or with a control that works from the keyboard. Two cards show the two costs, which the site calls bills. One sentence under the cards says what the current rules mean for the run. An expander named Details gives the equation, the parameters, the kind of law behind each set of rules, and links to these pages and to the papers.

**Compare** shows both costs under the five sets of rules as bars, from one of the four preset profiles or averaged over random profiles. Where no one steers and the rod runs away, the chart says so in words and shows no number. A second part compares two committed gains, one computed for smooth random profiles and one for rough ones. It draws both as curves along the rod and gives the average costs of each on both kinds of profile. A third part shows the costs of runs with one bump at a fixed time.

**How it is computed** replays the descent that produced the committed gain of the Play page. A slider or a Play button goes through its iterates, with the average cost of player 1 at each one and the gain drawn as a curve along the rod. The page then shows both players' gains as curves for 4, 8, 16, 32 and 64 cosine functions. For the cubic rod it shows one polynomial value function on a plane of states, next to costs measured by simulation. Three tiles report checks of the descent against problems with a known solution.

**Results** lists the findings of the two papers, under the title of each paper and with a link to its PDF file. Each finding has its status in one word, proved or observed, its sentence, and, where a chart helps, one chart from the result files with one sentence on what to look at. An expander gives the numbers of the chart as text and as a table.

**About** says in plain words what the site is, how to use it and what to notice. It quotes the average costs behind its statements, shows the steps from the equation to the bills as a diagram, and lists limits, privacy and sources.

A guided tour of six cards walks through the Play page. It is offered once in a corner of the page and can be started from the header of every page.

The names on the site map to the solution concepts of [solution-concepts.md](solution-concepts.md) as follows.

| On the site | Solution concept | Law on the simple rod | Law on the rod that fights back |
|---|---|---|---|
| No one steers | no control | both controls are zero | both controls are zero |
| Team | team | matrix gain for each player | polynomial of degree three for each player |
| Rivals | feedback Nash | matrix gain for each player | polynomial of degree three for each player |
| Blue announces a plan | announced plan | a function of time for player 1, a reply in feedback form for player 2 | a stored function of time for player 1, a feedback around the planned path for player 2 |
| Blue commits to a rule | committed feedback | matrix gain for each player | the same matrix gain for player 1, a polynomial of degree three for player 2 |

## The data files

| File | Holds |
|---|---|
| `site/public/data/play-linear.json` | the reduced linear model, the coefficients of the time step, the laws of the four sets of rules that steer, the four preset starting profiles, and the name of the profile the page opens on |
| `site/public/data/play-cubic.json` | the reduced cubic model, the coefficients of the time step, the polynomial laws, the stored plans of the preset profiles, the trusted range with the test that determined it, and both costs from each preset profile |
| `site/public/data/about.json` | the average costs under team, rivals and committed feedback, every local minimizer found for the committed gain with both costs, and both costs from each preset profile under each set of rules |
| `site/public/data/compare.json` | both costs under each set of rules, from each preset profile and on average, without and with the bump; the committed gain for smooth random profiles; and the average costs of both committed gains on both kinds of profile |
| `site/public/data/method.json` | the iterates of the descent with both average costs at each; both gains for 4 to 64 cosine functions; one polynomial value function on a plane of states with the costs measured there; and the three checks against known solutions |
| `site/public/data/results.json` | the findings of the two papers, each with its status and its sentence, and for most of them the numbers of one chart |

Two commands write them.

    python tasks.py site-data
    python tasks.py site-export

The first computes the result files `play_linear.json`, `play_cubic.json`, `compare.json` and `method.json` in the folder `results/site`. It also writes the reference runs `play_parity.json` and `play_cubic_parity.json` for the tests. The second copies what the pages need into `site/public/data/` in compact form. It also writes `results.json`. The sentences in that file are the ones that the command `text-blocks` writes into the README. The numbers of its charts are read from the result files of the two studies in `results/nash` and `results/commit`. Tests check that the exported files agree with the result files entry for entry.

The file of the cubic rod is far larger than the others, because it holds the plans. The page fetches it, together with the code of the cubic rod, only when a visitor chooses that rod. The first view of the page loads neither.

The site shows no number that is not read from one of these files when the page runs. This holds for the parameters under Details, for every cost on the About page, and for every mark and every sentence of the three pages with charts. The percentages on the About page and on Compare are computed in the page from the costs in the data files.

The average costs are expected values over the Gaussian starting profiles of [setting.md](setting.md) with s = 1. They are computed as traces of cost matrices and not by sampling. The committed gain on the site is the local minimizer that the search reaches from the feedback Nash gain. The About page also quotes the minimizer with the lowest cost for player 1, with what it costs player 2.

The page opens on the first preset profile for which player 1 pays no more under its committed gain than at the feedback Nash equilibrium. The command `site-data` fails if no preset has this property, and a test of the site repeats the comparison with the page's own integrator.

## What is computed in the browser

### The reduced model

The page works with the reduced model of [setting.md](setting.md) with n = 16 cosine functions. The simple rod has κ = 0, and the rod that fights back has the κ of its data file. The state of a run has n + 4 entries. The first n are the cosine coefficients x of the temperature. The last four are accumulated costs: for player 1 the part for the state and the part for its effort, then the same two for player 2. Their rates are

    xᵀ x,    r1 u1² + s1 u2²,    xᵀ Q2 x,    r2 u2² + s2 u1².

A bill on the page is the sum of a player's two parts. The split is shown under Details in each card.

### The time step

One step has the fixed length h = 0.005 and is an exponential Runge-Kutta step of fourth order. Write the model as x' = A x + g(x), where A is diagonal and g holds the two controls and, for the cubic rod, the cubic term. With E = exp(h A) and E½ = exp(h A / 2), the step has the three stages

    a = E½ x + q g(x)
    b = E½ x + q g(a)
    c = E½ a + q (2 g(b) - g(x))

and ends at

    x⁺ = E x + f1 g(x) + 2 f2 (g(a) + g(b)) + f3 g(c).

The vectors q, f1, f2 and f3 depend on h and on the diagonal of A only. They are computed in Python and stored in the data file, so the browser evaluates no exponential. The linear part, which is the stiff part, is integrated exactly. The four accumulated costs have no linear part, and for them the step is the classical Runge-Kutta step of fourth order. The controls are evaluated at each stage from the state of that stage.

One second on the screen is 0.6 units of model time. The step never changes. On a slow device a run takes longer on the screen and its result is the same. When the rod and both controls are below 1e-9 in size, the page stops integrating until the next bump.

### The rules of the simple rod

Under Team, Rivals and "Blue commits to a rule" each control is u_i = -k_i · x with a fixed vector k_i from the data file.

Under "Blue announces a plan" the plan has its own state ζ with 2n entries. It starts at ζ = (x(0), 0) when the run starts, and it moves by a fixed matrix per half step, whatever happens to the rod. The controls are

    u1 = c1 · ζ,    u2 = -k · x - m · ζ,

with the vectors c1, k and m from the data file. Player 1 follows its schedule, and a bump does not change it. Player 2 uses its best reply to that schedule in feedback form, so it reads the rod and still reacts to a bump. Without a bump the run is the announced plan with the follower's optimal reply.

Under "No one steers" both controls are zero.

### The rod that fights back

The cubic rod adds the term -κ N(x) to the rate of the coefficients, where N(x) is the projection of the cube of the temperature onto the cosine functions φ_k. The page evaluates it by the midpoint rule on M points z_j = (j + 1/2) / M:

    y_j = Σ_k φ_k(z_j) x_k,    N_k = (1 / M) Σ_j φ_k(z_j) y_j³.

M is in the data file. The rule is exact when 2M > 4 (n - 1), which holds. The linear part of the model is that of the simple rod, so the time step is the same, and the cubic term is evaluated at every stage with the controls.

Without control this rod does not run away. From a start with a warm middle it goes to the uniform temperature √(γ/κ) and stays there, so both bills grow at a constant rate.

**Polynomial laws.** Under Team, Rivals and "Blue commits to a rule" each control is a polynomial in the coefficients x. A law is stored as two lists of equal length. Entry m of `monomials` is a list of indices, in increasing order and repeated for powers, and the law is

    u(x) = Σ_m coefficients[m] · Π x[i] over the indices i in monomials[m].

The laws have terms of degree one and three. They are the Taylor expansions of [value-functions.md](value-functions.md) around the rest state, and their linear parts are the gains of the simple rod. Player 1's committed law is its gain from the simple rod, with no cubic terms. The page evaluates the cubic terms in nested form, x_i times a sum over j of x_j times a sum over k of c x_k, which costs about one multiplication per term. One time step evaluates the two laws four times and the cubic term four times. At 60 frames per second the page takes two time steps per frame.

**Stored plans.** Under "Blue announces a plan" the plan is computed in advance for each preset profile, up to the time `horizon`, and stored every `grid_every` time steps. Four quantities are stored at each grid time. They are the control of player 1, the control of player 2 along the plan, the planned state, and the row by which the gain of player 2 differs from its final value. The page counts stages: stage 2i at the start of step i, one more at its middle and two more at its end. At a stage between two grid times every stored quantity is interpolated linearly. The controls are

    u1 = u1(s),    u2 = u2(s) - Σ_j (gain[j] + gain_change(s)[j]) · (x[j] - path(s)[j]).

Once the plan has ended, player 1's control is zero and player 2 uses u2 = -gain · x. A step uses one of the two forms for all of its stages. A bump changes the state and never the plan. No plan is stored for a shape that the visitor draws, so under this rule the control for a drawn shape is disabled, and one line says why.

**Trusted range.** The polynomial laws are expansions around the rest state and are trusted near it only. The data file holds two radii under `trusted`, measured in the Euclidean norm of x, which is the L2 norm of the temperature profile. They apply under Team, Rivals and "Blue commits to a rule". There the page scales a drawn start down to the trusted radius and scales a bump so that the bumped state stays within it. It stops a run whose state leaves the larger pause radius.

The entry also records the test that determined the radii. Closed-loop runs from random directions at several radii had to settle without growing. In addition, no player may gain more than a set fraction by re-optimizing against the other's law. Under a plan the controls are affine in the state and the cubic term keeps the state bounded, so no radius applies there.

### Starting shapes and bumps

The four preset profiles come from the data file. Coefficients below 1e-12 in size, which are rounding noise, are set to zero. The profile "Ripple" then has no part in an unstable mode and decays by itself when no one steers.

A shape that the visitor draws is sampled at 256 midpoints along the rod and projected onto the n cosine functions by the midpoint rule. Its height is limited to 1.2.

A bump adds the profile a exp(-((ξ - c) / 0.06)²) to the rod, projected onto the n cosine functions by the midpoint rule on 4096 points. From the controls, c and a are chosen by the visitor, with a between -0.6 and 0.6. From a drag, c is the place of the pointer, and a is 0.6 times the difference between the temperature under the pointer and the temperature of the rod there, limited to the same range.

### Guard rails

The rules of the linear model are exact for every state, so they need no trusted range. The polynomial laws of the cubic model have the trusted range described above. For both rods the page keeps a run inside the picture, which shows temperatures between -1.5 and 1.5.

- A bump that would bring the temperature at its center beyond 1.5 in size is reduced, and one line says so.
- A drawn shape that reaches beyond its limit is reduced, and one line says so.
- A run is stopped when the temperature is above 3 in size somewhere on the rod. This happens on the simple rod when no one steers, and one line says so.
- On the cubic rod, under the three sets of rules with polynomial laws, a start or a bump beyond the trusted radius is reduced, and a run beyond the pause radius is stopped. One line says so in each case.

If a data file cannot be loaded, the page shows one line with a Retry button, and the rest of the page stays usable. If the file of the cubic rod cannot be loaded, the page stays on the simple rod.

## What the pages with charts show

### The charts

Every chart is drawn in the page as SVG, from a short description with two forms. A bar chart is a list of groups, each with one bar per player. A line chart is a list of series of points on two axes, each of which can be logarithmic. The marks of player 1 are blue squares and those of player 2 are orange circles, so no reading depends on color alone. The same description gives the text of the chart and its table, which sit in an expander under the picture, and the picture refers to that text for screen readers. A bar without a number, where the rod runs away, is replaced by those words in the picture, in the text and in the table.

### Compare

The costs without a bump are x0ᵀ P x0 for the cost matrices P of each set of rules, and their averages are trace(P Σ) with the covariance Σ of the random profiles. The averages are exact. No profiles are sampled, so there is no sampling error and no interval. The costs from the preset profiles and the three averages that the Play page already has are computed again from the stored gains, and the command fails if they differ.

The page calls the random profiles of [setting.md](setting.md) with s = 2 smooth and those with s = 1 rough. The first and the third chart average over rough profiles, as the rest of the site does. The committed gain for smooth profiles is found as the one for rough profiles is, by the descent from the feedback Nash gain, with the same 4 cosine functions for player 1. The page gives the average costs of both gains, and of the feedback Nash equilibrium, on both kinds of profile. One sentence gives the same six costs on a third kind of profile, with s = 0, in which every cosine coefficient has the variance 1. No gain is computed for that kind.

With no control the reduced model has two modes that grow. A profile with a part on them has no finite cost. The profile "Ripple" has none, so its costs without control are finite, and the page shows them.

The bump is the one of the second paper. It is a Gaussian profile centered at 0.5 with standard deviation 0.05 and unit L2 norm. It is scaled to half the norm of the starting profile and added to the state at time 1. The costs with it follow from the matrix exponential of the closed loop up to that time and from the cost matrices. In the average the term that is linear in the bump vanishes, because it is odd in the starting profile, and what remains is the cost matrix applied to the bump times trace(Σ) / 4.

Under the announced plan the page keeps the convention of the Play page. Player 1 follows its schedule, and player 2 uses its reply in feedback form and reacts to the bump. If both players carried out schedules, nobody would react. The bump has a part on the two growing modes, so both costs would be unbounded. The page says this under Details, with the size of that part.

### How it is computed

**The descent.** The result file holds every iterate of the descent of [linear-quadratic.md](linear-quadratic.md) from the feedback Nash gain of player 1, restricted to its first 4 cosine functions. The descent is deterministic. The same descent, stopped after k iterations, ends at iterate k. The iterates are recorded in this way, one by one, without a change to the minimizer. The command fails if the last iterate is not the committed gain of the Play page. The first iterate differs from the feedback Nash gain by the restriction only, and its costs agree with those of the equilibrium to 10⁻⁴.

**More cosine functions.** The same descent is run for n = 4, 8, 16, 32 and 64 with the class of player 1 fixed. The file holds both gains for each n, and the distance of each gain to the one for the n before, relative to its own norm. The basis is orthonormal, so this is the distance of the two kernels in L2. A gain k is drawn as the curve Σ k_j φ_j(ξ). The control is u = -k · x, so where the curve is positive, a warm rod at that place makes the player cool its stretch.

**The value function of the cubic rod.** The picture shows V1 of the feedback Nash pair of the cubic rod on the plane of states x = a φ_0 + b φ_1. It is a polynomial of degree four from the expansion of [value-functions.md](value-functions.md). The polynomial is not fitted to data.

The dots are a separate check. They lie at 36 points of the plane, on circles of radius 0.2, 0.4 and 0.6. At each one the cost of player 1 is measured by the reference simulation of the cubic rod under the stored laws, up to time 30. The file holds three values at each point: the measured cost, the polynomial and its quadratic part. It also holds the largest relative differences. The shades of the picture are computed in the page from the terms of the polynomial.

**Known solutions.** Three problems are solved by the descent with n = 16 and no restriction on the gain of player 1, each from 0.8 times the known gain.

| Tile | Problem | Known solution |
|---|---|---|
| One controller | player 2 has no actuator | the regulator gain of player 1 |
| Team | both players pay the sum of the two costs | player 1's part of the team gain |
| Pure opponents | player 2 pays the negative of player 1's cost, with a penalty on its effort of four times the smallest one for which the game has a value | player 1's gain at the saddle point |

A check passes when the descent converges, the gain agrees with the known one to 5 digits and the average cost to 10 digits. For the third problem the gradient at the known gain must also vanish to 10 digits. The file records the digits that were reached, and the tiles quote them.

### Results

The findings and their status come from `pdegames.textblocks.findings`, which also writes the list in the README. The page adds a heading to each finding and capitalizes its sentence. It adds no finding and no number. Three findings are statements about classes of games and have no chart. The sentence on what to look at belongs to the chart and states no number. A test checks each of these sentences against the numbers of its chart.

In the charts of this page, blue stands for the leader, or player 1, and orange for the follower, or player 2. The page says so at its top.

## Tests

All tests of the site are run from the folder `site`. The Python tests of its data are run from the root of the repository with `pytest`.

**Parity with Python.** The command `python tasks.py site-data` writes reference runs that are computed step for step as the page computes them. There is one run for each of the five sets of rules from each of two preset profiles, to model time 2, with a bump at time 0.5. The test `tests/parity.test.ts` repeats each run with the page's integrator and compares the whole state every 100 steps and the two controls at the end. The differences must be at most 1e-9 times the largest entry of the reference state, or 1e-9 where that entry is below one. The same file checks the projection of the bump and of the preset profiles to 1e-12.

The test `tests/parity-cubic.test.ts` does the same for the cubic rod, with the same tolerance. Its reference runs are those of the simple rod, with the stored plans in place of the linear plan. One more run under a plan is bumped shortly before the plan ends and continues past its end.

**The cubic rod in parts.** The file `tests/cubic.test.ts` checks the nested evaluation of every stored law against the sum of its terms, and the cubic term against a projection on 4096 points. It reads the plans at a grid time, between two grid times, at the last grid time and after it. It also checks three facts about the data. The linear parts of the laws are the gains of the simple rod. Every preset profile lies within the trusted radius. The page arrives at the costs that the data file records.

**The rules.** The file `tests/rules.test.ts` checks on the page's integrator what the sentences of the Play page state. Under a plan, the controls of player 1 are the same with and without a bump, and those of player 2 are not. Under the three sets of rules with gains, both players react in the step of the bump.

**The text against the data.** The file `tests/about.test.ts` reads `about.json` and checks every fact that a fixed sentence of the site relies on. For example, player 1 must pay less under its committed gain than at the feedback Nash equilibrium, and player 2 must pay more. The two costs at the feedback Nash equilibrium must add up to more than for the team. If a recomputation changes one of these facts, the test fails and the text has to change.

**The pages with charts.** The file `tests/charts.test.ts` checks the printed form of numbers, the ticks, the scales, and the text and the table of a chart. The files `tests/compare.test.ts`, `tests/method.test.ts` and `tests/results.test.ts` read the data files of the three pages. As for the About page, each fixed sentence has its fact. Each committed gain must be the better one of the two for player 1 on the profiles it was computed for. The bump must raise the cost of player 2 by a larger share under the plan than under the committed gain. The cost of player 1 may not rise at any iterate of the descent. All three checks against known solutions must have passed. The tests also compare the generated sentences and the marks of the charts with the numbers in the files.

**The data of the pages with charts.** The file `tests/test_site_pages.py` solves the three problems with known solutions again on a smaller model. It checks the recorded descent against the minimizer, and the average cost of a bump against the costs from a profile and from its negative. On the result files it recomputes the data of Compare and of the descent. It simulates two of the measured costs of the cubic rod and three of the costs with a bump again, and it checks that the exported files are the result files.

For Results the same file checks four things. The exported findings are those of `textblocks.findings`. The charts hold the numbers of the result files. A number stated in a finding is the rounded value of a mark of its chart. Every sentence on what to look at holds.

**The visitor's path.** The command `npm run e2e` builds the site for production, serves it locally, and drives it with Playwright in an installed browser. It does so once on a desktop screen of 1280 by 800 and once on a phone screen of 390 by 844 with touch input. The tests check the following.

- The rod is moving within three seconds under "Blue commits to a rule", and both bills grow and then level off.
- With no one steering, the rod runs away and the run stops with its message.
- From the default profile, the final bill of player 1 under its rule is not above its bill as a rival, and the final bills agree with the costs in `about.json` to 1e-4.
- A bump under the committed rule changes the control of player 1 at once. A bump under a plan leaves it unchanged and changes the control of player 2. The sentence under the cards says so in both cases.
- A drawn shape starts a run, and the same can be done with the keyboard alone.
- The tour opens from the header and steps through its six cards, with the mouse and with the keyboard.
- The About page has its headings, its numbers, the tour button, the repository link and the footer line.
- The header has the five pages in order on every page and leads from one to the next.
- On Compare the bar chart has its labels and the costs of the data file, and it says in words where the rod runs away. The switch to the average changes the chart and the sentence. Both committed gains are drawn, and the choice between them changes which one is solid. The chart after a bump marks the costs without it.
- On How it is computed the slider moves through the iterates, also from the keyboard. Play lights the four boxes in turn, can be paused, and stops at the last iterate. The slider for the number of cosine functions changes the curves. The three tiles show their check marks with the digits of the data file.
- On Results every finding shows its sentence and its status, and its chart where it has one. The expander gives the status and the table. Both links to the papers name PDF files that are in the repository.
- On each of the three pages, a data file that cannot be loaded gives one line with Retry, and Retry works.
- With the reduced-motion setting, the page opens on a still frame with a Play button.
- The file of the cubic rod is requested only after the switch. Under the default rules the cubic rod settles, at the costs that its data file records.
- On the cubic rod under a plan, the control for a drawn shape is disabled with its reason, and a bump leaves the control of player 1 unchanged.
- On the cubic rod, repeated bumps are reduced with one line and the run goes on. With no one steering the rod stays away from rest and the run does not stop.

Every one of these tests also fails if the page logs an error to the console or requests anything from another host.

**Accessibility.** The same command scans every page in the dark and in the light theme with axe, with the panels open and with each rod chosen. It fails on any finding of serious or critical impact. It also checks that no page and no chart is wider than the screen, and it saves a picture of each state in the folder `site/test-results/screens`. The command `npm run audit` runs Lighthouse on every page, for a phone and for a desktop screen, in the categories accessibility and best practices. Its reports go to the folder `site/test-results/lighthouse`.

## Privacy and third-party code

The site makes no request to another host when it runs. It sets no cookies and has no analytics. It keeps two settings in the local storage of the browser: whether the visitor has answered the invitation to the tour, and the theme the visitor chose.

Formulas are rendered by KaTeX, which is bundled with the site together with its fonts and is fetched from the site itself when Details is opened. All other text uses the fonts of the visitor's device. The copyright and license notices of the bundled code and fonts are in `THIRD_PARTY.md`, with the full texts of the three licenses, and the build copies them into the built site. The font license is also in `site/public/OFL.txt`.

## Build and preview

Node.js in a current long-term-support version is needed.

    cd site
    npm install
    npm run build
    npm run preview

The build checks the types and writes the static site to `site/dist`. The preview serves that folder locally and prints the address. For work on the sources, `npm run dev` serves them and reloads the page when a file changes.

    npm test
    npm run e2e
    npm run audit

The unit tests need the result files in the folder `results/site`. The browser tests use Microsoft Edge unless the environment variable `BROWSER_CHANNEL` is set to `chrome`. With `SITE_URL` set to an address, they test the site at that address in place of the local build. The audit uses Chrome, or the browser named by `CHROME_PATH`.

The published copy is at <https://eigenreza.github.io/pde-feedback-games/>. The workflow `.github/workflows/pages.yml` installs the packages, builds the site and hands the folder `site/dist` to GitHub Pages. It runs only when it is started by hand.

## Where this lives in the code

| File in `site/src` | Content |
|---|---|
| `sim.ts` | the time step, and the two interfaces through which it sees a rod and a set of rules |
| `linear.ts` | the linear rod and its laws |
| `cubic.ts`, `cubic-model.ts` | the cubic rod, its polynomial laws and stored plans, and its Details text |
| `shapes.ts` | the cosine functions, projections and bumps |
| `rod.ts` | the drawing of the rod |
| `play.ts`, `models.ts`, `main.ts` | the Play page |
| `about.ts`, `about-facts.ts`, `diagram.ts` | the About page |
| `chart-math.ts`, `charts.ts` | what a chart is made of, its text and table, and its drawing |
| `compare.ts`, `compare-facts.ts` | the Compare page |
| `method.ts`, `method-facts.ts` | the page How it is computed |
| `results.ts`, `results-facts.ts` | the Results page |
| `page.ts` | loading of a data file with Retry, option groups and tables for these three pages |
| `layout.ts`, `tour.ts` | the header, the footer, the theme and the tour |
| `details.ts`, `formula.ts` | the Details panels and the formulas |

| File in `src/pdegames` | Content |
|---|---|
| `sitedata.py` | the data of the Play page for both rods, and the reference runs |
| `sitepages.py` | the data of Compare, How it is computed and Results |
