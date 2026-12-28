"""Checks of the proved statements on committed feedback, on random games.

Each test evaluates one statement of the paper on a leader that commits to a
feedback law. The games are drawn with a fixed seed. Where a statement is an
identity, its two sides are computed by different routes: the routines of the
package on one side, and plain matrix computations or integration in time on
the other.
"""

import warnings
from itertools import combinations

import numpy as np
from scipy import linalg
from scipy.integrate import quad_vec, solve_ivp

from pdegames import commitstudy, cubiclaw, games, openloop, riccati
from pdegames.committed import CommittedProblem, Evaluation
from pdegames.poly import Poly, coefficients_on, forms_of_degree

SEED = 4004


def definite(rng, n, shift):
    """A random symmetric matrix whose eigenvalues are at least `shift`."""
    w = rng.standard_normal((n, n))
    return w @ w.T + shift * np.eye(n)


def random_game(rng, n, m1=1, m2=1, s1=0.0, s2=0.0, scale=1.0, growth=None):
    """A random game with positive definite state weights.

    With `growth` the matrix A is shifted so that the largest real part of
    its eigenvalues equals that number.
    """
    a = scale * rng.standard_normal((n, n))
    if growth is not None:
        a = a + (growth - np.linalg.eigvals(a).real.max()) * np.eye(n)
    return games.Game(
        A=a,
        B1=rng.standard_normal((n, m1)),
        B2=rng.standard_normal((n, m2)),
        Q1=definite(rng, n, 0.1),
        Q2=definite(rng, n, 0.1),
        r1=float(rng.uniform(0.3, 2.0)),
        r2=float(rng.uniform(0.3, 2.0)),
        s1=s1,
        s2=s2,
    )


def defining_defect(game, evaluation):
    """Largest relative residual of the equations that define an admissible gain and its cost matrices.

    Checked directly: the follower's Riccati equation, the follower's gain
    and the leader's Lyapunov equation. The value is infinite when the closed
    loop is not stable or a cost matrix is not positive semidefinite.
    """
    k, k2, p1, p2 = evaluation.K, evaluation.K2, evaluation.P1, evaluation.P2
    f = game.A - game.B1 @ k
    closed = f - game.B2 @ k2
    weight = game.Q2 + game.s2 * k.T @ k
    running = game.Q1 + game.r1 * k.T @ k + game.s1 * k2.T @ k2
    if np.linalg.eigvals(closed).real.max() >= 0.0:
        return np.inf
    if any(np.linalg.eigvalsh(p).min() < -1e-9 * np.abs(p).max() for p in (p1, p2)):
        return np.inf
    follower = f.T @ p2 + p2 @ f - p2 @ game.S2 @ p2 + weight
    leader = closed.T @ p1 + p1 @ closed + running
    tiny = np.finfo(float).tiny
    return max(
        np.abs(follower).max() / max(np.abs(f.T @ p2).max(), np.abs(weight).max(), tiny),
        np.abs(leader).max() / max(np.abs(closed.T @ p1).max(), np.abs(running).max(), tiny),
        np.abs(k2 - game.B2.T @ p2 / game.r2).max() / (1.0 + np.abs(k2).max()),
    )


# ---------------------------------------------------------------------- the follower's reply
def symmetric_riccati_solutions(f, s, q):
    """Real symmetric solutions of F' P + P F - P S P + Q = 0 from the Hamiltonian matrix.

    Every solution is the graph of an invariant subspace of dimension n. When
    the eigenvalues are distinct, such a subspace is spanned by n of the 2n
    eigenvectors, so the choices of n eigenvectors give all solutions.
    """
    n = f.shape[0]
    values, vectors = np.linalg.eig(np.block([[f, -s], [-q, -f.T]]))
    assert np.abs(values[:, None] - values[None, :])[~np.eye(2 * n, dtype=bool)].min() > 1e-6
    out = []
    for pick in combinations(range(2 * n), n):
        basis = vectors[:, list(pick)]
        if np.linalg.cond(basis[:n]) > 1e8:
            continue
        solution = basis[n:] @ np.linalg.inv(basis[:n])
        size = max(1.0, np.abs(solution).max())
        if np.abs(solution.imag).max() > 1e-8 * size or np.abs(solution - solution.T).max() > 1e-8 * size:
            continue
        out.append(solution.real)
    return out


def test_reply_is_unique_and_optimal_on_random_games():
    """The follower's reply: one stabilizing Riccati solution, and J2 = x0' P2 x0 + r2 int |u2 + K2 x|^2 for a control that is not a feedback."""
    rng = np.random.default_rng(SEED)
    for n, m1, m2, s2 in ((2, 1, 1, 0.0), (2, 2, 1, 0.7), (3, 1, 2, 0.0), (3, 1, 1, 0.4), (4, 2, 2, 0.0), (4, 1, 1, 1.2)):
        game = random_game(rng, n, m1, m2, s1=0.3, s2=s2)
        gain = rng.standard_normal((m1, n))
        evaluation = CommittedProblem(game, np.eye(n)).evaluate(gain)
        assert evaluation is not None and defining_defect(game, evaluation) < 1e-9
        p2, k2 = evaluation.P2, evaluation.K2
        assert np.linalg.eigvalsh(p2).min() >= -1e-12 * np.abs(p2).max()

        # (a) Among all symmetric solutions exactly one gives a stable closed loop, and it is the one of the code.
        f = game.A - game.B1 @ gain
        weight = game.Q2 + game.s2 * gain.T @ gain
        solutions = symmetric_riccati_solutions(f, game.S2, weight)
        assert len(solutions) >= 2
        stabilizing = []
        for solution in solutions:
            residual = f.T @ solution + solution @ f - solution @ game.S2 @ solution + weight
            assert np.abs(residual).max() < 1e-10 * (1.0 + np.abs(solution).max()) ** 2
            if np.linalg.eigvals(f - game.S2 @ solution).real.max() < 0.0:
                stabilizing.append(solution)
        assert len(stabilizing) == 1
        assert np.abs(stabilizing[0] - p2).max() < 1e-10 * np.abs(p2).max()

        # (b) The follower uses another stabilizing feedback plus decaying signals, which is not a feedback of the state.
        # The other gain is the reply for the system with all growth rates raised by one half, so the state decays at least at that rate.
        other = game.B2.T @ riccati.care(f + 0.5 * np.eye(n), game.B2, weight, game.r2) / game.r2
        assert np.linalg.eigvals(f - game.B2 @ other).real.max() < -0.5
        amplitudes, rates, frequencies = rng.standard_normal(m2), rng.uniform(0.5, 2.0, m2), rng.uniform(0.0, 3.0, m2)
        x0 = rng.standard_normal(n)

        def rhs(t, y):
            x = y[:n]
            u2 = -other @ x + amplitudes * np.exp(-rates * t) * np.cos(frequencies * t)
            return np.concatenate([f @ x + game.B2 @ u2, [x @ weight @ x + game.r2 * u2 @ u2, np.sum((u2 + k2 @ x) ** 2)]])

        end = solve_ivp(rhs, (0.0, 70.0), np.concatenate([x0, [0.0, 0.0]]), method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1]
        assert np.linalg.norm(end[:n]) < 1e-11
        cost, square = end[n], game.r2 * end[n + 1]
        assert abs(cost - (x0 @ p2 @ x0 + square)) < 1e-10 * cost
        assert square > 1e-3 * cost


# ---------------------------------------------------------------------- Nash and team
def nash_by_alternating_replies(game, sweeps=200):
    """Matrices P1, P2 of a feedback Nash equilibrium by alternating best replies with the library solver alone, or None."""
    m1, m2 = game.B1.shape[1], game.B2.shape[1]
    k1 = np.zeros((m1, game.n))
    try:
        for _ in range(sweeps):
            p2 = linalg.solve_continuous_are(game.A - game.B1 @ k1, game.B2, game.Q2 + game.s2 * k1.T @ k1, game.r2 * np.eye(m2))
            k2 = game.B2.T @ p2 / game.r2
            p1 = linalg.solve_continuous_are(game.A - game.B2 @ k2, game.B1, game.Q1 + game.s1 * k2.T @ k2, game.r1 * np.eye(m1))
            change = np.abs(game.B1.T @ p1 / game.r1 - k1).max()
            k1 = game.B1.T @ p1 / game.r1
            if change <= 1e-12 * (1.0 + np.abs(k1).max()):
                return p1, p2
    except (np.linalg.LinAlgError, ValueError):
        pass
    return None


def test_nash_gain_is_admissible_and_reproduces_the_nash_costs_with_cross_weights():
    """Nash and team, part (a), with s1, s2 > 0: the leader's Nash gain is admissible, and the reply to it and the matrix P1 are those of the equilibrium."""
    rng = np.random.default_rng(SEED)
    verified = 0
    for _ in range(20):
        n, m1, m2 = int(rng.integers(2, 5)), int(rng.integers(1, 3)), int(rng.integers(1, 3))
        game = random_game(rng, n, m1, m2, s1=float(rng.uniform(0.05, 0.5)), s2=float(rng.uniform(0.05, 0.5)), scale=0.5)
        sigma0 = definite(rng, n, 0.2)
        found = nash_by_alternating_replies(game)
        if found is None:
            continue
        p1, p2 = found
        k1, k2 = game.B1.T @ p1 / game.r1, game.B2.T @ p2 / game.r2
        # The hypothesis: the coupled Riccati equations in the form of the paper, and a stable closed loop.
        a1, a2 = game.A - game.B2 @ k2, game.A - game.B1 @ k1
        first = a1.T @ p1 + p1 @ a1 - p1 @ game.S1 @ p1 + game.Q1 + game.s1 * k2.T @ k2
        second = a2.T @ p2 + p2 @ a2 - p2 @ game.S2 @ p2 + game.Q2 + game.s2 * k1.T @ k1
        if max(np.abs(first).max(), np.abs(second).max()) > 1e-10 * (1.0 + max(np.abs(p1).max(), np.abs(p2).max())) ** 2:
            continue
        if np.linalg.eigvals(game.A - game.B1 @ k1 - game.B2 @ k2).real.max() >= 0.0:
            continue
        verified += 1
        evaluation = CommittedProblem(game, sigma0).evaluate(k1)
        assert evaluation is not None and defining_defect(game, evaluation) < 1e-9
        assert np.abs(evaluation.K2 - k2).max() < 1e-9 * (1.0 + np.abs(k2).max())
        assert np.abs(evaluation.P2 - p2).max() < 1e-9 * np.abs(p2).max()
        assert np.abs(evaluation.P1 - p1).max() < 1e-9 * np.abs(p1).max()
        assert abs(evaluation.leader_cost - np.trace(p1 @ sigma0)) < 1e-9 * np.trace(p1 @ sigma0)
    assert verified >= 15


def test_team_cost_matrix_is_a_lower_bound_for_every_admissible_gain():
    """Nash and team, part (b): with a common cost, P1(K) = P2(K) >= P for random admissible gains, with equality at the team gain."""
    rng = np.random.default_rng(SEED)
    checked = 0
    for _ in range(12):
        n, m1, m2 = int(rng.integers(2, 5)), int(rng.integers(1, 3)), int(rng.integers(1, 3))
        base = random_game(rng, n, m1, m2)
        game = games.Game(base.A, base.B1, base.B2, base.Q1, base.Q1, base.r1, base.r2, s1=base.r2, s2=base.r1)
        value = riccati.care(game.A, np.hstack([game.B1, game.B2]), game.Q1, np.diag([game.r1] * m1 + [game.r2] * m2))
        coupling = game.S1 + game.S2
        assert np.abs(game.A.T @ value + value @ game.A - value @ coupling @ value + game.Q1).max() < 1e-10 * (1.0 + np.abs(value).max()) ** 2
        assert np.linalg.eigvals(game.A - coupling @ value).real.max() < 0.0
        team_gain = game.B1.T @ value / game.r1
        problem = CommittedProblem(game, np.eye(n))
        at_team = problem.evaluate(team_gain)
        assert at_team is not None and defining_defect(game, at_team) < 1e-9
        assert np.abs(at_team.P1 - value).max() < 1e-10 * np.abs(value).max()
        assert np.abs(at_team.P2 - value).max() < 1e-10 * np.abs(value).max()
        # Gains near the team gain, far from it, and unrelated to it.
        gains = [team_gain + scale * rng.standard_normal(team_gain.shape) for scale in (0.1, 1.0, 5.0)]
        gains += [scale * rng.standard_normal(team_gain.shape) for scale in (1.0, 3.0)]
        for gain in gains:
            evaluation = problem.evaluate(gain)
            if evaluation is None:
                continue
            checked += 1
            assert defining_defect(game, evaluation) < 1e-9
            assert np.abs(evaluation.P1 - evaluation.P2).max() < 1e-10 * np.abs(evaluation.P2).max()
            difference = evaluation.P2 - value
            assert np.linalg.eigvalsh(difference).min() >= -1e-10 * np.abs(evaluation.P2).max()
            assert np.trace(difference) > 0.0
    assert checked >= 50


# ---------------------------------------------------------------------- one state
def test_one_state_minima_for_stable_and_neutral_systems():
    """Two local minima, parts (b), (d), (e): the minima counted on a grid follow the stated condition, and the global minimum is where the statement puts it."""
    rng = np.random.default_rng(SEED)
    grid = np.linspace(-20.0, 20.0, 160001)
    spacing = grid[1] - grid[0]
    one = np.ones((1, 1))
    cases = {"two minima": 0, "one minimum": 0, "stable": 0, "neutral with two minima": 0}
    for draw in range(120):
        a = (0.0, -float(rng.uniform(0.05, 2.0)), float(rng.uniform(0.05, 2.0)))[draw % 3]
        b1, b2 = rng.uniform(0.5, 1.5, 2) * rng.choice([-1.0, 1.0], 2)
        q1, q2 = float(rng.uniform(0.05, 12.0)), float(rng.uniform(0.02, 2.0))
        r1, r2 = rng.uniform(0.3, 2.0, 2)
        rho, c = r1 / b1**2, b2**2 * q2 / r2
        costs = commitstudy.scalar_leader_cost(grid, a, c, rho, q1)
        inner = costs[1:-1]
        minima = grid[1:-1][(inner < costs[:-2]) & (inner <= costs[2:])]

        # (b) The number of local minima on the grid against the condition on the data.
        two = a * a + q1 / rho > 2.0 * c + 3.0 * (a * a * c * c) ** (1.0 / 3.0)
        assert len(minima) == (2 if two else 1)
        cases["two minima" if two else "one minimum"] += 1
        lowest = grid[np.argmin(costs)]

        def at_stationary_point(z):
            # The general code at the gain K = (a - z) / b1: the closed formula for the cost and a vanishing gradient.
            problem = CommittedProblem(games.Game(a * one, b1 * one, b2 * one, q1 * one, q2 * one, r1, r2), one)
            evaluation = problem.evaluate(np.array([[(a - z) / b1]]))
            expected = commitstudy.scalar_leader_cost(z, a, c, rho, q1)
            assert abs(evaluation.leader_cost - expected) < 1e-10 * expected
            assert abs(problem.gradient(evaluation)[0, 0]) < 1e-8 * (1.0 + expected)
            return evaluation

        if a < 0.0:
            # (d) The global minimum is at the smallest root of the cubic, to the left of a.
            roots = np.roots([1.0, 0.0, 2.0 * c - a * a - q1 / rho, -2.0 * a * c])
            smallest = np.sort(roots[np.abs(roots.imag) < 1e-9].real)[0]
            assert smallest < a
            assert abs(lowest - smallest) <= spacing
            at_stationary_point(smallest)
            cases["stable"] += 1
        if a == 0.0 and q1 / rho > 2.0 * c:
            # (e) Two global minima at plus and minus the square root of q1 / rho - 2 c, with the same cost.
            z = np.sqrt(q1 / rho - 2.0 * c)
            assert len(minima) == 2
            assert abs(minima[0] + z) <= spacing and abs(minima[1] - z) <= spacing
            left, right = commitstudy.scalar_leader_cost(np.array([-z, z]), a, c, rho, q1)
            assert abs(left - right) < 1e-12 * right
            assert abs(costs.min() - right) < 1e-8 * right
            # The follower pays more at the minimum on the right, by the general code.
            assert at_stationary_point(z).follower_cost > at_stationary_point(-z).follower_cost
            cases["neutral with two minima"] += 1
    assert min(cases.values()) >= 20


# ---------------------------------------------------------------------- the edge of the admissible gains
def evaluation_from_hamiltonian(game, gain, sigma0):
    """The follower's reply and both cost matrices from the stable subspace of the Hamiltonian matrix, without the package.

    One Newton step on the Riccati equation follows, which removes most of
    the rounding error of the subspace when the solution is large. Returns
    None when the subspace does not have the dimension of the state or the
    closed loop is not stable.
    """
    n = game.n
    f = game.A - game.B1 @ gain
    weight = game.Q2 + game.s2 * gain.T @ gain
    _, basis, dimension = linalg.schur(np.block([[f, -game.S2], [-weight, -f.T]]), output="real", sort="lhp")
    if dimension != n:
        return None
    p2 = np.linalg.solve(basis[:n, :n].T, basis[n:, :n].T).T
    k2 = game.B2.T @ (p2 + p2.T) / (2.0 * game.r2)
    if np.linalg.eigvals(f - game.B2 @ k2).real.max() >= 0.0:
        return None
    p2 = linalg.solve_continuous_lyapunov((f - game.B2 @ k2).T, -(weight + game.r2 * k2.T @ k2))
    p2 = 0.5 * (p2 + p2.T)
    k2 = game.B2.T @ p2 / game.r2
    closed = f - game.B2 @ k2
    if np.linalg.eigvals(closed).real.max() >= 0.0:
        return None
    p1 = linalg.solve_continuous_lyapunov(closed.T, -(game.Q1 + game.r1 * gain.T @ gain + game.s1 * k2.T @ k2))
    return Evaluation(gain, k2, p1, p2, closed, float(np.trace(p1 @ sigma0)), float(np.trace(p2 @ sigma0)))


def test_leader_cost_grows_at_a_second_kind_of_gain_that_is_not_admissible():
    """The cost at the edge of the admissible gains: the leader's cost grows on the approach to gains that are not admissible for two different reasons."""
    rng = np.random.default_rng(SEED)
    for draw in range(24):
        first_kind = draw % 2 == 0
        n = int(rng.integers(3, 5)) if first_kind else int(rng.integers(2, 5))
        base = random_game(rng, n, s1=float(rng.choice([0.0, 0.5])), s2=float(rng.choice([0.0, 0.5])))
        a, b1, b2, q2, s2 = base.A.copy(), base.B1, base.B2.copy(), base.Q2, base.s2
        if first_kind:
            # Under the gain the last state grows on its own and the follower does not act on it,
            # so the follower cannot stabilize.
            a[-1, :-1] = 0.0
            a[-1, -1] = rng.uniform(0.2, 1.0)
            b2[-1] = 0.0
            edge = np.zeros((1, n))
            edge[0, -1] = (a[-1, -1] - rng.uniform(0.1, 0.5)) / b1[-1, 0]
            f = a - b1 @ edge
            assert np.all(f[-1, :-1] == 0.0) and f[-1, -1] > 0.0 and np.all(b2[-1] == 0.0)
        else:
            # The follower pays for its own effort only, and A - B1 K has an eigenvalue at zero.
            # The follower can stabilize at a cost as small as it likes, but no stabilizing reply is the best one.
            q2, s2 = np.zeros((n, n)), 0.0
            start, direction = rng.standard_normal((2, 1, n))
            # The determinant of A - B1 (start + t direction) is affine in t, because B1 has one column.
            at_zero, at_one = (np.linalg.det(a - b1 @ (start + t * direction)) for t in (0.0, 1.0))
            assert abs(at_one - at_zero) > 1e-6
            edge = start - at_zero / (at_one - at_zero) * direction
            f = a - b1 @ edge
            assert np.abs(np.linalg.eigvals(f)).min() < 1e-12 * np.abs(f).max()
            assert riccati.is_stable(f - b2 @ riccati.stabilizing_gain(f + 0.01 * np.eye(n), b2))
        game = games.Game(a, b1, b2, base.Q1, q2, base.r1, base.r2, base.s1, s2)
        sigma0 = definite(rng, n, 0.3)
        problem = CommittedProblem(game, sigma0)
        if first_kind:
            # The code rejects the gain. In the other case the eigenvalue is zero up to rounding only,
            # so the code is not asked about the gain itself.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assert problem.evaluate(edge) is None
        approach = rng.standard_normal(edge.shape)
        approach /= np.linalg.norm(approach)
        # Close to such a gain the Riccati iteration of the package can stop without a result, and the gain
        # then counts as not admissible. The costs along the approach therefore come from the Hamiltonian
        # matrix, and the package is compared with them at the three larger distances. The cost matrices
        # are large there, so the equations hold to fewer digits than elsewhere in this file.
        costs = []
        for distance in (1e-1, 1e-2, 1e-3, 1e-4):
            gain = edge + distance * approach
            evaluation = evaluation_from_hamiltonian(game, gain, sigma0)
            assert evaluation is not None and defining_defect(game, evaluation) < 1e-3
            costs.append(evaluation.leader_cost)
            if distance >= 1e-3:
                by_the_package = problem.evaluate(gain)
                assert by_the_package is not None
                assert abs(by_the_package.leader_cost - evaluation.leader_cost) < 5e-2 * evaluation.leader_cost
        # The cost increases over three decades of the distance, in the last one by more than a factor of three.
        assert all(later > earlier for earlier, later in zip(costs[:-1], costs[1:]))
        assert costs[-1] > 3.0 * costs[-2]
        assert costs[-1] > 100.0 * costs[0] and costs[-1] > 1e4


# ---------------------------------------------------------------------- the announced plan
def reply_beats_perturbed_replies(rng, game, size=3, floor=1e-8):
    """For one game: the reply -(1/r2) B2' (P x + h) to a schedule of decaying exponentials against perturbed controls."""
    n, m1, m2 = game.n, game.B1.shape[1], game.B2.shape[1]
    # The schedule u1(t) = C exp(M t) eta0 with a stable M.
    generator = -np.diag(rng.uniform(0.3, 2.0, size)) + 0.3 * np.triu(rng.standard_normal((size, size)), 1)
    readout = rng.standard_normal((m1, size))
    eta0, x0 = rng.standard_normal(size), rng.standard_normal(n)
    reply = openloop.reply_to_plan(game, 2, generator, readout)
    p = reply.P
    stable = game.A - game.S2 @ p
    assert np.abs(game.A.T @ p + p @ game.A - p @ game.S2 @ p + game.Q2).max() < 1e-10 * (1.0 + np.abs(p).max()) ** 2
    assert np.linalg.eigvals(stable).real.max() < 0.0

    # The term h of the reply, from its definition as an integral over the rest of the schedule.
    for t in (0.0, 0.7, 2.0):
        by_quadrature = quad_vec(
            lambda tau: linalg.expm(stable.T * (tau - t)) @ p @ game.B1 @ readout @ linalg.expm(generator * tau) @ eta0,
            t,
            t + 150.0,
            epsabs=1e-12,
            epsrel=1e-12,
        )[0]
        in_the_code = reply.G @ linalg.expm(generator * t) @ eta0
        assert np.abs(by_quadrature - in_the_code).max() < 1e-10 * (1.0 + np.abs(in_the_code).max())

    # The follower's cost under the reply, by the code and by the closed formula of the proof.
    _, _, cost_matrix = openloop.costs_of_plan_against_reply(game, generator, readout, reply)
    joint_start = np.concatenate([x0, eta0])
    lowest = float(joint_start @ cost_matrix @ joint_start)
    h_matrix = reply.G
    integrand = h_matrix.T @ game.B1 @ readout + readout.T @ game.B1.T @ h_matrix - h_matrix.T @ game.S2 @ h_matrix + game.s2 * readout.T @ readout
    formula = x0 @ p @ x0 + 2.0 * (h_matrix @ eta0) @ x0 + eta0 @ riccati.lyapunov(generator, integrand) @ eta0
    assert abs(lowest - formula) < 1e-11 * abs(formula)

    # Perturbed controls: other gains on the state and on the schedule, and added signals that are functions of time alone.
    compared = 0
    smallest_excess = np.inf
    for index in range(240):
        scale = (0.03, 0.3, 1.0)[index % 3]
        kind = (index // 3) % 3
        d_state = scale * rng.standard_normal((m2, n)) if kind != 0 else np.zeros((m2, n))
        d_plan = scale * rng.standard_normal((m2, size)) if kind != 0 else np.zeros((m2, size))
        d_signal = scale * rng.standard_normal((m2, 2)) if kind != 1 else np.zeros((m2, 2))
        signal_generator = -np.diag(rng.uniform(0.3, 3.0, 2))
        signal0 = rng.standard_normal(2)
        f = linalg.block_diag(generator, signal_generator)
        c1 = np.hstack([readout, np.zeros((m1, 2))])
        perturbed = openloop.ReplyToPlan(p, np.hstack([reply.G, np.zeros((n, 2))]), reply.state_gain + d_state, np.hstack([reply.plan_gain + d_plan, d_signal]))
        try:
            joint, _, perturbed_matrix = openloop.costs_of_plan_against_reply(game, f, c1, perturbed)
        except riccati.NoStabilizingSolution:
            continue
        compared += 1
        begin = np.concatenate([x0, eta0, signal0])
        excess = float(begin @ perturbed_matrix @ begin) - lowest
        assert excess > 0.0
        smallest_excess = min(smallest_excess, excess / lowest)
        # The excess is r2 times the integral of the squared distance to the reply along the trajectory.
        deviation = np.hstack([d_state, d_plan, d_signal])
        square = game.r2 * float(begin @ riccati.lyapunov(joint, deviation.T @ deviation) @ begin)
        assert abs(excess - square) < 1e-11 * (lowest + excess)
    assert compared >= 200
    assert smallest_excess > floor


def test_follower_reply_to_a_schedule_beats_perturbed_replies():
    """Announced plan, part (a): against a schedule of decaying exponentials the reply -(1/r2) B2' (P x + h) costs the follower less than perturbed controls.

    The second game has a state cost of rank one for the follower. It is
    detectable and not positive definite, which is the hypothesis of the lemma.
    """
    rng = np.random.default_rng(SEED)
    game = random_game(rng, 3, 1, 2, s1=0.4, s2=0.25, growth=0.5)
    reply_beats_perturbed_replies(rng, game)
    row = rng.standard_normal((1, 3))
    singular = games.Game(game.A, game.B1, game.B2, game.Q1, row.T @ row, game.r1, game.r2, game.s1, game.s2)
    assert np.linalg.eigvalsh(singular.Q2)[1] < 1e-12 * np.linalg.eigvalsh(singular.Q2)[2]
    unstable = [value for value in np.linalg.eigvals(game.A) if value.real >= 0.0]
    assert unstable
    for value in unstable:
        # Detectable: no eigenvector of an unstable eigenvalue lies in the kernel of the state cost.
        assert np.linalg.svd(np.vstack([game.A - value * np.eye(3), row]), compute_uv=False)[-1] > 1e-3
    reply_beats_perturbed_replies(rng, singular, floor=1e-9)


# ---------------------------------------------------------------------- descent
def game_with_an_edge(rng, n, block):
    """A game and a starting gain for which the admissible gains on the first `block` states have an edge.

    The first states do not depend on the others and the follower does not
    act on them, and on their own they are unstable. A gain on these states
    is then admissible exactly when it stabilizes them, whatever the follower
    does. The starting gain is the leader's regulator gain for these states.
    """
    base = random_game(rng, n, s1=0.6, s2=0.2)
    a, b2 = base.A.copy(), base.B2.copy()
    a[:block, block:] = 0.0
    a[:block, :block] += (0.3 - np.linalg.eigvals(a[:block, :block]).real.max()) * np.eye(block)
    b2[:block] = 0.0
    game = games.Game(a, base.B1, b2, base.Q1, base.Q2, base.r1, base.r2, base.s1, base.s2)
    start = np.zeros((1, n))
    start[:, :block] = base.B1[:block].T @ riccati.care(a[:block, :block], base.B1[:block], np.eye(block), 1.0)
    return game, start


def descent_cases(rng):
    """Four random games started at the zero gain and two games with an edge of the admissible gains."""
    cases = []
    for n, modes in ((2, None), (3, 2), (4, 2), (3, None)):
        game = random_game(rng, n, s1=0.6, s2=0.2, growth=0.5)
        cases.append((game, definite(rng, n, 0.2), modes, np.zeros((1, n)), False))
    for n, modes in ((3, 2), (4, 2)):
        # A large covariance gives a large gradient, so that first trial steps leave the admissible gains.
        game, start = game_with_an_edge(rng, n, modes)
        cases.append((game, 30.0 * definite(rng, n, 0.2), modes, start, True))
    return cases


def test_plain_gradient_descent_stays_admissible_and_decreases():
    """Descent stays admissible, with a constant alpha in (0, 1): steps halved from t = 1 stay admissible, lower the cost and reach a stationary gain."""
    rng = np.random.default_rng(SEED)
    for game, sigma0, modes, start, with_edge in descent_cases(rng):
        problem = CommittedProblem(game, sigma0, modes=modes)
        if with_edge:
            assert problem.evaluate(np.zeros_like(start)) is None
        left = 0
        for alpha in (0.5, 1e-4):
            gain, evaluation = start, problem.evaluate(start)
            assert evaluation is not None and defining_defect(game, evaluation) < 1e-9
            first_cost = evaluation.leader_cost
            first_gradient = np.linalg.norm(problem.restrict(problem.gradient(evaluation)))
            guaranteed, flat, ended = 0.0, 0, False
            for _ in range(1000):
                gradient = problem.restrict(problem.gradient(evaluation))
                square = float(np.sum(gradient * gradient))
                if np.sqrt(square) <= 1e-7 * (1.0 + evaluation.leader_cost):
                    ended = True
                    break
                # The first step in 1, 1/2, 1/4, ... that is admissible and lowers the cost by alpha t |G|^2.
                step, accepted = 1.0, None
                for _ in range(60):
                    trial = problem.evaluate(gain - step * gradient)
                    if trial is None:
                        left += 1
                    elif trial.leader_cost <= evaluation.leader_cost - alpha * step * square:
                        accepted = trial
                        break
                    step *= 0.5
                if accepted is None:
                    # No step is accepted once the demanded decrease is below the rounding level of the cost.
                    ended = True
                    break
                assert defining_defect(game, accepted) < 1e-9
                assert accepted.leader_cost <= evaluation.leader_cost
                guaranteed += alpha * step * square
                flat = flat + 1 if evaluation.leader_cost - accepted.leader_cost <= 1e-13 * (1.0 + evaluation.leader_cost) else 0
                gain, evaluation = gain - step * gradient, accepted
                if modes is not None:
                    assert np.all(gain[:, modes:] == 0.0)
                if flat >= 5:
                    # Five steps in a row changed the cost by no more than its rounding level.
                    ended = True
                    break
            assert ended
            cost = evaluation.leader_cost
            assert cost < first_cost
            assert guaranteed <= first_cost - cost + 1e-10 * first_cost
            # The gradient at the last iterate is small, by the formula and by central differences of the cost.
            last_gradient = np.linalg.norm(problem.restrict(problem.gradient(evaluation)))
            assert last_gradient <= 1e-5 * (1.0 + cost) and last_gradient <= 1e-4 * first_gradient
            for _ in range(3):
                direction = problem.restrict(rng.standard_normal(gain.shape))
                direction /= np.linalg.norm(direction)
                slope = (problem.cost(gain + 1e-5 * direction) - problem.cost(gain - 1e-5 * direction)) / 2e-5
                assert abs(slope) <= 1e-5 * (1.0 + cost)
        # With an edge some trial gains were not admissible, and the step rule turned them down.
        assert left > 0 or not with_edge


def test_plain_gradient_descent_in_scaled_variables_stays_admissible_and_decreases():
    """Descent stays admissible, last sentence: the same in the variables Z = K L of the code, with the first trial step min(1, 1/|G|).

    L is the Cholesky factor of the state covariance at the start, as in the
    code. The gradient with respect to Z is the gradient with respect to K
    times the inverse of L transposed.
    """
    rng = np.random.default_rng(SEED)
    for game, sigma0, modes, start, with_edge in descent_cases(rng):
        problem = CommittedProblem(game, sigma0, modes=modes)
        free = problem.free
        factor = problem.factor_at(start)

        def gain_of(z):
            gain = np.zeros_like(start)
            gain[:, :free] = np.linalg.solve(factor.T, z.T).T
            return gain

        def scaled_gradient(evaluation):
            return np.linalg.solve(factor, problem.gradient(evaluation)[:, :free].T).T

        left = 0
        # The first trial step is min(1, 1/|G|) as in the code, or the fixed number 1000, which is long enough to leave the admissible gains.
        for alpha, fixed in ((0.5, None), (1e-4, None), (0.5, 1000.0)):
            z = start[:, :free] @ factor
            evaluation = problem.evaluate(gain_of(z))
            assert evaluation is not None
            first_cost = evaluation.leader_cost
            first_gradient = np.linalg.norm(scaled_gradient(evaluation))
            guaranteed, flat, ended, smallest_first = 0.0, 0, False, np.inf
            for _ in range(2000):
                gradient = scaled_gradient(evaluation)
                square = float(np.sum(gradient * gradient))
                if np.sqrt(square) <= 1e-7 * (1.0 + evaluation.leader_cost):
                    ended = True
                    break
                step, accepted = (min(1.0, 1.0 / np.sqrt(square)) if fixed is None else fixed), None
                smallest_first = min(smallest_first, step)
                for _ in range(60):
                    trial = problem.evaluate(gain_of(z - step * gradient))
                    if trial is None:
                        left += 1
                    elif trial.leader_cost <= evaluation.leader_cost - alpha * step * square:
                        accepted = trial
                        break
                    step *= 0.5
                if accepted is None:
                    ended = True
                    break
                assert defining_defect(game, accepted) < 1e-9
                assert accepted.leader_cost <= evaluation.leader_cost
                guaranteed += alpha * step * square
                flat = flat + 1 if evaluation.leader_cost - accepted.leader_cost <= 1e-13 * (1.0 + evaluation.leader_cost) else 0
                z, evaluation = z - step * gradient, accepted
                if flat >= 5:
                    ended = True
                    break
            assert ended
            cost = evaluation.leader_cost
            assert cost < first_cost
            assert guaranteed <= first_cost - cost + 1e-10 * first_cost
            # The first trial steps stay away from zero, which is what the corollary asks of them.
            assert smallest_first >= min(1.0, 1.0 / first_gradient) * 1e-3 or fixed is not None
            last_gradient = np.linalg.norm(scaled_gradient(evaluation))
            assert last_gradient <= 1e-5 * (1.0 + cost) and last_gradient <= 1e-4 * first_gradient
        # With an edge and the long first step some trial gains were not admissible, and the step rule turned them down.
        assert left > 0 or not with_edge


# ---------------------------------------------------------------------- cubic terms
def quartic_gradient_terms(x):
    """Partial derivatives of the monomials x1^(4-j) x2^j, j = 0..4, at a point: two rows of five numbers."""
    j = np.arange(5)
    return np.array([(4 - j) * x[0] ** np.maximum(3 - j, 0) * x[1] ** j, j * x[0] ** (4 - j) * x[1] ** np.maximum(j - 1, 0)])


def quartic_form_with_lie_derivative(closed, rhs, rng):
    """Coefficients on x1^(4-j) x2^j of the quartic form p with grad p(x) . (closed x) = rhs(x).

    Both sides are quartic forms in two variables, so the equation at 40
    random points determines the five coefficients.
    """
    points = rng.standard_normal((40, 2))
    rows = np.array([(closed @ x) @ quartic_gradient_terms(x) for x in points])
    values = np.array([rhs(x) for x in points])
    coefficients = np.linalg.lstsq(rows, values, rcond=None)[0]
    assert np.abs(rows @ coefficients - values).max() < 1e-10 * (1.0 + np.abs(values).max())
    return coefficients


def test_quartic_forms_with_cross_weights_are_additive_in_drift_and_law():
    """Cubic terms at fourth order, parts (a), (b), with s1, s2 > 0: the quadratic form ignores the cubic terms, the quartic form is F(f3) + G(c), both linear."""
    rng = np.random.default_rng(SEED)
    game = random_game(rng, 2, s1=0.4, s2=0.3, scale=0.5, growth=0.4)
    gain = rng.standard_normal((1, 2))
    evaluation = CommittedProblem(game, np.eye(2)).evaluate(gain)
    assert evaluation is not None and defining_defect(game, evaluation) < 1e-9
    quadratics, cubics, quartics = (forms_of_degree(2, degree) for degree in (2, 3, 4))
    assert quartics.tolist() == [[4 - j, j] for j in range(5)]

    def forms(drift_cubic, law_cubic):
        """Coefficient vectors of the quadratic and the quartic form of the leader's cost, by the code."""
        drift = [Poly.linear(game.A[i]) + Poly.from_arrays(cubics, drift_cubic[i]) for i in range(2)]
        law = [Poly.linear(-gain[0]) + Poly.from_arrays(cubics, law_cubic)]
        value = cubiclaw.leader_expansion(drift, game, law, 4).V1
        return coefficients_on(value.part(2), quadratics), coefficients_on(value.part(4), quartics)

    f3, other_f3 = rng.standard_normal((2, 2, 4))
    c, other_c = rng.standard_normal((2, 4))
    no_f3, no_c = np.zeros((2, 4)), np.zeros(4)
    quartic = forms(f3, c)[1]
    quartic_of_drift, quartic_of_law = forms(f3, no_c)[1], forms(no_f3, c)[1]
    size = np.abs(quartic).max()
    assert min(np.abs(quartic_of_drift).max(), np.abs(quartic_of_law).max()) > 1e-2

    # (a) The quadratic form is x' P1(K) x whatever the cubic terms are.
    expected = coefficients_on(Poly.quadratic(evaluation.P1), quadratics)
    for drift_cubic, law_cubic in ((f3, c), (f3, no_c), (no_f3, c), (no_f3, no_c), (other_f3, other_c)):
        assert np.abs(forms(drift_cubic, law_cubic)[0] - expected).max() < 1e-11 * np.abs(expected).max()

    # (b) The quartic form is the sum of a part from the drift and a part from the law, and it vanishes without both.
    assert np.abs(forms(no_f3, no_c)[1]).max() < 1e-11 * size
    assert np.abs(quartic - quartic_of_drift - quartic_of_law).max() < 1e-11 * size
    # Each part is linear, and the part from the law is the same with another drift.
    assert np.abs(forms(no_f3, 0.7 * c - 1.9 * other_c)[1] - 0.7 * quartic_of_law + 1.9 * forms(no_f3, other_c)[1]).max() < 1e-11 * size
    assert np.abs(forms(1.3 * f3 + 0.4 * other_f3, no_c)[1] - 1.3 * quartic_of_drift - 0.4 * forms(other_f3, no_c)[1]).max() < 1e-11 * size
    assert np.abs(forms(other_f3, c)[1] - forms(other_f3, no_c)[1] - quartic_of_law).max() < 1e-11 * size

    # The two equations of degree four of the proof, solved here without the code, give the same quartic form.
    k, k2, p1, p2 = gain[0], evaluation.K2[0], evaluation.P1, evaluation.P2
    b1, b2 = game.B1[:, 0], game.B2[:, 0]

    def cubic_terms(x):
        monomials = np.array([x[0] ** 3, x[0] ** 2 * x[1], x[0] * x[1] ** 2, x[1] ** 3])
        return f3 @ monomials, c @ monomials

    def follower_rhs(x):
        drift_term, law_term = cubic_terms(x)
        return -2.0 * x @ p2 @ (drift_term + b1 * law_term) + 2.0 * game.s2 * (k @ x) * law_term

    follower_quartic = quartic_form_with_lie_derivative(evaluation.closed_loop, follower_rhs, rng)

    def leader_rhs(x):
        drift_term, law_term = cubic_terms(x)
        follower_term = -(b2 @ (quartic_gradient_terms(x) @ follower_quartic)) / (2.0 * game.r2)
        return -2.0 * x @ p1 @ (drift_term + b1 * law_term + b2 * follower_term) + 2.0 * game.r1 * (k @ x) * law_term + 2.0 * game.s1 * (k2 @ x) * follower_term

    own = quartic_form_with_lie_derivative(evaluation.closed_loop, leader_rhs, rng)
    assert np.abs(own - quartic).max() < 1e-10 * size
