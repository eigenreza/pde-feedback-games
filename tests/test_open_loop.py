"""Checks of open-loop Nash, its finite-horizon limit and the announced plan."""

import numpy as np
import pytest
from scipy import linalg

from pdegames import galerkin, games, openloop, riccati


@pytest.mark.parametrize("n", [4, 8])
def test_open_loop_nash_is_a_pair_of_mutual_best_replies(n):
    game = games.model_game(n)
    solution = openloop.open_loop_nash(game)
    plan = solution.plan
    assert solution.residual < 1e-9
    for player, own, other in ((1, plan.c1, plan.c2), (2, plan.c2, plan.c1)):
        reply = openloop.reply_to_plan(game, player, plan.F, other)
        assert np.abs(-(reply.state_gain + reply.plan_gain) - own).max() < 1e-8 * np.abs(own).max()


def test_open_loop_necessary_conditions_have_more_stable_solutions_than_states():
    """With two unstable modes the matrix of the necessary conditions has n + 2 stable eigenvalues."""
    for n in (4, 8, 16):
        game = games.model_game(n)
        solution = openloop.open_loop_nash(game)
        assert solution.stable_eigenvalues == n + 2
        assert solution.separation > 0.1


def test_finite_horizon_equilibria_approach_the_selected_one():
    game = games.model_game(4)
    selected = openloop.open_loop_nash(game)
    result = openloop.finite_horizon_open_loop_nash(game, horizons=(5.0, 10.0, 20.0, 40.0, 80.0))
    rows = openloop.horizon_convergence(result)
    assert rows[-1]["cost_change"] < 1e-6 and rows[-1]["gain_change"] < 1e-6
    l1, l2 = openloop.plan_cost_matrices(game, selected.plan)
    assert np.abs(result[80.0]["L1"] - l1).max() < 1e-7 * np.abs(l1).max()
    assert np.abs(result[80.0]["L2"] - l2).max() < 1e-7 * np.abs(l2).max()
    assert np.abs(result[80.0]["gains1"][-1] + selected.plan.c1).max() < 1e-7 * np.abs(selected.plan.c1).max()
    assert np.abs(result[80.0]["gains2"][-1] + selected.plan.c2).max() < 1e-7 * np.abs(selected.plan.c2).max()


def test_feedback_nash_matrices_leave_a_known_residual_in_the_open_loop_equations():
    """The residual is the term with the other player's gain; it vanishes at a saddle point."""
    game = games.model_game(8)
    nash, _ = games.nash_by_replies(game)
    s1, s2 = game.S1, game.S2
    residual = game.A.T @ nash.P1 + nash.P1 @ game.A + game.Q1 - nash.P1 @ (s1 @ nash.P1 + s2 @ nash.P2)
    assert np.abs(residual).max() > 1e-4
    assert np.abs(residual - nash.P2 @ s2 @ nash.P1).max() < 1e-9
    penalty = 4.0 * riccati.smallest_penalty(game.A, game.B1, game.B2, game.Q1, game.r1)
    saddle = riccati.zero_sum_solution(game.A, game.B1, game.B2, game.Q1, game.r1, penalty)
    s2_zero_sum = game.B2 @ game.B2.T / penalty
    at_saddle = game.A.T @ saddle + saddle @ game.A + game.Q1 - saddle @ (s1 @ saddle - s2_zero_sum @ saddle)
    assert np.abs(at_saddle).max() < 1e-8 * np.abs(saddle).max()


@pytest.mark.parametrize("n", [4, 8])
def test_announced_plan_is_consistent_and_optimal_for_the_leader(n):
    game = games.model_game(n, s1=0.3)
    plan = openloop.announced_plan(game)
    reply = openloop.reply_to_plan(game, 2, plan.F, plan.c1)
    x0 = galerkin.profile_coefficients(n, "one-hump")
    times = np.linspace(0.0, 4.0, 9)
    _, u2, states = plan.controls(x0, times)
    zetas = np.array([linalg.expm(plan.F * t) @ (plan.E @ x0) for t in times])
    in_feedback_form = -(states @ reply.state_gain.T + zetas @ reply.plan_gain.T)
    assert np.abs(in_feedback_form - u2).max() < 1e-8 * np.abs(u2).max()

    l1_plan, _ = openloop.plan_cost_matrices(game, plan)
    base = float(x0 @ l1_plan @ x0)
    _, l1_joint, _ = openloop.costs_of_plan_against_reply(game, plan.F, plan.c1, reply)
    start = np.concatenate([x0, plan.E @ x0])
    assert abs(start @ l1_joint @ start - base) < 1e-8 * base

    rng = np.random.default_rng(4004)
    big = plan.F.shape[0]
    for _ in range(5):
        d_matrix = -np.diag(rng.uniform(0.3, 3.0, size=3))
        direction = rng.standard_normal((1, 3))
        w = rng.standard_normal(3)
        f = linalg.block_diag(plan.F, d_matrix)
        costs = []
        for eps in (-0.2, 0.2):
            c1 = np.hstack([plan.c1, eps * direction])
            perturbed_reply = openloop.reply_to_plan(game, 2, f, c1)
            _, l1, _ = openloop.costs_of_plan_against_reply(game, f, c1, perturbed_reply)
            joint_start = np.concatenate([x0, plan.E @ x0, w])
            costs.append(float(joint_start @ l1 @ joint_start))
        assert min(costs) >= base * (1 - 1e-10)
        assert abs(costs[0] - costs[1]) < 1e-6 * (sum(costs) - 2 * base + 1e-12 * base) + 1e-9 * base
    assert big == 2 * n


def test_leader_does_at_least_as_well_with_the_plan_as_in_open_loop_nash():
    """The leader can announce its open-loop Nash control, to which the follower's reply is the Nash control."""
    for weights in ("S", "L", "F"):
        game = games.model_game(8, weights=weights)
        nash_l1, _ = openloop.plan_cost_matrices(game, openloop.open_loop_nash(game).plan)
        plan_l1, _ = openloop.plan_cost_matrices(game, openloop.announced_plan(game))
        assert np.linalg.eigvalsh(nash_l1 - plan_l1).min() > -1e-8 * np.abs(nash_l1).max()
