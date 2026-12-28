"""Blocks of text that are generated and then placed between markers in the README and the docs.

A block sits between the lines

    <!-- name:start -->
    <!-- name:end -->

and is replaced as a whole. The findings of the README are computed from
the result files. The worked example of the solution concepts is computed
by the same functions that produce the results, for a game with one state.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import commitstudy, games, openloop, riccati

# The game with one state used as the worked example in the docs: x' = a x + b1 u1 + b2 u2,
# player i pays the integral of q_i x^2 + r_i u_i^2.
# Player 2 weighs the state half as much as player 1. With equal weights the game is symmetric and sits
# exactly on the border of the weak-coupling condition, where alternating replies stall.
EXAMPLE = {"a": 1.0, "b1": 1.0, "b2": 1.0, "q1": 1.0, "q2": 0.5, "r1": 1.0, "r2": 1.0}
EXAMPLE_PENALTY = 2.0


def replace_block(text: str, name: str, block: str) -> str:
    """The text with the block between the two markers of this name replaced."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"the markers of the block {name} must occur exactly once")
    head, rest = text.split(start)
    _, tail = rest.split(end)
    return f"{head}{start}\n{block.strip()}\n{end}{tail}"


def read_block(text: str, name: str) -> str:
    """The block between the two markers of this name, without surrounding blank space."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    return text.split(start)[1].split(end)[0].strip()


# ---------------------------------------------------------------------- worked example
def example_game() -> games.Game:
    """The game with one state of the worked example."""
    e = EXAMPLE
    one = np.eye(1)
    return games.Game(e["a"] * one, e["b1"] * one, e["b2"] * one, e["q1"] * one, e["q2"] * one, e["r1"], e["r2"])


def example_values() -> list[dict]:
    """Rate of decay and both costs from x0 = 1 under every solution concept, for the worked example.

    Each entry holds the public name of the concept, the closed-loop rate
    (the state is x0 exp(-rate t)), the two costs and a short note.
    """
    e = EXAMPLE
    game = example_game()
    rows = []

    alone = games.single_controller(game)
    rows.append(
        {
            "concept": "single controller",
            "rate": -float(alone.closed_loop(game)[0, 0]),
            "cost1": float(alone.P1[0, 0]),
            "cost2": None,
            "note": "player 2 does nothing; player 1 pays for all the control",
        }
    )

    pair, _ = games.team(game)
    rows.append(
        {
            "concept": "team",
            "rate": -float(pair.closed_loop(game)[0, 0]),
            "cost1": float(pair.P1[0, 0]),
            "cost2": float(pair.P2[0, 0]),
            "note": "both minimize the sum of the two costs",
        }
    )

    saddle = riccati.zero_sum_solution(game.A, game.B1, game.B2, game.Q1, game.r1, EXAMPLE_PENALTY)
    k1 = game.B1.T @ saddle / game.r1
    k2 = -game.B2.T @ saddle / EXAMPLE_PENALTY
    rows.append(
        {
            "concept": "zero-sum",
            "rate": -float((game.A - game.B1 @ k1 - game.B2 @ k2)[0, 0]),
            "cost1": float(saddle[0, 0]),
            "cost2": -float(saddle[0, 0]),
            "note": f"player 2 maximizes player 1's cost and pays {EXAMPLE_PENALTY:g} per unit of squared effort",
        }
    )

    nash = openloop.open_loop_nash(game)
    l1, l2 = openloop.plan_cost_matrices(game, nash.plan)
    rows.append(
        {
            "concept": "open-loop Nash",
            "rate": -float(np.max(np.linalg.eigvals(nash.plan.F).real)),
            "cost1": float(l1[0, 0]),
            "cost2": float(l2[0, 0]),
            "note": "two control functions of time, each optimal against the other",
        }
    )

    feedback, _ = games.nash_by_replies(game)
    rows.append(
        {
            "concept": "feedback Nash",
            "rate": -float(feedback.closed_loop(game)[0, 0]),
            "cost1": float(feedback.P1[0, 0]),
            "cost2": float(feedback.P2[0, 0]),
            "note": "two feedback laws, each optimal against the other",
        }
    )

    plan = openloop.announced_plan(game)
    l1, l2 = openloop.plan_cost_matrices(game, plan)
    rows.append(
        {
            "concept": "announced plan",
            "rate": -float(np.max(np.linalg.eigvals(plan.F).real)),
            "cost1": float(l1[0, 0]),
            "cost2": float(l2[0, 0]),
            "note": "the leader announces a control function of time; the rate is that of the slowest part",
        }
    )

    c = e["b2"] ** 2 * e["q2"] / e["r2"]
    rho = e["r1"] / e["b1"] ** 2
    minima = commitstudy.scalar_minima(e["a"], c, rho, e["q1"], 0.0)
    best = min(minima, key=lambda m: m["leader_cost"])
    z = best["z"]
    rows.append(
        {
            "concept": "committed feedback",
            "rate": float(np.sqrt(z * z + c)),
            "cost1": float(best["leader_cost"]),
            "cost2": float((e["r2"] / e["b2"] ** 2) * (z + np.sqrt(z * z + c))),
            "note": f"the leader announces u1 = {-(e['a'] - z) / e['b1']:.3f} x, which pushes the state away from rest",
            "leader_gain": float((e["a"] - z) / e["b1"]),
        }
    )
    return rows


def example_table() -> str:
    """The worked example as a table in Markdown."""
    lines = [
        "| Solution concept | Rate of decay | Cost of player 1 | Cost of player 2 | Remark |",
        "|---|---|---|---|---|",
    ]
    for row in example_values():
        second = "" if row["cost2"] is None else f"{row['cost2']:.3f}"
        lines.append(f"| {row['concept']} | {row['rate']:.3f} | {row['cost1']:.3f} | {second} | {row['note']} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------- findings
def _load(results: Path, name: str) -> dict | None:
    path = results / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _case(cases: list[dict], weights: str, ensemble: float) -> dict:
    return next(c for c in cases if c["weights"] == weights and c["ensemble_exponent"] == ensemble)


def _percent(new: float, old: float) -> str:
    change = 100.0 * (new - old) / old
    return f"{abs(change):.1f} percent {'less' if change < 0 else 'more'}"


def findings(results: Path) -> list[dict] | None:
    """The main findings of both manuscripts, every number read from a result file; None when one is missing.

    Each finding has the manuscript it belongs to ("nash" or "commit"), a short name, its status
    ("proved" or "observed") and its sentence. The README and the Results page of the site show these.
    """
    from . import paperfiles

    numbers = paperfiles.nash_numbers(results)
    concepts = _load(results, "commit/concepts_n32_m4.json")
    disturbance = _load(results, "commit/disturbance_n32_m4.json")
    far_bump = _load(results, "commit/disturbance_follower_n32_m4.json")
    if numbers is None or concepts is None or disturbance is None or far_bump is None:
        return None

    def n(key: str) -> str:
        return numbers[key].replace("\\ensuremath{", "").replace("}", "").replace("\\times10^{", "e").replace("{", "")

    def near(case: dict) -> dict:
        return next(m for m in case["committed"] if m["from_nash"])

    def with_bump(entry: dict, player: str) -> float:
        return entry[f"{player}_cost"] + entry[f"{player}_cost_of_bump"]

    case = _case(concepts["cases"], "S", 2.0)
    rivals, rule, team, plan = case["feedback_nash"][0], near(case), case["team"], case["announced_plan"]
    best = min((m for m in case["committed"] if m["converged"]), key=lambda m: m["leader_cost"])
    priced = _case(concepts["cases"], "S1", 2.0)
    priced_rivals, priced_rule = priced["feedback_nash"][0], near(priced)
    priced_best = min((m for m in priced["committed"] if m["converged"]), key=lambda m: m["leader_cost"])
    bumped = _case(disturbance["cases"], "S", 2.0)
    far = _case(far_bump["cases"], "S", 2.0)
    growing = bumped["announced_plan"]["bump_on_growing_modes"]
    modes, leader_modes = concepts["n"], concepts["leader_modes"]

    out: list[dict] = []

    def add(paper: str, name: str, status: str, text: str) -> None:
        out.append({"paper": paper, "name": name, "status": status, "text": text})

    add("nash", "solvability", "proved",
        "the two value functions of a feedback Nash equilibrium can be expanded degree by degree around a "
        "linear-quadratic equilibrium exactly when one linear operator per degree is invertible. Under a condition "
        "called weak coupling, a ratio below one, every degree is solvable and the inverse at degree k is bounded "
        "by a constant divided by k.")
    add("nash", "singular", "proved",
        "a stable closed loop is not enough. In an explicit game with two states the equations of degree "
        "three have no solution, and in a second one every degree is solvable while the inverses do not decay.")
    add("nash", "ratio", "observed",
        f"for the rod with equal effort prices the ratio is {n('ref.S.theta')} and it does not change "
        f"between 8 and 64 cosine modes. With an expensive first player it is {n('ref.L.theta')}.")
    add("nash", "truncation", "proved",
        "cutting the expansion at degree k gives a pair of polynomial laws from which neither player can "
        "gain more than a constant times the 2k-th power of the size of the start, among deviations that keep the "
        "state in a small ball. Where the next term of the expansion vanishes, as it does for the rod, the power is "
        "2k + 2. When the running costs are nonnegative and the state costs positive definite, the bound also "
        "covers deviations that leave the ball, for smaller starts.")
    add("nash", "orders", "observed",
        f"on the rod with 8 modes the gain for the linear laws grows with a fitted power between "
        f"{n('gain.S.eight.two.orderlow')} and {n('gain.S.eight.two.orderhigh')}, where 6 is predicted, and for the "
        f"cubic laws between {n('gain.S.eight.four.orderlow')} and {n('gain.S.eight.four.orderhigh')}, where 10 is "
        f"predicted. At a start of size one a player gains up to {n('test.eight.two.relativepercent')} percent of its "
        f"cost by deviating from the linear laws and at most {n('test.eight.four.relative')} of its cost by deviating "
        "from the cubic laws.")
    add("nash", "convergence", "proved",
        "under weak coupling the expansion converges in a ball around the rest state. In the game with "
        f"one state the computed radius is {n('one.S.radius')} and the guaranteed one is {n('one.S.bestguaranteed')}.")
    add("nash", "refinement", "observed",
        f"for the rod the guaranteed radius shrinks as modes are added, from {n('guar.S.eight')} with 8 "
        f"modes to {n('guar.S.sixtyfour')} with 64. Nothing is proved for the equation itself.")
    add("nash", "several", "observed",
        f"with an expensive second player the search finds three equilibria. Their ratios are "
        f"{n('cond.F.theta')}, {n('cond.F.b.theta')} and {n('cond.F.c.theta')}, so the condition fails for one of them. "
        f"At two of the three the cubic laws are worse than the linear ones away from the rest state. Under them "
        f"the rod does not come back to rest from {n('settle.F.a.lost.high')} and {n('settle.F.c.lost.high')} of 64 "
        "starts of moderate size.")
    add("nash", "open-loop", "observed",
        f"open-loop and feedback Nash equilibria differ. With equal effort prices the two players pay "
        f"{n('open.S.costone')} and {n('open.S.costtwo')} in the open-loop equilibrium and {n('open.S.a.costone')} and "
        f"{n('open.S.a.costtwo')} in the feedback equilibrium.")

    add("commit", "one-state", "proved",
        "in the game with one state and an unstable system, the rule that is best for the leader pushes the state "
        "away from rest. The follower then has to stabilize harder, and it pays more than under the rule with which "
        "the leader stabilizes.")
    add("commit", "existence", "proved",
        "the leader's cost grows without bound when its rule approaches a rule against which the follower "
        "cannot stabilize. If the leader's cost contains a price on the follower's effort, a best rule exists. "
        "Without that price this is open for more than one state.")
    add("commit", "no-price", "observed",
        f"without a price on the follower's effort, as rivals the leader pays {rivals['leader_cost']:.2f} and the "
        f"follower {rivals['follower_cost']:.2f}, and as a team they would pay {team['leader_cost']:.2f} and "
        f"{team['follower_cost']:.2f}. When the leader commits to the rule that the search reaches from its rival rule, it pays "
        f"{rule['leader_cost']:.2f}, which is {_percent(rule['leader_cost'], rivals['leader_cost'])}, and the follower "
        f"pays {rule['follower_cost']:.2f}, which is {_percent(rule['follower_cost'], rivals['follower_cost'])}.")
    add("commit", "withdrawal", "observed",
        f"the search finds {len(case['committed'])} locally best rules. Under the best of them the leader pays "
        f"{best['leader_cost']:.2f} and the follower {best['follower_cost']:.1f}. With that rule alone the rod has "
        f"{best['unstable_without_follower']} directions that grow, against "
        f"{rivals['unstable_without_follower']} with the leader's rival rule alone, and the follower has to "
        "stabilize them.")
    add("commit", "price", "observed",
        f"when the leader pays for the follower's effort at the follower's own price, the rivals pay "
        f"{priced_rivals['leader_cost']:.2f} and {priced_rivals['follower_cost']:.2f}. The best rule found is "
        + ("the one that the search reaches from the rival rule. Under it " if priced_best is priced_rule
           else "not the one that the search reaches from the rival rule. Under that rule ")
        + f"the leader pays {priced_rule['leader_cost']:.2f}, which is "
        f"{_percent(priced_rule['leader_cost'], priced_rivals['leader_cost'])}, and the follower pays "
        f"{priced_rule['follower_cost']:.2f}, which is {_percent(priced_rule['follower_cost'], priced_rivals['follower_cost'])}.")
    add("commit", "schedules", "observed",
        f"a plan announced in advance gives the leader {plan['leader_cost']:.2f} and the follower "
        f"{plan['follower_cost']:.1f} without the price, as long as nothing disturbs the rod. If both controllers "
        f"carry out their schedules and the rod is bumped once at time 1, nobody reacts to the bump. A part of it, "
        f"{growing:.2f} of its size, lies on the modes that grow, so the rod runs away and both costs are unbounded.")
    add("commit", "bump", "observed",
        f"the same bump in the middle of the rod raises the costs under the committed rule from "
        f"{near(bumped)['leader_cost']:.2f} and {near(bumped)['follower_cost']:.2f} to "
        f"{with_bump(near(bumped), 'leader'):.2f} and {with_bump(near(bumped), 'follower'):.2f}, and between rivals to "
        f"{with_bump(bumped['feedback_nash'][0], 'leader'):.2f} and {with_bump(bumped['feedback_nash'][0], 'follower'):.2f}. "
        f"A bump near the follower's end raises the leader's cost under the committed rule to "
        f"{with_bump(near(far), 'leader'):.2f}, above the {with_bump(far['feedback_nash'][0], 'leader'):.2f} that it "
        "pays as a rival with the same bump. A rule chosen for smooth starts can lose its advantage under a "
        "disturbance of another shape.")
    for finding in out:
        if finding["paper"] == "commit":
            finding["modes"], finding["leader_modes"] = modes, leader_modes
    return out


def readme_findings(results: Path) -> str | None:
    """The findings of the README in Markdown; None when a result file is missing."""
    found = findings(results)
    if found is None:
        return None

    def items(paper: str) -> list[str]:
        return [f"- {f['status'].capitalize()}: {f['text']}" for f in found if f["paper"] == paper]

    first = next(f for f in found if f["paper"] == "commit")
    lines = [
        "Costs are averages over random starting profiles unless a start is named. "
        "Each statement says whether it is proved or observed.",
        "",
        "**Taylor expansions of feedback Nash equilibria**",
        "",
        *items("nash"),
        "",
        "**A leader that commits to a feedback law**",
        "",
        f"The observed numbers in this part are for {first['modes']} modes, equal effort prices and smooth random "
        f"starts, with a leader's rule that uses the first {first['leader_modes']} modes.",
        "",
        *items("commit"),
    ]
    return "\n".join(lines)


def blocks(results: Path) -> dict[tuple[str, str], str | None]:
    """Every generated block, by the file that holds it (relative to the repository) and its name."""
    return {
        ("README.md", "findings"): readme_findings(results),
        ("docs/solution-concepts.md", "example"): example_table(),
    }


def write_blocks(root: Path, results: Path) -> dict[str, list[str]]:
    """Replace every generated block in place; return what was written and what was skipped."""
    written, skipped = [], []
    for (name, block_name), block in blocks(results).items():
        path = root / name
        if block is None or not path.is_file():
            skipped.append(f"{name}:{block_name}")
            continue
        text = path.read_text(encoding="utf-8")
        path.write_text(replace_block(text, block_name, block), encoding="utf-8", newline="\n")
        written.append(f"{name}:{block_name}")
    return {"written": written, "skipped": skipped}
