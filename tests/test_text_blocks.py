"""The generated blocks of the README and the docs agree with the result files and with closed forms."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pdegames import textblocks

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_blocks_on_disk_are_the_generated_ones():
    checked = 0
    for (name, block_name), block in textblocks.blocks(RESULTS).items():
        path = ROOT / name
        if block is None or not path.is_file():
            continue
        on_disk = textblocks.read_block(path.read_text(encoding="utf-8"), block_name)
        assert on_disk == block.strip(), f"{name}: run the task that writes the text blocks"
        checked += 1
    if checked == 0:
        pytest.skip("neither the README nor the docs are present")


def test_replace_block_keeps_the_text_around_it():
    text = "before\n<!-- x:start -->\nold\n<!-- x:end -->\nafter\n"
    out = textblocks.replace_block(text, "x", "new line")
    assert out == "before\n<!-- x:start -->\nnew line\n<!-- x:end -->\nafter\n"
    assert textblocks.read_block(out, "x") == "new line"
    with pytest.raises(ValueError):
        textblocks.replace_block("no markers", "x", "new")


def test_worked_example_against_closed_forms():
    e = textblocks.EXAMPLE
    a, q1, q2 = e["a"], e["q1"], e["q2"]
    s1, s2 = e["b1"] ** 2 / e["r1"], e["b2"] ** 2 / e["r2"]
    rows = {row["concept"]: row for row in textblocks.example_values()}

    # One controller: s1 p^2 - 2 a p - q1 = 0.
    p = (a + np.sqrt(a * a + s1 * q1)) / s1
    assert rows["single controller"]["cost1"] == pytest.approx(p, rel=1e-10)
    assert rows["single controller"]["rate"] == pytest.approx(np.sqrt(a * a + s1 * q1), rel=1e-10)

    # Team: one Riccati equation for the sum of the costs, with both inputs.
    total = (a + np.sqrt(a * a + (s1 + s2) * (q1 + q2))) / (s1 + s2)
    assert rows["team"]["cost1"] + rows["team"]["cost2"] == pytest.approx(total, rel=1e-10)
    assert rows["team"]["rate"] == pytest.approx(np.sqrt(a * a + (s1 + s2) * (q1 + q2)), rel=1e-10)

    # Zero-sum: (s1 - b2^2 / penalty) p^2 - 2 a p - q1 = 0.
    s = s1 - e["b2"] ** 2 / textblocks.EXAMPLE_PENALTY
    assert rows["zero-sum"]["cost1"] == pytest.approx((a + np.sqrt(a * a + s * q1)) / s, rel=1e-10)

    # Open-loop Nash: the state decays at the rate w with w^2 = a^2 + s1 q1 + s2 q2.
    w = np.sqrt(a * a + s1 * q1 + s2 * q2)
    assert rows["open-loop Nash"]["rate"] == pytest.approx(w, rel=1e-9)
    for cost, q, r, b in ((rows["open-loop Nash"]["cost1"], q1, e["r1"], e["b1"]), (rows["open-loop Nash"]["cost2"], q2, e["r2"], e["b2"])):
        slope = q / (w - a)
        assert cost == pytest.approx((q + r * (b * slope / r) ** 2) / (2 * w), rel=1e-9)

    # Feedback Nash: the coupled Riccati equations of one state.
    p1, p2 = rows["feedback Nash"]["cost1"], rows["feedback Nash"]["cost2"]
    assert 2 * (a - s2 * p2) * p1 - s1 * p1**2 + q1 == pytest.approx(0.0, abs=1e-9)
    assert 2 * (a - s1 * p1) * p2 - s2 * p2**2 + q2 == pytest.approx(0.0, abs=1e-9)
    assert rows["feedback Nash"]["rate"] == pytest.approx(s1 * p1 + s2 * p2 - a, rel=1e-9)

    # Committed feedback: the leader's cost as a function of its gain has a minimum at the reported gain,
    # and no gain on a fine grid does better.
    def costs(gain: float) -> tuple[float, float]:
        z = a - e["b1"] * gain
        rate = np.sqrt(z * z + s2 * q2)
        return (q1 + e["r1"] * gain**2) / (2 * rate), (z + rate) / s2

    best = rows["committed feedback"]
    leader, follower = costs(best["leader_gain"])
    assert leader == pytest.approx(best["cost1"], rel=1e-9)
    assert follower == pytest.approx(best["cost2"], rel=1e-9)
    grid = np.linspace(-20.0, 20.0, 400001)
    assert min(costs(k)[0] for k in grid[::50]) >= best["cost1"] - 1e-9
    assert best["leader_gain"] < 0.0

    # The leader does at least as well with either kind of announcement as in the matching Nash equilibrium.
    assert rows["announced plan"]["cost1"] <= rows["open-loop Nash"]["cost1"]
    assert rows["committed feedback"]["cost1"] <= rows["feedback Nash"]["cost1"]
