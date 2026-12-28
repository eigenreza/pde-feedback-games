"""Numbers in the manuscripts, tables and figures agree with the result files.

Tables and figures are LaTeX fragments that the task runner writes from the
result files, and the text reads every number it quotes by name from one
such fragment. The tests check that the fragments on disk are the ones the
current result files give, and that the text of each manuscript quotes no
number by hand. They are skipped where the result files or the manuscript
sources are not present.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from pdegames import paperfiles

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Decimal numbers that the text may contain as typed: parameters of the model and settings of the computations.
MODEL = {
    "0.1",  # diffusion coefficient; also a radius, an initial state and a weight
    "0.002",  # smoothing time of the actuator shapes
    "0.08", "0.38", "0.68", "0.91",  # actuator intervals
}
FIXED_NASH = MODEL | {
    "0.3", "0.23", "0.5",  # the model with one mode: b_1, b_2, q_2
    "0.05", "0.2", "0.4", "0.6", "0.8",  # radii and initial states
    "0.98",  # largest shift in the family of matrices H, as a fraction of the decay rate
}
FIXED_COMMIT = MODEL | {
    "1.01",  # growth rate of the second mode, gamma - d pi^2, to two decimals
    "0.5", "0.05", "0.795",  # size, width and centers of the bump; half of the random starts
    "0.2", "0.4",  # ensemble scales of the cubic study
    "0.01", "0.02", "0.15", "0.3", "0.6", "0.8",  # swept weights on the follower's effort
    "0.75", "0.7", "0.65", "0.575", "0.55", "0.525", "0.51",  # swept centers of the follower's actuator
}
MANUSCRIPTS = [
    ("feedback-nash", paperfiles.nash_numbers, FIXED_NASH, 40),
    ("committed-feedback", paperfiles.commit_numbers, FIXED_COMMIT, 150),
]


def test_fragments_on_disk_are_those_of_the_result_files():
    if not (RESULTS / "tables").exists():
        pytest.skip("the fragments have not been written here")
    checked = 0
    for name, text in paperfiles.fragments(RESULTS).items():
        path = RESULTS / f"{name}.tex"
        if text is None:
            continue
        assert path.exists(), f"{name}: run the task that writes the fragments"
        assert path.read_text(encoding="utf-8") == text, f"{name} does not agree with its result file"
        checked += 1
    assert checked > 0


def _prose(text: str) -> str:
    """The source without comments and without the arguments that are names, not text."""
    lines = [re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\d+\.\d+\\textwidth", " ", text)
    return re.sub(r"\\(num|input|label|ref|eqref|cite|bibitem)(\[[^\]]*\])?\{[^}]*\}", " ", text)


@pytest.mark.parametrize("name, numbers, fixed, least", MANUSCRIPTS, ids=[m[0] for m in MANUSCRIPTS])
def test_text_quotes_numbers_by_name_only(name, numbers, fixed, least):
    sources = ROOT / "paper" / name
    if not sources.exists():
        pytest.skip("the manuscript sources are not present")
    values = numbers(RESULTS)
    if values is None:
        pytest.skip("a result file is missing")
    used = set()
    for path in sorted(sources.glob("*.tex")):
        if path.name in ("refs.tex", "main.tex"):
            continue
        text = path.read_text(encoding="utf-8")
        for key in re.findall(r"\\num\{([^}]*)\}", text):
            assert key in values, f"{path.name}: unknown number {key}"
            used.add(key)
        typed = set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.]*\})", _prose(text)))
        assert typed <= fixed, f"{path.name}: numbers typed by hand: {sorted(typed - fixed)}"
    assert len(used) > least


def test_built_manuscript_shows_the_numbers_of_the_result_files():
    pypdf = pytest.importorskip("pypdf")
    built = ROOT / "paper" / "feedback-nash.pdf"
    values = paperfiles.nash_numbers(RESULTS) if (RESULTS / "nash").exists() else None
    if not built.exists() or values is None:
        pytest.skip("the built manuscript or a result file is not present")
    text = "".join(page.extract_text() for page in pypdf.PdfReader(str(built)).pages)
    text = re.sub(r"\s+", "", text.replace("\u2212", "-"))
    for key in ("one.S.radius", "one.L.radius", "one.S.guaranteed", "ref.S.theta", "ref.L.Lambda", "cond.F.c.theta", "open.S.costone", "growth.two.ratio"):
        assert values[key] in text, f"{key} = {values[key]} is not in the built manuscript"


def test_built_commitment_manuscript_shows_the_numbers_of_the_result_files():
    pypdf = pytest.importorskip("pypdf")
    built = ROOT / "paper" / "committed-feedback.pdf"
    values = paperfiles.commit_numbers(RESULTS) if (RESULTS / "commit").exists() else None
    if not built.exists() or values is None:
        pytest.skip("the built manuscript or a result file is not present")
    text = "".join(page.extract_text() for page in pypdf.PdfReader(str(built)).pages)
    text = re.sub(r"\s+", "", text.replace("\u2212", "-"))
    keys = (
        "c.S.smooth.nash.one", "c.S.smooth.best.two", "c.S1.smooth.near.one", "c.S1.smooth.plan.two", "m.S.smooth.eight.lowest.two",
        "r.S.smooth.all.kernel", "x.S.four.smooth.on.white.one", "b.mid.S1.smooth.planfb.one", "b.far.S.smooth.near.one", "w.minima.S.lyapunov",
    )
    for key in keys:
        assert values[key] in text, f"{key} = {values[key]} is not in the built manuscript"
