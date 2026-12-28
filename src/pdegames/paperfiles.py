"""Tables and figures of the two papers, written as LaTeX fragments from the result files.

Every function reads result files only. A table or figure whose result
file is missing is skipped and reported, so that the fragments can be
rebuilt after any subset of the computations.
"""

from __future__ import annotations

import json
from math import log10
from pathlib import Path

import numpy as np

from .tikzplot import Panel, Series, picture

MARKS = {1: ("seriesA", "o"), 2: ("seriesB", "s"), 3: ("seriesC", "t")}
# How a stabilizing solution of the coupled Riccati equations was found; any other label is "c".
EQUILIBRIUM_LETTER = {"alternating replies": "a", "alternating replies, other start": "b"}
OTHER = ("seriesD", "d")

# Cell of a table for a quantity that was not computed. A dot, since a dash would read as a minus sign.
MISSING = r"$\cdot$"


# Two degrees of the reply expansion must agree to this relative accuracy for a gain to be reported.
GAIN_AGREEMENT = 0.05


def _load(results: Path, name: str) -> dict | None:
    path = results / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def number(value: float, digits: int = 4) -> str:
    """A number with the given count of significant digits, in mathematics mode."""
    if value is None or not np.isfinite(value):
        return MISSING
    if value == 0.0:
        return "$0$"
    exponent = int(np.floor(log10(abs(value))))
    if -3 <= exponent < 5:
        decimals = max(digits - 1 - exponent, 0)
        return f"${value:.{decimals}f}$"
    mantissa = value / 10.0**exponent
    return f"${mantissa:.{max(digits - 1, 0)}f}\\times10^{{{exponent}}}$"


def tabular(columns: str, header: list[str], rows: list[list[str]], groups: list[int] | None = None) -> str:
    """A booktabs tabular; `groups` lists row indices before which a thin rule is drawn."""
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for index, row in enumerate(rows):
        if groups and index in groups:
            lines.append("\\addlinespace")
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- committed feedback


def scalar_table(results: Path) -> str | None:
    data = _load(results, "commit/scalar_example.json")
    if data is None:
        return None
    names = {"weak_follower": "weak follower", "equal_players": "equal players", "stable_plant": "stable plant"}
    rows, groups = [], []
    for key, name in names.items():
        case = data[key]
        groups.append(len(rows))
        p = case["parameters"]
        for index, point in enumerate(case["stationary_points"]):
            rows.append(
                [
                    name if index == 0 else "",
                    f"${p['a']:g}$, ${p['q2']:g}$" if index == 0 else "",
                    number(point["z"]),
                    number(point["leader_gain"]),
                    number(point["leader_cost"]),
                    number(point["follower_cost"]),
                    "minimum" if point["minimum"] else "maximum",
                ]
            )
    return tabular("llrrrrl", ["case", "$a$, $q_2$", "$z$", "$K$", "$J_1$", "$J_2$", "kind"], rows, groups[1:])


def scalar_figure(results: Path) -> str | None:
    from . import commitstudy

    data = _load(results, "commit/scalar_example.json")
    if data is None:
        return None
    case = data["weak_follower"]
    p = case["parameters"]
    z = np.linspace(-3.0, 3.0, 241)
    leader = commitstudy.scalar_leader_cost(z, p["a"], case["c"], case["rho"], p["q1"])
    follower = (p["r2"] / p["b2"] ** 2) * (z + np.sqrt(z * z + case["c"]))
    minima = [s for s in case["stationary_points"] if s["minimum"]]
    maxima = [s for s in case["stationary_points"] if not s["minimum"]]
    panels = [
        Panel(
            [
                Series(list(zip(z, leader)), color="seriesA"),
                Series([(s["z"], s["leader_cost"]) for s in minima], color="ink", mark="o", line=False, label="local minimum of $J_1$"),
                Series([(s["z"], s["leader_cost"]) for s in maxima], color="muted", mark="d", line=False, label="local maximum of $J_1$"),
            ],
            xlabel="$z=a-b_1K$",
            ylabel="leader's cost $J_1$",
            ylim=(0.0, 5.0),
        ),
        Panel(
            [
                Series(list(zip(z, follower)), color="seriesB"),
                Series([(s["z"], s["follower_cost"]) for s in minima], color="ink", mark="o", line=False),
                Series([(s["z"], s["follower_cost"]) for s in maxima], color="muted", mark="d", line=False),
            ],
            xlabel="$z=a-b_1K$",
            ylabel="follower's cost $J_2$",
            ylim=(0.0, 7.0),
        ),
    ]
    return picture(panels, columns=2, legend_columns=2)


def _relative(points: list[tuple[float, dict]], cost: str) -> list[tuple[float, dict, float]]:
    """Points that have a feedback Nash equilibrium, with its cost as the base."""
    return [(x, record, record["feedback_nash"][0][cost]) for x, record in points if record.get("feedback_nash")]


def _minima_series(points: list[tuple[float, dict]], cost: str) -> list[Series]:
    """One marker series per number of unstable eigenvalues of the leader's own loop; costs over the Nash cost."""
    based = _relative(points, cost)
    out = []
    for count, (color, mark) in MARKS.items():
        marks = [(x, m[cost] / base) for x, record, base in based for m in record["minima"] if m["unstable_without_follower"] == count]
        if marks:
            out.append(Series(marks, color=color, mark=mark, line=False, label=f"local minimum, $N_+={count}$"))
    rest = [(x, m[cost] / base) for x, record, base in based for m in record["minima"] if m["unstable_without_follower"] not in MARKS]
    if rest:
        out.append(Series(rest, color=OTHER[0], mark=OTHER[1], line=False, label="local minimum, other $N_+$"))
    return out


def _reference_series(points: list[tuple[float, dict]], cost: str, team: bool) -> list[Series]:
    based = _relative(points, cost)
    out = [Series([(x, 1.0) for x, _, _ in based], color="ink", label="feedback Nash equilibrium")]
    values = [(x, record["team"][cost] / base) for x, record, base in based if record.get("team")]
    if team and len(values) > 1:
        out.append(Series(values, color="muted", dashed=True, label="team optimum"))
    return out


def _cost_panels(groups: list[tuple[list[tuple[float, dict]], str, bool]]) -> list[Panel]:
    """Two rows of panels, leader above follower, with common vertical ranges in each row."""
    panels = []
    for cost, label in (("leader_cost", "leader's cost over its Nash cost"), ("follower_cost", "follower's cost over its Nash cost")):
        rows = [_reference_series(points, cost, team) + _minima_series(points, cost) for points, _, team in groups]
        values = [y for series in rows for s in series for _, y in s.points]
        wide = max(values) / min(values) >= 10.0
        if wide:
            ylim = (10.0 ** np.floor(log10(min(values)) + 1e-9), 10.0 ** np.ceil(log10(max(values)) - 1e-9))
        else:
            ylim = (np.floor(10.0 * min(values) - 0.5) / 10.0, np.ceil(10.0 * max(values) + 0.5) / 10.0)
        for series, (_, xlabel, _) in zip(rows, groups):
            panels.append(Panel(series, xlabel=xlabel, ylabel=label, ylim=ylim, ylog=wide, height=4.0))
    return panels


def alignment_figure(results: Path, name: str) -> str | None:
    data = _load(results, f"commit/{name}.json")
    if data is None:
        return None
    path = data["path"]
    first = [(r["theta"], r) for r in path if r["phi"] == 0.0]
    second = [(r["phi"], r) for r in path if r["theta"] == 1.0]
    groups = [(first, "alignment $\\theta$ ($\\varphi=0$)", True), (second, "opposition $\\varphi$ ($\\theta=1$)", False)]
    return picture(_cost_panels(groups), columns=2, legend_columns=2)


def removal_figure(results: Path, name: str, sweeps: list[tuple[str, str, str]]) -> str | None:
    data = _load(results, f"commit/{name}.json")
    if data is None:
        return None
    groups = [([(r[parameter], r) for r in data["sweeps"][key]], xlabel, False) for key, parameter, xlabel in sweeps]
    return picture(_cost_panels(groups), columns=2, legend_columns=2)


def _merged_minima(found: list[dict]) -> list[dict]:
    """The minima in the order of the leader's cost, with entries that agree in both costs to the digits shown joined."""
    minima: list[dict] = []
    for m in sorted(found, key=lambda m: m["leader_cost"]):
        same = [k for k in minima if abs(k["leader_cost"] - m["leader_cost"]) < 5e-5 * m["leader_cost"] and abs(k["follower_cost"] - m["follower_cost"]) < 5e-5 * m["follower_cost"]]
        if same:
            same[0]["hits"] += m["hits"]
            same[0]["from_nash"] = same[0]["from_nash"] or m["from_nash"]
            same[0]["converged"] = same[0]["converged"] or m["converged"]
            same[0]["from_nash_equilibria"] = sorted(set(same[0].get("from_nash_equilibria", [])) | set(m.get("from_nash_equilibria", [])))
        else:
            minima.append(dict(m))
    return minima


def _reached_from(m: dict) -> list[int]:
    """The equilibria, counted from one, from whose gain the descent ended at this point."""
    return m.get("from_nash_equilibria") or ([1] if m.get("from_nash") else [])


def _notes(m: dict) -> str:
    """Marks of a listed point: N for the end of the descent from a Nash gain, s for a stalled descent, h for a Hessian that is not positive definite."""
    note = ["N" if index == 1 else f"N{index}" for index in _reached_from(m)]
    if not m["converged"]:
        note.append("s")
    if m.get("hessian_smallest") is not None and m["hessian_smallest"] <= 0.0:
        note.append("h")
    return ", ".join(note)


def minima_table(results: Path, weights: str, ensemble: float = 2.0) -> str | None:
    data = _load(results, f"commit/minima_{weights}_n32.json")
    if data is None:
        return None
    rows, groups = [], []
    for case in data["cases"]:
        if case["ensemble_exponent"] != ensemble:
            continue
        groups.append(len(rows))
        modes = case["leader_modes"]
        minima = _merged_minima(case["minima"])
        for index, m in enumerate(minima):
            rows.append(
                [
                    (f"${modes}$" if modes else "all") if index == 0 else "",
                    number(m["leader_cost"], 5),
                    number(m["follower_cost"], 5),
                    f"${m['unstable_without_follower']}$",
                    number(m["kernel_norm"], 4),
                    number(m["distance_from_nash"][0], 4),
                    f"${m['hits']}$ of ${case['starts']}$",
                    _notes(m),
                ]
            )
    header = ["$m$", "$J_1$", "$J_2$", "$N_+$", "$\\|k_1\\|$", "distance", "starts", "note"]
    return tabular("lrrcrrcl", header, rows, groups[1:])


def equilibria_table(results: Path) -> str | None:
    """Every feedback Nash equilibrium that alternating replies reach, per weight set, for the smooth ensemble."""
    rows, groups = [], []
    for weights in ("S", "S1", "L", "F"):
        data = _load(results, f"commit/minima_{weights}_n32.json")
        if data is None:
            return None
        case = next(c for c in data["cases"] if c["ensemble_exponent"] == 2.0)
        groups.append(len(rows))
        for index, entry in enumerate(case["feedback_nash"]):
            rows.append(
                [
                    weights if index == 0 else "",
                    f"${index + 1}$",
                    number(entry["leader_cost"], 5),
                    number(entry["follower_cost"], 5),
                    f"${entry['unstable_without_follower']}$",
                    f"${entry['unstable_without_leader']}$",
                    number(entry["kernel_norm"], 4),
                    number(entry["follower_kernel_norm"], 4),
                ]
            )
    header = ["set", "equilibrium", "$J_1$", "$J_2$", "$N_+$", "$N_+$, follower", "$\\|k_1\\|$", "$\\|k_2\\|$"]
    return tabular("lcrrccrr", header, rows, groups[1:])


def _smooth_four(data: dict) -> dict:
    return next(c for c in data["cases"] if c["ensemble_exponent"] == 2.0 and c["leader_modes"] == 4)


def _price_cases(results: Path) -> list[tuple[float, dict]] | None:
    """The searches for the weights S with a price s1, in the order of the price; 0 and 1 are the sets S and S1."""
    price = _load(results, "commit/price_n32_m4.json")
    base = _load(results, "commit/minima_S_n32.json")
    priced = _load(results, "commit/minima_S1_n32.json")
    if price is None or base is None or priced is None:
        return None
    cases = [(0.0, _smooth_four(base)), (1.0, _smooth_four(priced))] + [(row["s1"], row) for row in price["rows"]]
    return sorted(cases, key=lambda item: item[0])


def price_table(results: Path) -> str | None:
    """Nash equilibrium, minimum reached from the Nash gain and best point found, for a range of prices s1."""
    cases = _price_cases(results)
    if cases is None:
        return None
    rows = []
    for value, case in cases:
        nash = case["feedback_nash"][0]
        near = next(m for m in case["minima"] if m["from_nash"])
        best = min(case["minima"], key=lambda m: m["leader_cost"])
        rows.append(
            [
                f"${value:g}$",
                number(nash["leader_cost"], 4),
                number(nash["follower_cost"], 4),
                number(near["leader_cost"], 4),
                number(near["follower_cost"], 4),
                f"${100.0 * (near['leader_cost'] / nash['leader_cost'] - 1.0):+.1f}$",
                f"${100.0 * (near['follower_cost'] / nash['follower_cost'] - 1.0):+.1f}$",
                number(best["leader_cost"], 4) + ("$^{\\mathrm{s}}$" if not best["converged"] else ""),
                number(best["follower_cost"], 4),
                f"${len(_merged_minima(case['minima']))}$",
            ]
        )
    header = ["$s_1$", "$J_1$, Nash", "$J_2$", "$J_1$, from Nash", "$J_2$", "\\%", "\\%", "$J_1$, best found", "$J_2$", "minima"]
    return tabular("rrrrrrrrrc", header, rows)


def starts_table(results: Path) -> str | None:
    """Which points each variant of the starting gains finds."""
    data = _load(results, "commit/starts_n32_m4.json")
    if data is None:
        return None
    rows, groups = [], []
    for case in data["cases"]:
        names = [v["variant"] for v in case["variants"]]
        groups.append(len(rows))
        for index, point in enumerate(case["union"]):
            rows.append(
                [
                    case["weights"] if index == 0 else "",
                    number(point["leader_cost"], 5),
                    number(point["follower_cost"], 5),
                    f"${point['unstable_without_follower']}$",
                ]
                + ["yes" if name in point["found_by"] else "no" for name in names]
            )
    labels = [("seed $" + name.split("-")[1] + "$") if name.startswith("seed") else "around zero" for name in names]
    return tabular("lrrc" + "c" * len(labels), ["set", "$J_1$", "$J_2$", "$N_+$"] + labels, rows, groups[1:])


def spectrum_table(results: Path, modes: int = 4) -> str | None:
    """Signs and range of the eigenvalues of P_i(K) - P_i(Nash) at the minimum reached from the Nash gain."""
    loaded = _kernel_cases(results)
    if loaded is None:
        return None
    _, cases = loaded
    rows, groups = [], []
    for weights in ("S", "S1"):
        for exponent, name in ((2.0, "smooth"), (1.0, "rough")):
            case = cases[(weights, exponent, modes)]
            groups.append(len(rows))
            for index, player in enumerate(("leader", "follower")):
                entry = case["after_a_bump"][player]
                values = entry["eigenvalues"]
                rows.append(
                    [
                        weights if index == 0 else "",
                        name if index == 0 else "",
                        player,
                        f"${entry['negative']}$",
                        f"${entry['positive']}$",
                        number(values[0], 3),
                        number(values[-1], 3),
                        number(entry["mean"], 3),
                    ]
                )
    header = ["set", "ensemble", "player", "cheaper", "costlier", "smallest", "largest", "mean"]
    return tabular("lllccrrr", header, rows, groups[1:])


def concepts_table(results: Path, sets: tuple[str, ...] = ("S", "S1"), ensemble: float = 2.0) -> str | None:
    data = _load(results, "commit/concepts_n32_m4.json")
    if data is None:
        return None
    cases = {c["weights"]: c for c in data["cases"] if c["ensemble_exponent"] == ensemble}
    if any(w not in cases for w in sets):
        return None
    order = list(sets)

    def pair(entry: dict | None) -> list[str]:
        if entry is None:
            return [MISSING, MISSING]
        return [number(entry["leader_cost"], 5), number(entry["follower_cost"], 5)]

    def committed(case: dict, which: str) -> dict | None:
        found = [m for m in case["committed"] if m["converged"]]
        if which == "nash":
            near = [m for m in case["committed"] if m["from_nash"]]
            return near[0] if near else None
        return min(found, key=lambda m: m["leader_cost"]) if found else None

    def fixed(case: dict, name: str) -> dict | None:
        entry = case.get(name)
        return None if entry is None or "failed" in entry else entry

    modes = data["leader_modes"]
    lines = [
        ("team optimum", "state", lambda c: c["team"]),
        ("feedback Nash equilibrium", "state", lambda c: c["feedback_nash"][0]),
        ("feedback Nash equilibrium, second solution", "state", lambda c: c["feedback_nash"][1] if len(c["feedback_nash"]) > 1 else None),
        ("open-loop Nash equilibrium", "$x_0$", lambda c: c["open_loop_nash"]),
        ("leader does nothing, $K=0$", "nothing", lambda c: fixed(c, "zero_gain")),
        ("leader's own regulator gain", "state", lambda c: fixed(c, "own_regulator")),
        (f"committed, reached from Nash, $m={modes}$", "state, ensemble", lambda c: committed(c, "nash")),
        ("committed, reached from Nash, all modes", "state, ensemble", lambda c: fixed(c, "committed_all_modes")),
        (f"committed, best found, $m={modes}$", "state, ensemble", lambda c: committed(c, "best")),
        ("announced plan", "$x_0$", lambda c: c["announced_plan"]),
    ]
    rows = [[name, uses] + [cell for w in order for cell in pair(pick(cases[w]))] for name, uses, pick in lines]
    # A line that no weight set of the table has, such as a second equilibrium, is left out.
    rows = [row for row in rows if any(cell != MISSING for cell in row[2:])]
    header = ["", "law uses"] + [f"$J_{i}$ ({w})" for w in order for i in (1, 2)]
    return tabular("ll" + "rr" * len(order), header, rows)


def disturbance_table(results: Path, name: str = "disturbance", sets: tuple[str, ...] = ("S", "S1"), ensemble: float = 2.0) -> str | None:
    data = _load(results, f"commit/{name}_n32_m4.json")
    if data is None:
        return None
    cases = {c["weights"]: c for c in data["cases"] if c["ensemble_exponent"] == ensemble}
    if any(w not in cases for w in sets):
        return None

    def cells(entry: dict | None) -> list[str] | None:
        if entry is None or "failed" in entry:
            return None
        base = [number(entry["leader_cost"], 4), number(entry["follower_cost"], 4)]
        if not entry["bounded_after_bump"]:
            return base + ["not finite", "not finite"]
        return base + [number(entry["leader_cost"] + entry["leader_cost_of_bump"], 4), number(entry["follower_cost"] + entry["follower_cost_of_bump"], 4)]

    rows, groups = [], []
    for weights in sets:
        case = cases[weights]
        near = [m for m in case["committed"] if m["from_nash"]]
        entries = [("team optimum", case["team"])]
        entries += [("feedback Nash equilibrium" + (", second solution" if index else ""), e) for index, e in enumerate(case["feedback_nash"][:2])]
        entries += [
            ("committed gain reached from the Nash gain", near[0] if near else None),
            ("best committed gain found", min(case["committed"], key=lambda m: m["leader_cost"])),
            ("open-loop Nash equilibrium, two control functions", case["open_loop_nash"]),
            ("announced plan, two control functions", case["announced_plan"]),
            ("announced plan, follower's reply in feedback form", case.get("announced_plan_follower_in_feedback_form")),
        ]
        groups.append(len(rows))
        first = True
        for name, entry in entries:
            values = cells(entry)
            if values is None:
                continue
            rows.append([weights if first else "", name] + values)
            first = False
    header = ["", "", "$J_1$", "$J_2$", "$J_1$ with bump", "$J_2$ with bump"]
    return tabular("llrrrr", header, rows, groups=groups[1:])


def refinement_table(results: Path, weights: str = "S", ensemble: float = 2.0) -> str | None:
    data = _load(results, f"commit/refinement_{weights}.json")
    if data is None:
        return None
    cases = {c["leader_modes"]: {r["n"]: r for r in c["rows"]} for c in data["cases"] if c["ensemble_exponent"] == ensemble}
    counts = sorted({n for rows in cases.values() for n in rows})
    rows = []
    for n in counts:
        row = [f"${n}$"]
        for modes in (4, 8, "all"):
            entry = cases.get(modes, {}).get(n)
            stalled = "$^{\\mathrm{s}}$" if entry and not entry["converged"] else ""
            row += [number(entry["leader_cost"], 7) + stalled, number(entry["follower_cost"], 7)] if entry else [MISSING, MISSING]
        entry = cases.get("all", {}).get(n)
        row.append(number(entry["kernel_norm"], 5) if entry else MISSING)
        rows.append(row)
    header = ["$n$", "$J_1$ ($m=4$)", "$J_2$", "$J_1$ ($m=8$)", "$J_2$", "$J_1$ (all)", "$J_2$", "$\\|k_1\\|$"]
    return tabular("rrrrrrrr", header, rows)


def _kernel_cases(results: Path) -> tuple[dict, dict] | None:
    data = _load(results, "commit/kernels_n32.json")
    if data is None:
        return None
    return data, {(c["weights"], c["ensemble_exponent"], c["leader_modes"]): c for c in data["cases"]}


def gain_modes_table(results: Path, modes: int = 4) -> str | None:
    """The committed gain reached from the Nash gain, coefficient by coefficient, next to the Nash gain."""
    loaded = _kernel_cases(results)
    if loaded is None:
        return None
    _, cases = loaded
    rows = []
    for k in range(modes):
        row = [f"${k}$"]
        for exponent in (2.0, 1.0):
            row.append(number(float(np.sqrt(cases[("S", exponent, modes)]["variance_by_mode"][k])), 3))
        for weights in ("S", "S1"):
            row.append(number(cases[(weights, 2.0, modes)]["nash_leader_gain_by_mode"][k], 3))
            for exponent in (2.0, 1.0):
                row.append(number(cases[(weights, exponent, modes)]["leader_gain_by_mode"][k], 3))
        rows.append(row)
    header = ["mode", "sd, smooth", "sd, rough", "Nash (S)", "smooth (S)", "rough (S)", "Nash (S1)", "smooth (S1)", "rough (S1)"]
    return tabular("rrrrrrrrr", header, rows)


def cross_table(results: Path, modes: int = 4) -> str | None:
    """Each committed gain on the ensemble it was chosen for and on the other two, next to the Nash pair."""
    loaded = _kernel_cases(results)
    if loaded is None:
        return None
    _, cases = loaded
    rows, groups = [], []
    for weights in ("S", "S1"):
        groups.append(len(rows))
        base = cases[(weights, 2.0, modes)]["on_ensemble"]
        lines = [("feedback Nash equilibrium", [(base[e]["nash_leader_cost"], base[e]["nash_follower_cost"]) for e in ("2", "1", "0")])]
        for exponent, name in ((2.0, "smooth"), (1.0, "rough")):
            on = cases[(weights, exponent, modes)]["on_ensemble"]
            lines.append((f"gain committed for the {name} ensemble", [(on[e]["leader_cost"], on[e]["follower_cost"]) for e in ("2", "1", "0")]))
        for index, (name, pairs) in enumerate(lines):
            rows.append([weights if index == 0 else "", name] + [number(value, 4) for pair in pairs for value in pair])
    header = ["", "", "$J_1$, smooth", "$J_2$", "$J_1$, rough", "$J_2$", "$J_1$, flat", "$J_2$"]
    return tabular("llrrrrrr", header, rows, groups=groups[1:])


def kernels_figure(results: Path, modes: int = 4) -> str | None:
    """Kernels of the leader's gain along the interval: the Nash gain and the committed gains for two ensembles."""
    loaded = _kernel_cases(results)
    if loaded is None:
        return None
    data, cases = loaded
    x = data["x"]
    panels = []
    for weights in ("S", "S1"):
        for exponent, name in ((1.0, "rough"), (2.0, "smooth")):
            case = cases[(weights, exponent, modes)]
            first = not panels
            panels.append(
                Panel(
                    [
                        Series(list(zip(x, case["nash_leader_kernel"])), color="muted", label="feedback Nash gain" if first else None),
                        Series(list(zip(x, case["leader_kernel"])), color="seriesA", label="committed gain" if first else None),
                    ],
                    xlabel="position $\\xi$",
                    ylabel=f"kernel, {weights}, {name}",
                )
            )
    return picture(panels, columns=2, legend_columns=2)


def cubic_table(results: Path, name: str = "cubic_law_S_n8_m4") -> str | None:
    data = _load(results, f"commit/{name}.json")
    if data is None:
        return None
    rows = []
    for case in data["cases"]:
        for row in case["scales"]:
            rows.append(
                [
                    f"${case['kappa']:g}$",
                    f"${row['eps']:g}$",
                    number(row["size_of_cubic_over_linear"], 3),
                    number(row["model_leader_change_percent"], 3),
                    number(row.get("simulated_leader_change_percent"), 3) + " $\\pm$ " + number(row.get("standard_error_of_change_percent"), 2),
                    number(row["model_follower_change_percent"], 3),
                    f"${row['samples_from_which_the_cubic_law_does_not_stabilize']}$",
                ]
            )
    header = ["$\\kappa$", "$\\varepsilon$", "size", "model, $J_1$ (\\%)", "simulation, $J_1$ (\\%)", "model, $J_2$ (\\%)", "lost"]
    return tabular("rrrrrrr", header, rows)


# ---------------------------------------------------------------- feedback Nash


def _guide(x0: float, y0: float, x1: float, slope: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0 * (x1 / x0) ** slope)]


def defect_figure(results: Path, n: int) -> str | None:
    data = _load(results, f"nash/defect_S_n{n}.json")
    if data is None:
        return None
    floor = data["setting"]["floor"]
    styles = {(2, 1): ("seriesA", "o", False), (2, 2): ("seriesA", "s", True), (4, 1): ("seriesB", "o", False), (4, 2): ("seriesB", "s", True)}
    gain, value = [], []
    for entry in data["summary"]:
        color, mark, dashed = styles[(entry["degree"], entry["player"])]
        whole = [p for p in entry["radii"] if p.get("failed", 1) == 0]
        label = f"degree {entry['degree']}, player {entry['player']}"
        gain.append(Series([(p["radius"], p["max_gain"]) for p in whole if p["max_relative_gain"] > 10.0 * floor], color=color, mark=mark, dashed=dashed, label=label))
        value.append(Series([(p["radius"], p["max_absolute_value_error"]) for p in whole], color=color, mark=mark, dashed=dashed, label=label))
    low = min(p[0] for s in value for p in s.points)
    high = max(p[0] for s in value for p in s.points)

    def guide(series: list[Series], index: int, slope: float, factor: float) -> Series:
        x, y = series[index].points[-1]
        return Series(_guide(x, factor * y, series[index].points[0][0], slope), color="muted", dashed=True, width=0.5)

    def middle(series: Series) -> tuple[float, float]:
        (xa, ya), (xb, yb) = series.points
        return float(np.sqrt(xa * xb)), float(np.sqrt(ya * yb))

    gain_guides = [guide(gain, 0, 6.0, 5.0), guide(gain, 2, 10.0, 0.2)]
    value_guides = [guide(value, 0, 4.0, 5.0), guide(value, 2, 6.0, 0.2)]
    xlim = (low / 1.25, high * 1.6)
    ticks = [t for t in (0.05, 0.1, 0.2, 0.4, 1.0) if low <= t <= high]
    panels = []
    for series, guides, slopes, label in ((gain, gain_guides, ("slope 6", "slope 10"), "largest gain from deviating"), (value, value_guides, ("slope 4", "slope 6"), "largest $|V_i^{(k)}-J_i^{(k)}|$")):
        notes = [(*middle(guides[0]), slopes[0], "above left=3pt"), (*middle(guides[1]), slopes[1], "below right=3pt")]
        panels.append(Panel(series + guides, xlabel="radius of the initial state", ylabel=label, xlog=True, ylog=True, xlim=xlim, xticks=ticks, plain_xticks=True, height=5.2, notes=notes))
    return picture(panels, columns=2, legend_columns=2)


def defect_table(results: Path, n: int) -> str | None:
    data = _load(results, f"nash/defect_S_n{n}.json")
    if data is None:
        return None
    floor = data["setting"]["floor"]
    rows, groups = [], []
    for degree in data["setting"]["degrees"]:
        entries = {e["player"]: e for e in data["summary"] if e["degree"] == degree}
        groups.append(len(rows))
        radii = [p["radius"] for p in entries[1]["radii"] if p.get("failed", 1) == 0 and {q["radius"]: q for q in entries[2]["radii"]}[p["radius"]].get("failed", 1) == 0]
        slopes = {player: {o["to"]: o for o in entries[player]["local_orders"]} for player in (1, 2)}
        for index, radius in enumerate(radii):
            row = [f"${degree}$" if index == 0 else "", f"${radius:g}$"]
            for player in (1, 2):
                point = {p["radius"]: p for p in entries[player]["radii"]}[radius]
                slope = slopes[player].get(radius, {})
                below = point["max_relative_gain"] <= 10.0 * floor
                row += [
                    "below floor" if below else number(point["max_gain"], 3),
                    number(slope.get("largest_gain"), 3) if slope.get("largest_gain") else "",
                    number(point["max_absolute_value_error"], 3),
                    number(slope.get("value_error"), 3) if slope.get("value_error") else "",
                ]
            rows.append(row)
    header = ["$k$", "radius", "gain, 1", "slope", "$|V_1^{(k)}-J_1^{(k)}|$", "slope", "gain, 2", "slope", "$|V_2^{(k)}-J_2^{(k)}|$", "slope"]
    return tabular("rrrrrrrrrr", header, rows, groups[1:])


def conditioning_table(results: Path) -> str | None:
    rows, groups = [], []
    for weights in ("S", "L", "F"):
        data = _load(results, f"nash/expansion_{weights}.json")
        if data is None:
            continue
        reports = [(r, "") for r in sorted(data["reports"], key=lambda r: r["n"])]
        # One block per equilibrium, each in the order of the mode count.
        reports += [
            (r, "other")
            for r in sorted(data.get("other_equilibria", []), key=lambda r: (EQUILIBRIUM_LETTER.get(r["equilibrium"], "c"), r["n"]))
        ]
        groups.append(len(rows))
        for index, (report, kind) in enumerate(reports):
            orders = {o["degree"]: o for o in report["orders"]}
            coupling = report["weak_coupling"]
            rows.append(
                [
                    weights if index == 0 else "",
                    EQUILIBRIUM_LETTER.get(report["equilibrium"], "c"),
                    f"${report['n']}$",
                    number(report["cost_1"], 5),
                    number(report["cost_2"], 5),
                    number(coupling["ratio"], 3),
                    number(orders[2]["smallest_singular_value"], 3) if 2 in orders else MISSING,
                    number(orders[4]["smallest_singular_value"], 3) if 4 in orders and orders[4].get("smallest_singular_value") else MISSING,
                    number(orders[4]["largest_singular_value"], 3) if 4 in orders and orders[4].get("largest_singular_value") else MISSING,
                    number(orders[4]["reply_spectral_radius"], 3) if 4 in orders and orders[4].get("reply_spectral_radius") else MISSING,
                ]
            )
    if not rows:
        return None
    header = ["weights", "", "$n$", "$J_1$", "$J_2$", "$\\vartheta$", "$\\sigma_{\\min}(\\mathcal L_2)$", "$\\sigma_{\\min}(\\mathcal L_4)$", "$\\sigma_{\\max}(\\mathcal L_4)$", "$\\spr(\\mathcal D_4)$"]
    return tabular("llrrrrrrrr", header, rows, groups[1:])


def openloop_table(results: Path) -> str | None:
    data = _load(results, "nash/openloop_linear.json")
    if data is None:
        return None
    rows, groups = [], []
    previous = None
    for case in data["cases"]:
        if case["weights"] != previous:
            groups.append(len(rows))
        open_loop = case["open_loop_nash"]
        for index, feedback in enumerate(case["feedback_nash"]):
            rows.append(
                [
                    case["weights"] if case["weights"] != previous and index == 0 else "",
                    f"${case['n']}$" if index == 0 else "",
                    EQUILIBRIUM_LETTER.get(feedback.get("equilibrium", "alternating replies"), "c"),
                    number(feedback["cost_1"], 6),
                    number(feedback["cost_2"], 6),
                    number(open_loop["cost_1"], 6) if index == 0 else "",
                    number(open_loop["cost_2"], 6) if index == 0 else "",
                    number(case["fits"]["costs"]["relative_distance_of_gains"], 3) if index == 0 else "",
                    number(max(case["fits"]["costs"]["gain_from_deviating_1"], case["fits"]["costs"]["gain_from_deviating_2"]), 2) if index == 0 else "",
                    number(case["fits"]["costates"]["relative_distance_of_gains"], 3) if index == 0 else "",
                    (number(max(case["fits"]["costates"]["gain_from_deviating_1"], case["fits"]["costates"]["gain_from_deviating_2"]), 2) if case["fits"]["costates"].get("stable") else "unstable") if index == 0 else "",
                ]
            )
        previous = case["weights"]
    header = ["weights", "$n$", "", "$J_1$ (feedback)", "$J_2$", "$J_1$ (open loop)", "$J_2$", "distance", "gain", "distance", "gain"]
    return tabular("lrlrrrrrrrr", header, rows, groups[1:])


def openfit_table(results: Path) -> str | None:
    """Cubic model: polynomials of degree four fitted to data from open-loop equilibrium trajectories."""
    data = _load(results, "nash/openfit_cubic_S.json")
    if data is None:
        return None
    names = {"costs": "costs", "costates": "costates", "both": "costs and costates"}
    rows, groups = [], []
    for case in data["cases"]:
        groups.append(len(rows))
        for index, (key, label) in enumerate(names.items()):
            fit = case["fits"][key]
            players = [fit["player_1"], fit["player_2"]]
            stable = fit["linear_closed_loop_stable"]
            rows.append(
                [
                    f"${case['setting']['radius']:g}$" if index == 0 else "",
                    label,
                    number(max(p["value"] for p in players), 2),
                    number(max(p["law"] for p in players), 2),
                    "yes" if stable else "no",
                    number(max(p["largest_gain_from_deviating"] for p in players), 2) if stable else "",
                ]
            )
    header = ["radius", "fitted to", "value", "law", "stable", "gain"]
    return tabular("rlrrlr", header, rows, groups[1:])


def quartic_change_table(results: Path) -> str | None:
    """Relative change of the quartic coefficients on the first four modes between successive mode counts."""
    rows = []
    for weights in ("S", "L", "F"):
        data = _load(results, f"nash/expansion_{weights}.json")
        if data is None:
            return None
        steps = {(s["from"], s["to"]): s for s in data["refinement"]}
        rows.append([weights] + [number(max(steps[key]["V1"], steps[key]["V2"]), 2) for key in ((4, 8), (8, 12), (12, 16))])
    header = ["weights", "$n=4$ to $8$", "$8$ to $12$", "$12$ to $16$"]
    return tabular("lrrr", header, rows)


def replies_table(results: Path) -> str | None:
    data = _load(results, "nash/replies.json")
    if data is None:
        return None
    rows = []
    for case in data["cases"]:
        factors = case["factors"]
        rows.append(
            [
                case["weights"],
                f"${case['n']}$",
                number(case["weak_coupling_ratio"], 3),
                number(factors["degree_2"]["spectral_radius"], 3),
                number(factors["degree_2"]["observed_factor"], 3),
                number(factors["degree_4"]["spectral_radius"], 3),
                number(factors["degree_4"]["observed_factor"], 3),
            ]
        )
    header = ["weights", "$n$", "$\\vartheta$", "$\\spr(\\mathcal D_2)$", "observed", "$\\spr(\\mathcal D_4)$", "observed"]
    return tabular("lrrrrrr", header, rows)


def growth_figure(results: Path) -> str | None:
    data = _load(results, "nash/growth.json")
    if data is None:
        return None
    colors = ["seriesA", "seriesB", "seriesC"]
    marks = ["o", "s", "t"]
    series = []
    for index, case in enumerate([c for c in data["cases"] if c["weights"] == "S"][:3]):
        points = [(f["degree"], f["norm_V1"]) for f in case["forms"]]
        series.append(Series(points, color=colors[index], mark=marks[index], end_label=f"$n={case['n']}$"))
    panel = Panel(series, xlabel="degree $k$ of the form", ylabel="norm of $V_1^{[k]}$", ylog=True, width=9.0, height=5.0, xlim=(1.0, 33.0), xticks=[2, 6, 10, 14, 18, 22, 26, 30])
    return picture([panel], columns=1)


def bound_table(results: Path) -> str | None:
    data = _load(results, "nash/inverse_bound.json")
    if data is None:
        return None
    rows, groups = [], []
    previous = None
    for case in data["cases"]:
        if (case["weights"], case["n"]) != previous:
            groups.append(len(rows))
        first = (case["weights"], case["n"]) != previous
        previous = (case["weights"], case["n"])
        rows.append(
            [
                case["weights"] if first else "",
                f"${case['n']}$" if first else "",
                number(case["ratio"], 3) if first else "",
                number(case["rate"], 3) if first else "",
                f"${case['degree']}$",
                number(case["measured"], 3),
                number(case["bound"], 3),
            ]
        )
    header = ["weights", "$n$", "$\\vartheta$", "$\\omega$", "$k$", "measured", "bound $\\Lambda/k$"]
    return tabular("lrrrrrr", header, rows, groups[1:])


def onestate_table(results: Path, names: tuple[str, ...] = ("S", "L")) -> str | None:
    """Gains of player 1 from leaving the pairs of degree 2 and 4, for one state."""
    data = _load(results, "nash/onestate.json")
    if data is None:
        return None
    rows, groups = [], []
    for case in data["cases"]:
        if case["weights"] not in names:
            continue
        groups.append(len(rows))
        gains = {(row["degree"], row["x0"]): row for row in case["gains"] if row["player"] == 1}
        for index, x0 in enumerate(sorted({row["x0"] for row in case["gains"]})):
            two, four = gains[(2, x0)], gains[(4, x0)]
            rows.append(
                [
                    case["weights"] if index == 0 else "",
                    number(x0, 1),
                    number(two["gain"], 3),
                    number(two.get("gain_order"), 3) if "gain_order" in two else "",
                    number(two["gain"] / two["cost"], 3),
                    number(four["gain"], 3),
                    number(four.get("gain_order"), 4) if "gain_order" in four else "",
                    number(four["gain"] / four["cost"], 3),
                ]
            )
    header = ["weights", "$x_0$", "gain, $k=2$", "order", "share of cost", "gain, $k=4$", "order", "share of cost"]
    return tabular("lrrrrrrr", header, rows, groups[1:])


def onestate_radius_table(results: Path, names: tuple[str, ...] = ("S", "L")) -> str | None:
    """What the coefficients up to a degree suggest for the radius of convergence, for one state."""
    data = _load(results, "nash/onestate.json")
    if data is None:
        return None
    cases = [case for case in data["cases"] if case["weights"] in names]
    degrees = [g["degree"] for g in cases[0]["growth"]]
    rows = []
    for case in cases:
        growth = {g["degree"]: g for g in case["growth"]}
        for key, label in (("ratio_V1", "two successive coefficients"), ("root_V1", "one coefficient")):
            rows.append([case["weights"] if key == "ratio_V1" else "", label] + [number(growth[d][key], 3) for d in degrees] + [number(case["exact_radius"]["radius"], 4) if key == "ratio_V1" else ""])
    header = ["weights", "estimate from"] + [f"degree ${d}$" for d in degrees] + ["computed"]
    return tabular("ll" + "r" * (len(degrees) + 1), header, rows, [2 * i for i in range(1, len(cases))])


def onestate_solutions_table(results: Path) -> str | None:
    """Every stabilizing solution of the two Riccati equations for one state, with its factor and its radii."""
    data = _load(results, "nash/onestate.json")
    if data is None:
        return None
    rows, groups = [], []
    for case in data["cases"]:
        groups.append(len(rows))
        for index, solution in enumerate(case["solutions"]):
            rows.append(
                [
                    case["weights"] if index == 0 else "",
                    "$\\ast$" if solution["selected"] else "",
                    number(solution["p1"], 4),
                    number(solution["p2"], 4),
                    number(solution["closed_loop"], 4),
                    number(solution["reply_factor"], 3),
                    number(solution["radius"], 4),
                    number(solution.get("guaranteed"), 3),
                    number(solution.get("best_guaranteed"), 3),
                ]
            )
    header = ["weights", "", "$p_1$", "$p_2$", "$a_c$", "$m_{12}m_{21}/a_c^2$", "computed", "guaranteed", "guaranteed, best $c$"]
    return tabular("llrrrrrrr", header, rows, groups[1:])


def guaranteed_table(results: Path) -> str | None:
    """The radius that the convergence proof guarantees, as the number of modes grows."""
    data = _load(results, "nash/refinement.json")
    one = _load(results, "nash/onestate.json")
    if data is None or one is None:
        return None
    single = {case["weights"]: case for case in one["cases"]}
    rows, groups = [], []
    previous = None
    for case in data["cases"]:
        if case.get("guaranteed_radius") is None:
            continue
        if case["weights"] != previous:
            groups.append(len(rows))
            first = single[case["weights"]]
            kappa = abs(first["game"]["kappa"])
            rows.append(
                [
                    case["weights"],
                    "$1$",
                    number(kappa, 3),
                    number(first["majorant"]["Lambda"], 3),
                    number(first["majorant"]["radius"], 3),
                    number(first["best_majorant"]["factor"], 3),
                    number(first["best_majorant"]["Lambda"], 3),
                    number(first["best_majorant"]["radius"], 3),
                ]
            )
        previous = case["weights"]
        rows.append(
            [
                "",
                f"${case['n']}$",
                number(case["cubic_norm"], 3),
                number(case["Lambda"], 3),
                number(case["guaranteed_radius"], 3),
                number(case["best_factor"], 3),
                number(case["best_Lambda"], 3),
                number(case["best_guaranteed_radius"], 3),
            ]
        )
    header = ["weights", "$n$", "$\\tnorm{\\kappa N}$", "$\\Lambda$", "radius, $c=1$", "best $c$", "$\\Lambda_c$", "radius, best $c$"]
    return tabular("lrrrrrrr", header, rows, groups[1:])


def _gain_cases(results: Path) -> dict[str, dict] | None:
    data = _load(results, "nash/gain.json")
    if data is None:
        return None
    return {case["name"]: case for case in data["cases"]}


def _gain_lines(case: dict, degree: int, player: int) -> dict[float, dict]:
    """Largest gain per radius from the expansion of the reply, with its order and whether two reply degrees agree.

    A value is called resolved when the results for the two degrees of the
    reply expansion agree to within five percent.
    """
    low, high = sorted(d for d in case["setting"]["reply_degrees"] if d > degree)[-2:]
    entry = next(e for e in case["summary"] if e["degree"] == degree and e["player"] == player)
    lines = {}
    for line in entry["radii"]:
        gain, other = line[f"largest_gain_{high}"], line[f"largest_gain_{low}"]
        resolved = bool(np.isfinite(gain) and np.isfinite(other) and gain > 0.0 and abs(gain - other) <= GAIN_AGREEMENT * gain)
        lines[line["radius"]] = {"gain": gain, "order": line.get(f"order_{high}"), "resolved": resolved, "spread": abs(gain - other) / gain if gain > 0.0 and np.isfinite(gain) else float("inf")}
    return lines


def _gain_cells(lines: dict[float, dict], radius: float, previous: float | None, order: bool = True) -> list[str]:
    line = lines[radius]
    if not line["resolved"]:
        return ["not resolved"] + ([""] if order else [])
    cells = [number(line["gain"], 3)]
    if order:
        cells.append(number(line["order"], 3) if previous is not None and lines[previous]["resolved"] and line["order"] is not None else "")
    return cells


def gain_table(results: Path, main: str = "S_n8", same_profiles: str = "S_n4_profiles_n8") -> str | None:
    """Gain from deviating by the cost identity, weights S: eight modes, and four modes on the same profiles."""
    cases = _gain_cases(results)
    if cases is None or main not in cases or same_profiles not in cases:
        return None
    rows, groups = [], []
    for degree in cases[main]["setting"]["degrees"]:
        groups.append(len(rows))
        fine = {player: _gain_lines(cases[main], degree, player) for player in (1, 2)}
        coarse = {player: _gain_lines(cases[same_profiles], degree, player) for player in (1, 2)}
        previous = None
        for index, radius in enumerate(cases[main]["setting"]["radii"]):
            row = [f"${degree}$" if index == 0 else "", f"${radius:g}$"]
            for player in (1, 2):
                row += _gain_cells(fine[player], radius, previous)
            for player in (1, 2):
                row += _gain_cells(coarse[player], radius, previous)
            rows.append(row)
            previous = radius
    header = ["$k$", "radius", "gain, 1", "order", "gain, 2", "order", "gain, 1", "order", "gain, 2", "order"]
    return tabular("rrrrrrrrrr", header, rows, groups[1:])


def gain_other_table(results: Path, names: tuple[tuple[str, str], ...] = (("a", "F_a_n8"), ("b", "F_b_n8"), ("c", "F_c_n8"))) -> str | None:
    """Gain from deviating by the cost identity at the equilibria found for the weights F."""
    cases = _gain_cases(results)
    if cases is None or any(name not in cases for _, name in names):
        return None
    rows, groups = [], []
    for letter, name in names:
        case = cases[name]
        groups.append(len(rows))
        for degree in case["setting"]["degrees"]:
            lines = {player: _gain_lines(case, degree, player) for player in (1, 2)}
            previous = None
            for index, radius in enumerate(case["setting"]["radii"]):
                row = [letter if degree == case["setting"]["degrees"][0] and index == 0 else "", f"${degree}$" if index == 0 else "", f"${radius:g}$"]
                for player in (1, 2):
                    row += _gain_cells(lines[player], radius, previous)
                rows.append(row)
                previous = radius
    header = ["", "$k$", "radius", "gain, 1", "order", "gain, 2", "order"]
    return tabular("lrrrrrr", header, rows, groups[1:])


def gain_comparison_table(results: Path, names: tuple[str, ...] = ("S_n4", "S_n8")) -> str | None:
    """Ratio of the gain by the cost identity to the gain by optimal control, state by state."""
    cases = _gain_cases(results)
    if cases is None or any(name not in cases or "comparison" not in cases[name] for name in names):
        return None
    rows, groups = [], []
    for name in names:
        case = cases[name]
        groups.append(len(rows))
        keys = sorted({(line["degree"], line["radius"]) for line in case["comparison"]})
        for index, (degree, radius) in enumerate(keys):
            both = {line["player"]: line for line in case["comparison"] if line["degree"] == degree and line["radius"] == radius}
            rows.append(
                [
                    f"${case['setting']['n']}$" if index == 0 else "",
                    f"${degree}$",
                    f"${radius:g}$",
                    f"${sum(line['states'] for line in both.values())}$",
                    number(min(line["smallest"] for line in both.values()), 4),
                    number(both[1]["median"], 5) if 1 in both else "",
                    number(both[2]["median"], 5) if 2 in both else "",
                    number(max(line["largest"] for line in both.values()), 4),
                ]
            )
    header = ["$n$", "$k$", "radius", "states", "smallest", "median, 1", "median, 2", "largest"]
    return tabular("rrrrrrrr", header, rows, groups[1:])


def settling_table(results: Path, weights: str = "F") -> str | None:
    """Closed loops of the polynomial pairs: largest law coefficient and number of sampled states that return."""
    data = _load(results, "nash/settling.json")
    if data is None:
        return None
    rows, groups = [], []
    for case in data["cases"]:
        if case["setting"]["weights"] != weights:
            continue
        groups.append(len(rows))
        letter = case["name"].split("_")[1]
        for degree in case["setting"]["degrees"]:
            chosen = [row for row in case["rows"] if row["degree"] == degree]
            line = [letter if degree == case["setting"]["degrees"][0] else "", f"${degree}$", number(chosen[0]["largest_law_coefficient"], 3)]
            line += [f"${row['returned']}$" for row in chosen]
            line.append(number(max(row["largest_amplification"] for row in chosen), 3))
            rows.append(line)
    if not rows:
        return None
    radii = next(case for case in data["cases"] if case["setting"]["weights"] == weights)["setting"]["radii"]
    header = ["", "$k$", "largest coefficient"] + [f"radius ${radius:g}$" for radius in radii] + ["amplification"]
    return tabular("lrr" + "r" * len(radii) + "r", header, rows, groups[1:])


def refinement_nash_table(results: Path) -> str | None:
    data = _load(results, "nash/refinement.json")
    if data is None:
        return None
    rows, groups = [], []
    previous = None
    for case in data["cases"]:
        first = case["weights"] != previous
        if first:
            groups.append(len(rows))
        previous = case["weights"]
        rows.append(
            [
                case["weights"] if first else "",
                f"${case['n']}$",
                number(case["ratio"], 3),
                number(case["rate"], 4),
                number(-case["spectral_abscissa"], 4),
                number(case["norm_m12"], 3),
                number(case["norm_m21"], 3),
                number(case["Lambda"], 3),
                number(case["smallest_weight_2"], 2) if case["smallest_weight_2"] > 1e-13 else "$<10^{-13}$",
            ]
        )
    header = ["weights", "$n$", "$\\vartheta$", "$\\omega$", "decay rate", "$\\|M_{12}\\|_H$", "$\\|M_{21}\\|_H$", "$\\Lambda$", "$\\lambda_{\\min}(Q_2)$"]
    return tabular("lrrrrrrrr", header, rows, groups[1:])


# ---------------------------------------------------------------- numbers quoted in the text


def _fixed(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def _ceiling(value: float, decimals: int) -> str:
    """A positive number rounded up at the digits shown, for statements of the form "at most"."""
    scale = 10.0**decimals
    return f"{np.ceil(value * scale - 1e-9) / scale:.{decimals}f}"


def _power(value: float, digits: int = 2, up: bool = False) -> str:
    """Mantissa times a power of ten, usable in text and in mathematics mode; `up` rounds the mantissa up."""
    exponent = int(np.floor(log10(abs(value))))
    mantissa = value / 10.0**exponent
    if up:
        mantissa = float(_ceiling(mantissa, digits - 1))
    if round(mantissa, digits - 1) >= 10.0:
        mantissa, exponent = mantissa / 10.0, exponent + 1
    return f"\\ensuremath{{{mantissa:.{digits - 1}f}\\times10^{{{exponent}}}}}"


def nash_numbers(results: Path) -> dict[str, str] | None:
    """Every number that the text of the feedback Nash manuscript quotes, by name, from the result files."""
    names = ("onestate", "refinement", "defect_S_n8", "defect_S_n4", "expansion_S", "expansion_L", "expansion_F", "inverse_bound", "growth", "openloop_linear", "openfit_cubic_S", "replies", "gain", "settling")
    data = {name: _load(results, f"nash/{name}.json") for name in names}
    if any(value is None for value in data.values()):
        return None
    out: dict[str, str] = {}

    # One state.
    for case in data["onestate"]["cases"]:
        w = case["weights"]
        game = case["game"]
        out[f"one.{w}.pone"] = number(game["p1"], 4).strip("$")
        out[f"one.{w}.ptwo"] = number(game["p2"], 4).strip("$")
        out[f"one.{w}.ac"] = _fixed(case["closed_loop"], 3)
        out[f"one.{w}.factor"] = _fixed(case["reply_factor"], 4)
        out[f"one.{w}.radius"] = _fixed(case["exact_radius"]["radius"], 3)
        out[f"one.{w}.driftreal"] = _fixed(case["exact_radius"]["drift_real"], 3)
        out[f"one.{w}.driftimag"] = _fixed(abs(case["exact_radius"]["drift_imag"]), 3)
        out[f"one.{w}.driftradius"] = _fixed(case["exact_radius"]["drift_radius"], 3)
        out[f"one.{w}.guaranteed"] = number(case["majorant"]["radius"], 3).strip("$")
        out[f"one.{w}.factorbelow"] = _fixed(case["exact_radius"]["radius"] / case["majorant"]["radius"], 0)
        best = case["best_majorant"]
        out[f"one.{w}.bestguaranteed"] = number(best["radius"], 3).strip("$")
        out[f"one.{w}.bestscale"] = number(best["factor"], 3).strip("$")
        out[f"one.{w}.bestfactorbelow"] = _fixed(case["exact_radius"]["radius"] / best["radius"], 1)
        middle = max(case["solutions"], key=lambda s: s["reply_factor"])
        out[f"one.{w}.middlefactor"] = _fixed(middle["reply_factor"], 2)
        out[f"one.{w}.middleradius"] = _fixed(middle["radius"], 3)
        others = sorted({round(s["drift_real"], 6) for s in case["solutions"] if not s["selected"] and abs(s["drift_imag"]) < 1e-9})
        if others:
            out[f"one.{w}.othersheet"] = _fixed(others[0], 3)
        growth = {g["degree"]: g for g in case["growth"]}
        for degree, label in ((20, "twenty"), (80, "eighty")):
            out[f"one.{w}.ratio{label}"] = _fixed(growth[degree]["ratio_V1"], 2)
            out[f"one.{w}.root{label}"] = _fixed(growth[degree]["root_V1"], 2)
        gains = {(g["degree"], g["player"], g["x0"]): g for g in case["gains"]}
        for degree, label in ((2, "two"), (4, "four")):
            small, large = gains[(degree, 1, 0.1)], gains[(degree, 1, 0.2)]
            out[f"one.{w}.order{label}"] = _fixed(np.log(large["gain"] / small["gain"]) / np.log(2.0), 2)
            wide = gains[(degree, 1, 0.8)]
            out[f"one.{w}.relative{label}"] = _power(wide["gain"] / wide["cost"], 2)
        out[f"one.{w}.gaintwo"] = _power(gains[(2, 1, 0.1)]["gain"], 3)
        out[f"one.{w}.leadingtwo"] = _power(case["leading_gain_degree_two"][0] * 0.1**6, 3)
        out[f"one.{w}.relativetwopercent"] = _fixed(100 * gains[(2, 1, 0.8)]["gain"] / gains[(2, 1, 0.8)]["cost"], 1)
    estimates = [
        g[key] / case["exact_radius"]["radius"] - 1.0
        for case in data["onestate"]["cases"]
        if case["weights"] in ("S", "L")
        for g in case["growth"]
        if g["degree"] == 20
        for key in ("ratio_V1", "root_V1")
    ]
    out["one.excesslow"] = _fixed(100 * min(estimates), 0)
    out["one.excesshigh"] = _fixed(100 * max(estimates), 0)
    out["one.rest"] = _fixed(float(np.sqrt(data["onestate"]["cases"][0]["game"]["a"] / data["onestate"]["cases"][0]["game"]["kappa"])), 3)

    # Refinement of the quantities in the theorems.
    cases = {(c["weights"], c["n"]): c for c in data["refinement"]["cases"]}
    for w in ("S", "L"):
        fine = [cases[(w, n)] for n in (8, 16, 32, 64)]
        for key, label, decimals in (("ratio", "theta", 3), ("rate", "omega", 3), ("Lambda", "Lambda", 2)):
            values = {_fixed(c[key], decimals) for c in fine}
            out[f"ref.{w}.{label}"] = min(values) if len(values) == 1 else f"{min(values)} to {max(values)}"
        values = {_fixed(-c["spectral_abscissa"], 3) for c in fine}
        out[f"ref.{w}.decay"] = min(values) if len(values) == 1 else f"{min(values)} to {max(values)}"
        out[f"ref.{w}.thetashort"] = _fixed(cases[(w, 8)]["ratio"], 2)
    for n, label in ((2, "two"), (4, "four"), (8, "eight")):
        out[f"ref.weight.{label}"] = _power(cases[("S", n)]["smallest_weight_2"], 2)

    # Equilibrium test, weights S.
    for name, tag in (("defect_S_n8", "eight"), ("defect_S_n4", "four")):
        summary = {(s["degree"], s["player"]): s for s in data[name]["summary"]}

        def at(degree: int, radius: float, key: str) -> float:
            return max(next(r for r in summary[(degree, player)]["radii"] if abs(r["radius"] - radius) < 1e-12)[key] for player in (1, 2))

        def slopes(degree: int, key: str, start: float, stop: float) -> list[float]:
            return [
                o[key]
                for player in (1, 2)
                for o in summary[(degree, player)]["local_orders"]
                if o.get(key) is not None and o["from"] >= start - 1e-12 and o["to"] <= stop + 1e-12
            ]

        out[f"test.{tag}.two.gainlow"] = _fixed(min(slopes(2, "largest_gain", 0.05, 0.2)), 2)
        out[f"test.{tag}.two.gainhigh"] = _fixed(max(slopes(2, "largest_gain", 0.05, 0.2)), 2)
        out[f"test.{tag}.two.valuelow"] = _fixed(min(slopes(2, "value_error", 0.05, 0.2)), 2)
        out[f"test.{tag}.two.valuehigh"] = _fixed(max(slopes(2, "value_error", 0.05, 0.2)), 2)
        out[f"test.{tag}.four.valuelow"] = _fixed(min(slopes(4, "value_error", 0.05, 0.2)), 2)
        out[f"test.{tag}.four.valuehigh"] = _fixed(max(slopes(4, "value_error", 0.05, 0.2)), 2)
        wide = slopes(4, "largest_gain", 0.4, 1.0)
        out[f"test.{tag}.four.gainlow"] = _fixed(min(wide), 1)
        out[f"test.{tag}.four.gainhigh"] = _fixed(max(wide), 1)
        out[f"test.{tag}.two.relativepercent"] = _ceiling(100 * at(2, 1.0, "max_relative_gain"), 2)
        out[f"test.{tag}.four.relative"] = _power(at(4, 1.0, "max_relative_gain"), 2, up=True)
        out[f"test.{tag}.improvement"] = _fixed(log10(at(2, 1.0, "max_relative_gain") / at(4, 1.0, "max_relative_gain")), 1)
        out[f"test.{tag}.four.small"] = _power(at(4, 0.4, "max_relative_gain"), 2)

    # Conditioning.
    for w in ("S", "L", "F"):
        reports = {r["n"]: r for r in data[f"expansion_{w}"]["reports"]}
        eight = reports[8]
        orders = {o["degree"]: o for o in eight["orders"]}
        out[f"cond.{w}.theta"] = _fixed(eight["weak_coupling"]["ratio"], 2)
        out[f"cond.{w}.costone"] = number(eight["cost_1"], 4).strip("$")
        out[f"cond.{w}.costtwo"] = number(eight["cost_2"], 4).strip("$")
        out[f"cond.{w}.sigmatwo"] = number(orders[2]["smallest_singular_value"], 2).strip("$") if orders[2]["smallest_singular_value"] >= 1e-3 else _power(orders[2]["smallest_singular_value"], 2)
        out[f"cond.{w}.sigmafour"] = number(orders[4]["smallest_singular_value"], 2).strip("$") if orders[4]["smallest_singular_value"] >= 1e-3 else _power(orders[4]["smallest_singular_value"], 2)
        out[f"cond.{w}.reply"] = _fixed(orders[4]["reply_spectral_radius"], 2)
        out[f"cond.{w}.unknowns"] = str(orders[4]["unknowns"])
    out["cond.sigmatwo.F.power"] = _power({o["degree"]: o for o in {r["n"]: r for r in data["expansion_F"]["reports"]}[8]["orders"]}[2]["smallest_singular_value"], 2)
    for step in data["expansion_S"]["refinement"]:
        label = {4: "four", 8: "eight", 12: "twelve"}[step["from"]]
        change = max(step["V1"], step["V2"])
        out[f"cond.S.change.{label}"] = _fixed(100 * change, 1) if change > 1e-3 else _power(change, 1)
    for other in data["expansion_F"]["other_equilibria"]:
        if other["n"] != 8:
            continue
        tag = "b" if other["equilibrium"] == "alternating replies, other start" else "c"
        orders = {o["degree"]: o for o in other["orders"]}
        out[f"cond.F.{tag}.costone"] = number(other["cost_1"], 4).strip("$")
        out[f"cond.F.{tag}.costtwo"] = number(other["cost_2"], 4).strip("$")
        out[f"cond.F.{tag}.theta"] = number(other["weak_coupling"]["ratio"], 2).strip("$")
        for degree, label in ((2, "sigmatwo"), (4, "sigmafour")):
            value = orders[degree]["smallest_singular_value"]
            out[f"cond.F.{tag}.{label}"] = number(value, 2).strip("$") if value >= 1e-2 else _power(value, 2)
        out[f"cond.F.{tag}.reply"] = number(orders[4]["reply_spectral_radius"], 2).strip("$")
    ratios = [c["bound"] / c["measured"] for c in data["inverse_bound"]["cases"]]
    out["bound.worst"] = _ceiling(max(ratios), 2)
    out["bound.best"] = f"{np.floor(min(ratios) * 100.0) / 100.0:.2f}"
    factors = [c["factors"]["degree_2"]["observed_factor"] for c in data["replies"]["cases"] if c["weights"] in ("S", "L")]
    out["replies.low"] = _fixed(min(factors), 2)
    out["replies.high"] = _fixed(max(factors), 2)

    # Growth of the forms, weights S.
    growth = {(c["weights"], c["n"]): c for c in data["growth"]["cases"]}
    two = growth[("S", 2)]
    forms = two["forms"]
    out["growth.two.degree"] = str(forms[-1]["degree"])
    out["growth.two.ratio"] = _fixed(forms[-1]["norm_V1"] / forms[-2]["norm_V1"], 2)
    out["growth.two.radius"] = _fixed(two["radius_estimate_V1"], 2)
    more = [growth[("S", n)][key] for n in (3, 4) for key in ("radius_estimate_V1", "radius_estimate_V2")]
    out["growth.more.low"] = _fixed(min(more), 2)
    out["growth.more.high"] = _fixed(max(more), 2)
    out["growth.three.degree"] = str(growth[("S", 3)]["forms"][-1]["degree"])
    out["growth.four.degree"] = str(growth[("S", 4)]["forms"][-1]["degree"])

    # Open-loop and feedback equilibria.
    linear = {(c["weights"], c["n"]): c for c in data["openloop_linear"]["cases"]}
    for w in ("S", "L", "F"):
        case = linear[(w, 8)]
        out[f"open.{w}.costone"] = number(case["open_loop_nash"]["cost_1"], 4).strip("$")
        out[f"open.{w}.costtwo"] = number(case["open_loop_nash"]["cost_2"], 4).strip("$")
        for index, feedback in enumerate(case["feedback_nash"]):
            tag = "abc"[index]
            out[f"open.{w}.{tag}.costone"] = number(feedback["cost_1"], 4).strip("$")
            out[f"open.{w}.{tag}.costtwo"] = number(feedback["cost_2"], 4).strip("$")
    everything = list(data["openloop_linear"]["cases"])
    distance = [100 * c["fits"]["costs"]["relative_distance_of_gains"] for c in everything]
    out["open.fit.distancelow"] = _fixed(min(distance), 1)
    out["open.fit.distancehigh"] = _fixed(max(distance), 1)
    out["open.costates.distance"] = str(int(np.floor(100 * min(c["fits"]["costates"]["relative_distance_of_gains"] for c in everything))))
    gains = [100 * c["fits"]["costates"][f"gain_from_deviating_{p}"] for c in everything for p in (1, 2) if c["fits"]["costates"].get("stable")]
    out["open.costates.gainlow"] = _fixed(min(gains), 0)
    out["open.costates.gainhigh"] = _fixed(max(gains), 0)
    cubic = data["openfit_cubic_S"]["cases"]
    players = [case["fits"]["costs"][p] for case in cubic for p in ("player_1", "player_2")]
    out["cubic.value"] = _ceiling(100 * max(p["value"] for p in players), 1)
    out["cubic.law"] = _ceiling(100 * max(p["law"] for p in players), 1)
    out["cubic.gain"] = _ceiling(100 * max(p["largest_gain_from_deviating"] for p in players), 2)
    out["cubic.trajectories"] = str(cubic[0]["setting"]["trajectories"])
    summary = {(s["degree"], s["player"]): s for s in data["defect_S_n4"]["summary"]}
    radii = {case["setting"]["radius"] for case in cubic}
    small = [r["max_relative_gain"] for player in (1, 2) for r in summary[(4, player)]["radii"] if any(abs(r["radius"] - q) < 1e-12 for q in radii)]
    out["cubic.expansion"] = _power(max(small), 2, up=True)

    # Gain from deviating by the cost identity.
    gain = {case["name"]: case for case in data["gain"]["cases"]}

    def resolved_orders(name: str, degree: int, stop: float) -> list[float]:
        found = []
        for player in (1, 2):
            lines = _gain_lines(gain[name], degree, player)
            radii = sorted(lines)
            for before, radius in zip(radii, radii[1:]):
                if radius <= stop + 1e-12 and lines[before]["resolved"] and lines[radius]["resolved"]:
                    found.append(lines[radius]["order"])
        return found

    for name, tag in (("S_n4_profiles_n8", "S.four"), ("S_n8", "S.eight"), ("F_b_n8", "F.b")):
        for degree, label in ((2, "two"), (4, "four")):
            orders = resolved_orders(name, degree, 0.2)
            out[f"gain.{tag}.{label}.orderlow"] = _fixed(min(orders), 2)
            out[f"gain.{tag}.{label}.orderhigh"] = _fixed(max(orders), 2)
    wide = [_gain_lines(gain["S_n4_profiles_n8"], 4, player)[0.8] for player in (1, 2)]
    out["gain.S.four.four.orderwide"] = _fixed(min(line["order"] for line in wide), 1)
    for degree, label in ((2, "two"), (4, "four")):
        lines = [line for name in ("S_n4", "S_n8") for line in gain[name]["comparison"] if line["degree"] == degree]
        out[f"gain.compare.{label}.low"] = f"{np.floor(min(line['smallest'] for line in lines) * 1000.0) / 1000.0:.3f}"
        out[f"gain.compare.{label}.high"] = _ceiling(max(line["largest"] for line in lines), 3)
        out[f"gain.compare.{label}.medianlow"] = f"{np.floor(min(line['median'] for line in lines) * 1000.0) / 1000.0:.3f}"
        out[f"gain.compare.{label}.medianhigh"] = _ceiling(max(line["median"] for line in lines), 3)
    for degree, label in ((2, "two"), (4, "four")):
        ratios = []
        for player in (1, 2):
            fine, coarse = _gain_lines(gain["S_n8"], degree, player), _gain_lines(gain["S_n4_profiles_n8"], degree, player)
            ratios += [fine[radius]["gain"] / coarse[radius]["gain"] for radius in fine if radius <= 0.2 + 1e-12 and fine[radius]["resolved"] and coarse[radius]["resolved"]]
        out[f"gain.profiles.{label}.low"] = f"{np.floor(min(ratios) * 100.0) / 100.0:.2f}" if degree == 2 else f"{np.floor(min(ratios) * 10.0) / 10.0:.1f}"
        out[f"gain.profiles.{label}.high"] = _ceiling(max(ratios), 2 if degree == 2 else 1)
    first = min(gain["F_a_n8"]["setting"]["radii"])
    out["gain.F.a.over.b"] = _power(_gain_lines(gain["F_a_n8"], 2, 1)[first]["gain"] / _gain_lines(gain["F_b_n8"], 2, 1)[first]["gain"], 1)
    out["gain.agreement"] = str(int(round(100 * GAIN_AGREEMENT)))

    # Radius guaranteed by the convergence proof, against the number of modes.
    words = {2: "two", 8: "eight", 64: "sixtyfour"}
    for w in ("S", "L"):
        for n, label in words.items():
            out[f"guar.{w}.{label}"] = number(cases[(w, n)]["guaranteed_radius"], 2).strip("$")
            out[f"guar.{w}.best.{label}"] = number(cases[(w, n)]["best_guaranteed_radius"], 2).strip("$")
    for n, label in words.items():
        out[f"guar.cubic.{label}"] = number(cases[("S", n)]["cubic_norm"], 3).strip("$")
    falls = [cases[(w, n)]["guaranteed_radius"] / cases[(w, 2 * n)]["guaranteed_radius"] for w in ("S", "L") for n in (8, 16, 32)]
    out["guar.fall.low"] = f"{np.floor(min(falls) * 10.0) / 10.0:.1f}"
    out["guar.fall.high"] = _ceiling(max(falls), 1)

    # Alternating replies: observed factor of the quadratic forms against the spectral radius.
    deviations = [abs(c["factors"]["degree_2"]["observed_factor"] / c["factors"]["degree_2"]["spectral_radius"] - 1.0) for c in data["replies"]["cases"]]
    out["replies.deviation"] = _ceiling(100 * max(deviations), 0)

    # Closed loops of the polynomial pairs at the equilibria for the weights F.
    low, high = 0.2, 0.4
    for case in data["settling"]["cases"]:
        w, letter = case["name"].split("_")[:2]
        rows = {(row["degree"], row["radius"]): row for row in case["rows"]}
        out[f"settle.{w}.{letter}.coefficient"] = number(rows[(4, low)]["largest_law_coefficient"], 2).strip("$")
        out[f"settle.{w}.{letter}.lost.low"] = str(rows[(4, low)]["states"] - rows[(4, low)]["returned"])
        out[f"settle.{w}.{letter}.lost.high"] = str(rows[(4, high)]["states"] - rows[(4, high)]["returned"])
        out[f"settle.{w}.{letter}.linear.lost"] = str(sum(row["states"] - row["returned"] for (degree, _), row in rows.items() if degree == 2))
    return out


ENSEMBLE_NAME = {2.0: "smooth", 1.0: "rough", 0.0: "white"}
CLASS_NAME = {2: "two", 4: "four", 8: "eight", 16: "sixteen", "all": "all"}


def _cost(value: float) -> str:
    """A cost as the text quotes it: two decimals below one hundred, one below one thousand, none above."""
    if value < 100.0:
        return f"{value:.2f}"
    return f"{value:.1f}" if value < 1000.0 else f"{value:.0f}"


def _percent(new: float, old: float, decimals: int = 1) -> str:
    """The size of the relative change from old to new in percent, without its sign."""
    return f"{abs(100.0 * (new - old) / old):.{decimals}f}"


def _factor(value: float) -> str:
    return f"{value:.1f}" if value < 10.0 else f"{value:.0f}"


def commit_numbers(results: Path) -> dict[str, str] | None:
    """Every number that the text of the commitment manuscript quotes, by name, from the result files."""
    names = ["scalar_example", "concepts_n32_m4", "disturbance_n32_m4", "disturbance_follower_n32_m4", "cubic_law_S_n8_m4", "removal_S_n16_m4_smooth"]
    names += [f"minima_{w}_n32" for w in ("S", "L", "F", "S1")] + ["refinement_S", "refinement_S1"]
    names += ["alignment_S_n16_m4_smooth", "alignment_S_n16_m4_rough", "kernels_n32", "price_n32_m4", "starts_n32_m4"]
    data = {name: _load(results, f"commit/{name}.json") for name in names}
    if any(value is None for value in data.values()):
        return None
    out: dict[str, str] = {}

    def pair(key: str, entry: dict) -> None:
        out[f"{key}.one"] = _cost(entry["leader_cost"])
        out[f"{key}.two"] = _cost(entry["follower_cost"])

    def near_of(entries: list[dict]) -> dict:
        return next(m for m in entries if m["from_nash"])

    def best_of(entries: list[dict]) -> dict:
        return min((m for m in entries if m.get("converged", not m.get("stalled", False))), key=lambda m: m["leader_cost"])

    # One state.
    for name, case in data["scalar_example"].items():
        short = {"weak_follower": "weak", "equal_players": "equal", "stable_plant": "stable"}[name]
        minima = [p for p in case["stationary_points"] if p["minimum"]]
        for label, point in zip(("left", "right") if len(minima) == 2 else ("only",), minima):
            out[f"s.{short}.{label}.z"] = _fixed(point["z"], 3)
            out[f"s.{short}.{label}.gain"] = _fixed(point["leader_gain"], 3)
            out[f"s.{short}.{label}.one"] = _fixed(point["leader_cost"], 3)
            out[f"s.{short}.{label}.two"] = _fixed(point["follower_cost"], 3)
        if case["sufficient_s1"] is not None:
            out[f"s.{short}.sufficient"] = _fixed(case["sufficient_s1"], 1)
        sweep = case["effort_weight_sweep"]
        single = [p["s1"] for p in sweep if len(p["minima"]) == 1 and all(m["z"] < 0 for m in p["minima"])]
        if single and len(minima) == 2:
            out[f"s.{short}.sweep.first"] = f"{min(single):g}"
            out[f"s.{short}.sweep.last"] = f"{max(p['s1'] for p in sweep if len(p['minima']) == 2):g}"
            out[f"s.{short}.factor.one"] = _factor(minima[0]["leader_cost"] / minima[1]["leader_cost"])
            out[f"s.{short}.factor.two"] = _factor(minima[1]["follower_cost"] / minima[0]["follower_cost"])
    stable = data["scalar_example"]["stable_plant"]["stationary_points"][0]
    out["s.stable.only.gainlong"] = _fixed(stable["leader_gain"], 5)
    out["s.stable.only.onelong"] = _fixed(stable["leader_cost"], 5)
    out["s.stable.only.followergain"] = _fixed(stable["follower_gain"], 5)

    # The solutions side by side.
    concepts = data["concepts_n32_m4"]
    out["c.n"] = str(concepts["n"])
    out["c.m"] = str(concepts["leader_modes"])
    for case in concepts["cases"]:
        key = f"c.{case['weights']}.{ENSEMBLE_NAME[case['ensemble_exponent']]}"
        nash = case["feedback_nash"][0]
        near, best = near_of(case["committed"]), best_of(case["committed"])
        pair(f"{key}.team", case["team"])
        pair(f"{key}.nash", nash)
        if len(case["feedback_nash"]) > 1:
            pair(f"{key}.nashb", case["feedback_nash"][1])
        pair(f"{key}.open", case["open_loop_nash"])
        pair(f"{key}.near", near)
        pair(f"{key}.best", best)
        pair(f"{key}.plan", case["announced_plan"])
        for name, entry in (("team", case["team"]), ("nash", nash), ("near", near), ("plan", case["announced_plan"])):
            out[f"{key}.{name}.sum"] = _cost(entry["leader_cost"] + entry["follower_cost"])
        for name, entry in (("near", near), ("best", best), ("plan", case["announced_plan"]), ("team", case["team"])):
            out[f"{key}.{name}.gain"] = _percent(entry["leader_cost"], nash["leader_cost"])
            out[f"{key}.{name}.loss"] = _percent(entry["follower_cost"], nash["follower_cost"])
            out[f"{key}.{name}.factor"] = _factor(entry["follower_cost"] / nash["follower_cost"])
        for name in ("zero_gain", "own_regulator", "committed_all_modes"):
            if name in case and "failed" not in case[name]:
                short = {"zero_gain": "zero", "own_regulator": "regulator", "committed_all_modes": "all"}[name]
                pair(f"{key}.{short}", case[name])
                out[f"{key}.{short}.gain"] = _percent(case[name]["leader_cost"], nash["leader_cost"])
                out[f"{key}.{short}.loss"] = _percent(case[name]["follower_cost"], nash["follower_cost"])
                out[f"{key}.{short}.factor"] = _factor(case[name]["follower_cost"] / nash["follower_cost"])
        out[f"{key}.near.ratio"] = _factor((near["follower_cost"] - nash["follower_cost"]) / (nash["leader_cost"] - near["leader_cost"]))
        out[f"{key}.best.sumfactor"] = _factor((best["leader_cost"] + best["follower_cost"]) / (nash["leader_cost"] + nash["follower_cost"]))
        out[f"{key}.best.sum"] = _cost(best["leader_cost"] + best["follower_cost"])
        out[f"{key}.open.sum"] = _cost(case["open_loop_nash"]["leader_cost"] + case["open_loop_nash"]["follower_cost"])
        if case["weights"] == "S" and case["ensemble_exponent"] == 2.0:
            # The text says that both players pay less in the open-loop equilibrium than in the feedback one,
            # and that the committed gain reached from the Nash gain costs the leader less and the follower more than the open-loop one.
            assert case["open_loop_nash"]["leader_cost"] < nash["leader_cost"] and case["open_loop_nash"]["follower_cost"] < nash["follower_cost"]
            assert near["leader_cost"] < case["open_loop_nash"]["leader_cost"] and near["follower_cost"] > case["open_loop_nash"]["follower_cost"]
        out[f"{key}.best.gainwhole"] = _percent(best["leader_cost"], nash["leader_cost"], 0)
        out[f"{key}.plan.gainwhole"] = _percent(case["announced_plan"]["leader_cost"], nash["leader_cost"], 0)
        out[f"{key}.count"] = str(len(case["committed"]))
        for name, entry in (("nash", nash), ("near", near), ("best", best)):
            out[f"{key}.{name}.kernel"] = _cost(entry["kernel_norm"])
            out[f"{key}.{name}.unstable"] = str(entry["unstable_without_follower"])

    # The minima found, per set, ensemble and class.
    for weights in ("S", "L", "F", "S1"):
        for case in data[f"minima_{weights}_n32"]["cases"]:
            key = f"m.{weights}.{ENSEMBLE_NAME[case['ensemble_exponent']]}.{CLASS_NAME[case['leader_modes']]}"
            nash = case["feedback_nash"][0]
            near = near_of(case["minima"])
            lowest = min(case["minima"], key=lambda m: m["leader_cost"])
            pair(f"{key}.nash", nash)
            pair(f"{key}.near", near)
            pair(f"{key}.lowest", lowest)
            out[f"{key}.near.gain"] = _percent(near["leader_cost"], nash["leader_cost"])
            # The text says "less than 0.1 percent" for the set S1 on the flat ensemble with four modes.
            if weights == "S1" and case["ensemble_exponent"] == 0.0 and case["leader_modes"] == 4:
                assert 100.0 * (nash["leader_cost"] - near["leader_cost"]) / nash["leader_cost"] < 0.1
            out[f"{key}.near.loss"] = _percent(near["follower_cost"], nash["follower_cost"])
            out[f"{key}.near.starts"] = str(sum(m["hits"] for m in case["minima"] if abs(m["leader_cost"] - near["leader_cost"]) < 5e-5 * near["leader_cost"]))
            out[f"{key}.near.kernel"] = _cost(near["kernel_norm"])
            out[f"{key}.lowest.kernel"] = _cost(lowest["kernel_norm"])
            out[f"{key}.nash.kernel"] = _cost(nash["kernel_norm"])
            out[f"{key}.nash.unstable"] = str(nash["unstable_without_follower"])
            out[f"{key}.near.distance"] = _cost(near["distance_from_nash"][0])
            out[f"{key}.lowest.distance"] = _cost(lowest["distance_from_nash"][0])
            out[f"{key}.near.unstable"] = str(near["unstable_without_follower"])
            out[f"{key}.lowest.unstable"] = str(lowest["unstable_without_follower"])
            out[f"{key}.lowest.starts"] = str(sum(m["hits"] for m in case["minima"] if abs(m["leader_cost"] - lowest["leader_cost"]) < 5e-5 * lowest["leader_cost"]))
            out[f"{key}.lowest.gain"] = _percent(lowest["leader_cost"], nash["leader_cost"])
            out[f"{key}.dropped"] = str(len(case["not_converged"]))
            if case["end_states"]:
                out[f"{key}.dropped.lowest.one"] = _cost(min(e["leader_cost"] for e in case["end_states"]))
            for index, other in enumerate(case["feedback_nash"][1:], start=2):
                reached = [m for m in case["minima"] if index in m.get("from_nash_equilibria", [])]
                if reached:
                    pair(f"{key}.from{index}", reached[0])
                    out[f"{key}.from{index}.gain"] = _percent(reached[0]["leader_cost"], other["leader_cost"])
                    out[f"{key}.from{index}.loss"] = _percent(reached[0]["follower_cost"], other["follower_cost"])
                    out[f"{key}.from{index}.unstable"] = str(reached[0]["unstable_without_follower"])
                    # The same point, by the rule with which the tables join rows.
                    agree = all(abs(reached[0][c] - near[c]) <= 5e-5 * abs(near[c]) for c in ("leader_cost", "follower_cost"))
                    out[f"{key}.from{index}.same"] = "yes" if agree else "no"
            out[f"{key}.lowest.factor"] = _factor(lowest["follower_cost"] / nash["follower_cost"])
            out[f"{key}.lowest.gainwhole"] = _percent(lowest["leader_cost"], nash["leader_cost"], 0)
            out[f"{key}.starts"] = str(case["starts"])
            merged = _merged_minima(case["minima"])
            out[f"{key}.count"] = str(len(merged))
            out[f"{key}.stalled"] = str(sum(1 for m in merged if not m["converged"]))
            out[f"{key}.riccati"] = str(case["riccati_solves"])
            out[f"{key}.lyapunov"] = str(case["lyapunov_solves"])
    smooth_four = next(c for c in data["minima_S_n32"]["cases"] if c["ensemble_exponent"] == 2.0 and c["leader_modes"] == 4)
    others = sorted((m for m in smooth_four["minima"] if not m["from_nash"]), key=lambda m: m["leader_cost"])[1:]
    out["m.S.smooth.four.middle.two.low"] = f"{min(m['follower_cost'] for m in others):.0f}"
    out["m.S.smooth.four.middle.two.high"] = f"{max(m['follower_cost'] for m in others):.0f}"
    out["m.random"] = "24"

    # The feedback Nash equilibria that alternating replies reach.
    for weights in ("S", "L", "F", "S1"):
        equilibria = _smooth_four(data[f"minima_{weights}_n32"])["feedback_nash"]
        out[f"e.{weights}.count"] = str(len(equilibria))
        for index, entry in enumerate(equilibria, start=1):
            pair(f"e.{weights}.{index}", entry)
            out[f"e.{weights}.{index}.unstable"] = str(entry["unstable_without_follower"])
            out[f"e.{weights}.{index}.unstablefollower"] = str(entry["unstable_without_leader"])
    assert all(out[f"e.{w}.count"] == "1" for w in ("S", "L", "S1")) and out["e.F.count"] == "2"

    # Controls on the search: the second-order check, the runs that were dropped, the rows that the tables merge.
    ratios = {weights: [] for weights in ("S", "L", "F", "S1")}
    for weights in ("S", "L", "F", "S1"):
        cases = data[f"minima_{weights}_n32"]["cases"]
        points = [m for c in cases for m in c["minima"]]
        positive = [m for m in points if m["hessian_smallest"] is not None and m["hessian_smallest"] > 0.0]
        out[f"w.minima.{weights}.points"] = str(len(points))
        out[f"w.minima.{weights}.hessian.positive"] = str(len(positive))
        out[f"w.minima.{weights}.hessian.other"] = str(len(points) - len(positive))
        # The text says that every listed point passes the check of the second order.
        assert len(positive) == len(points), weights
        out[f"w.minima.{weights}.hessian.other.stalled"] = str(sum(1 for m in points if m not in positive and m["stalled"]))
        out[f"w.minima.{weights}.merged"] = str(sum(len(c["minima"]) - len(_merged_minima(c["minima"])) for c in cases))
        below = 0
        for c in cases:
            lowest = min(m["leader_cost"] for m in c["minima"])
            below += sum(1 for e in c["end_states"] if e["leader_cost"] < lowest * (1.0 - 5e-5))
        out[f"w.minima.{weights}.dropped.below"] = str(below)
        # The text says that no dropped run ended below the best listed point for S and S1, and that some did for L and F.
        assert (below == 0) == (weights in ("S", "S1")), (weights, below)
        out[f"w.minima.{weights}.stalled"] = str(sum(1 for m in points if m["stalled"]))
        # The follower pays more at the minimum reached from an equilibrium's gain than in that equilibrium,
        # and more at every listed point than in the equilibrium that is cheapest for it. The text states both.
        for c in cases:
            cheapest = min(e["follower_cost"] for e in c["feedback_nash"])
            assert all(m["follower_cost"] > cheapest for m in c["minima"]), (weights, c["leader_modes"], c["ensemble_exponent"])
            for index, e in enumerate(c["feedback_nash"], start=1):
                for m in c["minima"]:
                    if index in m.get("from_nash_equilibria", []):
                        assert m["follower_cost"] > e["follower_cost"] and m["leader_cost"] < e["leader_cost"], (weights, index)
                        ratios[weights].append((m["follower_cost"] - e["follower_cost"]) / (e["leader_cost"] - m["leader_cost"]))
    # With equal effort weights the follower loses more than the leader gains, in every class and for every ensemble.
    # For L and F the two costs are not in the same units of effort, and the ratio is given as it is.
    equal = ratios["S"] + ratios["S1"]
    assert min(equal) > 1.0
    out["m.ratio.low"] = f"{np.floor(min(equal) * 10.0) / 10.0:.1f}"
    out["m.ratio.high"] = f"{np.ceil(max(equal)):.0f}"
    for weights in ("L", "F"):
        out[f"m.ratio.{weights}.low"] = f"{np.floor(min(ratios[weights]) * 100.0) / 100.0:.2f}"
        out[f"m.ratio.{weights}.high"] = _ceiling(max(ratios[weights]), 1) if max(ratios[weights]) < 10.0 else f"{np.ceil(max(ratios[weights])):.0f}"
    # For F and the smooth ensemble the descents from the two equilibria end at different points in the classes 2 and 4
    # and at the same point in the classes 8 and 16. The text says so.
    assert [out[f"m.F.smooth.{name}.from2.same"] for name in ("two", "four", "eight", "sixteen")] == ["no", "no", "yes", "yes"]
    for name in ("rough", "white"):
        assert all(out[f"m.F.{name}.{c}.from2.same"] == "no" for c in ("two", "four", "eight", "sixteen"))
    # The best cost listed does not rise with the class, except in the one case that the appendix names.
    rises = []
    for weights in ("S", "L", "F", "S1"):
        for exponent in ENSEMBLE_NAME:
            cases = sorted((c for c in data[f"minima_{weights}_n32"]["cases"] if c["ensemble_exponent"] == exponent), key=lambda c: c["leader_modes"])
            best = [min(m["leader_cost"] for m in c["minima"]) for c in cases]
            rises += [(weights, exponent, c["leader_modes"]) for a, b, c in zip(best, best[1:], cases[1:]) if b > a * (1.0 + 5e-5)]
    assert rises == [("F", 2.0, 16)], rises

    # Counted work of the searches, per result file.
    for weights in ("S", "L", "F", "S1"):
        cases = data[f"minima_{weights}_n32"]["cases"]
        out[f"w.minima.{weights}.cases"] = str(len(cases))
        out[f"w.minima.{weights}.riccati"] = str(sum(c["riccati_solves"] for c in cases))
        out[f"w.minima.{weights}.lyapunov"] = str(sum(c["lyapunov_solves"] for c in cases))
        out[f"w.minima.{weights}.dropped"] = str(sum(len(c["not_converged"]) for c in cases))
        out[f"w.minima.{weights}.runs"] = str(sum(c["starts"] for c in cases))
    for name in ("smooth", "rough"):
        path = data[f"alignment_S_n16_m4_{name}"]["path"]
        out[f"w.path.{name}.points"] = str(len(path))
        out[f"w.path.{name}.riccati"] = str(sum(p["riccati_solves"] for p in path))
        out[f"w.path.{name}.lyapunov"] = str(sum(p["lyapunov_solves"] for p in path))
    sweeps = data["removal_S_n16_m4_smooth"]["sweeps"]
    out["w.removal.points"] = str(sum(len(v) for v in sweeps.values()))
    out["w.removal.riccati"] = str(sum(p["riccati_solves"] for v in sweeps.values() for p in v))
    out["w.removal.lyapunov"] = str(sum(p["lyapunov_solves"] for v in sweeps.values() for p in v))

    # Refinement of the minimum reached from the Nash gain.
    for weights in ("S", "S1"):
        for case in data[f"refinement_{weights}"]["cases"]:
            key = f"r.{weights}.{ENSEMBLE_NAME[case['ensemble_exponent']]}.{CLASS_NAME[case['leader_modes']]}"
            rows = {row["n"]: row for row in case["rows"]}
            for count, row in rows.items():
                out[f"{key}.{count}.one"] = f"{row['leader_cost']:.5f}"
                out[f"{key}.{count}.two"] = f"{row['follower_cost']:.5f}"
                out[f"{key}.{count}.kernel"] = _cost(row["kernel_norm"])
            last = rows[max(rows)]
            out[f"{key}.kernel"] = _cost(last["kernel_norm"])
            out[f"{key}.nashkernel"] = _cost(last["nash_kernel_norm"])
            out[f"{key}.kernelratio"] = f"{last['kernel_norm'] / last['nash_kernel_norm']:.0f}"
            out[f"{key}.gain"] = _percent(last["leader_cost"], last["nash_leader_cost"], 2)
            out[f"{key}.loss"] = _percent(last["follower_cost"], last["nash_follower_cost"], 2)
            out[f"{key}.stalled.sizes"] = ", ".join(f"$n={count}$" for count in sorted(rows) if not rows[count]["converged"]) or "none"
            settled = [count for count in sorted(rows) if all(abs(rows[k]["leader_cost"] - last["leader_cost"]) < 5e-6 and abs(rows[k]["follower_cost"] - last["follower_cost"]) < 5e-6 for k in rows if k >= count)]
            out[f"{key}.settled"] = str(min(settled))
        cases = {(c["leader_modes"], c["ensemble_exponent"]): {row["n"]: row for row in c["rows"]} for c in data[f"refinement_{weights}"]["cases"]}
        for exponent, name in ENSEMBLE_NAME.items():
            if ("all", exponent) in cases and (4, exponent) in cases:
                whole, four = cases[("all", exponent)], cases[(4, exponent)]
                top = max(whole)
                out[f"r.{weights}.{name}.all.overfour"] = _percent(whole[top]["leader_cost"], four[top]["leader_cost"], 2)
                out[f"r.{weights}.{name}.all.kerneloverfour"] = _factor(whole[top]["kernel_norm"] / four[top]["kernel_norm"])
    sizes = {row["n"]: row for row in next(c for c in data["refinement_S"]["cases"] if c["ensemble_exponent"] == 2.0 and c["leader_modes"] == 4)["rows"]}
    out["r.qtwo.four"] = _power(sizes[4]["follower_state_weight_smallest_eigenvalue"])
    out["r.qtwo.eight"] = _power(sizes[8]["follower_state_weight_smallest_eigenvalue"])
    assert all(abs(sizes[count]["follower_state_weight_smallest_eigenvalue"]) < 1e-12 for count in (16, 32, 64))
    out["r.qtwo.unstable"] = _fixed(sizes[32]["follower_state_weight_on_unstable_modes"], 3)
    assert all(abs(row["follower_state_weight_on_unstable_modes"] - sizes[32]["follower_state_weight_on_unstable_modes"]) < 1e-9 for row in sizes.values())
    out["r.sigma.smooth"] = _power(sizes[32]["smallest_variance"])

    # The path from common to opposed interests.
    for name in ("smooth", "rough"):
        path = data[f"alignment_S_n16_m4_{name}"]["path"]
        first = [p for p in path if p["phi"] == 0.0]
        second = [p for p in path if p["theta"] == 1.0]
        key = f"a.{name}"
        several = [p["theta"] for p in first if len(p["minima"]) > 1]
        out[f"{key}.single.last"] = f"{max(p['theta'] for p in first if len(p['minima']) == 1):.2f}"
        out[f"{key}.second.first"] = f"{min(several):.2f}"
        better = [p["theta"] for p in first if not min(p["minima"], key=lambda m: m["leader_cost"])["from_nash"]]
        out[f"{key}.other.first"] = f"{min(better):.2f}"
        out[f"{key}.near.last"] = f"{max(p['theta'] for p in first if min(p['minima'], key=lambda m: m['leader_cost'])['from_nash']):.2f}"
        three = [p["theta"] for p in first if len(p["minima"]) > 2]
        if three:
            out[f"{key}.third.first"] = f"{min(three):.2f}"
        base = next(p for p in first if p["theta"] == 1.0)
        out[f"{key}.base.count"] = str(len(base["minima"]))
        start = next(p for p in first if p["theta"] == 0.0)
        out[f"{key}.team.excess"] = _power(max(start["minima"][0]["leader_cost"] / start["feedback_nash"][0]["leader_cost"] - 1.0, 1e-16), up=True)
        assert all(len(p["feedback_nash"]) == 1 for p in path)
        half = next(p for p in first if abs(p["theta"] - 0.5) < 1e-9)
        if len(half["minima"]) > 1:
            pair(f"{key}.half.near", near_of(half["minima"]))
            pair(f"{key}.half.other", next(m for m in half["minima"] if not m["from_nash"]))
        for label, point in (("base", base), ("end", max(second, key=lambda p: p["phi"]))):
            nash = point["feedback_nash"][0]
            lowest = min(point["minima"], key=lambda m: m["leader_cost"])
            out[f"{key}.{label}.lowest.ratio"] = f"{lowest['leader_cost'] / nash['leader_cost']:.2f}"
            out[f"{key}.{label}.lowest.factor"] = _factor(lowest["follower_cost"] / nash["follower_cost"])
            out[f"{key}.{label}.nash.two"] = _cost(nash["follower_cost"])
            out[f"{key}.{label}.count"] = str(len(point["minima"]))
        out[f"{key}.end.phi"] = f"{max(p['phi'] for p in second):g}"
        out[f"{key}.riccati"] = str(sum(p["riccati_solves"] for p in path))
        out[f"{key}.points"] = str(len(path))

    # In every game of the path and of the sweeps, every point found costs the follower more than the reference equilibrium,
    # except in the team game, where the two agree.
    games_checked = 0
    for points in [data["alignment_S_n16_m4_smooth"]["path"], data["alignment_S_n16_m4_rough"]["path"], *data["removal_S_n16_m4_smooth"]["sweeps"].values()]:
        for point in points:
            reference = point["feedback_nash"][0]["follower_cost"]
            team_game = point.get("theta") == 0.0 and point.get("phi") == 0.0
            assert team_game or all(m["follower_cost"] > reference for m in point["minima"])
            games_checked += 1
    out["w.games.checked"] = str(games_checked)

    # Changes of the base game, one at a time.
    sweeps = data["removal_S_n16_m4_smooth"]["sweeps"]
    effort = sweeps["effort_weight"]
    small = next(p for p in effort if abs(p["s1"] - 0.1) < 1e-9)
    costs = [m["leader_cost"] for m in small["minima"]]
    out["v.effort.small.count"] = str(len(costs))
    out["v.effort.small.spread"] = _ceiling(100.0 * (max(costs) / min(costs) - 1.0), 0)
    out["v.effort.small.lowest.two"] = _cost(min(small["minima"], key=lambda m: m["leader_cost"])["follower_cost"])
    near_is_best = [p["s1"] for p in effort if min(p["minima"], key=lambda m: m["leader_cost"])["from_nash"]]
    switch = min(near_is_best)
    assert all(p["s1"] in near_is_best for p in effort if p["s1"] >= switch)
    out["v.effort.switch"] = f"{switch:g}"
    out["v.effort.before"] = f"{max(p['s1'] for p in effort if p['s1'] < switch):g}"
    at_switch = next(p for p in effort if p["s1"] == switch)
    pair("v.effort.switch.near", near_of(at_switch["minima"]))
    excess = [100.0 * (m["leader_cost"] / near_of(p["minima"])["leader_cost"] - 1.0) for p in effort if p["s1"] >= switch for m in p["minima"] if not m["from_nash"]]
    out["v.effort.others.within"] = _ceiling(max(excess), 0)
    out["v.effort.others.count"] = str(min(len(p["minima"]) - 1 for p in effort if p["s1"] >= switch))
    last = max(effort, key=lambda p: p["s1"])
    out["v.effort.last"] = f"{last['s1']:g}"
    out["v.effort.last.count"] = str(len(last["minima"]))
    out["v.effort.last.gain"] = _percent(near_of(last["minima"])["leader_cost"], last["feedback_nash"][0]["leader_cost"])
    out["v.effort.last.loss"] = _percent(near_of(last["minima"])["follower_cost"], last["feedback_nash"][0]["follower_cost"])
    position = sweeps["follower_position"]
    near_best = [p["follower_center"] for p in position if min(p["minima"], key=lambda m: m["leader_cost"])["from_nash"]]
    out["v.position.switch"] = f"{max(near_best):g}"
    middle = min(position, key=lambda p: p["follower_center"])
    others = [m for m in middle["minima"] if not m["from_nash"]]
    out["v.position.middle.near.one"] = _cost(near_of(middle["minima"])["leader_cost"])
    out["v.position.middle.near.two"] = f"{near_of(middle['minima'])['follower_cost']:.0f}"
    out["v.position.middle.others.one.low"] = _cost(min(m["leader_cost"] for m in others))
    out["v.position.middle.others.one.high"] = _cost(max(m["leader_cost"] for m in others))
    out["v.position.middle.others.two.low"] = f"{min(m['follower_cost'] for m in others):.0f}"
    out["v.position.middle.others.two.high"] = f"{max(m['follower_cost'] for m in others):.0f}"
    for mode in (0, 1):
        top = max(sweeps[f"leader_weight_mode{mode}"], key=lambda p: p["extra_weight"])
        key = f"v.mode{'zero' if mode == 0 else 'one'}"
        out[f"{key}.weight"] = f"{top['extra_weight']:g}"
        out[f"{key}.count"] = str(len(top["minima"]))
        pair(f"{key}.near", near_of(top["minima"]))
        pair(f"{key}.lowest", min(top["minima"], key=lambda m: m["leader_cost"]))
        ordered = sorted(top["minima"], key=lambda m: m["leader_cost"])
        out[f"{key}.one.list"] = ", ".join(_cost(m["leader_cost"]) for m in ordered[:-1]) + " and " + _cost(ordered[-1]["leader_cost"])
        out[f"{key}.two.list"] = ", ".join(f"{m['follower_cost']:.1f}" for m in ordered[:-1]) + f" and {ordered[-1]['follower_cost']:.1f}"

    second = {name: [p for p in points if len(p["feedback_nash"]) > 1] for name, points in sweeps.items()}
    out["e.sweeps.second.count"] = str(sum(len(v) for v in second.values()))
    out["e.sweeps.second.position"] = str(len(second["follower_position"]))
    out["e.sweeps.second.modeone"] = str(len(second["leader_weight_mode1"]))
    assert not second["effort_weight"] and not second["leader_weight_mode0"]
    assert all(p["feedback_nash"][0]["unstable_without_follower"] == 1 and p["feedback_nash"][1]["unstable_without_follower"] == 0 for v in second.values() for p in v)
    out["e.sweeps.second.one.low"] = f"{min(p['feedback_nash'][1]['leader_cost'] for v in second.values() for p in v):.0f}"
    out["e.sweeps.second.one.high"] = f"{max(p['feedback_nash'][1]['leader_cost'] for v in second.values() for p in v):.0f}"
    out["v.position.switch.near.two"] = _cost(near_of(next(p for p in position if p["follower_center"] == max(near_best))["minima"])["follower_cost"])
    out["v.position.switch.near.one"] = _cost(near_of(next(p for p in position if p["follower_center"] == max(near_best))["minima"])["leader_cost"])
    top = max(sweeps["leader_weight_mode1"], key=lambda p: p["extra_weight"])
    out["v.modeone.near.rank"] = str(1 + sum(1 for m in top["minima"] if m["leader_cost"] < near_of(top["minima"])["leader_cost"]))

    # The price on the follower's effort at the size of the main tables.
    priced = _price_cases(results)
    best_is_near = []
    for value, case in priced:
        key = f"p.{value:g}"
        nash, near = case["feedback_nash"][0], near_of(case["minima"])
        lowest = min(case["minima"], key=lambda m: m["leader_cost"])
        pair(f"{key}.nash", nash)
        pair(f"{key}.near", near)
        pair(f"{key}.lowest", lowest)
        out[f"{key}.near.gain"] = _percent(near["leader_cost"], nash["leader_cost"])
        out[f"{key}.near.loss"] = _percent(near["follower_cost"], nash["follower_cost"])
        out[f"{key}.count"] = str(len(_merged_minima(case["minima"])))
        # The caption of the table explains no mark, so the best point of each row has to be a converged one.
        assert lowest["converged"], value
        assert near["leader_cost"] < nash["leader_cost"] and all(m["follower_cost"] > nash["follower_cost"] for m in case["minima"])
        if abs(lowest["leader_cost"] - near["leader_cost"]) < 5e-5 * near["leader_cost"]:
            best_is_near.append(value)
    out["p.switch"] = f"{min(best_is_near):g}"
    out["p.before"] = f"{max(value for value, _ in priced if value < min(best_is_near)):g}"
    assert all(value in best_is_near for value, _ in priced if value >= min(best_is_near))
    out["p.values"] = ", ".join(f"{value:g}" for value, _ in priced[:-1]) + f" and {priced[-1][0]:g}"

    # The search repeated with other seeds and with random gains around the zero gain.
    for case in data["starts_n32_m4"]["cases"]:
        key = f"t.{case['weights']}"
        names = [v["variant"] for v in case["variants"]]
        union = case["union"]
        out[f"{key}.variants"] = str(len(names))
        out[f"{key}.union"] = str(len(union))
        out[f"{key}.byall"] = str(sum(1 for point in union if len(point["found_by"]) == len(names)))
        out[f"{key}.lowest.foundby"] = str(len(union[0]["found_by"]))
        pair(f"{key}.lowest", union[0])
        for variant in case["variants"]:
            out[f"{key}.{variant['variant']}.count"] = str(len(variant["minima"]))
            out[f"{key}.{variant['variant']}.lowest.one"] = _cost(min(m["leader_cost"] for m in variant["minima"]))
        reached = [near_of(v["minima"]) for v in case["variants"]]
        assert all(abs(m["leader_cost"] - reached[0]["leader_cost"]) < 1e-6 * reached[0]["leader_cost"] for m in reached)
        out[f"{key}.near.foundby"] = str(sum(1 for point in union if abs(point["leader_cost"] - reached[0]["leader_cost"]) < 1e-6 * reached[0]["leader_cost"] for _ in point["found_by"]))

    # One bump of the state.
    for label, name in (("mid", "disturbance_n32_m4"), ("far", "disturbance_follower_n32_m4")):
        file = data[name]
        bump = file["cases"][0]["bump"]
        out[f"b.{label}.center"] = f"{bump['center']:g}"
        rises: list[float] = []
        for case in file["cases"]:
            key = f"b.{label}.{case['weights']}.{ENSEMBLE_NAME[case['ensemble_exponent']]}"
            entries = [("team", case["team"]), ("nash", case["feedback_nash"][0]), ("near", near_of(case["committed"]))]
            entries += [("best", min(case["committed"], key=lambda m: m["leader_cost"])), ("planfb", case["announced_plan_follower_in_feedback_form"])]
            if len(case["feedback_nash"]) > 1:
                entries.append(("nashb", case["feedback_nash"][1]))
            for concept, entry in entries:
                one = entry["leader_cost"] + entry["leader_cost_of_bump"]
                two = entry["follower_cost"] + entry["follower_cost_of_bump"]
                out[f"{key}.{concept}.one"] = _cost(one)
                out[f"{key}.{concept}.two"] = _cost(two)
                out[f"{key}.{concept}.before.one"] = _cost(entry["leader_cost"])
                out[f"{key}.{concept}.before.two"] = _cost(entry["follower_cost"])
                out[f"{key}.{concept}.extra.one"] = _fixed(entry["leader_cost_of_bump"], 2)
                out[f"{key}.{concept}.extra.two"] = _fixed(entry["follower_cost_of_bump"], 2)
                out[f"{key}.{concept}.rise.one"] = _percent(one, entry["leader_cost"], 0)
                out[f"{key}.{concept}.rise.two"] = _percent(two, entry["follower_cost"], 0)
                if concept in ("team", "nash", "near") and case["ensemble_exponent"] == 2.0:
                    rises += [100.0 * (one / entry["leader_cost"] - 1.0), 100.0 * (two / entry["follower_cost"] - 1.0)]
            for concept in ("open_loop_nash", "announced_plan"):
                assert not case[concept]["bounded_after_bump"]
            out[f"{key}.growing"] = f"{case['announced_plan']['bump_on_growing_modes']:.2f}"
        out[f"b.{label}.growing"] = f"{file['cases'][0]['announced_plan']['bump_on_growing_modes']:.2f}"
        out[f"b.{label}.feedback.rise.low"] = f"{np.floor(min(rises)):.0f}"
        out[f"b.{label}.feedback.rise.high"] = _ceiling(max(rises), 0)

    # In the table of eigenvalues the mean is positive for both players, the leader has more positive than negative
    # eigenvalues, and its largest eigenvalue is larger in size than its smallest.
    for case in data["kernels_n32"]["cases"]:
        if case.get("leader_modes") == 4 and "after_a_bump" in case:
            both = case["after_a_bump"]
            assert both["leader"]["mean"] > 0.0 and both["follower"]["mean"] > 0.0
            assert both["leader"]["positive"] > both["leader"]["negative"]
            assert both["leader"]["eigenvalues"][-1] > -both["leader"]["eigenvalues"][0]

    # With either bump the bump itself costs the leader more under the committed gain reached from the Nash gain than under the Nash gain.
    for name in ("disturbance_n32_m4", "disturbance_follower_n32_m4"):
        for case in data[name]["cases"]:
            if case["weights"] in ("S", "S1") and case["ensemble_exponent"] == 2.0:
                assert near_of(case["committed"])["leader_cost_of_bump"] > case["feedback_nash"][0]["leader_cost_of_bump"]

    # For the weights S the plan against a follower that reacts costs the leader less than every committed gain, with either bump.
    for label, name in (("mid", "disturbance_n32_m4"), ("far", "disturbance_follower_n32_m4")):
        case = next(c for c in data[name]["cases"] if c["weights"] == "S" and c["ensemble_exponent"] == 2.0)
        plan = case["announced_plan_follower_in_feedback_form"]
        with_bump = [m["leader_cost"] + m["leader_cost_of_bump"] for m in case["committed"]]
        assert plan["leader_cost"] + plan["leader_cost_of_bump"] < min(with_bump)
        out[f"b.{label}.S.smooth.committed.lowest.one"] = _cost(min(with_bump))

    # The committed gains as kernels, and each of them on the other ensembles.
    for case in data["kernels_n32"]["cases"]:
        size = CLASS_NAME[case["leader_modes"]]
        chosen = ENSEMBLE_NAME[case["ensemble_exponent"]]
        key = f"x.{case['weights']}.{size}.{chosen}"
        out[f"{key}.kernel"] = _cost(case["kernel_norm"])
        out[f"{key}.distance"] = _cost(case["distance_from_nash"][0])
        out[f"{key}.kernelmax"] = _cost(max(abs(value) for value in case["leader_kernel"]))
        out[f"{key}.nashkernelmax"] = _cost(max(abs(value) for value in case["nash_leader_kernel"]))
        for player in ("leader", "follower"):
            entry = case["after_a_bump"][player]
            out[f"{key}.bump.{player}.negative"] = str(entry["negative"])
            out[f"{key}.bump.{player}.positive"] = str(entry["positive"])
            out[f"{key}.bump.{player}.smallest"] = number(entry["eigenvalues"][0], 3).strip("$")
            out[f"{key}.bump.{player}.largest"] = number(entry["eigenvalues"][-1], 3).strip("$")
            out[f"{key}.bump.{player}.mean"] = number(entry["mean"], 3).strip("$")
        for exponent, name in ENSEMBLE_NAME.items():
            on = case["on_ensemble"][f"{exponent:g}"]
            # The text says that the follower pays more than its Nash cost in every cell of the table.
            assert case["leader_modes"] != 4 or on["follower_cost"] > on["nash_follower_cost"]
            out[f"{key}.on.{name}.one"] = _cost(on["leader_cost"])
            out[f"{key}.on.{name}.two"] = _cost(on["follower_cost"])
            out[f"{key}.on.{name}.change"] = _percent(on["leader_cost"], on["nash_leader_cost"], 0 if abs(on["leader_cost"] / on["nash_leader_cost"] - 1.0) >= 0.1 else 1)
            out[f"{key}.on.{name}.factor"] = _factor(on["leader_cost"] / on["nash_leader_cost"])
            out[f"x.{case['weights']}.nash.on.{name}.one"] = _cost(on["nash_leader_cost"])
            out[f"x.{case['weights']}.nash.on.{name}.two"] = _cost(on["nash_follower_cost"])
        for mode, (gain, nash, variance) in enumerate(zip(case["leader_gain_by_mode"][:4], case["nash_leader_gain_by_mode"][:4], case["variance_by_mode"][:4])):
            out[f"{key}.gain.{mode}"] = number(gain, 3).strip("$")
            out[f"{key}.nashgain.{mode}"] = number(nash, 2).strip("$")
            out[f"{key}.sd.{mode}"] = number(float(np.sqrt(variance)), 2).strip("$")
            out[f"{key}.gainsd.{mode}"] = number(abs(gain) * float(np.sqrt(variance)), 2).strip("$")

    # Cubic terms in the leader's law.
    cubic = data["cubic_law_S_n8_m4"]["cases"]
    linear = next(c for c in cubic if c["kappa"] == 0.0)
    out["q.near.gain"] = _percent(linear["linear_law"]["leader_cost"], linear["nash"]["leader_cost"])
    for case in cubic:
        for scale in case["scales"]:
            name = "lin" if case["kappa"] == 0.0 else {0.1: "cub.small", 0.2: "cub.mid", 0.4: "cub.large"}[scale["eps"]]
            out[f"q.{name}.model"] = _fixed(abs(scale["model_leader_change_percent"]), 2)
            out[f"q.{name}.follower"] = _fixed(abs(scale["model_follower_change_percent"]), 2 if abs(scale["model_follower_change_percent"]) < 0.1 else 1)
            out[f"q.{name}.size"] = _fixed(scale["size_of_cubic_over_linear"], 2)
            out[f"q.{name}.lost"] = str(scale["samples_from_which_the_cubic_law_does_not_stabilize"])
            out[f"q.{name}.samples"] = str(scale["samples"])
            for field, short in (("simulated_leader_change_percent", "sim"), ("standard_error_of_change_percent", "se"), ("polynomial_on_samples_change_percent", "paired")):
                if field in scale:
                    out[f"q.{name}.{short}"] = _fixed(abs(scale[field]), 2)
            assert scale["polynomial_on_samples_change_percent"] < scale["simulated_leader_change_percent"] < 0.0
            out[f"q.{name}.excess"] = f"{100.0 * (scale['polynomial_on_samples_change_percent'] / scale['simulated_leader_change_percent'] - 1.0):.0f}"
        out[f"q.{'lin' if case['kappa'] == 0.0 else 'cub'}.heig"] = number(min(case["model"]["eigenvalues_of_H"]), 2).strip("$")
        assert min(case["model"]["eigenvalues_of_H"]) > 0.0
    excess = [float(value) for name, value in out.items() if name.startswith("q.") and name.endswith(".excess")]
    out["q.excess.low"], out["q.excess.high"] = f"{min(excess):.0f}", f"{max(excess):.0f}"
    return out


def numbers_file(values: dict[str, str]) -> str:
    """The numbers as LaTeX definitions; the manuscript reads one with \\num{name}."""
    lines = ["% Written by the task runner from the result files. Do not edit."]
    lines += [f"\\expandafter\\def\\csname num/{name}\\endcsname{{{value}}}" for name, value in sorted(values.items())]
    return "\n".join(lines) + "\n"


def fragments(results: Path) -> dict[str, str | None]:
    """Every table and figure as text, by its path below the results folder; None when a result file is missing."""
    tables = {
        "commit_scalar": lambda: scalar_table(results),
        "commit_minima_S": lambda: minima_table(results, "S"),
        "commit_minima_L": lambda: minima_table(results, "L"),
        "commit_minima_F": lambda: minima_table(results, "F"),
        "commit_minima_S1": lambda: minima_table(results, "S1"),
        "commit_concepts": lambda: concepts_table(results),
        "commit_concepts_LF": lambda: concepts_table(results, ("L", "F")),
        "commit_refinement": lambda: refinement_table(results),
        "commit_refinement_S1": lambda: refinement_table(results, "S1"),
        "commit_disturbance": lambda: disturbance_table(results),
        "commit_disturbance_LF": lambda: disturbance_table(results, sets=("L", "F")),
        "commit_disturbance_follower": lambda: disturbance_table(results, "disturbance_follower"),
        "commit_disturbance_follower_LF": lambda: disturbance_table(results, "disturbance_follower", ("L", "F")),
        "commit_cubic": lambda: cubic_table(results),
        "commit_gain_modes": lambda: gain_modes_table(results),
        "commit_equilibria": lambda: equilibria_table(results),
        "commit_price": lambda: price_table(results),
        "commit_starts": lambda: starts_table(results),
        "commit_spectrum": lambda: spectrum_table(results),
        "commit_disturbance_follower_rough": lambda: disturbance_table(results, "disturbance_follower", ensemble=1.0),
        "commit_cross": lambda: cross_table(results),
        "nash_defect_n4": lambda: defect_table(results, 4),
        "nash_defect_n8": lambda: defect_table(results, 8),
        "nash_conditioning": lambda: conditioning_table(results),
        "nash_bound": lambda: bound_table(results),
        "nash_openloop": lambda: openloop_table(results),
        "nash_replies": lambda: replies_table(results),
        "nash_onestate": lambda: onestate_table(results),
        "nash_onestate_radius": lambda: onestate_radius_table(results),
        "nash_onestate_solutions": lambda: onestate_solutions_table(results),
        "nash_guaranteed": lambda: guaranteed_table(results),
        "nash_gain": lambda: gain_table(results),
        "nash_settling": lambda: settling_table(results),
        "nash_gain_F": lambda: gain_other_table(results),
        "nash_gain_comparison": lambda: gain_comparison_table(results),
        "nash_openfit": lambda: openfit_table(results),
        "nash_quartic_change": lambda: quartic_change_table(results),
        "nash_refinement": lambda: refinement_nash_table(results),
        "nash_numbers": lambda: (lambda values: None if values is None else numbers_file(values))(nash_numbers(results)),
        "commit_numbers": lambda: (lambda values: None if values is None else numbers_file(values))(commit_numbers(results)),
    }
    figures = {
        "commit_scalar": lambda: scalar_figure(results),
        "commit_kernels": lambda: kernels_figure(results),
        "commit_alignment_smooth": lambda: alignment_figure(results, "alignment_S_n16_m4_smooth"),
        "commit_alignment_rough": lambda: alignment_figure(results, "alignment_S_n16_m4_rough"),
        "commit_removal_follower": lambda: removal_figure(
            results,
            "removal_S_n16_m4_smooth",
            [("effort_weight", "s1", "weight $s_1$ on the follower's effort"), ("follower_position", "follower_center", "center of the follower's actuator")],
        ),
        "commit_removal_leader": lambda: removal_figure(
            results,
            "removal_S_n16_m4_smooth",
            [("leader_weight_mode0", "extra_weight", "leader's extra weight on mode 0"), ("leader_weight_mode1", "extra_weight", "leader's extra weight on mode 1")],
        ),
        "nash_defect_n4": lambda: defect_figure(results, 4),
        "nash_defect_n8": lambda: defect_figure(results, 8),
        "nash_growth": lambda: growth_figure(results),
    }
    out: dict[str, str | None] = {}
    for folder, builders in (("tables", tables), ("figures", figures)):
        for name, build in builders.items():
            out[f"{folder}/{name}"] = build()
    return out


def write_all(results: Path) -> dict[str, list[str]]:
    """Write every table and figure whose result file exists; return the names written and skipped."""
    written, skipped = [], []
    for name, text in fragments(results).items():
        if text is None:
            skipped.append(name)
            continue
        target = results / f"{name}.tex"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
        written.append(name)
    return {"written": written, "skipped": skipped}
