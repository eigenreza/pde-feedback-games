"""Command-line entry point for tests, computations and checks.

Run `python tasks.py <command>`. Every table and figure of the project is
produced by a command in this file from the code under `src/`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

LOCAL = ROOT / "_admin"


def command_check(args: argparse.Namespace) -> int:
    """Check the tree before it is shared: typography, dates, listed terms, paths, metadata, prose length."""
    from tools.hygiene import run_checks

    secret = None
    if not os.environ.get("TEXT_CHECK_KEY") and not os.environ.get("TEXT_CHECK_KEY_FILE"):
        secret_file = LOCAL / "scan-key.txt"
        if secret_file.is_file():
            secret = secret_file.read_text(encoding="ascii").strip()
    exceptions = []
    exceptions_file = LOCAL / "scan-allow.json"
    if exceptions_file.is_file():
        exceptions = json.loads(exceptions_file.read_text(encoding="utf-8")).get("allowed", [])

    findings = run_checks(ROOT, secret=secret, exceptions=exceptions)
    failures = [f for f in findings if f.level == "fail"]
    warnings = [f for f in findings if f.level == "warn"]
    for finding in failures + ([] if args.quiet else warnings):
        print(finding.format())
    print(f"check: {len(failures)} failure(s), {len(warnings)} warning(s)")
    return 1 if failures else 0


def command_test(args: argparse.Namespace) -> int:
    """Run the tests."""
    return subprocess.call([sys.executable, "-m", "pytest", *args.pytest_args], cwd=ROOT)


RESULTS = ROOT / "results"
SITE_DATA = ROOT / "site" / "public" / "data"


def _write_json(path: Path, content: dict, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, separators=(",", ":")) if compact else json.dumps(content, indent=1)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def command_site_data(args: argparse.Namespace) -> int:
    """Compute the rules of the interactive page for both models, the reference runs for its tests, and the numbers of the pages Compare and How it is computed."""
    from pdegames import sitedata, sitepages

    data = sitedata.build_play_linear()
    _write_json(RESULTS / "site" / "play_linear.json", data)
    _write_json(RESULTS / "site" / "play_parity.json", sitedata.build_parity(data))
    print(f"default profile: {data['default_profile']}")
    for minimum in data["committed_search"]["minima"]:
        print(
            "local minimum: leader {leader_cost:.6f}, follower {follower_cost:.6f}, reached from {hits} starts".format(**minimum)
            + (", reached from the Nash gain" if minimum["from_nash"] else "")
        )

    # The cubic model uses the leader's committed gain of the linear model.
    cubic = sitedata.build_play_cubic(linear=data)
    for name, content in (("play_cubic.json", cubic), ("play_cubic_parity.json", sitedata.build_parity_cubic(cubic))):
        target = RESULTS / "site" / name
        _write_json(target, content)
        print(f"{target.relative_to(ROOT).as_posix()}: {target.stat().st_size} bytes")
    trusted = cubic["trusted"]
    planned = "stored for every preset profile" if cubic["rules"]["plan"]["available"] else "not available"
    print(f"cubic model: trusted radius {trusted['radius']}, pause radius {trusted['pause_radius']}, announced plan {planned}")

    # Compare: both bills under every set of rules, without and with a bump, and the rule for smooth starts.
    # How it is computed: the recorded descent, the laws as modes are added, a value function of the cubic
    # model next to measured bills, and the checks against known answers.
    for name, content in (("compare.json", sitepages.build_compare(data)), ("method.json", sitepages.build_method(data, cubic))):
        target = RESULTS / "site" / name
        _write_json(target, content)
        print(f"{target.relative_to(ROOT).as_posix()}: {target.stat().st_size} bytes")
    return 0


def command_site_export(args: argparse.Namespace) -> int:
    """Copy what the pages need from the result files into the site's data folder, in compact form."""
    source = RESULTS / "site" / "play_linear.json"
    if not source.is_file():
        print("run `python tasks.py site-data` first")
        return 1
    data = json.loads(source.read_text(encoding="utf-8"))
    keep = ("model", "ensemble_exponent", "leader_modes", "step", "stepper", "cost_stepper", "rules", "profiles", "default_profile")
    target = SITE_DATA / "play-linear.json"
    _write_json(target, {key: data[key] for key in keep}, compact=True)
    print(f"{target.relative_to(ROOT).as_posix()}: {target.stat().st_size} bytes")

    # Numbers for the text of the About page: bills averaged over random starts under three sets of rules,
    # and the locally best rules that the search found for the leader, each with the follower's bill.
    minima = data["committed_search"]["minima"]
    about = {
        "modes": data["model"]["modes"],
        "weights": data["model"]["weights"],
        "ensemble_exponent": data["ensemble_exponent"],
        "leader_modes": data["leader_modes"],
        "average_bills": data["average_costs"],
        "rules_found": [
            {"blue": m["leader_cost"], "orange": m["follower_cost"], "used_on_the_page": bool(m["from_nash"]), "starts": m["hits"]}
            for m in sorted(minima, key=lambda m: m["leader_cost"])
        ],
        "starts": data["committed_search"]["starts"],
        "preset_bills": data["bills"],
    }
    target = SITE_DATA / "about.json"
    _write_json(target, about, compact=True)
    print(f"{target.relative_to(ROOT).as_posix()}: {target.stat().st_size} bytes")

    # The cubic model: laws, stored plans, the trusted range and the bills of the preset profiles.
    source = RESULTS / "site" / "play_cubic.json"
    if not source.is_file():
        print("run `python tasks.py site-data` first")
        return 1
    cubic = json.loads(source.read_text(encoding="utf-8"))
    keep = ("model", "step", "stepper", "cost_stepper", "rules", "profiles", "default_profile", "trusted", "bills", "bill_time")
    target = SITE_DATA / "play-cubic.json"
    _write_json(target, {key: cubic[key] for key in keep}, compact=True)
    print(f"{target.relative_to(ROOT).as_posix()}: {target.stat().st_size} bytes")

    # The pages Compare and How it is computed read their result files as they are.
    for name in ("compare", "method"):
        source = RESULTS / "site" / f"{name}.json"
        if not source.is_file():
            print("run `python tasks.py site-data` first")
            return 1
        target = SITE_DATA / f"{name}.json"
        _write_json(target, json.loads(source.read_text(encoding="utf-8")), compact=True)
        print(f"{target.relative_to(ROOT).as_posix()}: {target.stat().st_size} bytes")

    # The Results page: the findings of both manuscripts, each with the numbers of its chart from the result files.
    from pdegames import sitepages

    findings = sitepages.build_results(RESULTS)
    if findings is None:
        print("a result file behind the findings is missing")
        return 1
    target = SITE_DATA / "results.json"
    _write_json(target, findings, compact=True)
    print(f"{target.relative_to(ROOT).as_posix()}: {target.stat().st_size} bytes")
    return 0


def command_nash_expansion(args: argparse.Namespace) -> int:
    """Block systems of the coupled Taylor expansion and residuals of the coupled equations, per weight set and mode count."""
    import time

    from pdegames import nashstudy

    from pdegames import games

    for weights in args.weights:
        reports = []
        others = []
        equilibria = None
        for n in sorted(args.modes):
            started = time.time()
            report = nashstudy.expansion_report(n, weights, degree=6 if n <= 4 else 4)
            reports.append(report)
            quartic = next(o for o in report["orders"] if o["degree"] == 4)
            print(f"{weights} n={n}: unknowns {quartic['unknowns']}, smallest singular value {quartic['smallest_singular_value']}, {time.time() - started:.0f} s", flush=True)
            if n <= args.search_up_to:
                # Every other stabilizing solution of the coupled Riccati equations that the search finds.
                # The solutions found with fewer modes are extra starts, so a solution is followed as n grows.
                equilibria = nashstudy.stabilizing_equilibria(games.model_game(n, weights=weights), smaller=equilibria)
                for label, pair in equilibria[1:]:
                    other = nashstudy.expansion_report(n, weights, degree=4, pair=pair, label=label)
                    others.append(other)
                    quartic = next(o for o in other["orders"] if o["degree"] == 4)
                    print(f"{weights} n={n}, {label}: costs ({other['cost_1']:.4f}, {other['cost_2']:.4f}), smallest singular value {quartic['smallest_singular_value']}, ratio {other['weak_coupling']['ratio']:.3g}", flush=True)
        content = {"weights": weights, "reports": reports, "refinement": nashstudy.refinement_of_forms(reports), "other_equilibria": others}
        _write_json(RESULTS / "nash" / f"expansion_{weights}.json", content)
    return 0


def command_paper_files(args: argparse.Namespace) -> int:
    """Write the tables and figures of the papers as LaTeX fragments from the result files."""
    from pdegames import paperfiles

    report = paperfiles.write_all(RESULTS)
    print(f"written: {len(report['written'])}; skipped for lack of a result file: {report['skipped']}")
    return 0


# The manuscripts: folder of the sources under paper/, and the title written into the PDF.
PAPERS = {
    "feedback-nash": "Taylor expansions of feedback Nash equilibria near a linear-quadratic equilibrium",
    "committed-feedback": "A leader that commits to a feedback law: what the leader gains and what the follower pays",
}


def command_paper_pdf(args: argparse.Namespace) -> int:
    """Build the manuscripts whose sources are present and copy the PDFs to paper/, without dates in the metadata."""
    import shutil

    import tomllib

    from pypdf import PdfReader

    # The author as the project file names it.
    author = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["authors"][0]["name"]
    status = 0
    for name in args.papers:
        source = ROOT / "paper" / name
        if not (source / "main.tex").exists():
            print(f"{name}: no sources in paper/{name}, nothing built")
            continue
        build = subprocess.run(
            ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=source, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if build.returncode != 0:
            print(f"{name}: the build failed, see paper/{name}/main.log")
            status = 1
            continue
        log = (source / "main.log").read_text(encoding="utf-8", errors="replace")
        problems = [line for line in log.splitlines() if "Warning" in line or "Overfull" in line or "undefined" in line]
        target = ROOT / "paper" / f"{name}.pdf"
        shutil.copyfile(source / "main.pdf", target)
        reader = PdfReader(str(target))
        info = dict(reader.metadata or {})
        dated = sorted(key for key in info if "Date" in key)
        if dated or info.get("/Author") != author or info.get("/Title") != PAPERS[name] or reader.xmp_metadata is not None:
            print(f"{name}: metadata not as required: dates {dated}, author {info.get('/Author')!r}")
            status = 1
        print(f"paper/{name}.pdf: {len(reader.pages)} pages, {target.stat().st_size} bytes, {len(problems)} warnings in the log")
        if problems:
            status = 1
    return status


def command_text_blocks(args: argparse.Namespace) -> int:
    """Refresh the generated blocks of the README and the docs: the findings and the worked example."""
    from pdegames import textblocks

    report = textblocks.write_blocks(ROOT, RESULTS)
    print(f"written: {report['written']}; skipped: {report['skipped']}")
    return 0


# Every step that produces a result file, a table, a figure or a data file of the site, in the order of a
# full rerun, with the options that differ from the defaults. The two equilibrium tests and the search over
# cubic terms are the largest steps. The equilibrium test with eight modes runs with two workers, because one
# worker can need about 5 GB in its largest cases; the result file does not depend on the number of workers.
REPRODUCTION = [
    ["commit-scalar"],
    ["commit-minima"],
    ["commit-concepts"],
    ["commit-disturbance"],
    ["commit-disturbance", "--center", "0.795", "--tag", "follower"],
    ["commit-alignment"],
    ["commit-removal"],
    ["commit-refinement"],
    ["commit-refinement", "--weights", "S1"],
    ["commit-kernels"],
    ["commit-price"],
    ["commit-starts"],
    ["commit-cubic"],
    ["nash-expansion"],
    ["nash-bound"],
    ["nash-onestate"],
    ["nash-refinement"],
    ["nash-growth"],
    ["nash-replies"],
    ["nash-openloop"],
    ["nash-openfit"],
    ["nash-defect", "--modes", "4", "--radii", "0.05", "0.1", "0.2", "0.4", "0.6", "0.8", "1.0", "1.6"],
    ["nash-defect", "--modes", "8", "--radii", "0.05", "0.1", "0.2", "0.4", "0.6", "0.8", "1.0", "--workers", "2"],
    ["nash-gain"],
    ["nash-settling"],
    ["paper-files"],
    ["text-blocks"],
    ["site-data"],
    ["site-export"],
]


def command_reproduce(args: argparse.Namespace) -> int:
    """Run every step that produces a result file, a table, a figure or a data file of the site, in order."""
    import time

    steps = [step for step in REPRODUCTION if not args.only or step[0] in args.only]
    for step in steps:
        if args.list:
            print("python tasks.py " + " ".join(step))
            continue
        started = time.time()
        print(f"== {' '.join(step)}", flush=True)
        code = subprocess.call([sys.executable, str(ROOT / "tasks.py"), *step], cwd=ROOT)
        print(f"== {step[0]} finished after {time.time() - started:.0f} s with exit code {code}", flush=True)
        if code != 0:
            return code
    return 0


def command_nash_bound(args: argparse.Namespace) -> int:
    """Measured norm of the inverse block systems against the bound of the weak-coupling condition."""
    from pdegames import games, nashtaylor

    cases = []
    for weights in args.weights:
        for n in args.modes:
            game = games.model_game(n, weights=weights)
            pair = games.nash_by_replies(game)[0]
            check = nashtaylor.coupling_check(game, pair.P1, pair.P2)
            if not check.holds:
                print(f"{weights} n={n}: the condition does not hold, ratio {check.ratio:.3f}")
                continue
            h = nashtaylor.weight_matrix(game, pair.P1, pair.P2, check)
            for degree in (2, 3, 4, 6):
                if degree > 4 and n > 4:
                    continue
                measured = nashtaylor.inverse_norm(game, pair.P1, pair.P2, degree, h)
                cases.append({"weights": weights, "n": n, "ratio": check.ratio, "rate": check.rate, "degree": degree, "measured": measured, "bound": check.inverse_bound(degree)})
                print(f"{weights} n={n} degree {degree}: measured {measured:.4f}, bound {check.inverse_bound(degree):.4f}", flush=True)
    _write_json(RESULTS / "nash" / "inverse_bound.json", {"cases": cases})
    return 0


def command_nash_onestate(args: argparse.Namespace) -> int:
    """The game with one state: exact gains from deviating and the exact radius of convergence."""
    from pdegames import onestate

    cases = []
    for weights in args.weights:
        report = onestate.report(weights)
        cases.append(report)
        orders = [round(row["gain_order"], 2) for row in report["gains"] if row["player"] == 1 and "gain_order" in row]
        print(f"{weights}: gain orders of player 1 {orders}, exact radius {report['exact_radius']['radius']:.4f}, guaranteed {report['majorant']['radius']:.4f}", flush=True)
    _write_json(RESULTS / "nash" / "onestate.json", {"cases": cases})
    return 0


def command_nash_refinement(args: argparse.Namespace) -> int:
    """The weak-coupling ratio, the decay rate and the constant of the inverse bound as the number of modes grows."""
    from pdegames import nashstudy

    cases = []
    for weights in args.weights:
        for n in args.modes:
            row = nashstudy.coupling_under_refinement(n, weights)
            cases.append(row)
            print(f"{weights} n={n}: ratio {row['ratio']:.4f}, rate {row['rate']:.4f}, Lambda {row['Lambda']:.4f}, spectral abscissa {row['spectral_abscissa']:.4f}", flush=True)
    _write_json(RESULTS / "nash" / "refinement.json", {"cases": cases})
    return 0


def command_nash_growth(args: argparse.Namespace) -> int:
    """Norms of the forms of the coupled expansion up to a high degree, as evidence on the radius of convergence."""
    from pdegames import nashstudy

    cases = []
    for weights in args.weights:
        for n, degree in zip(args.modes, args.degrees):
            report = nashstudy.growth_of_forms(n, weights, degree=degree)
            cases.append(report)
            tail = report["forms"][-3:]
            print(f"{weights} n={n} to degree {degree}: last ratios {[round(r['ratio_V1'], 4) for r in tail]}, radius estimates {report['radius_estimate_V1']:.3f}, {report['radius_estimate_V2']:.3f}", flush=True)
    _write_json(RESULTS / "nash" / "growth.json", {"cases": cases})
    return 0


def command_nash_defect(args: argparse.Namespace) -> int:
    """Equilibrium test of the polynomial pair: each player re-optimizes against the other's fixed law."""
    import time

    from pdegames import nashstudy

    name = f"defect_{args.weights}_n{args.modes}" + (f"_{args.tag}" if args.tag else "")
    if args.resummarize:
        # Rebuild the summary of an existing result file from its rows, without new computations.
        path = RESULTS / "nash" / f"{name}.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result["summary"] = nashstudy.summarize_defects(result["rows"], result["setting"]["collocation_tolerance"])
        _write_json(path, result)
        return 0
    started = time.time()

    def progress(done: int, total: int) -> None:
        if done % 32 == 0 or done == total:
            print(f"{done}/{total} after {time.time() - started:.0f} s", flush=True)

    result = nashstudy.equilibrium_test(
        args.modes, weights=args.weights, degrees=tuple(args.degrees), radii=tuple(args.radii), count=args.states, s=args.ensemble, tol=args.tol, workers=args.workers, progress=progress
    )
    _write_json(RESULTS / "nash" / f"{name}.json", result)
    for entry in result["summary"]:
        print(f"degree {entry['degree']} player {entry['player']}: order of gain {entry['order_of_gain']}, of value error {entry['order_of_value_error']}")
        for radius in entry["radii"]:
            print("   ", {k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in radius.items()})
    return 0


def command_nash_gain(args: argparse.Namespace) -> int:
    """The gain from deviating by the cost identity and an expansion of the best reply, without a difference of costs."""
    from pdegames import games, nashstudy

    radii = tuple(args.radii)
    cases = []

    def run(name: str, n: int, weights: str, **options) -> dict:
        reply = (8, 10) if n <= 4 else (6, 8)
        result = nashstudy.gain_by_reply_expansion(n, weights, reply_degrees=reply, count=args.states, workers=args.workers, **options)
        result["name"] = name
        cases.append(result)
        top = max(reply)
        for entry in result["summary"]:
            orders = [round(line[f"order_{top}"], 3) for line in entry["radii"][1:]]
            print(f"{name}: degree {entry['degree']} player {entry['player']}: orders {orders}, largest gain at the last radius {entry['radii'][-1][f'largest_gain_{top}']:.3e}", flush=True)
        return result

    for n in args.modes:
        result = run(f"S_n{n}", n, "S", radii=radii)
        path = RESULTS / "nash" / f"defect_S_n{n}.json"
        if path.exists():
            result["comparison"] = nashstudy.compare_gains(result, json.loads(path.read_text(encoding="utf-8")))
            for line in result["comparison"]:
                print("   ", line, flush=True)
    low, high = min(args.modes), max(args.modes)
    if low < high:
        # The model with fewer modes, started from the profiles of the larger one.
        run(f"S_n{low}_profiles_n{high}", low, "S", radii=radii, profile_modes=high)
    equilibria = None
    for n in sorted({low, high}):
        equilibria = nashstudy.stabilizing_equilibria(games.model_game(n, weights="F"), smaller=equilibria)
    for label, pair in equilibria:
        letter = {"alternating replies": "a", "alternating replies, other start": "b"}.get(label, "c")
        run(f"F_{letter}_n{high}", high, "F", radii=tuple(args.radii_other), pair=pair, label=label)
    _write_json(RESULTS / "nash" / "gain.json", {"cases": cases})
    return 0


def command_nash_settling(args: argparse.Namespace) -> int:
    """Whether the closed loops of the polynomial pairs return to the origin, at every equilibrium found for the given weights."""
    from pdegames import games, nashstudy

    cases = []
    for weights in args.weights:
        equilibria = None
        for n in sorted({min(4, args.modes), args.modes}):
            equilibria = nashstudy.stabilizing_equilibria(games.model_game(n, weights=weights), smaller=equilibria)
        for label, pair in equilibria:
            letter = {"alternating replies": "a", "alternating replies, other start": "b"}.get(label, "c")
            result = nashstudy.closed_loop_settling(args.modes, weights, pair, label, radii=tuple(args.radii), count=args.states)
            result["name"] = f"{weights}_{letter}_n{args.modes}"
            cases.append(result)
            for row in result["rows"]:
                print(f"{result['name']}: degree {row['degree']} radius {row['radius']}: returned {row['returned']} of {row['states']}, amplification {row['largest_amplification']:.3g}", flush=True)
    _write_json(RESULTS / "nash" / "settling.json", {"cases": cases})
    return 0


def command_nash_openloop(args: argparse.Namespace) -> int:
    """Linear model: open-loop Nash against feedback Nash, and feedback laws built from fits to open-loop data."""
    import numpy as np

    from pdegames import galerkin, games, nashstudy, openfit, openloop

    content = {"ensemble_exponent": args.ensemble, "cases": []}
    for weights in args.weights:
        equilibria = None
        for n in sorted(args.modes):
            game = games.model_game(n, weights=weights)
            # Every stabilizing solution found: by alternating replies, by the Newton search with random
            # starts, and by Newton's method started at the solutions of the model with fewer modes.
            equilibria = nashstudy.stabilizing_equilibria(game, smaller=equilibria)
            report = openfit.linear_comparison(game, galerkin.ensemble_covariance(n, args.ensemble), equilibria)
            if n == min(args.modes):
                # The definition: equilibria with zero terminal cost on growing horizons. Compared with the eigenvalue rule.
                finite = openloop.finite_horizon_open_loop_nash(game)
                selected = openloop.plan_cost_matrices(game, openloop.open_loop_nash(game).plan)
                longest = max(finite)
                report["horizon_check"] = {
                    "horizons": sorted(finite),
                    "changes": openloop.horizon_convergence(finite),
                    "difference_to_selected": float(max(np.abs(finite[longest][key] - matrix).max() / np.abs(matrix).max() for key, matrix in (("L1", selected[0]), ("L2", selected[1])))),
                }
            content["cases"].append({"weights": weights, "n": n, "r1": game.r1, "r2": game.r2, **report})
            costs = [(round(f["cost_1"], 4), round(f["cost_2"], 4)) for f in report["feedback_nash"]]
            print(f"{weights} n={n}: feedback Nash {costs}, open-loop ({report['open_loop_nash']['cost_1']:.4f}, {report['open_loop_nash']['cost_2']:.4f})", flush=True)
    _write_json(RESULTS / "nash" / "openloop_linear.json", content)
    return 0


def command_nash_replies(args: argparse.Namespace) -> int:
    """Alternating best replies on polynomial laws, compared sweep by sweep with the coupled expansion."""
    from pdegames import nashstudy

    cases = []
    for weights in args.weights:
        for n in args.modes:
            case = nashstudy.reply_iteration(n, weights, degree=args.degree, sweeps=args.sweeps)
            cases.append(case)
            print(f"{weights} n={n}: {case['factors']}, final {case['history'][-1]}", flush=True)
    _write_json(RESULTS / "nash" / "replies.json", {"cases": cases})
    return 0


def command_nash_openfit(args: argparse.Namespace) -> int:
    """Cubic model: quartic value functions fitted to open-loop Nash data, against the feedback Nash expansion."""
    import time

    from pdegames import openfit

    cases = []
    for n in args.modes:
        for radius in args.radii:
            started = time.time()
            case = openfit.cubic_open_loop_fits(n, weights=args.weights, radius=radius, count=args.trajectories)
            cases.append(case)
            print(f"n={n} radius={radius}: {case['fits']}", flush=True)
    _write_json(RESULTS / "nash" / f"openfit_cubic_{args.weights}.json", {"cases": cases})
    return 0


def _ensemble_name(s: float) -> str:
    return {2.0: "smooth", 1.0: "rough", 0.0: "white"}.get(float(s), f"s{s}")


def command_commit_minima(args: argparse.Namespace) -> int:
    """Committed feedback, linear model: every local minimizer found by the multistart protocol, per weight set, ensemble and class."""
    import time

    from pdegames import commitstudy, games

    for weights in args.weights:
        cases = []
        for s in args.ensembles:
            started = time.time()
            game = games.model_game(args.modes, weights=weights)
            classes = [modes if modes > 0 else None for modes in sorted(args.leader_modes, key=lambda m: m if m > 0 else 10**9)]
            for record, _ in commitstudy.nested_minima(game, s, classes, args.random_starts):
                record["weights"] = weights
                cases.append(record)
                costs = [(round(m["leader_cost"], 4), round(m["follower_cost"], 4), m["hits"]) for m in record["minima"]]
                print(f"{weights} s={s} m={record['leader_modes']}: {len(costs)} minimizers {costs}; not converged {len(record['not_converged'])}; {time.time() - started:.0f} s", flush=True)
        _write_json(RESULTS / "commit" / f"minima_{weights}_n{args.modes}.json", {"weights": weights, "n": args.modes, "cases": cases})
    return 0


def command_commit_concepts(args: argparse.Namespace) -> int:
    """Both players' costs under every solution concept, per weight set and ensemble."""
    from pdegames import commitstudy, games

    cases = []
    for weights in args.weights:
        for s in args.ensembles:
            game = games.model_game(args.modes, weights=weights)
            record = commitstudy.concepts(game, s, args.leader_modes, args.random_starts)
            record["weights"] = weights
            cases.append(record)
            print(f"{weights} s={s}: team {record['team']}, plan {record['announced_plan']}", flush=True)
    _write_json(RESULTS / "commit" / f"concepts_n{args.modes}_m{args.leader_modes}.json", {"n": args.modes, "leader_modes": args.leader_modes, "cases": cases})
    return 0


def command_commit_disturbance(args: argparse.Namespace) -> int:
    """Both players' costs under every solution concept when the state is bumped once at t = 1."""
    from pdegames import commitstudy, games

    cases = []
    for weights in args.weights:
        for s in args.ensembles:
            record = commitstudy.disturbance_test(games.model_game(args.modes, weights=weights), s, args.leader_modes, center=args.center, random_starts=args.random_starts)
            record["weights"] = weights
            cases.append(record)
            nash = record["feedback_nash"][0]
            print(f"{weights} s={s}: Nash bump ({nash['leader_cost_of_bump']:.3f}, {nash['follower_cost_of_bump']:.3f}), committed {[(round(m['leader_cost_of_bump'], 3), round(m['follower_cost_of_bump'], 3)) for m in record['committed']]}", flush=True)
    name = "disturbance" + (f"_{args.tag}" if args.tag else "")
    _write_json(RESULTS / "commit" / f"{name}_n{args.modes}_m{args.leader_modes}.json", {"n": args.modes, "leader_modes": args.leader_modes, "cases": cases})
    return 0


def command_commit_alignment(args: argparse.Namespace) -> int:
    """Minimizers of the leader's problem along a path from the team to the base game and on to opposed interests."""
    import numpy as np

    from pdegames import commitstudy

    thetas = [round(float(t), 4) for t in np.linspace(0.0, 1.0, args.theta_points)]
    phis = [round(float(p), 4) for p in np.linspace(0.0, args.phi_max, args.phi_points)]
    for s in args.ensembles:
        path = commitstudy.alignment_path(args.modes, args.weights, s, args.leader_modes, thetas, phis, args.random_starts)
        for point in path:
            costs = [(round(m["leader_cost"], 3), round(m["follower_cost"], 3), m["unstable_without_follower"]) for m in point.get("minima", [])]
            print(f"s={s} theta={point['theta']} phi={point['phi']}: {costs if costs else point.get('failed')}", flush=True)
        name = f"alignment_{args.weights}_n{args.modes}_m{args.leader_modes}_{_ensemble_name(s)}"
        _write_json(RESULTS / "commit" / f"{name}.json", {"weights": args.weights, "n": args.modes, "leader_modes": args.leader_modes, "ensemble_exponent": s, "path": path})
    return 0


def command_commit_removal(args: argparse.Namespace) -> int:
    """Minimizers of the leader's problem as one feature of the base game is changed step by step."""
    from pdegames import commitstudy

    sweeps = {
        "effort_weight": [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0],
        "follower_position": [0.795, 0.75, 0.7, 0.65, 0.6, 0.575, 0.55, 0.525, 0.51, 0.5],
        "leader_weight": [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
    }
    out = {}
    for kind in args.kinds:
        cases = [(kind, 0)] if kind != "leader_weight" else [(kind, 0), (kind, 1)]
        for name, mode in cases:
            path = commitstudy.removal_path(name, sweeps[name], args.modes, args.weights, args.ensemble, args.leader_modes, args.random_starts, mode=mode)
            key = name if name != "leader_weight" else f"leader_weight_mode{mode}"
            out[key] = path
            for point in path:
                label = {k: v for k, v in point.items() if k in ("s1", "follower_center", "extra_weight")}
                costs = [(round(m["leader_cost"], 3), round(m["follower_cost"], 3), m["unstable_without_follower"]) for m in point.get("minima", [])]
                print(f"{key} {label}: {costs if costs else point.get('failed')}", flush=True)
    name = f"removal_{args.weights}_n{args.modes}_m{args.leader_modes}_{_ensemble_name(args.ensemble)}"
    _write_json(RESULTS / "commit" / f"{name}.json", {"weights": args.weights, "n": args.modes, "leader_modes": args.leader_modes, "ensemble_exponent": args.ensemble, "sweeps": out})
    return 0


def command_commit_cubic(args: argparse.Namespace) -> int:
    """Cubic terms in the leader's committed law: sixth-order model of the leader's cost and a check by simulation."""
    import time

    from pdegames import cubiclaw

    cases = []
    for kappa, scales in ((0.0, args.scales[:1]), (1.0, args.scales)):
        started = time.time()
        report = cubiclaw.enrichment_report(args.modes, args.weights, args.ensemble, args.leader_modes, kappa, scales=tuple(scales), cubic_modes=args.cubic_modes, cut=args.cut, samples=args.samples)
        cases.append(report)
        for row in report["scales"]:
            print(
                f"kappa={kappa} eps={row['eps']}: model {row['model_leader_change_percent']:.3f} percent, simulated {row.get('simulated_leader_change_percent', float('nan')):.3f} "
                f"+- {row.get('standard_error_of_change_percent', float('nan')):.3f}, follower {row['model_follower_change_percent']:.3f} percent, "
                f"cubic over linear {row['size_of_cubic_over_linear']:.3f}, not stabilized {row['samples_from_which_the_cubic_law_does_not_stabilize']}",
                flush=True,
            )
    name = f"cubic_law_{args.weights}_n{args.modes}_m{args.leader_modes}"
    _write_json(RESULTS / "commit" / f"{name}.json", {"cases": cases})
    return 0


def command_commit_refinement(args: argparse.Namespace) -> int:
    """The committed gain reached from the Nash gain as modes are added, for restricted and unrestricted classes."""
    from pdegames import commitstudy

    cases = []
    for s in args.ensembles:
        for modes in args.leader_modes:
            sizes = [n for n in args.sizes if modes <= 0 or n >= modes]
            rows = commitstudy.refinement(args.weights, s, modes if modes > 0 else None, sizes)
            cases.append({"ensemble_exponent": s, "leader_modes": modes if modes > 0 else "all", "rows": rows})
            for row in rows:
                print(f"s={s} m={modes} n={row['n']}: J1 {row.get('leader_cost')}, J2 {row.get('follower_cost')}, kernel norm {row.get('kernel_norm')}, change {row.get('kernel_change')}", flush=True)
    _write_json(RESULTS / "commit" / f"refinement_{args.weights}.json", {"weights": args.weights, "cases": cases})
    return 0


def command_commit_kernels(args: argparse.Namespace) -> int:
    """The committed gain reached from the Nash gain as a kernel on the interval, for two ensembles and two classes."""
    from pdegames import commitstudy

    cases = []
    for weights in args.weights:
        for s in args.ensembles:
            for modes in args.leader_modes:
                case = commitstudy.kernels(weights, s, modes if modes > 0 else None, args.n, samples=args.samples)
                cases.append(case)
                print(f"{weights} s={s} m={modes}: J1 {case.get('leader_cost')}, J2 {case.get('follower_cost')}, kernel norm {case.get('kernel_norm')}")
    grid = [index / (args.samples - 1) for index in range(args.samples)]
    _write_json(RESULTS / "commit" / f"kernels_n{args.n}.json", {"n": args.n, "x": grid, "cases": cases})
    return 0


def command_commit_price(args: argparse.Namespace) -> int:
    """Committed feedback, linear model: the minimizers found for a range of prices on the follower's effort in the leader's cost."""
    from pdegames import commitstudy

    rows = commitstudy.price_sweep(args.modes, args.prices, args.ensemble, args.leader_modes, args.random_starts)
    for row in rows:
        print(f"s1={row['s1']}: {[(round(m['leader_cost'], 3), round(m['follower_cost'], 3), m['from_nash']) for m in row['minima']]}", flush=True)
    _write_json(RESULTS / "commit" / f"price_n{args.modes}_m{args.leader_modes}.json", {"n": args.modes, "leader_modes": args.leader_modes, "ensemble_exponent": args.ensemble, "rows": rows})
    return 0


def command_commit_starts(args: argparse.Namespace) -> int:
    """Committed feedback, linear model: the search repeated with other seeds and with random gains around the zero gain."""
    from pdegames import commitstudy

    cases = []
    for weights in args.weights:
        case = commitstudy.start_variants(weights, args.modes, args.ensemble, args.leader_modes, args.seeds, args.random_starts)
        cases.append(case)
        print(f"{weights}: {[(round(u['leader_cost'], 3), round(u['follower_cost'], 3), len(u['found_by'])) for u in case['union']]}", flush=True)
    _write_json(RESULTS / "commit" / f"starts_n{args.modes}_m{args.leader_modes}.json", {"n": args.modes, "leader_modes": args.leader_modes, "cases": cases})
    return 0


def command_commit_scalar(args: argparse.Namespace) -> int:
    """The game with one state: stationary points of the leader's cost and the effect of a weight on the follower's effort."""
    from pdegames import commitstudy

    cases = {
        "weak_follower": (1.0, 1.0, 1.0, 1.0, 0.1, 1.0, 1.0),
        "equal_players": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        "stable_plant": (-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    }
    out = {}
    for name, data in cases.items():
        out[name] = commitstudy.scalar_example(*data, weights=args.effort_weights)
        points = [(round(p["z"], 4), round(p["leader_cost"], 4), round(p["follower_cost"], 4), p["minimum"]) for p in out[name]["stationary_points"]]
        print(f"{name}: beta {out[name]['beta']:.4f}, threshold {out[name]['threshold_for_two_minima']:.4f}, stationary points (z, J1, J2, minimum) {points}")
        print(f"   sufficient s1 {out[name]['sufficient_s1']}; minima by s1: " + "; ".join(f"{row['s1']}: {[round(m['z'], 3) for m in row['minima']]}" for row in out[name]["effort_weight_sweep"]))
    _write_json(RESULTS / "commit" / "scalar_example.json", out)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help=command_check.__doc__)
    check.add_argument("--quiet", action="store_true", help="list failures only")
    check.set_defaults(run=command_check)

    nash_expansion = commands.add_parser("nash-expansion", help=command_nash_expansion.__doc__)
    nash_expansion.add_argument("--weights", nargs="+", default=["S", "L", "F"])
    nash_expansion.add_argument("--modes", nargs="+", type=int, default=[4, 8, 12, 16])
    nash_expansion.add_argument("--search-up-to", type=int, default=16, help="largest mode count at which all stabilizing solutions are searched")
    nash_expansion.set_defaults(run=command_nash_expansion)

    nash_defect = commands.add_parser("nash-defect", help=command_nash_defect.__doc__)
    nash_defect.add_argument("--modes", type=int, default=4)
    nash_defect.add_argument("--weights", default="S")
    nash_defect.add_argument("--degrees", nargs="+", type=int, default=[2, 4])
    nash_defect.add_argument("--radii", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4])
    nash_defect.add_argument("--states", type=int, default=64)
    nash_defect.add_argument("--ensemble", type=float, default=2.0)
    nash_defect.add_argument("--tol", type=float, default=1e-10)
    nash_defect.add_argument("--workers", type=int, default=4)
    nash_defect.add_argument("--tag", default="")
    nash_defect.add_argument("--resummarize", action="store_true", help="rebuild the summary of an existing result file from its rows")
    nash_defect.set_defaults(run=command_nash_defect)

    nash_settling = commands.add_parser("nash-settling", help=command_nash_settling.__doc__)
    nash_settling.add_argument("--weights", nargs="+", default=["S", "F"])
    nash_settling.add_argument("--modes", type=int, default=8)
    nash_settling.add_argument("--radii", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4])
    nash_settling.add_argument("--states", type=int, default=64)
    nash_settling.set_defaults(run=command_nash_settling)
    nash_gain = commands.add_parser("nash-gain", help=command_nash_gain.__doc__)
    nash_gain.add_argument("--modes", nargs="+", type=int, default=[4, 8])
    nash_gain.add_argument("--radii", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4, 0.6, 0.8])
    nash_gain.add_argument("--radii-other", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4])
    nash_gain.add_argument("--states", type=int, default=64)
    nash_gain.add_argument("--workers", type=int, default=4)
    nash_gain.set_defaults(run=command_nash_gain)

    nash_openloop = commands.add_parser("nash-openloop", help=command_nash_openloop.__doc__)
    nash_openloop.add_argument("--weights", nargs="+", default=["S", "L", "F"])
    nash_openloop.add_argument("--modes", nargs="+", type=int, default=[8, 16, 32])
    nash_openloop.add_argument("--ensemble", type=float, default=2.0)
    nash_openloop.set_defaults(run=command_nash_openloop)

    minima_parser = commands.add_parser("commit-minima", help=command_commit_minima.__doc__)
    minima_parser.add_argument("--weights", nargs="+", default=["S", "L", "F", "S1"])
    minima_parser.add_argument("--modes", type=int, default=32)
    minima_parser.add_argument("--ensembles", nargs="+", type=float, default=[2.0, 1.0, 0.0])
    minima_parser.add_argument("--leader-modes", nargs="+", type=int, default=[2, 4, 8, 16])
    minima_parser.add_argument("--random-starts", type=int, default=24)
    minima_parser.set_defaults(run=command_commit_minima)

    concepts = commands.add_parser("commit-concepts", help=command_commit_concepts.__doc__)
    concepts.add_argument("--weights", nargs="+", default=["S", "L", "F", "S1"])
    concepts.add_argument("--modes", type=int, default=32)
    concepts.add_argument("--ensembles", nargs="+", type=float, default=[2.0, 1.0, 0.0])
    concepts.add_argument("--leader-modes", type=int, default=4)
    concepts.add_argument("--random-starts", type=int, default=24)
    concepts.set_defaults(run=command_commit_concepts)

    disturbance = commands.add_parser("commit-disturbance", help=command_commit_disturbance.__doc__)
    disturbance.add_argument("--weights", nargs="+", default=["S", "L", "F", "S1"])
    disturbance.add_argument("--center", type=float, default=0.5, help="center of the bump on the rod")
    disturbance.add_argument("--tag", default="", help="suffix of the result file for a bump that is not the default one")
    disturbance.add_argument("--modes", type=int, default=32)
    disturbance.add_argument("--ensembles", nargs="+", type=float, default=[2.0, 1.0])
    disturbance.add_argument("--leader-modes", type=int, default=4)
    disturbance.add_argument("--random-starts", type=int, default=24)
    disturbance.set_defaults(run=command_commit_disturbance)

    alignment = commands.add_parser("commit-alignment", help=command_commit_alignment.__doc__)
    alignment.add_argument("--weights", default="S")
    alignment.add_argument("--modes", type=int, default=16)
    alignment.add_argument("--leader-modes", type=int, default=4)
    alignment.add_argument("--ensembles", nargs="+", type=float, default=[2.0, 1.0])
    alignment.add_argument("--theta-points", type=int, default=21)
    alignment.add_argument("--phi-points", type=int, default=19)
    alignment.add_argument("--phi-max", type=float, default=0.9)
    alignment.add_argument("--random-starts", type=int, default=12)
    alignment.set_defaults(run=command_commit_alignment)

    removal = commands.add_parser("commit-removal", help=command_commit_removal.__doc__)
    removal.add_argument("--weights", default="S")
    removal.add_argument("--modes", type=int, default=16)
    removal.add_argument("--leader-modes", type=int, default=4)
    removal.add_argument("--ensemble", type=float, default=2.0)
    removal.add_argument("--kinds", nargs="+", default=["effort_weight", "follower_position", "leader_weight"])
    removal.add_argument("--random-starts", type=int, default=12)
    removal.set_defaults(run=command_commit_removal)

    cubic = commands.add_parser("commit-cubic", help=command_commit_cubic.__doc__)
    cubic.add_argument("--weights", default="S")
    cubic.add_argument("--modes", type=int, default=8)
    cubic.add_argument("--leader-modes", type=int, default=4)
    cubic.add_argument("--cubic-modes", type=int, default=2)
    cubic.add_argument("--ensemble", type=float, default=2.0)
    cubic.add_argument("--scales", nargs="+", type=float, default=[0.2, 0.1, 0.4])
    cubic.add_argument("--cut", type=float, default=2.0)
    cubic.add_argument("--samples", type=int, default=256)
    cubic.set_defaults(run=command_commit_cubic)

    refinement = commands.add_parser("commit-refinement", help=command_commit_refinement.__doc__)
    refinement.add_argument("--weights", default="S")
    refinement.add_argument("--ensembles", nargs="+", type=float, default=[2.0, 1.0, 0.0])
    refinement.add_argument("--leader-modes", nargs="+", type=int, default=[4, 8, 0])
    refinement.add_argument("--sizes", nargs="+", type=int, default=[4, 8, 16, 32, 64])
    refinement.set_defaults(run=command_commit_refinement)

    kernels = commands.add_parser("commit-kernels", help=command_commit_kernels.__doc__)
    kernels.add_argument("--weights", nargs="+", default=["S", "S1"])
    kernels.add_argument("--ensembles", nargs="+", type=float, default=[2.0, 1.0])
    kernels.add_argument("--leader-modes", nargs="+", type=int, default=[4, 0])
    kernels.add_argument("--n", type=int, default=32)
    kernels.add_argument("--samples", type=int, default=201)
    kernels.set_defaults(run=command_commit_kernels)

    price = commands.add_parser("commit-price", help=command_commit_price.__doc__)
    price.add_argument("--modes", type=int, default=32)
    price.add_argument("--leader-modes", type=int, default=4)
    price.add_argument("--ensemble", type=float, default=2.0)
    price.add_argument("--prices", nargs="+", type=float, default=[0.1, 0.25, 0.5, 2.0])
    price.add_argument("--random-starts", type=int, default=24)
    price.set_defaults(run=command_commit_price)

    variants = commands.add_parser("commit-starts", help=command_commit_starts.__doc__)
    variants.add_argument("--weights", nargs="+", default=["S", "S1"])
    variants.add_argument("--modes", type=int, default=32)
    variants.add_argument("--leader-modes", type=int, default=4)
    variants.add_argument("--ensemble", type=float, default=2.0)
    variants.add_argument("--seeds", nargs="+", type=int, default=[3003, 3004, 3005])
    variants.add_argument("--random-starts", type=int, default=24)
    variants.set_defaults(run=command_commit_starts)

    scalar = commands.add_parser("commit-scalar", help=command_commit_scalar.__doc__)
    scalar.add_argument("--effort-weights", nargs="+", type=float, default=[0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    scalar.set_defaults(run=command_commit_scalar)

    paper_files = commands.add_parser("paper-files", help=command_paper_files.__doc__)
    paper_files.set_defaults(run=command_paper_files)

    paper_pdf = commands.add_parser("paper-pdf", help=command_paper_pdf.__doc__)
    paper_pdf.add_argument("--papers", nargs="+", default=list(PAPERS), choices=list(PAPERS))
    paper_pdf.set_defaults(run=command_paper_pdf)

    text_blocks = commands.add_parser("text-blocks", help=command_text_blocks.__doc__)
    text_blocks.set_defaults(run=command_text_blocks)

    reproduce = commands.add_parser("reproduce", help=command_reproduce.__doc__)
    reproduce.add_argument("--list", action="store_true", help="print the steps without running them")
    reproduce.add_argument("--only", nargs="+", default=[], help="run only the named steps")
    reproduce.set_defaults(run=command_reproduce)

    nash_bound = commands.add_parser("nash-bound", help=command_nash_bound.__doc__)
    nash_bound.add_argument("--weights", nargs="+", default=["S", "L", "F"])
    nash_bound.add_argument("--modes", nargs="+", type=int, default=[4, 8])
    nash_bound.set_defaults(run=command_nash_bound)

    nash_onestate = commands.add_parser("nash-onestate", help=command_nash_onestate.__doc__)
    nash_onestate.add_argument("--weights", nargs="+", default=["S", "L", "F"])
    nash_onestate.set_defaults(run=command_nash_onestate)

    nash_refinement = commands.add_parser("nash-refinement", help=command_nash_refinement.__doc__)
    nash_refinement.add_argument("--weights", nargs="+", default=["S", "L"])
    nash_refinement.add_argument("--modes", nargs="+", type=int, default=[2, 4, 8, 16, 32, 64])
    nash_refinement.set_defaults(run=command_nash_refinement)

    nash_growth = commands.add_parser("nash-growth", help=command_nash_growth.__doc__)
    nash_growth.add_argument("--weights", nargs="+", default=["S", "L"])
    nash_growth.add_argument("--modes", nargs="+", type=int, default=[2, 3, 4])
    nash_growth.add_argument("--degrees", nargs="+", type=int, default=[30, 18, 12])
    nash_growth.set_defaults(run=command_nash_growth)

    nash_replies = commands.add_parser("nash-replies", help=command_nash_replies.__doc__)
    nash_replies.add_argument("--weights", nargs="+", default=["S", "L", "F"])
    nash_replies.add_argument("--modes", nargs="+", type=int, default=[4, 8])
    nash_replies.add_argument("--degree", type=int, default=4)
    nash_replies.add_argument("--sweeps", type=int, default=12)
    nash_replies.set_defaults(run=command_nash_replies)

    nash_openfit = commands.add_parser("nash-openfit", help=command_nash_openfit.__doc__)
    nash_openfit.add_argument("--weights", default="S")
    nash_openfit.add_argument("--modes", nargs="+", type=int, default=[4])
    nash_openfit.add_argument("--radii", nargs="+", type=float, default=[0.2, 0.4])
    nash_openfit.add_argument("--trajectories", type=int, default=60)
    nash_openfit.set_defaults(run=command_nash_openfit)

    site_data = commands.add_parser("site-data", help=command_site_data.__doc__)
    site_data.set_defaults(run=command_site_data)

    site_export = commands.add_parser("site-export", help=command_site_export.__doc__)
    site_export.set_defaults(run=command_site_export)

    test = commands.add_parser("test", help=command_test.__doc__)
    test.add_argument("pytest_args", nargs="*", default=[])
    test.set_defaults(run=command_test)

    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
