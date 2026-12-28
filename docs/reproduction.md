# Reproduction

Every table, every figure and every number in the two papers, in the README and on the live site is produced by a command of `tasks.py` from the code in `src/pdegames`. This page says how to run them on Windows and on Linux.

## What is needed

- Python 3.11 or later. The packages are NumPy, SciPy, pytest and pypdf, with the versions pinned in `requirements.txt`.
- Node.js in a current long-term-support version, for the live site only.
- A laptop is enough. The full rerun was sized for four cores and 16 GB of memory. No graphics card and no network access at run time are needed.

## Set up

Windows, in PowerShell, from the folder of the repository.

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

Linux.

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt

In what follows `python` stands for `.venv\Scripts\python` on Windows and `.venv/bin/python` on Linux.

## Run the tests

    python tasks.py test

The tests cover the discretization, the linear-quadratic layer, the value-function layer, the anchors, and each identity and inequality used in a proof. They also check that the tables and text blocks on disk agree with the result files.

## Recompute everything

    python tasks.py reproduce

This runs every step in order and stops at the first failure. `python tasks.py reproduce --list` prints the steps without running them, and `--only` followed by names runs a selection. The largest steps are the two equilibrium tests, each with about two thousand boundary value problems, and the search over cubic terms in the leader's law.

Two steps need much memory. In the largest cases of the equilibrium test with eight modes one worker process was seen to use about 5 GB for the sparse factorization of one boundary value problem. The list therefore runs this step with two workers. A case that runs out of memory in a worker is repeated alone after the workers have ended. With more memory the step can be run by hand with more workers, for example `python tasks.py nash-defect --modes 8 --radii 0.05 0.1 0.2 0.4 0.6 0.8 1.0 --workers 4`. It writes the same file. The step `site-data` was seen to use about 8 GB in one process for a short moment.

| Step | Writes | Used by |
|---|---|---|
| `commit-scalar` | `results/commit/scalar_example.json` | second paper, the game with one state |
| `commit-minima` | `results/commit/minima_*_n32.json` | second paper, all local minimizers found |
| `commit-concepts` | `results/commit/concepts_n32_m4.json` | second paper and README, both costs under every solution concept |
| `commit-disturbance` (twice) | `results/commit/disturbance_n32_m4.json`, `disturbance_follower_n32_m4.json` | second paper and README, the bump at time 1 in the middle of the rod and at the follower's end |
| `commit-alignment`, `commit-removal` | `results/commit/alignment_*.json`, `removal_*.json` | second paper, how the minimizers move with the game |
| `commit-refinement` (twice) | `results/commit/refinement_S.json`, `refinement_S1.json` | second paper, more modes, without and with the price on the follower's effort |
| `commit-kernels` | `results/commit/kernels_n32.json` | second paper, the leader's law as a kernel, each law on the other ensembles, and the comparison under a bump of any shape |
| `commit-price` | `results/commit/price_n32_m4.json` | second paper, the minimizers for several prices on the follower's effort |
| `commit-starts` | `results/commit/starts_n32_m4.json` | second paper, the search repeated with other random starts |
| `commit-cubic` | `results/commit/cubic_law_S_n8_m4.json` | second paper, cubic terms in the leader's law |
| `nash-expansion` | `results/nash/expansion_*.json` | first paper, conditioning of the block systems |
| `nash-bound` | `results/nash/inverse_bound.json` | first paper, measured inverse against the bound |
| `nash-onestate` | `results/nash/onestate.json` | first paper, the game with one state |
| `nash-refinement` | `results/nash/refinement.json` | first paper, the condition as modes are added |
| `nash-growth` | `results/nash/growth.json` | first paper, growth of the forms |
| `nash-replies` | `results/nash/replies.json` | first paper, alternating replies on polynomial laws |
| `nash-openloop`, `nash-openfit` | `results/nash/openloop_linear.json`, `openfit_cubic_S.json` | first paper, open-loop against feedback equilibria |
| `nash-defect` (twice) | `results/nash/defect_S_n4.json`, `defect_S_n8.json` | first paper, the equilibrium test |
| `nash-gain` | `results/nash/gain.json` | first paper, the equilibrium test by the cost identity, which needs the two files of `nash-defect` for its comparison |
| `nash-settling` | `results/nash/settling.json` | first paper, whether the closed loops of the polynomial laws return to rest |
| `paper-files` | `results/tables/*.tex`, `results/figures/*.tex` | the tables, figures and quoted numbers of both papers |
| `text-blocks` | the findings in `README.md`, the example in `docs/solution-concepts.md` | README and docs |
| `site-data`, `site-export` | `results/site/*.json`, `site/public/data/*.json` | the live site and its tests |

The computations use fixed seeds, so a rerun gives the same result files up to rounding in the last digits, which can differ between processors and library builds. The tables are written with fewer digits than that.

## How the numbers reach the papers

The manuscripts contain no result typed by hand. `paper-files` writes each table and figure as a LaTeX fragment, and one fragment that defines every number quoted in the text under a name. The text reads the numbers by name. `tests/test_paper_numbers.py` checks that the fragments on disk are the ones the result files give. It also checks that the text of each paper contains no typed decimal number other than model parameters and settings, and that the built PDFs show the same numbers.

The repository holds the two PDFs in `paper/` and the generated fragments in `results/`. The LaTeX sources of the manuscripts are not part of it.

## The live site

    cd site
    npm ci
    npm test
    npm run build
    npm run preview

`npm test` compares the time integrator and every rule of the site with reference runs computed in Python. The relative tolerance is 10⁻⁹. `npm run build` writes the static site to `site/dist`, and `npm run preview` serves it locally. The site makes no request to another host.

## The check of the tree

    python tasks.py check

This scans every tracked file for typographic rules, dates, local paths, addresses, secrets and metadata in images and PDFs, and reports failures and warnings.

One part of the check compares the text with a list of terms. The list is stored as keyed hashes. The secret for them and a short list of exceptions are kept outside the repository. Without them the command says that this part was skipped and ends with a failure.
