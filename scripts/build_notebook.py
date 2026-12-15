#!/usr/bin/env python3
"""Deterministically build ``Algorithm_Selection_MAXSAT_Colab.ipynb`` from ``solvermatch.py``.

The notebook is standalone: a short series of section cells (``%%writefile`` then ``%%writefile -a``) writes the
project module (byte-for-byte the repository's ``solvermatch.py``) into ``solvermatch_work/src``, a hash check
confirms it, and the remaining cells import it, so notebook and CLI share one implementation. Markdown cells explain each step but contain no measured numbers; every result is printed
by a code cell from the run's own artifacts.

    python scripts/build_notebook.py              # writes the un-executed notebook
    python scripts/execute_notebook.py            # executes it in an empty temp dir and stores the outputs
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Algorithm_Selection_MAXSAT_Colab.ipynb"
MODULE = ROOT / "solvermatch.py"
REPO = "https://github.com/yamanmohanned/solvermatch-maxsat"


def module_source() -> str:
    return MODULE.read_text(encoding="utf-8").rstrip("\n") + "\n"


WRITE_FIRST = "%%writefile solvermatch_work/src/solvermatch.py"
WRITE_APPEND = "%%writefile -a solvermatch_work/src/solvermatch.py"

# (title of the first banner of the group or None for the file head, short heading, one-paragraph note)
SECTIONS = [
    (None, "Module header and protocol constants",
     "Pinned data revision and expected snapshot counts, the split and budget settings, the CPU cap and the seed. "
     "Nothing is computed here; every other section reads these constants."),
    ("Small utilities", "Utilities and a strict ARFF parser",
     "Hashing, JSON writing, timers and a small dependency-free ARFF reader that takes column names from the file headers "
     "and turns `?` into a missing value."),
    ("Fetch: pinned", "Download, cache and hash-check the six files",
     "Fetches only the six scenario files from the pinned commit, reuses the local cache and verifies every file's SHA-256 "
     "(or accepts your own copy of the files if the hashes match)."),
    ("Scenario object", "Scenario object and the audit",
     "Joins features, runs, feature status, feature costs and folds on the instance id, converts every run to a penalised cost, "
     "and runs the hard checks (unique keys, complete coverage, finite values, documented snapshot counts)."),
    ("Split: fold 10", "Locked split and replay scoring",
     "Fold 10 becomes the holdout and folds 1-9 three development partitions; the manifest is hashed. The scoring function replays "
     "a recorded run under the 2,100 s budget, charges the learned policy its feature cost and keeps all-failure instances."),
    ("Candidate configurations", "Candidates, input validation and model families",
     "The four protocol candidates (two Random Forests, two histogram gradient boosting settings), the opt-in extended candidates, "
     "inference-time feature validation, and the model families themselves (fit on imputed features, predict a penalised cost per solver)."),
    ("The selector", "The selector: imputer, regressors, decision rule, SBS fallback",
     "Trains and applies a pipeline on one training partition only (the imputer, the single best solver and the regressors all see just "
     "those rows), recommends the lowest predicted cost, and falls back to the SBS when the features are unusable."),
    ("Development: three", "Development: out-of-fold search on folds 1-9",
     "Fits each candidate on two partitions and replays the third, then ranks by pooled out-of-fold, feature-cost-aware PAR10; "
     "writes the frozen-selection file."),
    ("Final holdout", "Final holdout: refit once, replay once",
     "Refuses to run without the frozen-selection file, refits the frozen candidate on folds 1-9, replays fold 10 once and "
     "computes the paired comparison, bootstrap interval and failure analysis."),
    ("Extended search (OPT-IN)", "Extended search (opt-in): functions",
     "More candidates, ranked on folds 1-9 only and averaged over several seeds, with its own frozen file and a clearly labelled "
     "post-hoc second look at fold 10. The primary protocol never calls these functions."),
    ("Demo: recommendation", "Demo, exploration and the inference check",
     "A recommendation that reads only the feature file, a separate reveal of the recorded outcome, development-only exploration, "
     "and the reload-reproduce-time check of the saved bundle."),
    ("Figures", "Figures",
     "Matplotlib Figure API (no global state) writing the report's PNG charts from the run's own results."),
    ("Pipeline stages", "Pipeline stages shared by the notebook and the command line",
     "One function per step; the command line and this notebook call exactly these, so there is one implementation of the protocol."),
    ("Extended search stages", "Extended-search stages and the command line",
     "The opt-in extended-search stages and the `argparse` command line (`run`, `audit`, `extend`, `recommend`, `reveal`)."),
]


assert len(SECTIONS) == 14, "the notebook text says 'fourteen cells'; update it together with SECTIONS"


def split_module(src: str) -> list[tuple[str, str, str, str]]:
    """Cut ``src`` at its banner comments into the notebook sections.

    Returns ``(heading, note, prefix, body)``; the cell source is ``prefix + body`` and ``%%writefile`` adds one
    trailing newline, so the concatenation of all cells equals ``src`` exactly. Blank lines between sections travel
    in ``prefix`` (the head of the next cell) so every body ends on a code line.
    """
    lines = src.split("\n")
    banner = {}
    for i in range(1, len(lines) - 1):
        if lines[i - 1].startswith("# ----") and lines[i].startswith("# ") and not lines[i].startswith("# ----") \
                and lines[i + 1].startswith("# ----"):
            banner[lines[i][2:]] = i - 1
    starts = [0]
    for key, _, _ in SECTIONS[1:]:
        hits = [v for t, v in banner.items() if t.startswith(key)]
        if len(hits) != 1:
            raise ValueError(f"section banner {key!r} matched {len(hits)} times in solvermatch.py")
        starts.append(hits[0])
    if starts != sorted(set(starts)):
        raise ValueError("section banners are out of order")
    ends = starts[1:] + [len(lines) - 1]
    pieces, prefix = [], ""
    for (key, heading, note), a, b in zip(SECTIONS, starts, ends):
        text = "\n".join(lines[a:b])
        body = text.rstrip("\n")
        pieces.append((heading, note, prefix, body))
        prefix = text[len(body):]
    assert "".join(pre + body + "\n" for _, _, pre, body in pieces) == src, "section cells do not rebuild the module"
    return pieces


def cells() -> list:
    src = module_source()
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    md, code = new_markdown_cell, new_code_cell
    c = []

    c.append(md(f"""# Learning to Choose the Best Algorithm: CPU solver selection on ASlib MAXSAT12-PMS

**Research question.** Can a lightweight model use the structure of an unseen Partial MaxSAT instance to pick a
solver that lowers timeout-penalised runtime (PAR10) compared with always running the best fixed solver?

**What this notebook does.** It trains regressors that predict a *penalised cost per solver* from 37 precomputed structural
features, recommends the solver with the lowest predicted cost, and **replays the benchmark's recorded runs** to see whether
that choice would have saved time on instances the model never saw. No MaxSAT solver is executed.

**How to run.** *Runtime → Run all.* Use the standard CPU runtime (**Runtime → Change runtime type → Hardware accelerator: None**);
the main workflow needs no GPU/TPU, login, Drive mount or path editing (step 10 has an *optional* XGBoost experiment that can use a GPU runtime). Everything is written under `solvermatch_work/` in the runtime's
working directory. Expect roughly one to two minutes including the small download (about 0.9 MB).

**Sources.** Dataset: [ASlib MAXSAT12-PMS at a pinned commit](https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS) ·
Paper: [Bischl et al., *ASlib: A Benchmark Library for Algorithm Selection*](https://arxiv.org/abs/1506.02465) ·
Code: [{REPO}]({REPO}).

**Protocol in one line.** Official fold 10 is locked as the final holdout *before* anything else. Folds 1-9 are the development set,
split into three out-of-fold partitions. Settings are chosen by out-of-fold, feature-cost-aware PAR10, **frozen**, then refit
on folds 1-9 and evaluated once on fold 10. Results are labelled *development*, *final holdout* or *illustrative* throughout."""))

    # 1 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 1. Setup: dependencies, seed, output paths, execution mode

*Purpose:* make the run self-contained and reproducible. The notebook needs only packages that ship with Colab
(numpy, pandas, scikit-learn, matplotlib, PyYAML). `SMOKE = False` runs the intended full protocol; set it to `True` only for a
quick plumbing check with a tiny model budget (its numbers must not be reported).

*How to read the output:* the fourteen cells after this one write the project module in sections (explained next) and the cell
after them checks its SHA-256 and prints the library versions, the seed (42), the CPU cap (at most two workers/threads) and the output folders.

**Library versions matter a little.** Colab's preinstalled scikit-learn/pandas may be older or newer than the versions used for the
numbers recorded in the repository's README (`requirements-lock.txt`). The code runs on both lines, but histogram gradient boosting
changed between scikit-learn releases, so with different versions the four candidates' validation scores shift slightly, the frozen
choice can differ, and your final-holdout numbers can differ from the README's. The notebook always reports what *it* measured; the
README documents one measured example of this sensitivity. To reproduce the recorded numbers exactly, start a fresh runtime, run
`!pip install -q numpy==2.5.5 pandas==3.1.2 scikit-learn==1.10.0 matplotlib==3.11.2 pyyaml==6.0.5` once in a cell of its own (these are the
versions in the repository's `requirements-lock.txt`, provided pip can resolve them for the runtime's Python), restart the session,
then Run all."""))
    c.append(code("""import hashlib, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

SMOKE = False            # False = intended full protocol (all reported numbers); True = tiny-budget plumbing check
DOWNLOAD_ZIP = True      # at the end, offer outputs as a zip download when running inside Colab
WORK_DIR = Path("solvermatch_work")      # everything the notebook writes lives here (relative to the working dir)
SRC_DIR = WORK_DIR / "src"
SRC_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 100)
pd.set_option("display.float_format", "{:,.2f}".format)"""))
    c.append(md("""### 1b. Write the project module, section by section

The project is one Python module, `solvermatch.py`, shared by this notebook, the command line and the tests. The fourteen code cells
below write it into `solvermatch_work/src/` **in order** (the first cell creates the file, each later one appends its section), each
introduced by a short note. You do not need to read them to run the notebook; they are here so you can inspect any part of the
implementation. Use *Run all*. If you ever re-run a single middle cell, re-run from the first module cell afterwards (a repeated
append would duplicate a section); the hash check after the last section stops the notebook if the file is not exactly the intended source."""))
    for k, (heading, note, prefix, body) in enumerate(split_module(src)):
        c.append(md(f"**Module part {k + 1} of {len(SECTIONS)}: {heading}.** {note}"))
        c.append(code((WRITE_FIRST if k == 0 else WRITE_APPEND) + "\n" + prefix + body))
    c.append(md("""**Check the written module and import it.** The cell below recomputes the SHA-256 of the file assembled from the sections and
compares it with the digest recorded when this notebook was built; it then imports the module and creates the run context."""))
    c.append(code("""sys.path.insert(0, str(SRC_DIR.resolve()))
import solvermatch as sm

# The cells above wrote the project's single canonical module. Confirm it is exactly the intended source.
written = (SRC_DIR / "solvermatch.py").read_text(encoding="utf-8").rstrip("\\n") + "\\n"
EXPECTED_SOURCE_SHA256 = "__DIGEST__"
assert hashlib.sha256(written.encode("utf-8")).hexdigest() == EXPECTED_SOURCE_SHA256, "module source differs from the build"

ctx = sm.RunContext(out_dir=WORK_DIR / "outputs", cache_dir=WORK_DIR / "data_cache", smoke=SMOKE,
                    command="notebook: Algorithm_Selection_MAXSAT_Colab.ipynb")
print("module sha256 :", EXPECTED_SOURCE_SHA256[:16], "...  (solvermatch", sm.__version__ + ")")
print("mode          :", ctx.mode)
print("seed          :", ctx.seed, "| CPU workers/threads cap:", sm.MAX_WORKERS, "| accelerator: none (CPU only)")
print("data revision :", sm.DATA_REVISION)
print("outputs       :", ctx.out_dir, "| download cache:", ctx.cache_dir)
print("python", platform.python_version(), "|", {k: v for k, v in sm.library_versions().items() if k != "python"})""".replace("__DIGEST__", digest)))

    # 2 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 2. Download, cache, parse and audit the six pinned files

*Purpose:* fetch only `description.txt`, `feature_values.arff`, `algorithm_runs.arff`, `feature_runstatus.arff`,
`feature_costs.arff` and `cv.arff` from the pinned commit, reuse the local cache on re-runs, and check every file against its
recorded SHA-256. The ARFF files are parsed strictly (headers give the column names; `?` becomes a missing value). The audit then
verifies unique keys, complete joins, one fold per instance, complete instance x solver coverage, finite runtimes and costs,
and compares the counts with the documented snapshot. **A missing run is never silently turned into a timeout** - it would
stop the audit.

*How to read the output:* all hard checks should pass; the snapshot table should show identical *expected* and *observed*
counts. Any genuine difference would be listed and would stop training until explained."""))
    c.append(code("""scn, audit = sm.stage_load(ctx)
display(pd.DataFrame(audit["checks"])[["name", "passed", "severity", "detail"]])
display(pd.DataFrame({"expected": audit["snapshot_expected"], "observed": audit["snapshot_observed"]}))
display(pd.DataFrame(audit["files"]).T[["bytes", "sha256", "origin", "matches_pinned_revision"]])
print("run statuses:", audit["status_counts"], "| all hard checks passed:", audit["all_hard_checks_passed"])
print("feature extraction cost (s):", {k: round(v, 3) for k, v in audit["feature_cost_summary_seconds"].items() if k in ("mean", "50%", "max")})
print("ok runs whose runtime + feature cost would exceed the cutoff:", audit["ok_runs_where_runtime_plus_feature_cost_exceeds_cutoff"])"""))

    # 3 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 3. Lock the holdout, then explore the development folds

*Purpose:* **fold 10 is locked first** (written to a hashed split manifest), so every look at the data below can only
involve folds 1-9. We then inspect the 37 structural features, each solver's success and failure rate, and winner diversity -
the key question for algorithm selection is whether *different* solvers win on *different* instances.

*How to read the output:* "unique best" counts instances where one solver is strictly fastest; solvers that tie (many
instances finish in 0.00-0.05 s) share the "tied" count. Instances solved by no solver are kept and later cost every policy the
full penalty. Note any features that never vary: tree models ignore them."""))
    c.append(code("""split = sm.stage_split(ctx, scn)
eda, dev_scn = sm.stage_explore(ctx, scn, split)

display(pd.DataFrame(eda["solvers"]).set_index("solver")[
    ["solved", "solved_rate", "failure_rate", "mean_par10", "median_runtime_when_solved", "unique_best_instances", "tied_best_instances"]])
print({k: v for k, v in eda.items() if k not in ("solvers", "contrast_pair", "label", "constant_feature_note")})
print(eda["constant_feature_note"])
display(Image(str(ctx.out_dir / "figures" / sm.figure_solver_outcomes(ctx.out_dir, eda))))
display(Image(str(ctx.out_dir / "figures" / sm.figure_feature_examples(ctx.out_dir, dev_scn))))"""))

    # 4 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 4. Build and verify the feature and cost matrices, and the frozen split

*Purpose:* confirm what the model is allowed to see and how decisions are scored.

* **Inputs** are exactly the 37 numeric structural features named in `description.txt`, in that order. Instance ids, repetitions,
  families, folds, statuses, solver runtimes and feature costs are used only for joining, splitting, reporting and scoring.
* **Target** = raw PAR10 *penalised cost* in seconds: a successful run costs its recorded runtime; an unsuccessful run costs
  `10 x cutoff = 21,000`. Timeout runtimes are censored, so the penalty is an evaluation convention, not a measured time.
* **Scoring a choice** replays the recorded run. The learned policy also pays the recorded feature-extraction cost; a selection
  counts as solved only if the run succeeded **and** runtime + feature cost fits the 2,100 s budget. A failure costs 21,000 with no
  feature cost stacked on top. Fixed solvers (SBS) and the oracle (VBS) pay no feature cost.

The hand-check cell below recomputes three real cases and one clearly labelled *what-if* (the real data contains no success that the
feature overhead pushes past the cutoff, so that rule is demonstrated with a hypothetical 10 s overhead)."""))
    c.append(code("""sm.verify_split(split, scn.folds)                       # raises if the split is not exactly the locked one
print("split manifest sha256:", split.manifest_sha256[:16], "...", split.summary()["partition_sizes"], "development partitions")
display(split.manifest.groupby(["role", "dev_partition"], dropna=False).size().rename("instances").to_frame())

X_dev, Y_dev = dev_scn.features, dev_scn.cost
print("development inputs:", X_dev.shape, "| targets (penalised cost, seconds):", Y_dev.shape, "| solver order:", list(Y_dev.columns))
assert list(X_dev.columns) == scn.feature_names and len(scn.feature_names) == 37
assert not ({"instance_id", "repetition", "fold", "group_basics"} | set(scn.solvers)) & set(X_dev.columns)
print("the 37 inputs, in schema order:", ", ".join(scn.feature_names))
display(Y_dev.head(3))

# --- hand check (development instances only) -----------------------------------------------------------------
def one(instance, solver, overhead):
    sub = dev_scn.subset([instance])
    return sm.replay(sub, pd.Series(solver, index=sub.instance_ids), overhead).iloc[0]

i_ok = dev_scn.instance_ids[0]
s_ok = dev_scn.success.loc[i_ok].idxmax()
fc = float(dev_scn.overhead[i_ok])
r = one(i_ok, s_ok, fc)
expected = dev_scn.runtime.loc[i_ok, s_ok] + fc
print(f"(a) success : {i_ok.split('/')[-1]} / {s_ok}: runtime {dev_scn.runtime.loc[i_ok, s_ok]} + feature cost {fc} = {expected:.2f} -> replay {r['cost']:.2f}, solved={r['solved']}")
assert abs(r["cost"] - expected) < 1e-9 and r["solved"]

fail = (~dev_scn.success).stack()
i_to, s_to = fail[fail].index[0]
r = one(i_to, s_to, float(dev_scn.overhead[i_to]))
print(f"(b) timeout : {i_to.split('/')[-1]} / {s_to}: status {dev_scn.status.loc[i_to, s_to]} -> penalty {dev_scn.penalty:,.0f}, replay {r['cost']:,.0f}, solved={r['solved']} (feature cost not stacked)")
assert r["cost"] == dev_scn.penalty and not r["solved"]

slow = dev_scn.runtime.where(dev_scn.success).stack().idxmax()
i_sl, s_sl = slow
t = dev_scn.runtime.loc[i_sl, s_sl]
fixed, learned = one(i_sl, s_sl, 0.0), one(i_sl, s_sl, 10.0)
print(f"(c) WHAT-IF (hypothetical 10 s overhead): slowest real success {t} s: fixed solver (no overhead) cost {fixed['cost']:.2f}; "
      f"learned policy {t} + 10 = {t + 10:.2f} > {dev_scn.cutoff:g} -> cost {learned['cost']:,.0f}, solved={learned['solved']}")
assert fixed["solved"] and not learned["solved"] and learned["cost"] == dev_scn.penalty"""))

    # 5 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 5. Score the baselines inside development and fit the candidate models

*Purpose:* establish the references and fit the (deliberately small) search: two Random Forest and two histogram gradient
boosting settings, evaluated on the same three out-of-fold partitions of folds 1-9.

* **SBS (Single Best Solver)** is chosen *inside each training split* by lowest mean PAR10 and scored on that split's validation
  instances with zero feature overhead.
* **VBS (Virtual Best Solver)** takes the best observed solver per instance - a retrospective oracle, not a deployable policy.
* **Random Forest**: one multioutput forest (96 trees) predicts all six costs; **boosting**: one regressor per solver (65 iterations,
  learning rate 0.10). Median imputation (with missingness indicators) is fitted inside each training partition. Predictions are
  clipped to [0, 21,000]; the selector picks the minimum predicted cost; ties go to the lower training PAR10, then the solver name.
  Parallelism is capped at two workers.

*How to read the output:* each partition is predicted once by a model that never saw it; the pooled 789 decisions are
the *development* evidence (not a final result)."""))
    c.append(code("""dev = sm.stage_develop(ctx, scn, split)
for key in ("sbs", "vbs"):
    r = dev.references[key]
    print(f"DEVELOPMENT {r['policy']}: mean PAR10 {r['mean_par10']:,.2f} | solved {r['solved']}/{r['n']}")
print("SBS chosen inside each training split:", dev.references["sbs"]["per_partition_sbs"])
display(dev.table[["candidate", "label", "val_par10", "val_solved", "val_par10_solver_only", "fit_seconds_total"]])"""))

    # 6 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 6. Compare training and validation scores, then freeze the setting

*Purpose:* choose a setting using **only out-of-fold, feature-cost-aware policy PAR10** and look for over- or under-fitting.

* *Overfitting* shows as a train PAR10 well below the validation PAR10, a gap that widens with capacity.
* *Underfitting / little signal* shows as both being high and close to the SBS.
* Differences between candidates that are small relative to the gap to the SBS should not be over-interpreted.

The rule is fixed in advance: lowest pooled validation PAR10, exact ties to the lower-capacity candidate. The cell below then writes
`frozen_selection.json` (with the split-manifest hash). **The holdout stage refuses to run without it.** RMSE/MAE are secondary
diagnostics on a censored, penalised target."""))
    c.append(code("""display(dev.ranking[["rank", "candidate", "val_par10", "val_solved", "val_relative_reduction_vs_sbs_pct", "val_gap_closed_to_vbs_pct",
                      "train_par10", "gap_val_minus_train", "val_rmse", "train_rmse", "fit_seconds_total"]])
spread = dev.table["val_par10"].max() - dev.table["val_par10"].min()
print(f"validation PAR10 spread across the four candidates: {spread:,.1f} "
      f"({100 * spread / dev.table['val_par10'].min():.1f}% of the best) vs {dev.references['sbs']['mean_par10'] - dev.table['val_par10'].min():,.1f} below the SBS")
display(Image(str(ctx.out_dir / "figures" / sm.figure_model_selection(ctx.out_dir, dev))))
frozen = sm.stage_freeze(ctx, scn, split, dev)
print("chosen:", frozen["chosen"]["label"])"""))

    # 7 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 7. Refit on folds 1-9, evaluate once on the locked holdout, and chart it

*Purpose:* the **final holdout** assessment of the frozen policy. The model is refit on all 789 development instances (the SBS is
re-selected on the same 789) and replayed once on the 87 fold-10 instances.

*How to read the output (labelled FINAL HOLDOUT):* mean PAR10 (penalised seconds, lower is better), solved count with its
denominator, and the paired comparison with the SBS: the relative reduction is `100 x (PAR10_SBS - PAR10_selector) / PAR10_SBS`
(positive favours the selector). The bootstrap interval is **approximate and conditional on this split**: instances from the same
benchmark family are correlated, so it understates uncertainty. Look at *where* the policy wins and loses, how many instances no
solver can solve, and how much of the improvement comes from a handful of avoided timeouts. This is a replay of recorded runtimes,
not a live solver trial."""))
    c.append(code("""hold = sm.stage_holdout(ctx, scn, split)
m = hold.metrics
print(m["label"])
display(pd.DataFrame(m["policies"]).T[["policy", "n", "mean_par10", "solved", "solved_rate", "median_time_solved", "median_time_solved_n", "overhead_total_seconds"]])
v = m["vs_sbs"]; b = v["bootstrap"]
print(f"selector vs SBS: {v['absolute_change_par10_selector_minus_sbs']:+,.2f} PAR10  =  {v['relative_reduction_pct']:+.1f}% relative reduction | solved {v['solved_difference']:+d} instances"
      f" | gap to the oracle closed: {v['gap_closed_to_vbs_pct']:.1f}%")
print(f"approximate {b['nominal_coverage']:.0%} bootstrap interval ({b['resamples']:,} resamples, conditional on this split): "
      f"mean paired difference [{b['mean_diff_ci'][0]:,.1f}, {b['mean_diff_ci'][1]:,.1f}]; relative reduction [{b['relative_reduction_ci_pct'][0]:.1f}%, {b['relative_reduction_ci_pct'][1]:.1f}%]")
print("solver-only sensitivity (no feature cost):", f"{m['solver_only_vs_sbs']['relative_reduction_pct']:+.2f}% (feature overhead changes selector PAR10 by {m['solver_only_vs_sbs']['overhead_effect_on_par10']:.3f})")
fa = m["failure_analysis"]
print("paired vs SBS:", v["paired"])
print("same solver as SBS:", v["same_solver_as_sbs"])
print("different solver than SBS:", v["different_solver_than_sbs_paired"])
print("where the improvement comes from:", fa["decomposition_of_mean_paired_difference"])
print({k: fa[k] for k in ("all_solvers_failed_instances", "irreducible_par10_floor_from_all_fail_instances", "selector_unsolved",
                         "avoidable_selector_timeouts_vbs_solves", "selector_solved_where_sbs_failed", "selector_failed_where_sbs_solved",
                         "feature_overhead_pushed_a_success_past_cutoff", "fallbacks_to_sbs")})
cols = ["instance_id", "family", "selected", "selected_status", "selected_runtime", "sbs", "sbs_cost", "vbs", "vbs_cost", "difference_vs_sbs"]
print("\\nAvoidable timeouts (solvable by some solver, missed by the selector):"); display(pd.DataFrame(fa["avoidable_timeout_cases"])[cols])
print("Largest losses vs SBS:"); display(pd.DataFrame(fa["worst_losses_vs_sbs"])[cols])
print("Largest savings vs SBS:"); display(pd.DataFrame(fa["largest_savings_vs_sbs"])[cols])
for fn, args in ((sm.figure_holdout_comparison, (hold,)), (sm.figure_holdout_paired, (hold,)), (sm.figure_solver_choices, (dev_scn, hold))):
    display(Image(str(ctx.out_dir / "figures" / fn(ctx.out_dir, *args))))"""))

    # 8 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 8. Save the model, reload it, and predict through both the library and the command line

*Purpose:* export the deployable pipeline - imputer, regressors, ordered feature schema, solver order, SBS fallback,
cost settings and version metadata - as `selector_bundle.joblib` with a `.meta.json` sidecar (with the bundle's SHA-256).
We reload it, check that it reproduces every holdout recommendation, and **validate feature names, order and types at inference**.
The same `SolverSelector.recommend` logic backs the notebook, the CLI and the tests.

*Security note:* `joblib` files are pickles; only load bundles you trust (the sidecar hash helps you check).
Inference latency is measured here separately; the replay itself excludes it.

*How to read the output:* the reload check must say `True`; malformed inputs must be rejected with a clear message;
the CLI and in-notebook recommendations for the same feature vector must be identical."""))
    c.append(code("""rep = sm.stage_bundle(ctx, scn, split, hold)
print(json.dumps({k: v for k, v in rep.items() if k != "inference_latency"}, indent=2))
print("inference latency (this machine):", {k: round(v, 2) for k, v in rep["inference_latency"].items() if k.endswith("ms_median") or k.endswith("p95")}, "ms")

bundle_path = ctx.out_dir / "selector_bundle.joblib"
selector = sm.SolverSelector.load(bundle_path)
print("schema:", len(selector.feature_names), "features; first five:", selector.feature_names[:5], "| solver order:", selector.solver_order, "| fallback SBS:", selector.sbs)

for bad in ({"numVars": 100.0, "not_a_feature": 1.0}, {"numVars": "abc"}, [1.0, 2.0, 3.0]):
    try:
        selector.recommend(bad)
    except sm.SchemaError as exc:
        print("rejected ->", exc)

# Same prediction through the notebook and through the command line (separate process), from one raw feature vector.
probe_id = sorted(split.holdout_ids)[1]                 # a held-out feature row (features only; outcomes are not read)
probe = scn.features.loc[[probe_id]]
json_path = ctx.out_dir / "_probe_features.json"
json_path.write_text(json.dumps(probe.iloc[0].to_dict()))
in_notebook = selector.recommend(probe)
cli = subprocess.run([sys.executable, str(SRC_DIR / "solvermatch.py"), "recommend", "--bundle", str(bundle_path), "--features-json", str(json_path), "--json"],
                     capture_output=True, text=True, check=True)
from_cli = json.loads(cli.stdout)
json_path.unlink()
print("notebook :", in_notebook["recommended_solver"], [round(r["predicted_par10"], 2) for r in in_notebook["ranking"]])
print("CLI      :", from_cli["recommended_solver"], [round(r["predicted_par10"], 2) for r in from_cli["ranking"]])
assert from_cli["ranking"] == in_notebook["ranking"], "CLI and notebook disagree"
print("identical:", True)"""))

    # 9 -------------------------------------------------------------------------------------------------------
    c.append(md("""## 9. Demo: recommend first, reveal afterwards

*Purpose:* show the selector in use. The demo instance is fixed **before** looking at any outcome by a simple rule:
the first held-out instance id in sorted order. The recommendation cell loads the saved bundle and reads **only the feature file**
(`feature_values.arff`) - no runs, statuses or folds - then prints the solvers in ranked order with their predicted penalised
costs. The next cell is a separate step that reveals the recorded runs and explains the outcome.

*How to read the output:* predicted costs are expected PAR10 values (a mixture of runtimes and the 21,000 penalty), **not** predicted
runtimes. A confident recommendation can still be wrong; this example is shown whatever its outcome."""))
    c.append(code("""rec = sm.stage_demo_recommend(ctx, split)
print(rec["label"]); print("instance:", rec["instance_id"], "| family:", sm.family_of(rec["instance_id"]))
print("units:", rec["units"])
display(pd.DataFrame(rec["ranking"])[["rank", "solver", "predicted_par10"]])
print("recommended solver:", rec["recommended_solver"])
prof = pd.Series(rec["features"]).rename("value")
display(prof[["numVars", "numClauses", "perc_soft", "var_clauses_ratio", "binary", "trinary", "horn"]].to_frame())
cli = subprocess.run([sys.executable, str(SRC_DIR / "solvermatch.py"), "recommend", "--bundle", str(bundle_path), "--instance-id", rec["instance_id"],
                      "--cache-dir", str(ctx.cache_dir), "--offline", "--json"], capture_output=True, text=True, check=True)
assert json.loads(cli.stdout)["ranking"] == rec["ranking"]
print("the command line gives the identical ranking for this instance")"""))
    c.append(code("""rev = sm.stage_demo_reveal(ctx, scn, rec)         # reads the recorded runs for the first time
obs = pd.DataFrame(rev["observed"])
obs["prediction_error"] = obs["predicted_par10"] - obs["recorded_par10_cost"]
display(obs)
print("verdict:", rev["verdict"])
print(f"recommended cost incl. feature extraction: {rev['recommended_cost_with_feature_overhead']:,.2f} | best observed: {rev['best_observed_solver']} {rev['best_observed_cost']:,.2f}")
print(rev["note"])"""))
    c.append(md("""*Explaining a miss.* The regression target mixes small runtimes with a large penalty, and many solvers have nearly identical
costs on easy instances, so the ranking among near-ties is weak evidence. What matters for PAR10 is avoiding the expensive
failures; a slow-but-successful pick on an instance that every solver finishes quickly costs seconds, while a pick that times out costs 21,000."""))

    # 10 ------------------------------------------------------------------------------------------------------
    c.append(md("""## 10. Optional: a wider development-only search, and an opt-in XGBoost / GPU experiment

*Purpose:* steps 5-7 compare only four settings. This optional step adds more candidates - Extra Trees, a larger forest that sees
half of the features per split, slower-learning boosting, the average of a forest and boosting, and a *hurdle* model that predicts the
probability of solving and the runtime-if-solved separately - ranks all of them on **folds 1-9 only** by the *mean over three seeds*
of the out-of-fold feature-cost-aware PAR10, and writes its own frozen file under `outputs/extended/`. It never overwrites the
primary frozen file or the primary result.

*Labelling:* fold 10 was already scored once in step 7, so anything chosen here is a **post-hoc** selection and the step-7 result
stays the headline. Setting `POSTHOC_HOLDOUT = True` takes **one** labelled second look at fold 10 and compares it with the primary
selector on the same instances; it is a second look, not an untouched test. With around ten candidates the best development score is
optimistically biased (a winner's curse), so judge a difference against the spread across seeds, not against zero.

*GPU:* the models are small (a few hundred rows, 37 features, six solvers) and scikit-learn's forests and boosting run on the CPU only,
so a GPU runtime changes nothing for them. `XGB_DEVICE = "cuda"` adds two XGBoost candidates that train on the GPU (Runtime -> Change
runtime type -> a GPU); `"cpu"` adds the same candidates on the CPU; `None` (default) skips XGBoost. If you ask for `"cuda"` without a GPU the
notebook stops with a clear message instead of silently training on the CPU. Bundles are saved for CPU inference either way. Whether the
GPU is faster is not assumed: the run prints the measured fit time of every candidate, and the README records what was measured.

*How to read the output:* the table ranks every candidate (lower PAR10 is better) with its minimum and maximum across the seeds; the
lines below it compare the best extended candidate with the best of the four protocol candidates *under the same three-seed average*."""))
    c.append(code("""RUN_EXTENDED_SEARCH = True    # optional step; about a minute on a CPU runtime
XGB_DEVICE = None             # None = scikit-learn candidates only | "cpu" or "cuda" = also try the opt-in XGBoost candidates
POSTHOC_HOLDOUT = False       # True = take ONE clearly labelled post-hoc second look at fold 10 (not an untouched test)

if RUN_EXTENDED_SEARCH:
    if XGB_DEVICE is not None:
        print("accelerator report:", sm.gpu_info())
    ext_ctx = sm.RunContext(out_dir=ctx.out_dir, cache_dir=ctx.cache_dir, smoke=SMOKE,
                            command="notebook: extended search (step 10)")
    extended = sm.run_extended(ext_ctx, xgb_device=XGB_DEVICE, posthoc_holdout=POSTHOC_HOLDOUT)
    ext = extended["extended"]
    print()
    print("DEVELOPMENT (extended search, folds 1-9, mean over seeds %s):" % list(ext.seeds))
    display(ext.ranking[["rank", "candidate", "val_par10", "val_par10_min_over_seeds", "val_par10_max_over_seeds",
                         "val_par10_std_over_seeds", "val_solved_mean", "val_relative_reduction_vs_sbs_pct", "train_par10",
                         "gap_val_minus_train", "fit_seconds_mean_per_fit"]])
    t = ext.table.set_index("candidate")
    prim = t[t["order"] < 4]["val_par10"]
    best_p, best_e = prim.idxmin(), ext.chosen.name
    print(f"chosen on folds 1-9: {best_e} ({t.loc[best_e, 'val_par10']:,.2f}; seeds {t.loc[best_e, 'val_par10_min_over_seeds']:,.2f}"
          f"-{t.loc[best_e, 'val_par10_max_over_seeds']:,.2f}) | best of the four protocol candidates under the same averaging: "
          f"{best_p} ({prim.min():,.2f}) | difference {t.loc[best_e, 'val_par10'] - prim.min():+,.2f} PAR10 over {len(t)} candidates")
    if POSTHOC_HOLDOUT:
        pm = json.loads((ctx.out_dir / "extended" / "posthoc_holdout_metrics.json").read_text())
        print()
        print(pm["label"])
        if pm.get("same_configuration_as_primary"):
            print(pm["note"])
        else:
            v = pm["vs_primary_selector"]
            print(f"post-hoc fold-10 PAR10 {pm['policies']['selector']['mean_par10']:,.2f} vs primary frozen selector "
                  f"{v['primary_selector_mean_par10']:,.2f} ({v['difference_posthoc_minus_primary']:+,.2f}); paired: "
                  f"{v['paired']['a_cheaper']} cheaper / {v['paired']['a_costlier']} costlier / {v['paired']['tied']} tied of {v['paired']['n']}; "
                  f"bootstrap interval of the difference {[round(x, 2) for x in v['bootstrap']['mean_diff_ci']]}")
else:
    print("skipped (RUN_EXTENDED_SEARCH = False)")"""))

    c.append(md("""## 11. Export artifacts, timings and limitations

*Purpose:* write all report figures, the run metadata (library versions, seed, data revision, wall-clock per stage) and a zip of
everything under `outputs/`. In Colab the last cell also offers the zip as a browser download (no login required)."""))
    c.append(code("""with ctx.timer.step("figures"):
    made = sm.make_figures(ctx.out_dir, dev_scn, eda, dev, hold)
meta = sm.stage_metadata(ctx, scn, audit, dev, hold)
print("figures:", made)
print("wall-clock seconds per stage:", {k: round(v, 2) for k, v in meta["wall_clock_seconds"].items()})
print(f"notebook total so far: {ctx.timer.total():.1f} s on {meta['environment']['logical_cpus']} logical CPUs ({meta['environment']['cpu_model']})")
zip_path = shutil.make_archive(str(WORK_DIR / "solvermatch_outputs"), "zip", ctx.out_dir)
zip_rel = Path(zip_path).relative_to(Path.cwd())          # show a path relative to the runtime's working directory
print("outputs written:", sorted(p.name for p in ctx.out_dir.iterdir()))
print("zip:", zip_rel, f"({os.path.getsize(zip_path) / 1024:.0f} KiB)")
if DOWNLOAD_ZIP:
    try:
        from google.colab import files            # only exists inside Colab
        files.download(zip_path)
    except ImportError:
        print("not running in Colab: the zip stays in", zip_rel.parent)"""))
    c.append(md(f"""### Limitations to keep in mind

* **Replay, not a live trial.** Costs replay recorded solver runtimes and recorded (benchmark-hardware) feature costs. Model inference
  latency is measured separately and is not in the replay. No speed-up on another machine is claimed.
* **Related families appear across folds.** Instances from the same benchmark family are spread over all ten supplied folds, so
  the holdout result speaks to unseen *instances of this benchmark*, not to unseen families. Resampling intervals are approximate.
* **Single split, small holdout.** 87 held-out instances, one of them decisive for several policy differences; a large share of
  instances is solved by no solver and caps what any selector can gain.
* **Library-version sensitivity.** The four candidates are close, so a different scikit-learn/pandas version can reorder them,
  change the frozen model and move the holdout numbers (measured in `outputs/sensitivity.json`: the forests reproduce, boosting does not).
* **Timeouts are censored.** The 21,000 penalty is an evaluation convention; predicted costs are expected PAR10 values, not runtimes.
* **Post-hoc selections are not a fresh test.** Step 10 picks among more candidates after fold 10 was already scored once; its development
  ranking is evidence for the choice, any fold-10 number it prints is a second look, and the step-7 result remains the headline.
* **A GPU is not part of the method.** The protocol's models are CPU-only scikit-learn; the optional XGBoost candidates are the only
  place a GPU can be used, and no accuracy benefit from it is assumed.
* **Scope.** This semester project covers MAXSAT. Codeforces-style optimisation is future work that needs its own contest data,
  features, strategies and retraining; a model trained on MAXSAT features cannot read contest inputs.

### Links

* Code repository: [{REPO}]({REPO}) (README, tests, CLI, PowerPoint)
* Dataset (pinned): [ASlib MAXSAT12-PMS]({'https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS'}) · Paper: [arXiv:1506.02465](https://arxiv.org/abs/1506.02465)
* Colab link: see the README of the repository for the current, verified link."""))
    return c


def build(path: Path = NOTEBOOK) -> Path:
    nb = new_notebook()
    nb.cells = cells()
    for k, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{k:02d}"
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"name": "Algorithm_Selection_MAXSAT_Colab.ipynb", "provenance": []},
    }
    nbformat.validate(nb)
    nbformat.write(nb, path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(NOTEBOOK))
    args = ap.parse_args()
    print("wrote", build(Path(args.out)))
