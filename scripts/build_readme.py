#!/usr/bin/env python3
"""Generate ``README.md`` from the measured artifacts in ``outputs/``.

Every number in the README is read from a JSON/CSV artifact written by ``solvermatch.py`` (or by the
verification scripts). Qualitative statements ("lower", "wider than", "does not include zero") are guarded by
assertions, so the build fails instead of printing a sentence the numbers do not support.

    python scripts/build_readme.py
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
REPO = "https://github.com/yamanmohanned/solvermatch-maxsat"
BRANCH = "claude/dazzling-hawking-gxhwld"
COLAB = f"https://colab.research.google.com/github/yamanmohanned/solvermatch-maxsat/blob/{BRANCH}/Algorithm_Selection_MAXSAT_Colab.ipynb"
DATA_URL = "https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS"


def J(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def f2(x: float) -> str:
    return f"{x:,.2f}"


def f1(x: float) -> str:
    return f"{x:,.1f}"


def pct(x: float) -> str:
    return f"{x:.1f}%"


def main() -> None:
    audit, dev, hold = J("audit_summary.json"), J("development_metrics.json"), J("holdout_metrics.json")
    frozen, meta, sens = J("frozen_selection.json"), J("run_metadata.json"), J("sensitivity.json")
    eda, infer = J("eda_development.json"), J("inference_check.json")
    demo, reveal = J("demo_recommendation.json"), J("demo_reveal.json")
    ver, ver_cmp, tests = J("verification.json"), J("verification_compare_notebook_run.json"), J("test_report.json")
    bundle_meta, split = J("selector_bundle.meta.json"), J("split_manifest.json")
    nb = json.loads((ROOT / "Algorithm_Selection_MAXSAT_Colab.ipynb").read_text(encoding="utf-8"))
    nb_exec = nb["metadata"]["solvermatch_execution"]
    with zipfile.ZipFile(ROOT / "Algorithm_Selection_MAXSAT.pptx") as zf:
        n_slides = len([x for x in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", x)])
    EXT, XGB = OUT / "extended", OUT / "extended_xgboost_cpu"
    ext_fz = json.loads((EXT / "extended_frozen_selection.json").read_text(encoding="utf-8"))
    ext_meta = json.loads((EXT / "extended_run_metadata.json").read_text(encoding="utf-8"))
    ext_post = json.loads((EXT / "posthoc_holdout_metrics.json").read_text(encoding="utf-8"))
    xgb_meta = json.loads((XGB / "extended_run_metadata.json").read_text(encoding="utf-8"))
    ext_c = {r["candidate"]: r for r in read_csv(EXT / "extended_candidates.csv")}
    xgb_c = {r["candidate"]: r for r in read_csv(XGB / "extended_candidates.csv")}

    # ---- numbers --------------------------------------------------------------------------------------------
    obs = audit["snapshot_observed"]
    chosen = hold["chosen_config"]["name"]
    assert chosen == frozen["chosen"]["name"] == dev["chosen"]["name"], "chosen configuration must agree everywhere"
    assert frozen["holdout_fold"] == 10 and hold["n_instances"] == 87 and split["n_holdout"] == 87
    assert hold["frozen_selection_sha256"] and hold["split_manifest_sha256"] == split["manifest_sha256"]
    P = hold["policies"]
    sbs, sel, vbs, sel_so = P["sbs"], P["selector"], P["vbs"], P["selector_solver_only"]
    vs, boot = hold["vs_sbs"], hold["vs_sbs"]["bootstrap"]
    fa, dec = hold["failure_analysis"], hold["failure_analysis"]["decomposition_of_mean_paired_difference"]
    pair, dpair = vs["paired"], vs["different_solver_than_sbs_paired"]
    dsbs, dvbs = dev["references"]["sbs"], dev["references"]["vbs"]
    cand = {c["candidate"]: c for c in dev["candidates"]}
    best = cand[chosen]

    # qualitative guards
    assert sel["mean_par10"] < sbs["mean_par10"] and sel["solved"] > sbs["solved"] and vbs["mean_par10"] < sel["mean_par10"]
    assert boot["mean_diff_ci"][1] < 0 and boot["relative_reduction_ci_pct"][0] > 0, "CI excludes zero in this run"
    share = dec["selector_solved_where_sbs_failed"]["mean_par10_contribution"] / vs["absolute_change_par10_selector_minus_sbs"]
    assert share > 0.9 and dec["selector_solved_where_sbs_failed"]["n"] == fa["selector_solved_where_sbs_failed"] == 5
    assert fa["feature_overhead_pushed_a_success_past_cutoff"] == 0 and fa["fallbacks_to_sbs"] == 0
    assert fa["hypothetical_feature_costs_used"] == 0 and fa["selector_failed_where_sbs_solved"] == 0
    assert hold["family_descriptive"]["holdout_instances_from_families_seen_in_development"] == hold["n_instances"]
    assert vs["relative_reduction_pct"] < best["val_relative_reduction_vs_sbs_pct"], "holdout gain smaller than development"
    assert vs["gap_closed_to_vbs_pct"] > 0 and best["val_gap_closed_to_vbs_pct"] > 0
    vals = [c["val_par10"] for c in dev["candidates"]]
    spread = max(vals) - min(vals)
    seeds = sens["development_seed_check"]
    rf10_range = seeds["val_par10_range_over_seeds"][chosen]
    assert rf10_range[1] - rf10_range[0] > spread, "seed-to-seed range exceeds the between-candidate spread"
    assert seeds["choices"][chosen] < len(seeds["runs"]), "chosen candidate not selected under every seed"
    old = sens["older_library_stack_run"]
    assert old["frozen_choice"] != chosen
    assert all(r["failures"] == 0 and r["errors"] == 0 for r in tests["runs"])
    assert ver["n_failed"] == 0 and ver_cmp["n_failed"] == 0 and ver_cmp["n_checks"] > ver["n_checks"]
    assert audit["ok_runs_where_runtime_plus_feature_cost_exceeds_cutoff"] == 0
    assert infer["reload_reproduces_all_holdout_recommendations_and_costs"] is True
    assert audit["all_hard_checks_passed"] is True
    assert reveal["recommended_solver"] == demo["recommended_solver"] and reveal["best_observed_solver"] != reveal["recommended_solver"]
    hold_gap_dev_gap = (dsbs["mean_par10"] - dvbs["mean_par10"], sbs["mean_par10"] - vbs["mean_par10"])
    hold_fail_rate = hold["failure_analysis"]["all_solvers_failed_instances"] / hold["n_instances"]
    dev_fail_rate = eda["instances_no_solver_succeeds"] / dev["n_decisions"]
    assert hold_fail_rate > dev_fail_rate, "fold 10 has more unsolvable instances than development"
    assert hold_gap_dev_gap[1] < hold_gap_dev_gap[0], "fold 10 has a smaller SBS-to-VBS gap than development"
    assert abs(vs["gap_closed_to_vbs_pct"] - best["val_gap_closed_to_vbs_pct"]) < 10, "gap-closed shares are similar"
    rf6, rf10 = cand["rf_depth6_leaf8"], cand["rf_depth10_leaf4"]
    assert all(c["gap_val_minus_train"] > 0 for c in dev["candidates"])
    assert rf10["gap_val_minus_train"] > rf6["gap_val_minus_train"] and rf10["val_par10"] < rf6["val_par10"]
    assert sbs["overhead_total_seconds"] == 0.0 and vbs["overhead_total_seconds"] == 0.0
    same = vs["same_solver_as_sbs"]
    same_costlier = pair["a_costlier"] - dpair["a_costlier"]
    same_cheaper, same_tied = pair["a_cheaper"] - dpair["a_cheaper"], pair["tied"] - dpair["tied"]
    assert same_costlier + same_cheaper + same_tied == same["n"] and same_cheaper == 0
    per_instance = 10 * audit["snapshot_observed"]["cutoff_seconds"] / hold["n_instances"]

    # ---- extended search ----------------------------------------------------------------------------------------
    echosen = ext_fz["chosen"]["name"]
    ec = {k: {f: (float(v) if f not in ("candidate", "family", "label", "params", "seed_dependent") else v) for f, v in r.items()}
          for k, r in ext_c.items()}
    prim_names = [c["candidate"] for c in dev["candidates"]]
    best_prim = min(prim_names, key=lambda k: (ec[k]["val_par10"], ec[k]["order"]))
    et = ec[echosen]
    ext_gain = ec[best_prim]["val_par10"] - et["val_par10"]
    ext_solved_gain = et["val_solved_mean"] - ec[best_prim]["val_solved_mean"]
    ext_expected_holdout_instances = ext_solved_gain / dev["n_decisions"] * hold["n_instances"]
    assert ext_fz["holdout_opened_for_this_selection"] is False and "post-hoc" in ext_fz["status"]
    assert ext_fz["primary_chosen"] == chosen and ext_fz["seeds"] == [meta["seed"] + k for k in range(len(ext_fz["seeds"]))]
    assert echosen != chosen and not ext_post.get("same_configuration_as_primary") and "POST-HOC" in ext_post["label"]
    assert ext_gain > 0 and et["val_par10"] == min(r["val_par10"] for r in ec.values())
    assert et["val_par10_max_over_seeds"] < rf10_range[0], "the winner beats the protocol forest under every measured seed"
    assert ext_expected_holdout_instances < 1.0, "the development gain is below one holdout instance"
    pv = ext_post["vs_primary_selector"]
    assert pv["primary_selector_mean_par10"] == sel["mean_par10"] and pv["paired"]["n"] == hold["n_instances"]
    assert pv["bootstrap"]["mean_diff_ci"][0] < 0 < pv["bootstrap"]["mean_diff_ci"][1], "the post-hoc difference interval includes zero"
    assert ext_post["policies"]["sbs"]["mean_par10"] == sbs["mean_par10"] and ext_post["policies"]["vbs"]["mean_par10"] == vbs["mean_par10"]
    old_ext = sens["older_library_stack_extended_search"]
    assert old_ext["chosen"] == echosen and sens["primary_stack_extended_search"]["chosen"] == echosen
    xg = [k for k in xgb_c if k.startswith("xgb")]
    assert sorted(xg) == ["xgb_depth4_lr05_cpu", "xgb_depth6_lr03_cpu"]
    assert all(float(xgb_c[k]["val_par10"]) > et["val_par10"] for k in xg), "no XGBoost candidate beats the winner on development"
    assert ext_meta["accelerator"]["nvidia_smi"] is None and xgb_meta["xgboost_device"] == "cpu"
    ext_wc = ext_meta["wall_clock_seconds"]
    xgb_fit = {k: float(xgb_c[k]["fit_seconds_mean_per_fit"]) for k in xg}

    run_runs = {r["label"]: r for r in tests["runs"]}
    prim, older = run_runs["primary_stack"], run_runs["older_stack"]
    withx = run_runs["primary_stack_with_xgboost"]
    assert withx["skipped"] == 0 and withx["libraries"]["xgboost-cpu"] and prim["skipped"] == 2
    lib = meta["environment"]["libraries"]
    wc = meta["wall_clock_seconds"]
    sel_counts = hold["selection_counts"]
    n = hold["n_instances"]

    def pol_row(name: str, p: dict, note: str = "") -> str:
        return (f"| {name} | {f2(p['mean_par10'])} | {p['solved']}/{p['n']} ({pct(100 * p['solved_rate'])}) | "
                f"{p['median_time_solved']:.2f} | {f2(p['overhead_total_seconds'])} | {note} |")

    cand_rows = []
    for c in dev["candidates"]:
        mark = " **(chosen)**" if c["candidate"] == chosen else ""
        cand_rows.append(f"| `{c['candidate']}`{mark} | {f2(c['val_par10'])} | {c['val_solved']}/{c['val_n']} | "
                         f"{f2(c['train_par10'])} | {f1(c['gap_val_minus_train'])} | {f1(c['val_rmse'])} | "
                         f"{c['fit_seconds_total']:.2f} |")

    solver_rows = "\n".join(
        f"| `{s['solver']}` | {s['solved']}/{s['n']} ({pct(100 * s['solved_rate'])}) | {f2(s['mean_par10'])} | "
        f"{s['unique_best_instances']} |" for s in eda["solvers"])

    choice_rows = "\n".join(
        f"| `{s}` | {sel_counts['selector_chose_all_instances'][s]} | {sel_counts['oracle_unique_best'][s]} | "
        f"{sel_counts['oracle_tied_best'][s]} |" for s in sel_counts["selector_chose_all_instances"])

    ext_rows = "\n".join(
        f"| {rank} | `{r['candidate']}`{' **(chosen)**' if r['candidate'] == echosen else ''}{' (protocol)' if r['candidate'] in prim_names else ''} | "
        f"{f2(r['val_par10'])} | {f1(r['val_par10_min_over_seeds'])} to {f1(r['val_par10_max_over_seeds'])} | {r['val_solved_mean']:.1f}/{int(r['val_n'])} | "
        f"{pct(r['val_gap_closed_to_vbs_pct'])} | {r['fit_seconds_mean_per_fit']:.2f} |"
        for rank, r in enumerate(sorted(ec.values(), key=lambda r: (round(r["val_par10"], 6), r["order"])), 1))
    xgb_rows = "\n".join(
        f"| `{k}` | {f2(float(xgb_c[k]['val_par10']))} | {f1(float(xgb_c[k]['val_par10_min_over_seeds']))} to {f1(float(xgb_c[k]['val_par10_max_over_seeds']))} | "
        f"{float(xgb_c[k]['val_solved_mean']):.1f}/{int(float(xgb_c[k]['val_n']))} | {xgb_fit[k]:.2f} |" for k in xg)

    readme = f"""# SolverMatch: learning to choose the best MaxSAT solver (CPU only)

Algorithm selection on the ASlib scenario **MAXSAT12-PMS** (Partial MaxSAT). A small regression model reads 37
structural features of an instance, predicts a **penalised cost (PAR10, seconds) for each of six solvers**, and
recommends the solver with the lowest prediction. Everything runs on a standard CPU (about {wc['total_so_far']:.0f} s for the
full pipeline on the machine listed under [Hardware, timing and reproducibility](#hardware-timing-and-reproducibility)).

> **Research question.** Can a lightweight model use the structure of an unseen Partial MaxSAT instance to pick a
> solver that lowers timeout-penalised runtime (PAR10) compared with always running the best fixed solver (the
> Single Best Solver, SBS)?

**Short answer (final holdout, fold 10, {n} instances, one frozen configuration scored once):** the selector's mean
PAR10 is **{f2(sel['mean_par10'])} s** against **{f2(sbs['mean_par10'])} s** for the SBS, a relative reduction of
**{pct(vs['relative_reduction_pct'])}** (approximate bootstrap 95% interval {pct(boot['relative_reduction_ci_pct'][0])} to
{pct(boot['relative_reduction_ci_pct'][1])}), and it solves {sel['solved']}/{n} instances against {sbs['solved']}/{n}.
The oracle (VBS) reaches {f2(vbs['mean_par10'])} s ({vbs['solved']}/{n} solved). **That improvement is concentrated
in {dec['selector_solved_where_sbs_failed']['n']} instances** where the SBS timed out and the selector found a solver that finishes, and the
result is sensitive to the scikit-learn version (see [Mixed and negative findings](#mixed-and-negative-findings)).
Scores are *replays of recorded benchmark runs*; no solver was executed.

**Added later, clearly separate (opt-in, post-hoc):** a wider development-only search
([details](#extended-search-and-the-optional-gpu-experiment-added-after-the-protocol-result)) found a candidate (`{echosen}`) that is better on the
development folds ({f2(et['val_par10'])} against {f2(ec[best_prim]['val_par10'])} PAR10 for the best protocol candidate under the same averaging), but on a labelled
post-hoc second look at fold 10 it is indistinguishable from the frozen model ({f2(ext_post['policies']['selector']['mean_par10'])} against {f2(sel['mean_par10'])} PAR10). The headline above is unchanged.
A GPU is not part of the method, and the optional XGBoost experiment did not beat that CPU candidate on development.

## Links

| What | Where |
|---|---|
| Repository | [{REPO}]({REPO}) |
| Colab notebook (this branch) | [Open in Colab]({COLAB}) |
| Dataset (pinned commit) | [{DATA_URL}]({DATA_URL}) |
| Dataset paper | [arXiv:1506.02465](https://arxiv.org/abs/1506.02465) |

The Colab link points at the pull-request branch `{BRANCH}`; after the branch is merged, replace the branch name in the
URL with `main`. The notebook was executed locally (see [Verification](#verification)); **it has not been opened in Colab by
the author of this change.** The slide deck is `Algorithm_Selection_MAXSAT.pptx` ({n_slides} slides with speaker notes; every number and chart comes from `outputs/`).

## Quick start

### Colab (no setup)

1. Open the notebook through the link above (or upload `Algorithm_Selection_MAXSAT_Colab.ipynb` to Colab).
2. Keep the default CPU runtime (*Runtime → Change runtime type → Hardware accelerator: None*).
3. *Runtime → Run all.* No GPU, login, Drive mount or path edits are needed (the code is written to the runtime in fourteen short, annotated
   section cells that a hash check verifies; step 10 is an optional wider search with flags `RUN_EXTENDED_SEARCH`, `XGB_DEVICE` and `POSTHOC_HOLDOUT`). The notebook downloads six small files
   (about {sum(f['bytes'] for f in audit['files'].values()) / 1e6:.1f} MB) from the pinned dataset commit, verifies their SHA-256 hashes, and writes everything under
   `solvermatch_work/`. The last cell zips the outputs and, inside Colab, offers a download.

### Local Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # numpy, pandas, scikit-learn, matplotlib, pyyaml
python solvermatch.py run                  # audit, split, develop, freeze, holdout, bundle, demo, figures -> outputs/
```

Optional extras (neither is needed for the default workflow):

```bash
python solvermatch.py extend                      # wider development-only search (about {ext_wc['total_so_far']:.0f} s on this machine), writes outputs/extended/
python solvermatch.py extend --posthoc-holdout    # ...plus ONE labelled post-hoc second look at fold 10
pip install -r requirements-gpu.txt               # adds xgboost
python solvermatch.py extend --with-xgboost cpu   # also evaluate the opt-in XGBoost candidates (use `cuda` on a GPU runtime)
```

Exact versions used for the recorded results are in `requirements-lock.txt`
(`pip install -r requirements-lock.txt`). Downloads are cached in `data_cache/` (git-ignored); use `--offline` to forbid
network access or `--data-dir DIR` for your own copy of the six files (hashes are still checked).

### Inference with the saved bundle

```bash
# recommend from a feature file row (reads features only, never run outcomes)
python solvermatch.py recommend --instance-id "{demo['instance_id']}"
# or from your own 37 feature values (JSON object keyed by feature name)
python solvermatch.py recommend --features-json my_features.json
# afterwards, reveal what the benchmark recorded for that instance
python solvermatch.py reveal --instance-id "{demo['instance_id']}"
```

From Python: `SolverSelector.load("outputs/selector_bundle.joblib").recommend({{...}})` returns the ranked solvers with
predicted PAR10. The notebook calls the same code. The bundle validates feature names, order and dtype
(schema in `outputs/selector_bundle.meta.json`) and refuses missing or extra features. Only load bundles you trust:
joblib files are pickles.

```bash
pip install -r requirements-dev.txt        # adds pytest, nbformat, nbclient, ipykernel, python-pptx
python -m pytest -q tests                  # {prim['tests']} tests, including hand-calculated PAR10 cases
python scripts/verify_outputs.py           # independent recomputation from the raw ARFF files (stdlib only)
python scripts/build_notebook.py && python scripts/execute_notebook.py   # rebuild and execute the notebook
```

## Data

ASlib `MAXSAT12-PMS` at commit `{audit['source']['pinned_revision']}`: {obs['n_instances']} instances, {obs['n_features']} structural features,
{obs['n_solvers']} solvers, {obs['n_runs']:,} recorded runs ({obs['n_ok_runs']:,} `ok`, {obs['n_unsuccessful_runs']:,} `timeout`),
cutoff {obs['cutoff_seconds']:.0f} s, one repetition, ten official folds. {obs['n_all_fail_instances']} instances are
solved by no solver; they stay in every mean. The audit checks key uniqueness, full instance × solver coverage, status
values, and cost/feature coverage, and never turns a missing run into a timeout. The data are not redistributed in this
repository.

**Citation.** Bischl et al., *ASlib: A Benchmark Library for Algorithm Selection*, Artificial Intelligence 237 (2016),
[arXiv:1506.02465](https://arxiv.org/abs/1506.02465) (see the arXiv page for the full author list). Scenario: `MAXSAT12-PMS` in
[coseal/aslib_data](https://github.com/coseal/aslib_data), pinned to commit `{audit['source']['pinned_revision'][:12]}`.

| Solver (development folds 1-9, n={dev['n_decisions']}) | Solved | Mean PAR10 (s) | Uniquely fastest on |
|---|---|---|---|
{solver_rows}

## Protocol

* **Inputs.** Only the {obs['n_features']} structural features listed in `description.txt`. Instance ids, family, fold, runtimes,
  statuses and feature cost are used for joining, splitting, reporting and scoring, never as model inputs.
* **Split.** Official fold 10 ({split['n_holdout']} instances) is locked as the final holdout before any modelling. Folds 1-9
  ({split['n_development']} instances) form three development partitions by `(fold - 1) % 3`
  (sizes {', '.join(str(v) for v in split['partition_sizes'].values())}); each partition is predicted once by a model fitted on the other two.
  Split manifest hash: `{split['manifest_sha256'][:16]}…`.
* **Target.** Raw PAR10 cost per solver: the recorded runtime if the run succeeded within the cutoff, otherwise
  10 × {obs['cutoff_seconds']:.0f} = {10 * obs['cutoff_seconds']:,.0f} s. Timeouts are censored measurements, so the regression
  predicts *penalised cost*, not a true runtime; RMSE/MAE are diagnostics only.
* **Candidates (fixed in advance, four).** Random forest, 96 trees, `(max_depth, min_samples_leaf)` = (6, 8) or (10, 4);
  histogram gradient boosting with one regressor per solver, 65 iterations, learning rate 0.10,
  `(max_leaf_nodes, min_samples_leaf)` = (8, 20) or (12, 12). Median imputation (with missing-value indicators) is fitted inside
  each training partition. Seed {meta['seed']}; at most {meta['max_cpu_workers']} CPU workers.
* **Selection.** Lowest pooled out-of-fold, feature-cost-aware PAR10 on folds 1-9; the choice is written to
  `outputs/frozen_selection.json` (with the split-manifest hash) before the holdout stage, which refuses to run
  without it.
* **Scoring.** Replay of recorded runs. A choice is solved only if its recorded run succeeded **and** runtime + feature
  overhead ≤ cutoff; otherwise it costs {10 * obs['cutoff_seconds']:,.0f} s (no feature cost is stacked on the penalty). The learned
  policy pays the recorded feature-extraction cost; SBS and VBS pay none. The SBS is the fixed solver with the lowest mean
  PAR10 *inside each training split*; the VBS is a retrospective oracle. All-failure instances are kept. If fewer than half of
  the features are usable, the policy falls back to the SBS (never triggered on the holdout).

## Results

### Development (folds 1-9, pooled out-of-fold; used for model selection)

| Policy | Mean PAR10 (s) | Solved |
|---|---|---|
| SBS (chosen inside each training split: `{dsbs['per_partition_sbs']['0']}`) | {f2(dsbs['mean_par10'])} | {dsbs['solved']}/{dev['n_decisions']} |
| VBS (oracle, retrospective) | {f2(dvbs['mean_par10'])} | {dvbs['solved']}/{dev['n_decisions']} |

| Candidate | Validation PAR10 (s) | Solved | Train PAR10 (s) | Val − train | Val RMSE | Fit time, 3 fits (s) |
|---|---|---|---|---|---|---|
{chr(10).join(cand_rows)}

The four candidates lie within {f1(spread)} PAR10 of each other: this is a near-tie, and `{chosen}` won by
{f1(sorted(vals)[1] - sorted(vals)[0])} PAR10 over the runner-up. On the development folds it cuts PAR10 by
{pct(best['val_relative_reduction_vs_sbs_pct'])} versus the SBS and closes {pct(best['val_gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap.
Validation PAR10 is higher than training PAR10 for every candidate (gaps {f1(min(c['gap_val_minus_train'] for c in dev['candidates']))}
to {f1(max(c['gap_val_minus_train'] for c in dev['candidates']))}), i.e. some overfitting; the deeper forest overfits more than the shallow one
but still validates better. "Train" PAR10 is measured on the rows each model was fitted on (pooled over the three fits), so it is
optimistic by construction.

### Final holdout (fold 10, {n} instances; frozen `{chosen}`, scored once)

| Policy | Mean PAR10 (s) | Solved | Median solved time (s) | Feature overhead, total (s) | |
|---|---|---|---|---|---|
{pol_row(f"SBS `{hold['sbs_solver']}`", sbs, "fixed solver")}
{pol_row("Selector (pays feature cost)", sel, "the result")}
{pol_row("Selector, solver time only", sel_so, "sensitivity")}
{pol_row("VBS oracle", vbs, "retrospective")}

* Selector vs SBS: **{f2(vs['absolute_change_par10_selector_minus_sbs'])} s PAR10** ({pct(vs['relative_reduction_pct'])} relative reduction),
  **+{vs['solved_difference']} solved**; {pct(vs['gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap closed (development: {pct(best['val_gap_closed_to_vbs_pct'])}).
* Approximate paired bootstrap, {boot['resamples']:,} resamples over instances, seed {boot['seed']}: mean difference 95% interval
  [{f1(boot['mean_diff_ci'][0])}, {f1(boot['mean_diff_ci'][1])}] s; relative reduction [{pct(boot['relative_reduction_ci_pct'][0])}, {pct(boot['relative_reduction_ci_pct'][1])}].
  Conditional on this one split; instances from the same family are correlated, so the interval is probably too narrow.
* Regret versus the oracle: {f2(hold['vs_vbs']['mean_regret_par10'])} s PAR10. Feature overhead adds {f2(sel['overhead_total_seconds'])} s in total
  ({f2(hold['solver_only_vs_sbs']['overhead_effect_on_par10'])} s of mean PAR10).
* Holdout regression diagnostics on the censored target: RMSE {f1(hold['regression_diagnostics_holdout']['rmse'])} s, MAE {f1(hold['regression_diagnostics_holdout']['mae'])} s.

**Paired view** (selector vs SBS, {pair['n']} instances): cheaper on {pair['a_cheaper']}, costlier on {pair['a_costlier']}, tied on {pair['tied']}.
On {vs['same_solver_as_sbs']['n']} instances the selector picked the SBS's solver, so the only difference is {f2(vs['same_solver_as_sbs']['total_cost_difference_seconds'])} s of feature overhead in total.
On the other {dpair['n']} it was cheaper {dpair['a_cheaper']} times, costlier {dpair['a_costlier']} times and tied {dpair['tied']} times, saving {f2(dpair['total_saved_by_a'])} s
and losing {f2(dpair['total_lost_by_a'])} s in total (the savings are dominated by timeouts avoided, valued at the 21,000 s penalty).

Which solver the selector chose, over all {n} holdout instances. {sel_counts['no_solver_succeeds']} of them are unsolvable by every solver, so the oracle
columns count only the {sel_counts['solvable_instances']} solvable ones:

| Solver | Chosen | Uniquely fastest (oracle) | Tied fastest (oracle) |
|---|---|---|---|
{choice_rows}

Figures (all drawn from the artifacts above): `outputs/figures/fig1_solver_outcomes_development.png`,
`fig2_feature_examples_development.png`, `fig3_model_selection_development.png`, `fig4_holdout_comparison.png`,
`fig5_holdout_paired.png`, `fig6_holdout_solver_choices.png`. Per-instance holdout results (predictions, choices, recorded
outcomes, costs): `outputs/holdout_instance_results.csv`.

### Demo (illustrative, not a result)

The demo instance is fixed by rule (the first held-out instance id in sorted order, `{demo['instance_id']}`);
it was not chosen for its outcome. From features alone the selector recommends **`{demo['recommended_solver']}`**
(predicted PAR10 {f1(demo['ranking'][0]['predicted_par10'])} s). The reveal step then shows the recorded runs: {reveal['verdict']}
**This is a poor recommendation** (and the largest single loss against the SBS in the holdout, {f2(hold['failure_analysis']['worst_losses_vs_sbs'][0]['difference_vs_sbs'])} s),
shown on purpose because it is what the rule produced. In PAR10 terms it is small next to a single timeout.

## Extended search and the optional GPU experiment (added after the protocol result)

**What this is, and what it is not.** After the result above was frozen and scored, a wider search was added on request (the request: a more
accurate model that can also be trained on a GPU in Colab). It is a separate opt-in command (`python solvermatch.py extend`, notebook step 10) and never rewrites the protocol's
frozen file or results. **Fold 10 had already been scored once, so everything selected here is a post-hoc selection: the holdout result above
remains the headline.** The extended selection rule, the seeds and the output folder (`outputs/extended/`, with its own
`extended_frozen_selection.json`) are fixed before the post-hoc stage runs, and that stage refuses to run unless the primary holdout result exists.

**Search (DEVELOPMENT: folds 1-9 only, pooled out-of-fold, feature-cost-aware PAR10, mean over seeds {', '.join(str(x) for x in ext_fz['seeds'])}).** The four protocol
candidates plus six: a 300-tree forest, a forest with 300 trees that sees half of the features per split (`mf05`), Extra Trees, boosting with
half the learning rate and twice the iterations, the average of a forest and a boosting model, and a *hurdle* model (predicted solve probability
× predicted runtime-if-solved + (1 − probability) × penalty). Candidates that do not depend on the seed are fitted once.

| Rank | Candidate | Mean val PAR10 (s) | Range over seeds | Solved (mean) | Gap to VBS closed | Fit time per fit (s) |
|---|---|---|---|---|---|---|
{ext_rows}

* **Winner:** `{echosen}` ({f2(et['val_par10'])} s, {pct(et['val_relative_reduction_vs_sbs_pct'])} below the SBS) against the best protocol candidate `{best_prim}`
  under the same averaging ({f2(ec[best_prim]['val_par10'])} s): **{f2(ext_gain)} s lower ({pct(100 * ext_gain / ec[best_prim]['val_par10'])})**, about
  {ext_solved_gain:.1f} more solved instances out of {dev['n_decisions']}. Seed noise does not explain it: its worst seed
  ({f2(et['val_par10_max_over_seeds'])} s) is below the best of five other seeds for the protocol forest ({f2(rf10_range[0])} s). The same candidate wins with the same score
  under the older library stack (`outputs/sensitivity.json`: forests and Extra Trees reproduce across the two stacks, boosting does not).
* **Caveats.** Ten candidates were compared on the same development folds, so the winner's score is optimistic (a winner's curse), and no
  interval for the development difference was computed. The comparison is exploratory evidence, not a test.

**Post-hoc second look at fold 10 (POST-HOC, not an untouched test).** `{echosen}` was refit on folds 1-9 and replayed once on the same {n} instances
(`outputs/extended/posthoc_holdout_metrics.json`, labelled in the file):

| Policy | Mean PAR10 (s) | Solved |
|---|---|---|
| Frozen protocol selector `{chosen}` (the headline) | {f2(pv['primary_selector_mean_par10'])} | {pv['solved_primary']}/{n} |
| Post-hoc selector `{echosen}` | {f2(pv['posthoc_selector_mean_par10'])} | {pv['solved_posthoc']}/{n} |

The difference is {pv['difference_posthoc_minus_primary']:+.2f} s PAR10 ({pv['paired']['a_cheaper']} instances cheaper, {pv['paired']['a_costlier']} costlier, {pv['paired']['tied']} tied;
approximate paired bootstrap interval of the difference [{f2(pv['bootstrap']['mean_diff_ci'][0])}, {f2(pv['bootstrap']['mean_diff_ci'][1])}] s, which includes zero). **The wider search
did not move the holdout result.** That is also what to expect: the development gain is about {ext_solved_gain:.1f} solved instances in {dev['n_decisions']}, which
scales to roughly {ext_expected_holdout_instances:.1f} instance in an {n}-instance fold, so this holdout could not have shown it. "No measurable change" is what the data support; it is neither
evidence of a benefit nor of harm.

**Optional XGBoost / GPU experiment.** `--with-xgboost cpu|cuda` adds two XGBoost candidates (per-solver gradient boosting, installed through
`requirements-gpu.txt`). What was and was not measured:

| Candidate (run on CPU, development folds 1-9) | Mean val PAR10 (s) | Range over seeds | Solved (mean) | Fit time per fit (s) |
|---|---|---|---|---|
{xgb_rows}

* Neither XGBoost candidate beats `{echosen}` on development ({f2(et['val_par10'])} s), and `{echosen}` fits in {et['fit_seconds_mean_per_fit']:.2f} s per fit on the CPU. The
  models are small ({dev['n_decisions']} development rows, {obs['n_features']} features, {obs['n_solvers']} solvers), so there is no reason to expect a GPU to improve accuracy, and
  scikit-learn's forests and boosting (the protocol's models) have no GPU path. **Whether `cuda` is faster has not been measured.**
* **The `cuda` path was never executed on GPU hardware** (this environment has no GPU: `accelerator.nvidia_smi` is null in `outputs/extended/extended_run_metadata.json`). It is code-reviewed and
  its failure mode is tested: XGBoost silently falls back to the CPU when it cannot find a GPU, which would have mislabelled a CPU run as a GPU run, so the
  device actually used is verified before and after every fit and the run stops with a clear message otherwise. Trained models are switched to CPU
  inference before saving, so bundles stay portable.
* Run time: `extend` took {ext_wc['total_so_far']:.0f} s on {meta['environment']['logical_cpus']} CPUs (the protocol's `run` takes {wc['total_so_far']:.0f} s); the XGBoost experiment run on its own took
  {xgb_meta['wall_clock_seconds']['total_so_far']:.0f} s.

## Mixed and negative findings

* **The gain rests on {dec['selector_solved_where_sbs_failed']['n']} instances.** {dec['selector_solved_where_sbs_failed']['n']} of {n} instances account for
  {f2(-dec['selector_solved_where_sbs_failed']['mean_par10_contribution'])} of the {f2(-vs['absolute_change_par10_selector_minus_sbs'])} s mean PAR10 reduction ({pct(100 * share)}); the other
  {dec['all_other_instances']['n']} instances contribute {f2(dec['all_other_instances']['mean_par10_contribution'])} s. Moving a single holdout instance between "solved quickly" and "timed out" changes the holdout mean PAR10 by about
  {f2(per_instance)} s ({pct(100 * per_instance / (sbs['mean_par10'] - sel['mean_par10']))} of the selector's advantage).
* **The selector is not uniformly better.** It is costlier than the SBS on {pair['a_costlier']} of {pair['n']} instances: {same_costlier} only because it paid
  feature overhead for the same solver (small amounts, {f2(same['total_cost_difference_seconds'])} s in total), {dpair['a_costlier']} because it picked a slower solver
  (those cost {f2(dpair['total_lost_by_a'])} s in total). It left {fa['avoidable_selector_timeouts_vbs_solves']} avoidable timeout
  (`{fa['avoidable_timeout_cases'][0]['instance_id'].split('/')[-1]}`: it chose `{fa['avoidable_timeout_cases'][0]['selected']}`, which timed out, while
  `{fa['avoidable_timeout_cases'][0]['vbs']}` solved it in {f2(fa['avoidable_timeout_cases'][0]['vbs_cost'])} s).
* **The holdout gain is smaller than the development gain** ({pct(vs['relative_reduction_pct'])} vs {pct(best['val_relative_reduction_vs_sbs_pct'])} relative;
  {f2(-vs['absolute_change_par10_selector_minus_sbs'])} s vs {f2(dsbs['mean_par10'] - best['val_par10'])} s absolute). Fold 10 has more unsolvable instances
  ({fa['all_solvers_failed_instances']}/{n} = {pct(100 * hold_fail_rate)} against {pct(100 * dev_fail_rate)} in development), which add the same
  {f2(fa['irreducible_par10_floor_from_all_fail_instances'])} s PAR10 floor to every policy and shrink relative differences, and a smaller
  SBS-to-VBS gap ({f2(hold_gap_dev_gap[1])} s against {f2(hold_gap_dev_gap[0])} s); the share of that gap the selector closes is similar
  ({pct(vs['gap_closed_to_vbs_pct'])} vs {pct(best['val_gap_closed_to_vbs_pct'])}). Development numbers are pooled over three validation partitions
  and were used to pick the model, so they carry selection effects; the holdout is the cleaner estimate but a single, small fold.
* **The model choice is fragile.** The development spread between the four candidates ({f1(spread)} s PAR10) is smaller than the
  spread of the chosen forest across random seeds alone ({f1(rf10_range[0])} to {f1(rf10_range[1])} s over seeds 1-5, development folds only;
  it was picked in {seeds['choices'][chosen]} of {len(seeds['runs'])} seeds). Histogram boosting is seed-independent but
  library-version dependent: with an older stack (numpy {old['libraries']['numpy']}, pandas {old['libraries']['pandas']}, scikit-learn
  {old['libraries']['sklearn']}) the development ranking changes, the frozen choice becomes `{old['frozen_choice']}`, and the holdout result is
  {f2(old['holdout']['selector_par10'])} s PAR10 ({pct(old['holdout']['relative_reduction_vs_sbs_pct'])} below the SBS, {old['holdout']['selector_solved']}/{n} solved;
  approximate interval {pct(old['holdout']['bootstrap_relative_reduction_ci_pct'][0])} to {pct(old['holdout']['bootstrap_relative_reduction_ci_pct'][1])}). The headline above is the
  pre-declared primary run (`requirements-lock.txt`), not the better of the two. Details: `outputs/sensitivity.json`.
* **Not a test on new families.** All {hold['family_descriptive']['holdout_instances_from_families_seen_in_development']} holdout instances come from benchmark families that also appear in
  development folds. The claim is about held-out instances of this benchmark, not about unseen families or other MaxSAT suites.
* **Feature overhead never decided an outcome here.** No recorded `ok` run plus its feature cost exceeds the cutoff in this snapshot (largest feature cost
  {f2(audit['feature_cost_summary_seconds']['max'])} s; largest `ok` runtime {f2(audit['max_ok_runtime_seconds'])} s), so the "overhead pushes a success past the cutoff" rule is exercised only by hand-calculated unit tests and a labelled what-if in
  the notebook, not by real data.
* **The wider search did not improve the holdout.** The best development candidate (`{echosen}`) looked clearly better on folds 1-9 but is within
  {f2(abs(pv['difference_posthoc_minus_primary']))} s PAR10 of the frozen model on the post-hoc fold-10 look (an interval that includes zero); the holdout is too small and too
  close to the oracle ({f2(ext_post['policies']['selector']['mean_par10'] - vbs['mean_par10'])} s above the VBS) to resolve a development gain of this size. Fold 10 is no longer untouched for the extended selection.
* **No GPU benefit is claimed.** The only GPU-capable family (XGBoost) did not beat the CPU winner on development, and its `cuda` path has not been run on a GPU.

## Verification

Environment for all verification below: **a local clean-virtualenv CPU run on Linux, Python {lib['python']} (not Google Colab).**

| Check | Result |
|---|---|
| Unit tests (`python -m pytest -q tests`), primary stack, XGBoost not installed | {prim['passed']} passed, {prim['skipped']} skipped (the two XGBoost tests) of {prim['tests']}, in {prim['wall_clock_seconds']} s |
| Unit tests, primary stack with XGBoost {withx['libraries']['xgboost-cpu']} (CPU build) installed | {withx['passed']}/{withx['tests']} passed |
| Unit tests, older stack (numpy {older['libraries']['numpy']}, pandas {older['libraries']['pandas']}, scikit-learn {older['libraries']['scikit-learn']}) | {older['passed']} passed, {older['skipped']} skipped of {older['tests']} (`{older['pytest_summary_line']}`) |
| Independent recomputation from raw ARFF (`scripts/verify_outputs.py`, stdlib only: SBS, VBS, PAR10 per policy, paired counts, development out-of-fold scores, hand cases, schema, bundle hash, CLI reproduction of the demo, and the extended search: seed-mean ranking, the chosen candidate's out-of-fold score and the post-hoc costs recomputed from raw runtimes) | {ver['n_checks'] - ver['n_failed']}/{ver['n_checks']} checks passed |
| Same checks on the outputs of the isolated notebook run, plus {ver_cmp['n_checks'] - ver['n_checks']} notebook-vs-CLI comparisons | {ver_cmp['n_checks'] - ver_cmp['n_failed']}/{ver_cmp['n_checks']} checks passed |
| Notebook executed end to end in an empty temporary directory, standard CPU, no project files | {nb_exec['wall_clock_seconds_including_download']} s including download, no error outputs |
| Bundle save and reload reproduces all {infer['n_rows_compared']} holdout recommendations and costs | yes |
| Slide deck ({n_slides} slides, speaker notes on every slide) rendered to PDF with LibreOffice and inspected slide by slide for overflow and overlap | done; not opened in PowerPoint |

Hand-calculated PAR10 cases (success, timeout, a success pushed past the cutoff by feature overhead, exact boundary, all-fail,
SBS/VBS) are unit tests in `tests/test_solvermatch.py`. Leakage checks include a test in which poisoned holdout outcomes leave
every development result identical. The notebook embeds the repository module byte for byte (hash recorded in
`outputs/run_metadata.json`), so the notebook and `python solvermatch.py` share one prediction implementation.

## Hardware, timing and reproducibility

| | |
|---|---|
| Machine | {meta['environment']['cpu_model']}, {meta['environment']['logical_cpus']} logical CPUs, no accelerator |
| OS / Python | {meta['environment']['platform']} / {lib['python']} |
| Libraries | numpy {lib['numpy']}, pandas {lib['pandas']}, scikit-learn {lib['sklearn']}, scipy {lib['scipy']}, joblib {lib['joblib']}, matplotlib {lib['matplotlib']}, pyyaml {lib['yaml']} |
| Command | `{meta['command']}` (cold download cache) |
| Seed / workers | {meta['seed']} / at most {meta['max_cpu_workers']} |
| Data revision | `{meta['data_revision']}` (six files hash-checked; hashes in `outputs/audit_summary.json`) |
| Wall clock, `run` | {wc['total_so_far']:.1f} s total: load and audit {wc['load_and_audit']:.1f} s, development CV {wc['development_cv']:.1f} s, holdout refit and replay {wc['holdout_refit_and_replay']:.2f} s, bundle save/reload {wc['bundle_save_reload']:.2f} s, figures {wc['figures']:.1f} s |
| Wall clock, `extend --posthoc-holdout` | {ext_wc['total_so_far']:.1f} s total: wider development search {ext_wc['extended_development_cv']:.1f} s, post-hoc refit and replay {ext_wc['extended_holdout_refit_and_replay']:.2f} s |
| Wall clock, notebook | {nb_exec['wall_clock_seconds_including_download']} s including download |
| Bundle | {bundle_meta['bundle_file']}, {infer['bundle_bytes'] / 1024:.0f} KiB, sha256 `{infer['bundle_sha256'][:16]}…`; single-row inference median {infer['inference_latency']['single_row_ms_median']:.1f} ms |

Results can differ with other library versions (see above). To reproduce the recorded numbers, install the versions in
`requirements-lock.txt` on a Python version that provides them. Re-running with the same versions on this machine
reproduced identical metrics and a byte-identical `frozen_selection.json`.

### Disclosures about the process

* A reduced-budget smoke run (`--smoke`, plumbing check only) executed the holdout stage once before the full run, and a log line
  from it showed an improvement over the SBS. Its numbers were discarded and nothing in the protocol, candidates or
  selection rule was changed because of it; smoke mode now suppresses holdout numbers. The reported holdout result comes
  only from the full run, whose configuration was frozen from development folds first.
* The benchmark-family label used for reporting was corrected after the first full run (it initially used a sub-folder
  name); this changed labels only, not any metric.
* The sensitivity runs (older library stack, seed check) were run after the primary result was frozen and did not change it.
* The extended search was added after the primary result existed and was scored, at the project owner's request. Its selection used only folds 1-9;
  the post-hoc fold-10 look was taken once, after the extended selection was written, and its candidate list was not edited afterwards. The candidate list
  itself was written after the primary fold-10 score was known (it was not tuned on fold 10, but its author knew the protocol selector's holdout result), and the
  development search was run and inspected on its own before the post-hoc stage was ever executed.
* While testing the optional `cuda` path on a machine without a GPU, XGBoost 3.x ran the "cuda" candidates on the CPU without an error. The extension
  therefore checks the device the booster actually used and stops otherwise (unit-tested); no result in this repository came from the unchecked version.

## Known limits

* **Replay, not live solving.** Outcomes are the benchmark's recorded runs (one repetition each). Solver nondeterminism, other
  hardware and the cost of building the features for a new instance are not modelled; the solver versions are those recorded in the
  benchmark, not necessarily current ones.
* **Small data.** {obs['n_instances']} instances in total, {n} in the final holdout, with {hold['failure_analysis']['all_solvers_failed_instances']} unsolvable ones that no selector can help. Intervals are wide.
* **Censored targets.** Timeouts enter the regression as the 21,000 s penalty, so predicted values are not runtimes and the
  RMSE-type metrics are only diagnostics.
* **Seven of the 37 features are constant on the development folds** ({', '.join(f'`{x}`' for x in eda['constant_features_in_development'][:3])}, …),
  consistent with unit soft-clause weights in this snapshot; trees ignore them.
* **Single holdout split.** The result is one official fold, not a cross-validated estimate of the whole benchmark.
* **Extended-search selections are exploratory.** More candidates compared on the same development folds inflate the winner's score, and fold 10 has already been used once.
  A cleaner test would need data the project has not seen (other folds of a different scenario or new instances).
* **Feature cost** is the recorded cost of the `group_basics` step on the benchmark's machine, not the cost of running a feature extractor
  on your instance.

## File map

| Path | Purpose |
|---|---|
| `solvermatch.py` | Single module: ARFF parsing, audit, split, scoring, models, bundle, figures, CLI (`run`, `audit`, `extend`, `recommend`, `reveal`) |
| `Algorithm_Selection_MAXSAT_Colab.ipynb` | Executed Colab notebook (writes the module in 14 annotated section cells; outputs kept) |
| `Algorithm_Selection_MAXSAT.pptx` | Presentation with speaker notes (built from `outputs/`) |
| `REPORT.md`, `SolverMatch_Report.docx`, `SolverMatch_Report.pdf` | The detailed technical report (Markdown source, Word and PDF), generated from `outputs/` by `scripts/build_report.py` and `scripts/export_report.py` |
| `requirements.txt`, `requirements-dev.txt`, `requirements-lock.txt`, `requirements-gpu.txt` | Minimal, development, exact pinned, and optional XGBoost dependencies |
| `tests/test_solvermatch.py` | Unit and real-data tests |
| `scripts/` | `verify_outputs.py` (independent recomputation), `build_notebook.py`, `execute_notebook.py`, `build_readme.py`, `build_report.py`, `export_report.py`, `build_deck.py`, `record_tests.py`, `summarize_sensitivity.py` |
| `outputs/audit_summary.json`, `split_manifest.csv/.json` | Data audit and the frozen split |
| `outputs/eda_development.json`, `feature_summary_development.csv` | Development-only exploration |
| `outputs/development_candidates.csv`, `development_oof_decisions.csv`, `development_metrics.json` | Development results (selection evidence) |
| `outputs/frozen_selection.json` | Selection frozen before the holdout was scored |
| `outputs/holdout_metrics.json`, `holdout_policy_summary.csv`, `holdout_instance_results.csv` | Final holdout results and per-instance comparison |
| `outputs/selector_bundle.joblib`, `selector_bundle.meta.json`, `inference_check.json` | Deployable pipeline, ordered schema and version metadata, reload check |
| `outputs/demo_recommendation.json`, `demo_reveal.json` | Demo recommendation and (separate) ground-truth reveal |
| `outputs/run_metadata.json`, `sensitivity.json`, `test_report.json`, `verification*.json` | Environment, timing, sensitivity, test and verification records |
| `outputs/extended/` | Opt-in wider search: candidate table, per-seed scores, chosen candidate's out-of-fold decisions, its own frozen file, the labelled post-hoc fold-10 result and per-instance costs, run metadata (the 7 MB `extended_selector_bundle.joblib` is git-ignored; `extend --posthoc-holdout` recreates it) |
| `outputs/extended_xgboost_cpu/` | The same search with the two XGBoost candidates on CPU (development only) |
| `outputs/figures/` | Six PNG figures |

## Future work

Beyond this benchmark: unseen benchmark families, multiple repetitions, richer features and a cheaper or learned feature-extraction
budget, uncertainty-aware or censoring-aware models, and live solver runs. **Codeforces optimization problems** are a possible later
application of the same idea (choose among heuristics or solvers per problem), but they are not part of this project: they would need
separate contest data (problems, candidate solvers with measured outcomes, and features) and retraining; nothing here transfers
without it.

## Licence and attribution

The ASlib data and the solver results belong to their original authors; this repository does not redistribute them. No licence has been
chosen for the project code yet; add one before reusing it outside coursework.
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote README.md ({len(readme.splitlines())} lines)")


if __name__ == "__main__":
    main()
