#!/usr/bin/env python3
"""Generate the detailed technical report ``REPORT.md`` from the measured artifacts in ``outputs/``.

Every number is read from a JSON/CSV artifact written by ``solvermatch.py`` or by the verification scripts; nothing is
typed in by hand. Qualitative statements ("lower", "wider than", "includes zero") are guarded by assertions, so the build
fails instead of printing a sentence the numbers do not support.

    python scripts/build_report.py            # writes REPORT.md
    python scripts/export_report.py           # REPORT.md -> .docx and .pdf (needs pandoc, python-docx, LibreOffice)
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
DATA_URL = "https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS"


def J(path: str | Path) -> dict:
    return json.loads((OUT / path).read_text(encoding="utf-8"))


def rows_of(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def f0(x: float) -> str:
    return f"{x:,.0f}"


def f1(x: float) -> str:
    return f"{x:,.1f}"


def f2(x: float) -> str:
    return f"{x:,.2f}"


def pct(x: float) -> str:
    return f"{x:.1f}%"


def table(header: list[str], rows: list[list], align: list[str] | None = None) -> str:
    """Pipe table. The dash counts of the separator row are proportional to the content width of each column:
    pandoc uses them as relative column widths when it converts the table to Word."""
    align = align or ["l"] + ["r"] * (len(header) - 1)
    cells = [[str(c) for c in r] for r in rows]
    widths = []
    for j, h in enumerate(header):
        def eff(c: str) -> float:
            return len(c.replace("`", "")) * (1.25 if "`" in c else 1.0)
        word = max([eff(w) for c in [h] + [r[j] for r in cells] for w in c.split()] or [3])
        body = max([eff(r[j]) for r in cells] or [3])
        widths.append(int(max(7, min(word, 24) * 1.5 + 2, min(body, 36) + 2)))
    sep = [("-" * (w - 1) + ":") if a == "r" else (":" + "-" * (w - 1)) for a, w in zip(align, widths)]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in cells]
    return "\n".join(lines)


def short(instance_id: str) -> str:
    return instance_id.split("/", 1)[1] if "/" in instance_id else instance_id


def main() -> None:
    audit, dev, hold = J("audit_summary.json"), J("development_metrics.json"), J("holdout_metrics.json")
    frozen, meta, sens = J("frozen_selection.json"), J("run_metadata.json"), J("sensitivity.json")
    eda, infer = J("eda_development.json"), J("inference_check.json")
    demo, reveal = J("demo_recommendation.json"), J("demo_reveal.json")
    ver, ver_cmp, tests = J("verification.json"), J("verification_compare_notebook_run.json"), J("test_report.json")
    bundle, split = J("selector_bundle.meta.json"), J("split_manifest.json")
    nb = json.loads((ROOT / "Algorithm_Selection_MAXSAT_Colab.ipynb").read_text(encoding="utf-8"))
    nb_exec = nb["metadata"]["solvermatch_execution"]
    n_cells = len(nb["cells"])
    EXT, XGB = OUT / "extended", OUT / "extended_xgboost_cpu"
    efz = json.loads((EXT / "extended_frozen_selection.json").read_text(encoding="utf-8"))
    emeta = json.loads((EXT / "extended_run_metadata.json").read_text(encoding="utf-8"))
    post = json.loads((EXT / "posthoc_holdout_metrics.json").read_text(encoding="utf-8"))
    xmeta = json.loads((XGB / "extended_run_metadata.json").read_text(encoding="utf-8"))
    ec = {r["candidate"]: {k: (float(v) if k not in ("candidate", "family", "label", "params", "seed_dependent") else v)
                           for k, v in r.items()} for r in rows_of(EXT / "extended_candidates.csv")}
    xc = {r["candidate"]: r for r in rows_of(XGB / "extended_candidates.csv")}
    with zipfile.ZipFile(ROOT / "Algorithm_Selection_MAXSAT.pptx") as zf:
        n_slides = len([x for x in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", x)])

    # ---- numbers -------------------------------------------------------------------------------------------
    obs = audit["snapshot_observed"]
    cutoff = obs["cutoff_seconds"]
    penalty = 10 * cutoff
    chosen = hold["chosen_config"]["name"]
    P = hold["policies"]
    sbs, sel, vbs, sel_so = P["sbs"], P["selector"], P["vbs"], P["selector_solver_only"]
    vs, boot = hold["vs_sbs"], hold["vs_sbs"]["bootstrap"]
    fa, dec = hold["failure_analysis"], hold["failure_analysis"]["decomposition_of_mean_paired_difference"]
    pair, dpair, same = vs["paired"], vs["different_solver_than_sbs_paired"], vs["same_solver_as_sbs"]
    dsbs, dvbs = dev["references"]["sbs"], dev["references"]["vbs"]
    cand = {c["candidate"]: c for c in dev["candidates"]}
    best = cand[chosen]
    n, nd = hold["n_instances"], dev["n_decisions"]
    lib = meta["environment"]["libraries"]
    wc = meta["wall_clock_seconds"]
    seeds = sens["development_seed_check"]
    old = sens["older_library_stack_run"]
    old_ext = sens["older_library_stack_extended_search"]
    vals = [c["val_par10"] for c in dev["candidates"]]
    spread = max(vals) - min(vals)
    rf10_range = seeds["val_par10_range_over_seeds"][chosen]
    sel_counts = hold["selection_counts"]
    share = dec["selector_solved_where_sbs_failed"]["mean_par10_contribution"] / vs["absolute_change_par10_selector_minus_sbs"]
    runs = {r["label"]: r for r in tests["runs"]}
    prim_t, older_t, withx_t = runs["primary_stack"], runs["older_stack"], runs["primary_stack_with_xgboost"]
    hold_fail_rate = fa["all_solvers_failed_instances"] / n
    dev_fail_rate = eda["instances_no_solver_succeeds"] / nd
    cost_same_solver_costlier = pair["a_costlier"] - dpair["a_costlier"]
    per_instance = penalty / n
    echosen = efz["chosen"]["name"]
    prim_names = [c["candidate"] for c in dev["candidates"]]
    best_prim = min(prim_names, key=lambda k: (ec[k]["val_par10"], ec[k]["order"]))
    et = ec[echosen]
    ext_gain = ec[best_prim]["val_par10"] - et["val_par10"]
    solved_gain = et["val_solved_mean"] - ec[best_prim]["val_solved_mean"]
    expected_holdout = solved_gain / nd * n
    pv = post["vs_primary_selector"]
    xg = sorted(k for k in xc if k.startswith("xgb"))
    ext_wc = emeta["wall_clock_seconds"]

    # ---- guards: every qualitative sentence below is backed by these -------------------------------------------
    assert chosen == frozen["chosen"]["name"] == dev["chosen"]["name"]
    assert sel["mean_par10"] < sbs["mean_par10"] and sel["solved"] > sbs["solved"] and vbs["mean_par10"] < sel["mean_par10"]
    assert boot["mean_diff_ci"][1] < 0 < boot["relative_reduction_ci_pct"][0]
    assert share > 0.9 and dec["selector_solved_where_sbs_failed"]["n"] == fa["selector_solved_where_sbs_failed"] == 5
    assert fa["feature_overhead_pushed_a_success_past_cutoff"] == 0 and fa["fallbacks_to_sbs"] == 0
    assert fa["selector_failed_where_sbs_solved"] == 0 and fa["hypothetical_feature_costs_used"] == 0
    assert hold["family_descriptive"]["holdout_instances_from_families_seen_in_development"] == n
    assert vs["relative_reduction_pct"] < best["val_relative_reduction_vs_sbs_pct"]
    assert rf10_range[1] - rf10_range[0] > spread and seeds["choices"][chosen] < len(seeds["runs"])
    assert old["frozen_choice"] != chosen
    assert all(c["gap_val_minus_train"] > 0 for c in dev["candidates"])
    assert hold_fail_rate > dev_fail_rate and (sbs["mean_par10"] - vbs["mean_par10"]) < (dsbs["mean_par10"] - dvbs["mean_par10"])
    assert audit["ok_runs_where_runtime_plus_feature_cost_exceeds_cutoff"] == 0 and audit["all_hard_checks_passed"] is True
    assert infer["reload_reproduces_all_holdout_recommendations_and_costs"] is True
    assert ver["n_failed"] == 0 and ver_cmp["n_failed"] == 0
    assert all(r["failures"] == 0 and r["errors"] == 0 for r in tests["runs"])
    assert reveal["best_observed_solver"] != reveal["recommended_solver"]
    assert echosen != chosen and "POST-HOC" in post["label"] and efz["holdout_opened_for_this_selection"] is False
    assert ext_gain > 0 and et["val_par10"] == min(r["val_par10"] for r in ec.values())
    assert et["val_par10_max_over_seeds"] < rf10_range[0] and expected_holdout < 1.0
    assert pv["primary_selector_mean_par10"] == sel["mean_par10"] and pv["bootstrap"]["mean_diff_ci"][0] < 0 < pv["bootstrap"]["mean_diff_ci"][1]
    assert old_ext["chosen"] == echosen and sens["primary_stack_extended_search"]["chosen"] == echosen
    assert sorted(xg) == ["xgb_depth4_lr05_cpu", "xgb_depth6_lr03_cpu"] and all(float(xc[k]["val_par10"]) > et["val_par10"] for k in xg)
    assert emeta["accelerator"]["nvidia_smi"] is None
    assert withx_t["skipped"] == 0 and prim_t["skipped"] == 2

    # ---- tables ----------------------------------------------------------------------------------------------
    solver_rows = [[f"`{s['solver']}`", f"{s['solved']}/{s['n']}", pct(100 * s["solved_rate"]), f2(s["mean_par10"]),
                    f2(s["median_runtime_when_solved"]), s["unique_best_instances"], s["tied_best_instances"]] for s in eda["solvers"]]
    families = audit["families"]
    family_rows = [[f"`{k}`", v] for k, v in families.items()]
    cand_rows = [[f"`{c['candidate']}`" + (" **(chosen)**" if c["candidate"] == chosen else ""), f2(c["val_par10"]),
                  f"{c['val_solved']}/{c['val_n']}", f2(c["train_par10"]), f1(c["gap_val_minus_train"]),
                  pct(c["val_relative_reduction_vs_sbs_pct"]), pct(c["val_gap_closed_to_vbs_pct"])] for c in dev["candidates"]]
    cand_rows2 = [[f"`{c['candidate']}`", c["label"], f1(c["val_rmse"]), f1(c["val_mae"]), f"{c['fit_seconds_mean']:.2f}"] for c in dev["candidates"]]
    seed_rows = [[s["seed"], f"`{s['chosen']}`"] + [f2(s["val_par10"][k]) for k in prim_names] for s in seeds["runs"]]
    pol_rows = [
        [f"SBS `{hold['sbs_solver']}`", f2(sbs["mean_par10"]), f"{sbs['solved']}/{n}", pct(100 * sbs["solved_rate"]), f"{sbs['median_time_solved']:.2f}", "0.00"],
        ["Selector (pays feature cost)", f2(sel["mean_par10"]), f"{sel['solved']}/{n}", pct(100 * sel["solved_rate"]), f"{sel['median_time_solved']:.2f}", f2(sel["overhead_total_seconds"])],
        ["Selector, solver time only (sensitivity)", f2(sel_so["mean_par10"]), f"{sel_so['solved']}/{n}", pct(100 * sel_so["solved_rate"]), f"{sel_so['median_time_solved']:.2f}", "0.00"],
        ["VBS oracle (retrospective)", f2(vbs["mean_par10"]), f"{vbs['solved']}/{n}", pct(100 * vbs["solved_rate"]), f"{vbs['median_time_solved']:.2f}", "0.00"]]
    choice_rows = [[f"`{s}`", sel_counts["selector_chose_all_instances"][s], sel_counts["selector_chose_on_solvable"][s],
                    sel_counts["oracle_unique_best"][s], sel_counts["oracle_tied_best"][s]] for s in sel_counts["selector_chose_all_instances"]]
    fam_rows = [[f"`{r['family']}`", r["n"], f2(r["sbs_par10"]), f2(r["selector_par10"]), f2(r["vbs_par10"])]
                for r in hold["family_descriptive"]["rows"]]

    def case_rows(cases: list[dict]) -> list[list]:
        return [[f"`{short(c['instance_id'])}`", f"`{c['selected']}` ({c['selected_status']})", f2(c["selector_cost"]),
                 f2(c["sbs_cost"]), f"`{c['vbs']}` ({f2(c['vbs_cost'])} s)", f"{c['difference_vs_sbs']:+,.2f}"] for c in cases]

    case_head = ["Instance (benchmark path)", "Selected (outcome)", "Selector cost (s)", "SBS cost (s)", "Oracle solver (cost)", "Selector − SBS (s)"]
    case_align = ["l", "l", "r", "r", "l", "r"]

    ext_rank_rows = [[rank, f"`{r['candidate']}`" + (" **(chosen)**" if r["candidate"] == echosen else "") + (" (protocol)" if r["candidate"] in prim_names else ""),
                      f2(r["val_par10"]), f"{f1(r['val_par10_min_over_seeds'])} to {f1(r['val_par10_max_over_seeds'])}",
                      f"{r['val_solved_mean']:.1f}/{int(r['val_n'])}", pct(r["val_gap_closed_to_vbs_pct"]),
                      f"{r['fit_seconds_mean_per_fit']:.2f}"]
                     for rank, r in enumerate(sorted(ec.values(), key=lambda r: (round(r["val_par10"], 6), r["order"])), 1)]
    xgb_rows = [[f"`{k}`", f2(float(xc[k]["val_par10"])), f"{f1(float(xc[k]['val_min_over_seeds'] if 'val_min_over_seeds' in xc[k] else xc[k]['val_par10_min_over_seeds']))} to "
                 f"{f1(float(xc[k]['val_par10_max_over_seeds']))}", f"{float(xc[k]['val_solved_mean']):.1f}/{int(float(xc[k]['val_n']))}",
                 f"{float(xc[k]['fit_seconds_mean_per_fit']):.2f}"] for k in xg]
    feature_groups = ", ".join(f"`{x}`" for x in audit["feature_allowlist"])
    fsum = {r["feature"]: r for r in rows_of(OUT / "feature_summary_development.csv")}
    unit_w = ("soft_mean", "soft_min", "soft_max")
    assert all(float(fsum[k]["min"]) == float(fsum[k]["max"]) == 1.0 for k in unit_w) and float(fsum["soft_std"]["max"]) == 0.0
    forest_gap = max(abs(old["development_validation_par10"][k] - cand[k]["val_par10"]) for k in ("rf_depth6_leaf8", "rf_depth10_leaf4"))
    hgb_gap = max(abs(old["development_validation_par10"][k] - cand[k]["val_par10"]) for k in ("hgb_leaves8_leaf20", "hgb_leaves12_leaf12"))
    assert forest_gap < 0.05 < 10 < hgb_gap
    assert fa["worst_losses_vs_sbs"][0]["instance_id"] == demo["instance_id"]
    holdout_rows = rows_of(OUT / "holdout_instance_results.csv")
    assert len(holdout_rows) == n
    audit_rows = [[i, c["name"], "pass" if c["passed"] else "FAIL", str(c["detail"]).replace("|", "/")[:90]] for i, c in enumerate(audit["checks"], 1)]
    feat_rows = [[i, f"`{k}`", f"{float(fsum[k]['min']):,.4g}", f"{float(fsum[k]['median']):,.4g}", f"{float(fsum[k]['max']):,.4g}",
                  int(float(fsum[k]["n_unique"])), pct(100 * float(fsum[k]["share_zero"]))] for i, k in enumerate(audit["feature_allowlist"], 1)]
    inst_rows = [[i, f"`{short(r['instance_id'])}`", f"`{r['selector_solver']}` ({r['selector_status']})", f2(float(r["selector_cost"])),
                  f2(float(r["sbs_cost"])), f"`{r['vbs_solver']}`" if r["vbs_status"] == "ok" else "none solves",
                  f"{float(r['selector_minus_sbs']):+,.2f}"] for i, r in enumerate(holdout_rows, 1)]

    R: list[str] = []
    add = R.append

    # =========================================================================================================
    add(f"""# SolverMatch: Learning to Choose the Best MaxSAT Solver

**Technical report: algorithm selection by regression on the ASlib scenario MAXSAT12-PMS (standard CPU)**

| | |
|:----|:----------------|
| Code, notebook, outputs | [{REPO}]({REPO}) |
| Software version | SolverMatch {meta['solvermatch_version']} (module SHA-256 `{meta['solvermatch_py_sha256'][:16]}…`) |
| Data | ASlib `MAXSAT12-PMS`, pinned commit `{audit['source']['pinned_revision']}` |
| Run environment | {meta['environment']['cpu_model']}, {meta['environment']['logical_cpus']} logical CPUs, Python {lib['python']}, no accelerator |
| Seed | {meta['seed']} |

*Every number in this report is read from the measured artifacts in `outputs/` (listed in Section 14). Results are labelled
**DEVELOPMENT** (folds 1-9, used for model selection), **FINAL HOLDOUT** (fold 10, scored once with the frozen model),
**POST-HOC** (a later, clearly separate look) or **ILLUSTRATIVE** (a single example). All scores are replays of recorded
benchmark runs; no solver was executed.*

## Contents

1. Abstract
2. Introduction
3. Background and terminology
4. Data and exploratory analysis
5. Method
6. Development results (model selection)
7. Final holdout results
8. Illustrative demo
9. Extended search and the optional GPU experiment (post-hoc)
10. Deployment: model bundle, command line and notebook
11. Verification and testing
12. Discussion: what the results mean, mixed and negative findings, threats to validity
13. Process disclosures
14. Reproducing the work, and the file map
15. Future work, including Codeforces
16. References
17. Appendix A: the {len(audit['checks'])} data-audit checks
18. Appendix B: the {obs['n_features']} model inputs
19. Appendix C: every holdout instance

## 1. Abstract

Partial MaxSAT solvers differ widely in which instances they solve quickly, so a portfolio of solvers plus a rule that picks
one per instance can beat any single solver. We ask whether a lightweight regression model, using only the {obs['n_features']} precomputed
structural features of an instance, can pick a solver that lowers timeout-penalised runtime (PAR10) relative to always running the best
fixed solver (the Single Best Solver, SBS). The model predicts a penalised cost for each of {obs['n_solvers']} solvers and recommends the cheapest.
On ASlib `MAXSAT12-PMS` ({obs['n_instances']} instances, {obs['n_runs']:,} recorded runs, cutoff {f0(cutoff)} s) the official fold 10 ({n} instances)
was locked as the final holdout before any modelling; four configurations were compared on folds 1-9 by out-of-fold, feature-cost-aware PAR10;
the winner (a random forest) was frozen and scored once.

**On the final holdout** the selector reaches a mean PAR10 of **{f2(sel['mean_par10'])} s** against **{f2(sbs['mean_par10'])} s** for the SBS, a relative
reduction of **{pct(vs['relative_reduction_pct'])}** (approximate paired-bootstrap 95% interval {pct(boot['relative_reduction_ci_pct'][0])} to {pct(boot['relative_reduction_ci_pct'][1])}),
and it solves {sel['solved']}/{n} instances against {sbs['solved']}/{n}. The oracle (VBS) reaches {f2(vbs['mean_par10'])} s ({vbs['solved']}/{n}). The selector closes
{pct(vs['gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap. **The improvement is concentrated in {dec['selector_solved_where_sbs_failed']['n']} instances** where the SBS timed out and the
selector found a solver that finishes ({pct(100 * share)} of the PAR10 reduction); {fa['all_solvers_failed_instances']} of the {n} holdout instances are unsolvable by every solver. The model choice is a
near-tie among four candidates and changes with the scikit-learn version (an older stack freezes a different model and gives a {pct(old['holdout']['relative_reduction_vs_sbs_pct'])} reduction).
A later, opt-in wider search found a candidate that is better on the development folds ({f2(et['val_par10'])} against {f2(ec[best_prim]['val_par10'])} s) but is
indistinguishable from the frozen model on a labelled post-hoc second look at fold 10 ({f2(pv['posthoc_selector_mean_par10'])} against {f2(pv['primary_selector_mean_par10'])} s).
A GPU is not part of the method and no GPU benefit is claimed.

### 1.1 Findings at a glance

{table(['Question', 'Answer (measured)', 'Label'], [
    ['Does the selector beat the best fixed solver on unseen data?', f"Yes on this fold: PAR10 {f2(sel['mean_par10'])} s against {f2(sbs['mean_par10'])} s ({pct(vs['relative_reduction_pct'])} lower), {sel['solved']}/{n} against {sbs['solved']}/{n} solved", 'FINAL HOLDOUT'],
    ['How sure is that?', f"Approximate interval {pct(boot['relative_reduction_ci_pct'][0])} to {pct(boot['relative_reduction_ci_pct'][1])}; one fold of {n} instances; probably too narrow", 'FINAL HOLDOUT'],
    ['Where does the gain come from?', f"{dec['selector_solved_where_sbs_failed']['n']} instances where the SBS timed out ({pct(100 * share)} of the reduction)", 'FINAL HOLDOUT'],
    ['How close to the oracle?', f"{pct(vs['gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap closed; oracle {f2(vbs['mean_par10'])} s", 'FINAL HOLDOUT'],
    ['Does the feature cost matter?', f"{f2(sel['overhead_total_seconds'])} s in total; {f2(hold['solver_only_vs_sbs']['overhead_effect_on_par10'])} s of mean PAR10", 'FINAL HOLDOUT'],
    ['Is the chosen model clearly the best of the four?', f"No: four candidates within {f1(spread)} s; an older library stack picks another", 'DEVELOPMENT'],
    ['Did the wider search help?', f"Better on development ({f2(et['val_par10'])} against {f2(ec[best_prim]['val_par10'])} s), no measurable change on fold 10 ({pv['difference_posthoc_minus_primary']:+.2f} s)", 'DEVELOPMENT, POST-HOC'],
    ['Does a GPU help?', 'Not measured; the cuda path was never run on a GPU', 'not measured']], ['l', 'l', 'l'])}

## 2. Introduction

### 2.1 The problem

A Partial MaxSAT instance consists of *hard* clauses that every solution must satisfy and *soft* clauses of which as many as possible
should be satisfied. Several complete solvers exist, and their performance is complementary: one solver may finish an instance in a
fraction of a second while another runs into the time limit on the same instance, and the ordering reverses on a different instance.
Running every solver in parallel is expensive. Running one fixed solver wastes the complementarity. *Algorithm selection* chooses a
solver per instance from cheap-to-compute instance features.

### 2.2 Research question

> Can a lightweight model use the structure of an unseen Partial MaxSAT instance to pick a solver that lowers timeout-penalised
> runtime (PAR10) compared with always using the best fixed solver?

### 2.3 What this report contributes

* A leakage-controlled, reproducible implementation of regression-based algorithm selection on `MAXSAT12-PMS`, running on a standard
  CPU in about {wc['total_so_far']:.0f} s (`python solvermatch.py run`) and in a Colab notebook.
* A pre-registered-style protocol: the final fold is locked first, the model is chosen on out-of-fold development scores and frozen in a
  hashed file before the holdout is opened, and the holdout stage refuses to run without that file.
* An evaluation that charges the learned policy its feature-extraction cost, keeps instances no solver can solve, and reports paired
  differences, where the policy wins and loses, and sensitivity to library versions and seeds.
* An opt-in extension (wider search, optional XGBoost/GPU path) kept strictly separate from, and labelled as post-hoc relative to,
  the protocol result.

### 2.4 Scope

The semester project covers MAXSAT only. Codeforces-style optimisation is described as future work (Section 15): it needs separate
contest data and retraining and nothing here transfers to it without that.

## 3. Background and terminology

| Term | Meaning in this report |
|:----|:----------------|
| Instance | One Partial MaxSAT problem file (`.wcnf`). |
| Solver / algorithm | One of the {obs['n_solvers']} recorded solvers: {', '.join(f'`{s}`' for s in audit['solver_order_for_ties'])}. |
| Feature | One of the {obs['n_features']} numeric structural properties of an instance, computed once by the benchmark's `group_basics` step. |
| Cutoff | The time limit per run: {f0(cutoff)} s. |
| PAR10 | Penalised average runtime with factor 10. A successful run costs its runtime in seconds; an unsuccessful run costs 10 × cutoff = {f0(penalty)} s. Lower is better. |
| SBS | *Single Best Solver*: the one fixed solver with the lowest mean PAR10 on the training data (selected inside each training split here). The practical baseline. |
| VBS | *Virtual Best Solver*: the best observed solver per instance. A retrospective oracle that cannot be deployed; an optimistic reference. |
| Feature overhead | The recorded cost of computing the features. The learned policy pays it; the SBS and VBS do not. |
| Replay | Scoring a decision by looking up the recorded run of the chosen solver instead of running it. It is not a live solver trial. |
| Censoring | A timed-out run's true completion time is unknown (it is only known to exceed the cutoff). The {f0(penalty)} s penalty is an evaluation convention, not a measured time. |
| Out-of-fold | A prediction made by a model that did not see that instance during fitting. |

Because the regression target mixes real runtimes with a large penalty, predicted values are *expected PAR10 costs*, not predicted runtimes.
Accuracy of the winner label alone is not used to judge the system, because near-tied solvers have interchangeable costs.

## 4. Data and exploratory analysis

### 4.1 Source and integrity

The data are the ASlib scenario `MAXSAT12-PMS` ([{DATA_URL}]({DATA_URL})), pinned to commit `{audit['source']['pinned_revision']}`.
Only six small files are fetched (about {sum(f['bytes'] for f in audit['files'].values()) / 1e6:.1f} MB in total): `description.txt`, `feature_values.arff`,
`algorithm_runs.arff`, `feature_runstatus.arff`, `feature_costs.arff` and `cv.arff`. Each file's SHA-256 is verified against the recorded value
(`outputs/audit_summary.json`). The data are not redistributed in the repository; downloads are cached locally.

### 4.2 Audit

A strict ARFF parser (column names come from the file headers; `?` becomes a missing value) feeds an audit with {len(audit['checks'])} checks, all of which
{'passed' if audit['all_hard_checks_passed'] else 'did not pass'}. They cover key uniqueness for every table, identical instance sets across the five tables, one fold per
instance, complete instance × solver coverage, finite non-negative runtimes, that `ok` runs finish within the cutoff, that non-`ok` runs record
runtime = cutoff (censoring), that feature extraction succeeded for every instance, and agreement with the documented snapshot.
**A missing run is never silently converted into a timeout**; it would stop the audit.

| Quantity | Observed |
|:----|:----------------|
| Instances | {obs['n_instances']} |
| Structural features | {obs['n_features']} |
| Solvers | {obs['n_solvers']} |
| Recorded runs (one repetition) | {obs['n_runs']:,} ({obs['n_ok_runs']:,} `ok`, {obs['n_unsuccessful_runs']:,} `timeout`) |
| Instances solved by no solver | {obs['n_all_fail_instances']} (kept in every evaluation) |
| Cutoff | {f0(cutoff)} s |
| Official folds | {obs['n_folds']} (sizes {', '.join(str(v) for v in audit['fold_sizes'].values())}) |
| Missing or infinite feature cells | {audit['feature_missing_cells']} / {audit['feature_infinite_cells']} |
| Longest `ok` runtime | {f2(audit['max_ok_runtime_seconds'])} s |
| `ok` runs whose runtime plus feature cost exceeds the cutoff | {audit['ok_runs_where_runtime_plus_feature_cost_exceeds_cutoff']} |

### 4.3 Solvers (development folds 1-9, n = {eda['n_instances']})

{table(['Solver', 'Solved', 'Solved rate', 'Mean PAR10 (s)', 'Median time when solved (s)', 'Uniquely fastest on', 'Tied fastest on'], solver_rows)}

*Exploration used only the development folds.* Every one of the six solvers is the strictly fastest on some instances
({eda['instances_with_a_unique_best_solver']} instances have a unique best solver, {eda['instances_with_tied_best_solvers']} have tied best solvers and
{eda['instances_no_solver_succeeds']} are solved by none). Of the {eda['solvable_instances']} solvable instances, the SBS (`{eda['dev_sbs_all_development']}`) is *not* a best
solver on {eda['solvable_instances_where_sbs_is_not_a_best_solver']}. This complementarity is what makes selection worthwhile; it is the necessary condition, not
proof that a model can exploit it. Figure 1 shows each solver's success rate and mean PAR10.

![Figure 1 (DEVELOPMENT, folds 1-9): solver outcomes](outputs/figures/fig1_solver_outcomes_development.png)

### 4.4 Instance families

The {obs['n_instances']} instances come from {len(families)} benchmark families. Families are spread across all ten official folds, so fold 10 contains
families that also occur in folds 1-9 (all {hold['family_descriptive']['holdout_instances_from_families_seen_in_development']} holdout instances come from families seen in development).
The result therefore speaks to held-out *instances of this benchmark*, not to unseen families.

{table(['Family', 'Instances (all folds)'], family_rows)}

### 4.5 Features

The {obs['n_features']} model inputs, in schema order, are {feature_groups}. By their names they are
clause/variable counts, soft-clause weight statistics (`soft_*`), variable-clause-graph degree statistics (`vcg_*`),
positive/negative-literal ratio statistics (`pnr_*`), clause-length proportions (`unary`, `binary`, `trinary`) and Horn-clause statistics (`horn*`).
{len(eda['constant_features_in_development'])} of the {obs['n_features']} features never vary on the development folds
({', '.join(f'`{x}`' for x in eda['constant_features_in_development'])}). On those folds every soft clause has weight 1 (`soft_min` = `soft_max` = `soft_mean` = 1 and `soft_std` = 0), which is why the weight statistics carry no information here;
tree models ignore constant inputs. Appendix B lists all {obs['n_features']} inputs with their development-fold ranges. Feature extraction is the `group_basics` step with a {audit['features_cutoff_time']} s feature cutoff; its recorded cost is small
(mean {f2(audit['feature_cost_summary_seconds']['mean'])} s, median {f2(audit['feature_cost_summary_seconds']['50%'])} s, maximum {f2(audit['feature_cost_summary_seconds']['max'])} s).

![Figure 2 (DEVELOPMENT): two instances whose best solvers differ](outputs/figures/fig2_feature_examples_development.png)

## 5. Method

### 5.1 Inputs and leakage controls

Model inputs are restricted to the {obs['n_features']} structural features named in `description.txt` (an *allow-list*). Instance ids, repetitions, benchmark
families, folds, run statuses, solver runtimes and feature costs are used only for joining, splitting, reporting and scoring; they are never model inputs
(a unit test checks that none of these appears among the model's columns, and the saved bundle verifies the schema). All preprocessing is fitted inside the
training partition it is used for.

### 5.2 Split

* **Locked holdout:** official fold 10 ({split['n_holdout']} instances) is written to a hashed split manifest (`{split['manifest_sha256'][:16]}…`) before any modelling.
* **Development:** folds 1-9 ({split['n_development']} instances) are grouped into three partitions by `(fold − 1) mod 3` (sizes {', '.join(str(v) for v in split['partition_sizes'].values())}). Each partition is
  predicted once by a model fitted on the other two, giving {nd} out-of-fold decisions per policy. All rows of an instance stay together.

### 5.3 Target

For each instance and solver the target is the *raw PAR10 cost*: the recorded runtime if the run succeeded within the cutoff, otherwise {f0(penalty)} s. No log transform is applied.
Predictions are clipped to [0, {f0(penalty)}] s.

### 5.4 Models (four fixed candidates)

{table(['Candidate', 'Model', 'Settings'], [
    ['`rf_depth6_leaf8`', 'Random forest (one multi-output forest for all six costs)', '96 trees, max_depth 6, min_samples_leaf 8'],
    ['`rf_depth10_leaf4`', 'Random forest', '96 trees, max_depth 10, min_samples_leaf 4'],
    ['`hgb_leaves8_leaf20`', 'Histogram gradient boosting (one regressor per solver)', '65 iterations, learning rate 0.10, max_leaf_nodes 8, min_samples_leaf 20, no early stopping'],
    ['`hgb_leaves12_leaf12`', 'Histogram gradient boosting', '65 iterations, learning rate 0.10, max_leaf_nodes 12, min_samples_leaf 12, no early stopping']], ['l', 'l', 'l'])}

The search is deliberately small (two settings per family) so that it can be listed, fixed in advance and repeated quickly. Median imputation with
missing-value indicators is fitted inside each training partition. Parallelism is capped at {meta['max_cpu_workers']} workers and seed {meta['seed']} is used throughout.

### 5.5 Decision rule and fallback

The selector recommends the solver with the lowest predicted cost. Ties go to the solver with the lower training PAR10, then to the solver name. If fewer than half
of the {obs['n_features']} features are usable (or extraction failed), the policy falls back to the training-selected SBS. The fallback never triggered on the holdout.

### 5.6 Scoring by replay

For an instance *i*, chosen solver *s*, recorded runtime *t*(*i*,*s*), status, and feature cost *c*(*i*):

* **Fixed solver (SBS) and oracle (VBS):** cost = *t* if the run succeeded (status `ok`), otherwise {f0(penalty)} s. No feature cost.
* **Learned policy:** the run counts as solved only if it succeeded **and** *t* + *c* ≤ {f0(cutoff)} s; then cost = *t* + *c*, otherwise {f0(penalty)} s (the feature cost is *not* stacked on the penalty).
* **Relative reduction versus the SBS:** 100 × (PAR10<sub>SBS</sub> − PAR10<sub>selector</sub>) / PAR10<sub>SBS</sub>; positive favours the selector.

Worked cases (unit tests and an independent stdlib recomputation check them): a 100 s success with 0.05 s of features costs 100.05 s; a timeout costs {f0(penalty)} s; a
2,095 s success plus 10 s of features exceeds the cutoff and costs {f0(penalty)} s for the learned policy, but 2,095 s for a fixed solver with no overhead; 2,090 s + 10 s sits exactly on the
budget and counts as solved. In this snapshot no real `ok` run is pushed past the cutoff by its feature cost, so that rule is exercised by unit tests and a labelled what-if only.

### 5.7 Model selection and freezing

Among the four candidates the one with the lowest pooled out-of-fold, feature-cost-aware PAR10 on folds 1-9 is chosen; exact ties go to the lower-capacity candidate. The choice is written to
`outputs/frozen_selection.json` together with the split-manifest hash (`holdout_opened: false`). The holdout stage refuses to run if that file is missing or refers to a different split.
Only after that is the chosen configuration refit on all {split['n_development']} development instances (with the SBS re-selected on the same instances) and replayed once on fold 10.

### 5.8 Statistics

Paired differences use the identical {n} instances for both policies. The bootstrap is a percentile bootstrap over instances (paired, {boot['resamples']:,} resamples, seed {boot['seed']}). It is **approximate and conditional on this single split**;
instances from the same family are correlated, so instance-level resampling understates uncertainty and the nominal {boot['nominal_coverage']:.0%} coverage is not guaranteed.
Train-versus-validation PAR10 is used to diagnose over- and under-fitting; RMSE and MAE of the penalised target are secondary diagnostics only because the target is censored.

### 5.9 Compute budget and reproducibility

Downloads are cached; the search is small; CPU parallelism is bounded; the seed and dependency versions are recorded; wall-clock time is measured per stage. The full pipeline took
{wc['total_so_far']:.1f} s on {meta['environment']['logical_cpus']} logical CPUs with a cold download cache (load and audit {wc['load_and_audit']:.1f} s, development cross-validation {wc['development_cv']:.1f} s, holdout refit and replay {wc['holdout_refit_and_replay']:.2f} s,
bundle save and reload {wc['bundle_save_reload']:.2f} s, figures {wc['figures']:.1f} s). No GPU or TPU is used.

## 6. Development results (model selection)

*DEVELOPMENT: pooled out-of-fold predictions on folds 1-9 ({nd} decisions per policy). This is selection evidence, not a final result.*

| Policy | Mean PAR10 (s) | Solved |
|---|---:|---:|
| SBS (selected inside each training split: `{dsbs['per_partition_sbs']['0']}` in all three) | {f2(dsbs['mean_par10'])} | {dsbs['solved']}/{nd} |
| VBS oracle (retrospective) | {f2(dvbs['mean_par10'])} | {dvbs['solved']}/{nd} |

{table(['Candidate', 'Val PAR10 (s)', 'Solved', 'Train PAR10 (s)', 'Val − train (s)', 'Reduction vs SBS', 'Gap to VBS closed'], cand_rows)}

{table(['Candidate', 'Model', 'Val RMSE (s)', 'Val MAE (s)', 'Fit time per fit (s)'], cand_rows2, ['l', 'l', 'r', 'r', 'r'])}

![Figure 3 (DEVELOPMENT): model selection](outputs/figures/fig3_model_selection_development.png)

**Reading the table.**

* All four candidates beat the SBS out of fold. `{chosen}` was chosen ({pct(best['val_relative_reduction_vs_sbs_pct'])} below the SBS, {pct(best['val_gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap closed).
* **The four candidates are a near-tie:** they lie within {f1(spread)} s PAR10 of each other, and `{chosen}` won by {f1(sorted(vals)[1] - sorted(vals)[0])} s over the runner-up.
* **Over-fitting:** validation PAR10 is higher than training PAR10 for every candidate (gaps {f1(min(c['gap_val_minus_train'] for c in dev['candidates']))} to {f1(max(c['gap_val_minus_train'] for c in dev['candidates']))} s), so some over-fitting is present. The deeper forest has a larger gap than the shallow one
  but still validates better, i.e. the shallow forest is closer to under-fitting for this signal. Training PAR10 is measured on the rows each model was fitted on (pooled over the three fits), so it is optimistic by construction.
* Out-of-fold RMSE is large in absolute terms (thousands of penalised seconds) because the target contains {f0(penalty)} s penalties; this is why policy PAR10, not RMSE, drives the choice.

### 6.1 Sensitivity to the random seed (development folds only)

After freezing, the four candidates were re-scored on the development folds with seeds {', '.join(str(s['seed']) for s in seeds['runs'])} (the holdout was not read). Boosting is deterministic here; only the forests move.

{table(['Seed', 'Chosen'] + [f'`{k}`' for k in prim_names], seed_rows, ['r', 'l'] + ['r'] * 4)}

The chosen forest's validation PAR10 ranges from {f1(rf10_range[0])} to {f1(rf10_range[1])} s over these seeds, a wider range than the {f1(spread)} s between the four candidates at seed {meta['seed']}, and `{chosen}` is selected under {seeds['choices'][chosen]} of {len(seeds['runs'])} seeds.
**The choice among these four is therefore not statistically meaningful; it should be read as one reasonable member of a near-tie.**

### 6.2 Sensitivity to the library stack

The whole protocol was repeated in an older stack (numpy {old['libraries']['numpy']}, pandas {old['libraries']['pandas']}, scikit-learn {old['libraries']['sklearn']}). The two forests reproduce to within {forest_gap:.2f} s of PAR10, but histogram boosting does not (it moves by up to {hgb_gap:.1f} s), so the development ranking changes
and the frozen choice becomes `{old['frozen_choice']}`. Under that stack the holdout result is {f2(old['holdout']['selector_par10'])} s PAR10 ({pct(old['holdout']['relative_reduction_vs_sbs_pct'])} below the SBS, {old['holdout']['selector_solved']}/{n} solved; approximate interval
{pct(old['holdout']['bootstrap_relative_reduction_ci_pct'][0])} to {pct(old['holdout']['bootstrap_relative_reduction_ci_pct'][1])}). The headline of this report is the pre-declared primary run (`requirements-lock.txt`), not the better of the two.

## 7. Final holdout results

*FINAL HOLDOUT: official fold 10, {n} instances. The frozen configuration `{chosen}` was refit on folds 1-9 and scored once.*

{table(['Policy', 'Mean PAR10 (s)', 'Solved', 'Solved rate', 'Median time when solved (s)', 'Feature overhead, total (s)'], pol_rows)}

![Figure 4 (FINAL HOLDOUT): mean PAR10 and solved count](outputs/figures/fig4_holdout_comparison.png)

**Headline.** Relative to the SBS the selector changes mean PAR10 by **{f2(vs['absolute_change_par10_selector_minus_sbs'])} s** ({pct(vs['relative_reduction_pct'])} relative reduction) and solves **{vs['solved_difference']} more instances**;
it closes {pct(vs['gap_closed_to_vbs_pct'])} of the SBS-to-VBS gap (development: {pct(best['val_gap_closed_to_vbs_pct'])}). The approximate paired bootstrap interval ({boot['resamples']:,} resamples, seed {boot['seed']}) is
[{f1(boot['mean_diff_ci'][0])}, {f1(boot['mean_diff_ci'][1])}] s for the mean difference and [{pct(boot['relative_reduction_ci_pct'][0])}, {pct(boot['relative_reduction_ci_pct'][1])}] for the relative reduction; it is conditional on this split and probably too narrow
because of within-family correlation. The regret against the oracle is {f2(hold['vs_vbs']['mean_regret_par10'])} s PAR10.

**Feature overhead.** The selector pays {f2(sel['overhead_total_seconds'])} s of feature extraction in total over {n} instances, i.e. {f2(hold['solver_only_vs_sbs']['overhead_effect_on_par10'])} s of mean PAR10. Scored on solver time alone it reaches
{f2(sel_so['mean_par10'])} s ({pct(hold['solver_only_vs_sbs']['relative_reduction_pct'])} below the SBS), so the overhead does not drive the result. It never turned a success into a failure.

### 7.1 Paired analysis against the SBS

Over the {pair['n']} identical instances the selector is cheaper on **{pair['a_cheaper']}**, costlier on **{pair['a_costlier']}** and tied on **{pair['tied']}**. It picked the SBS's own solver on {same['n']} instances; there the only
difference is {f2(same['total_cost_difference_seconds'])} s of feature overhead in total (it is costlier on {cost_same_solver_costlier} of them for that reason alone). On the other {dpair['n']} instances it is cheaper {dpair['a_cheaper']} times, costlier {dpair['a_costlier']} times and tied {dpair['tied']} times, saving
{f2(dpair['total_saved_by_a'])} s and losing {f2(dpair['total_lost_by_a'])} s in total. The savings are dominated by timeouts avoided, each valued at the {f0(penalty)} s penalty.

![Figure 5 (FINAL HOLDOUT): paired comparison](outputs/figures/fig5_holdout_paired.png)

### 7.2 Where the improvement comes from

{table(['Group', 'Instances', 'Contribution to the mean paired difference (s)'], [
    ['SBS timed out, selector solved', dec['selector_solved_where_sbs_failed']['n'], f2(dec['selector_solved_where_sbs_failed']['mean_par10_contribution'])],
    ['All other instances', dec['all_other_instances']['n'], f2(dec['all_other_instances']['mean_par10_contribution'])],
    ['Total (selector − SBS)', pair['n'], f2(vs['absolute_change_par10_selector_minus_sbs'])]])}

The {dec['selector_solved_where_sbs_failed']['n']} instances where the SBS failed and the selector succeeded account for **{pct(100 * share)}** of the improvement. Moving one holdout instance between "solved quickly" and "timed out" changes the holdout
mean PAR10 by about {f2(per_instance)} s ({pct(100 * per_instance / (sbs['mean_par10'] - sel['mean_par10']))} of the selector's advantage). **This is the most important caveat of the result.**

### 7.3 Failure analysis

* {fa['all_solvers_failed_instances']} of the {n} holdout instances ({pct(100 * hold_fail_rate)}; development: {pct(100 * dev_fail_rate)}) are solved by no solver. Every policy pays {f0(penalty)} s on them, an irreducible floor of {f2(fa['irreducible_par10_floor_from_all_fail_instances'])} s mean PAR10.
* The selector leaves {fa['selector_unsolved']} instances unsolved: {fa['all_solvers_failed_instances']} unsolvable ones and **{fa['avoidable_selector_timeouts_vbs_solves']} avoidable timeout** (an instance that some solver solves). The SBS solves none of the avoidable cases either.
* The selector never timed out where the SBS succeeded ({fa['selector_failed_where_sbs_solved']} cases), and the SBS fallback never triggered ({fa['fallbacks_to_sbs']}).

Avoidable timeouts (solvable by some solver, missed by the selector):

{table(case_head, case_rows(fa['avoidable_timeout_cases']), case_align)}

Largest losses against the SBS (the first row is the demo instance of Section 8):

{table(case_head, case_rows(fa['worst_losses_vs_sbs']), case_align)}

Largest savings against the SBS:

{table(case_head, case_rows(fa['largest_savings_vs_sbs']), case_align)}

### 7.4 Which solvers were chosen

{table(['Solver', f'Chosen (all {n})', f"Chosen ({sel_counts['solvable_instances']} solvable)", 'Uniquely fastest (oracle)', 'Tied fastest (oracle)'], choice_rows)}

The oracle columns count only the {sel_counts['solvable_instances']} instances that some solver solves ({sel_counts['no_solver_succeeds']} are unsolvable). The selector spreads its choices over all six solvers rather than collapsing onto the SBS.

![Figure 6 (FINAL HOLDOUT): solver choices](outputs/figures/fig6_holdout_solver_choices.png)

### 7.5 Regression diagnostics and families

On the holdout the penalised-cost predictions have RMSE {f1(hold['regression_diagnostics_holdout']['rmse'])} s and MAE {f1(hold['regression_diagnostics_holdout']['mae'])} s. These are large because the target is bimodal (small runtimes versus a {f0(penalty)} s penalty);
the model is useful for *ranking* solvers per instance, not for predicting runtimes. By family (**descriptive only**: groups are tiny and were not used for selection):

{table(['Family', 'Holdout instances', 'SBS PAR10 (s)', 'Selector PAR10 (s)', 'VBS PAR10 (s)'], fam_rows)}

### 7.6 Why the holdout gain is smaller than the development gain

The relative reduction is {pct(vs['relative_reduction_pct'])} on the holdout against {pct(best['val_relative_reduction_vs_sbs_pct'])} on development ({f2(-vs['absolute_change_par10_selector_minus_sbs'])} s against {f2(dsbs['mean_par10'] - best['val_par10'])} s absolute).
Three reasons are visible in the data: fold 10 has proportionally more unsolvable instances ({pct(100 * hold_fail_rate)} against {pct(100 * dev_fail_rate)}), which add the same floor to every policy and shrink relative differences; its SBS-to-VBS gap is smaller
({f2(sbs['mean_par10'] - vbs['mean_par10'])} s against {f2(dsbs['mean_par10'] - dvbs['mean_par10'])} s); and the development numbers were used to pick the model and are pooled over three partitions, so they carry selection effects. The *share of the gap closed* is similar
({pct(vs['gap_closed_to_vbs_pct'])} against {pct(best['val_gap_closed_to_vbs_pct'])}). The holdout is the cleaner estimate, but it is a single fold of {n} instances.

## 8. Illustrative demo

*ILLUSTRATIVE (one holdout instance, not a result).* The demo instance is fixed by rule before any outcome is read: the first held-out instance id in sorted order, `{demo['instance_id']}`.
**Step 1 (recommend, features only):** from its 37 feature values the selector ranks the solvers by predicted PAR10 and recommends `{demo['recommended_solver']}`.

{table(['Rank', 'Solver', 'Predicted PAR10 (s)'], [[r['rank'], f"`{r['solver']}`", f2(r['predicted_par10'])] for r in demo['ranking']], ['r', 'l', 'r'])}

**Step 2 (reveal, a separate step that reads the recorded runs):** {reveal['verdict']}

{table(['Solver', 'Status', 'Recorded runtime (s)', 'Recorded PAR10 cost (s)', 'Predicted PAR10 (s)'], [[f"`{o['solver']}`", o['status'], f2(o['runtime_seconds']), f2(o['recorded_par10_cost']), f2(o['predicted_par10'])] for o in reveal['observed']], ['l', 'l', 'r', 'r', 'r'])}

**This is a poor recommendation** ({reveal['recommended_solver']} took {f2(reveal['recommended_cost_with_feature_overhead'])} s while `{reveal['best_observed_solver']}` needed {f2(reveal['best_observed_cost'])} s), and it is the largest single loss against the SBS in the holdout. It is shown on purpose because it
is what the fixed rule produced. In PAR10 terms it is small next to one timeout ({f0(penalty)} s). The recommendation path and the reveal path are separate functions, and the command-line and notebook recommendations are identical (checked).

## 9. Extended search and the optional GPU experiment (post-hoc)

### 9.1 What this is, and what it is not

After the protocol result was frozen and scored, a wider search was added on request (a more accurate model that can also be trained on a GPU in Colab). It is a separate opt-in command (`python solvermatch.py extend`, notebook step 10) that never rewrites the protocol's frozen file or results.
**Fold 10 had already been scored once, so everything selected here is a post-hoc selection. The holdout result in Section 7 remains the headline.** The extended selection rule, seeds and output folder (`outputs/extended/`, with its own `extended_frozen_selection.json`) are fixed before the post-hoc stage runs,
and that stage refuses to run unless the protocol's holdout result exists.

### 9.2 Development-only search

*DEVELOPMENT (extended): folds 1-9 only, pooled out-of-fold, feature-cost-aware PAR10, mean over seeds {', '.join(str(x) for x in efz['seeds'])}; fold 10 is not read.* The four protocol candidates plus six more: a 300-tree forest, a 300-tree forest that sees half of the features per split,
Extra Trees, boosting with half the learning rate and twice the iterations, the average of a forest and a boosting model, and a *hurdle* model (predicted probability of solving × predicted runtime-if-solved + (1 − probability) × penalty). Candidates whose fit does not depend on the seed are fitted once.

{table(['Rank', 'Candidate', 'Mean val PAR10 (s)', 'Range over seeds', 'Solved (mean)', 'Gap to VBS closed', 'Fit time per fit (s)'], ext_rank_rows, ['r', 'l', 'r', 'r', 'r', 'r', 'r'])}

* **Winner:** `{echosen}` ({f2(et['val_par10'])} s, {pct(et['val_relative_reduction_vs_sbs_pct'])} below the SBS) against the best protocol candidate `{best_prim}` under the same averaging ({f2(ec[best_prim]['val_par10'])} s): **{f2(ext_gain)} s lower ({pct(100 * ext_gain / ec[best_prim]['val_par10'])})**, about {solved_gain:.1f} more solved instances out of {nd}.
  Seed noise does not explain it: the winner's worst seed ({f2(et['val_par10_max_over_seeds'])} s) is below the best of the five check seeds of Section 6.1 for the protocol forest ({f2(rf10_range[0])} s). Under the older library stack the same candidate wins with the same score ({f2(old_ext['ranking'][0]['val_par10'])} s).
* **Caveats:** ten candidates were compared on the same development folds, so the winner's score is optimistic (a winner's curse); no interval for the development difference was computed. The comparison is exploratory evidence, not a test.

### 9.3 Post-hoc second look at fold 10

*POST-HOC SECOND LOOK (not an untouched test).* `{echosen}` was refit on folds 1-9 and replayed once on the same {n} instances (`outputs/extended/posthoc_holdout_metrics.json`, labelled in the file):

{table(['Policy', 'Mean PAR10 (s)', 'Solved'], [[f"Frozen protocol selector `{chosen}` (the headline)", f2(pv['primary_selector_mean_par10']), f"{pv['solved_primary']}/{n}"],
                                               [f"Post-hoc selector `{echosen}`", f2(pv['posthoc_selector_mean_par10']), f"{pv['solved_posthoc']}/{n}"],
                                               [f"SBS `{hold['sbs_solver']}`", f2(sbs['mean_par10']), f"{sbs['solved']}/{n}"],
                                               ["VBS oracle", f2(vbs['mean_par10']), f"{vbs['solved']}/{n}"]])}

The difference is {pv['difference_posthoc_minus_primary']:+.2f} s PAR10 ({pv['paired']['a_cheaper']} instances cheaper, {pv['paired']['a_costlier']} costlier, {pv['paired']['tied']} tied; approximate paired bootstrap interval of the difference
[{f2(pv['bootstrap']['mean_diff_ci'][0])}, {f2(pv['bootstrap']['mean_diff_ci'][1])}] s, which includes zero). **The wider search did not move the holdout result.** That is also what to expect: the development gain is about {solved_gain:.1f} solved instances in {nd}, which scales to roughly
{expected_holdout:.1f} instance in an {n}-instance fold, so this holdout could not have shown it. "No measurable change" is what the data support; it is neither evidence of a benefit nor of harm.

### 9.4 The optional XGBoost / GPU experiment

`--with-xgboost cpu|cuda` adds two per-solver XGBoost candidates (installed through `requirements-gpu.txt`). What was and was not measured:

{table(['Candidate (run on CPU, development folds 1-9)', 'Mean val PAR10 (s)', 'Range over seeds', 'Solved (mean)', 'Fit time per fit (s)'], xgb_rows, ['l', 'r', 'r', 'r', 'r'])}

* Neither XGBoost candidate beats `{echosen}` on development ({f2(et['val_par10'])} s), which fits in {et['fit_seconds_mean_per_fit']:.2f} s per fit on the CPU. The models are small ({nd} development rows, {obs['n_features']} features, {obs['n_solvers']} solvers), so there is no reason to expect a GPU to improve accuracy, and scikit-learn's
  forests and boosting (the protocol's models) have no GPU path. **Whether `cuda` is faster has not been measured.**
* **The `cuda` path was never executed on GPU hardware** (this environment has no GPU: `accelerator.nvidia_smi` is null in `outputs/extended/extended_run_metadata.json`). Testing it without a GPU exposed a hazard: XGBoost 3.x silently trains on the CPU when asked for `cuda` and no GPU is found, which would have
  mislabelled a CPU run as a GPU run. The code therefore reads back the device the booster actually used, before the run and after every fit, and stops with a clear message otherwise (unit-tested). Trained XGBoost models are switched to CPU inference before saving, so bundles stay portable.
* Run time: `extend` took {ext_wc['total_so_far']:.0f} s on {meta['environment']['logical_cpus']} CPUs (the protocol's `run` takes {wc['total_so_far']:.0f} s); the XGBoost experiment run on its own took {xmeta['wall_clock_seconds']['total_so_far']:.0f} s.

## 10. Deployment: model bundle, command line and notebook

**Bundle.** `outputs/selector_bundle.joblib` ({infer['bundle_bytes'] / 1024:.0f} KiB, SHA-256 `{infer['bundle_sha256'][:16]}…`) stores the fitted imputer, the regressors, the ordered feature schema ({bundle['schema']['n_features']} names, dtype {bundle['schema']['dtype']}, missing marker NaN),
the solver order, the tie order, the training-selected SBS (`{bundle['training_sbs']}`), the cutoff and penalty, the usable-feature threshold ({bundle['min_feature_fraction']:.0%}), the chosen configuration, the number of training rows and a hash of the training-instance list, the data revision, the hashes of the frozen selection and split manifest, and the library versions used for training; a `.meta.json` sidecar carries the same information and the bundle hash.
Inference reorders features to the saved schema and rejects unknown names, duplicate columns, wrong lengths and non-numeric values with a clear error; features that are merely missing are imputed (training medians) as long as at least {bundle['min_feature_fraction']:.0%} of the {bundle['schema']['n_features']} remain, and below that the recommendation falls back to the training-selected SBS and says so. Reloading the bundle reproduces all {infer['n_rows_compared']} holdout recommendations and predicted costs exactly.
*Security note:* joblib files are pickles; only load bundles you trust (the sidecar hash helps).

**Latency.** Single-row inference takes a median {infer['inference_latency']['single_row_ms_median']:.1f} ms (95th percentile {infer['inference_latency']['single_row_ms_p95']:.1f} ms, {infer['inference_latency']['single_row_calls']} calls) and a batch of {infer['inference_latency']['batch_rows']} rows a median {infer['inference_latency']['batch_ms_median']:.1f} ms on this machine.
The replay itself excludes inference latency.

**One implementation.** The same `SolverSelector.recommend` logic backs the Python API, the command line (`python solvermatch.py recommend|reveal`) and the Colab notebook. The notebook ({n_cells} cells) writes the module in 14 annotated section cells and checks its SHA-256 before importing it,
so notebook and repository share one prediction implementation (a test rebuilds the module from the notebook cells byte for byte). The notebook was executed end to end in an empty temporary directory on a standard CPU in {nb_exec['wall_clock_seconds_including_download']} s including the download, with no error outputs;
**it has not been opened in Google Colab by the author of this report.**

## 11. Verification and testing

| Check | Result |
|:----|:----------------|
| Unit tests, primary stack (numpy {prim_t['libraries']['numpy']}, pandas {prim_t['libraries']['pandas']}, scikit-learn {prim_t['libraries']['scikit-learn']}), XGBoost not installed | {prim_t['passed']} passed, {prim_t['skipped']} skipped (the two XGBoost tests) of {prim_t['tests']} |
| Unit tests, primary stack with XGBoost {withx_t['libraries']['xgboost-cpu']} (CPU build) | {withx_t['passed']}/{withx_t['tests']} passed |
| Unit tests, older stack (numpy {older_t['libraries']['numpy']}, pandas {older_t['libraries']['pandas']}, scikit-learn {older_t['libraries']['scikit-learn']}) | {older_t['passed']} passed, {older_t['skipped']} skipped of {older_t['tests']} |
| Independent recomputation from the raw ARFF files (`scripts/verify_outputs.py`, standard library only) | {ver['n_checks'] - ver['n_failed']}/{ver['n_checks']} checks passed |
| Same checks on the isolated notebook run plus {ver_cmp['n_checks'] - ver['n_checks']} notebook-versus-command-line comparisons | {ver_cmp['n_checks'] - ver_cmp['n_failed']}/{ver_cmp['n_checks']} checks passed |
| Bundle save and reload | reproduces all {infer['n_rows_compared']} holdout recommendations and costs |
| Slide deck ({n_slides} slides, speaker notes on every slide) | rendered to PDF with LibreOffice and inspected slide by slide for overflow and overlap; not opened in PowerPoint |

The unit tests include hand-calculated PAR10 cases (success, timeout, success pushed past the cutoff by feature overhead, exact boundary, all-fail, SBS/VBS), split integrity, a leakage test in which poisoned holdout features and outcomes leave every development result identical (for the protocol and for the extended search),
imputer statistics fitted on the training partition only, bundle round trips for every model family, a hand-calculated hurdle-model cost, guards that the post-hoc stage refuses to run without the protocol result or with a mismatched freeze, and notebook-consistency checks.
The independent verifier does not import the project code: it re-reads the raw ARFF files with a naive parser and recomputes SBS, VBS, per-policy PAR10, solved counts, paired counts, the development out-of-fold scores, the extended search's seed-mean ranking and post-hoc costs, and compares them with the files the pipeline wrote.

## 12. Discussion

### 12.1 What the results mean

On held-out instances of this benchmark, a small regression selector that reads {obs['n_features']} cheap structural features lowers mean PAR10 and solves more instances than the best fixed solver, recovering most of the gap to the oracle ({pct(vs['gap_closed_to_vbs_pct'])}). The mechanism is visible in the paired analysis:
for most instances the selector behaves like the SBS (same solver on {same['n']} of {n}), and its value comes from the few instances on which the SBS fails and another solver does not. This is the situation algorithm selection is meant for: avoiding expensive failures matters far more than shaving seconds from easy instances.

### 12.2 Mixed and negative findings

* **The gain rests on {dec['selector_solved_where_sbs_failed']['n']} instances** ({pct(100 * share)} of the PAR10 reduction). The other {dec['all_other_instances']['n']} contribute {f2(dec['all_other_instances']['mean_par10_contribution'])} s.
* **The selector is not uniformly better.** It is costlier than the SBS on {pair['a_costlier']} of {pair['n']} instances: {cost_same_solver_costlier} only through feature overhead for the same solver ({f2(same['total_cost_difference_seconds'])} s in total) and {dpair['a_costlier']} by picking a slower solver ({f2(dpair['total_lost_by_a'])} s in total). It left {fa['avoidable_selector_timeouts_vbs_solves']} avoidable timeout.
* **The holdout gain is smaller than the development gain** ({pct(vs['relative_reduction_pct'])} against {pct(best['val_relative_reduction_vs_sbs_pct'])}), for the reasons in Section 7.6.
* **The model choice is fragile.** The candidates are a near-tie, the chosen forest's seed-to-seed range exceeds the spread between candidates, and an older library stack freezes a different model with a smaller holdout gain ({pct(old['holdout']['relative_reduction_vs_sbs_pct'])}).
* **Not a test on unseen families.** All {n} holdout instances come from families present in development.
* **The wider search did not improve the holdout.** `{echosen}` looked clearly better on folds 1-9 but is within {f2(abs(pv['difference_posthoc_minus_primary']))} s PAR10 of the frozen model on the post-hoc look (an interval that includes zero); the holdout is too small and too close to the oracle
  ({f2(post['policies']['selector']['mean_par10'] - vbs['mean_par10'])} s above the VBS) to resolve a gain of that size.
* **No GPU benefit is claimed.** The only GPU-capable family did not beat the CPU winner on development, and its `cuda` path has not been run on a GPU.
* **Feature overhead never decided an outcome** in this snapshot, so that rule is covered by unit tests and a what-if rather than by real data.

### 12.3 Threats to validity

* **Replay, not live solving.** Outcomes are one recorded repetition per run; solver nondeterminism, other hardware and current solver versions are not modelled. Feature cost is the recorded cost of the `group_basics` step on the benchmark machine, not the cost of running a feature extractor on a new instance.
* **Small data.** {obs['n_instances']} instances in total, {n} in the holdout, {fa['all_solvers_failed_instances']} of which no selector can help. Intervals are wide.
* **Related instances.** Same-family instances in different folds make the holdout optimistic for unseen families and make instance-level intervals too narrow.
* **Censored targets.** Timeouts enter the regression as the {f0(penalty)} s penalty; predicted values are not runtimes.
* **Single split.** One official fold, not a cross-validated estimate of the whole benchmark.
* **Selection effects.** The development scores were used to choose the model; for the extended search ten candidates were compared on the same folds and fold 10 had already been scored once.

## 13. Process disclosures

* A reduced-budget smoke run (`--smoke`, a plumbing check only) executed the holdout stage once before the full run, and a log line from it showed an improvement over the SBS. Its numbers were discarded and nothing in the protocol, candidates or selection rule was changed because of it; smoke mode now suppresses holdout numbers.
  The reported holdout result comes only from the full run, whose configuration was frozen from the development folds first.
* The benchmark-family label used for reporting was corrected after the first full run (it initially used a sub-folder name); this changed labels only, not any metric.
* The sensitivity runs (older library stack, seed check) were run after the primary result was frozen and did not change it.
* The extended search was added after the protocol result existed and was scored. Its selection used only folds 1-9; the post-hoc fold-10 look was taken once, after the extended selection was written, and its candidate list was not edited afterwards.
  The candidate list was written after the protocol's fold-10 score was known (it was not tuned on fold 10, but its author knew that result), and the development search was run and inspected on its own before the post-hoc stage was ever executed.
* While testing the optional `cuda` path on a machine without a GPU, XGBoost 3.x ran the "cuda" candidates on the CPU without an error. The code therefore checks the device actually used and stops otherwise; no result in this repository came from the unchecked version.

## 14. Reproducing the work, and the file map

### 14.1 Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # numpy, pandas, scikit-learn, matplotlib, pyyaml (exact versions: requirements-lock.txt)
python solvermatch.py run                  # audit, split, develop, freeze, holdout, bundle, demo, figures -> outputs/
python solvermatch.py recommend --instance-id "{demo['instance_id']}"
python solvermatch.py reveal    --instance-id "{demo['instance_id']}"
python solvermatch.py extend --posthoc-holdout     # optional wider search plus ONE labelled post-hoc look
pip install -r requirements-gpu.txt && python solvermatch.py extend --with-xgboost cpu    # optional; use cuda on a GPU runtime
pip install -r requirements-dev.txt && python -m pytest -q tests && python scripts/verify_outputs.py
```

In Colab: open `Algorithm_Selection_MAXSAT_Colab.ipynb`, keep the CPU runtime, *Runtime → Run all*. Results can differ with other library versions (Section 6.2); the notebook always reports what it measured.

### 14.2 Environment of the recorded results

| | |
|:----|:----------------|
| Machine | {meta['environment']['cpu_model']}, {meta['environment']['logical_cpus']} logical CPUs, no accelerator |
| OS / Python | {meta['environment']['platform']} / {lib['python']} |
| Libraries | numpy {lib['numpy']}, pandas {lib['pandas']}, scikit-learn {lib['sklearn']}, scipy {lib['scipy']}, joblib {lib['joblib']}, matplotlib {lib['matplotlib']}, pyyaml {lib['yaml']} |
| Data revision | `{meta['data_revision']}` |
| Split manifest SHA-256 | `{split['manifest_sha256']}` |
| Frozen selection SHA-256 | `{hold['frozen_selection_sha256']}` |
| Seed / workers | {meta['seed']} / at most {meta['max_cpu_workers']} |

### 14.3 File map

| Path | Purpose |
|:----|:----------------|
| `solvermatch.py` | The single module: parsing, audit, split, scoring, models, bundle, figures, command line |
| `Algorithm_Selection_MAXSAT_Colab.ipynb` | Executed Colab notebook (14 annotated module cells, hash check, optional step 10) |
| `Algorithm_Selection_MAXSAT.pptx` | Presentation ({n_slides} slides with speaker notes) |
| `README.md`, `REPORT.md` | Short summary and this report (both generated from `outputs/`) |
| `tests/test_solvermatch.py` | Unit and real-data tests |
| `scripts/` | Independent verifier, notebook builder/executor, README/report/deck builders, test recorder, sensitivity summariser |
| `outputs/audit_summary.json`, `split_manifest.*` | Audit and the locked split |
| `outputs/development_*.csv/json`, `frozen_selection.json` | Development results and the frozen choice |
| `outputs/holdout_*.csv/json` | Final holdout results and per-instance comparison |
| `outputs/selector_bundle.*`, `inference_check.json` | Deployable pipeline, schema, reload check |
| `outputs/demo_*.json` | Demo recommendation and the separate reveal |
| `outputs/extended/`, `outputs/extended_xgboost_cpu/` | Opt-in extended search and XGBoost experiment (post-hoc) |
| `outputs/sensitivity.json`, `run_metadata.json`, `test_report.json`, `verification*.json` | Sensitivity, environment and timing, tests, verification |
| `outputs/figures/` | Six PNG figures |

## 15. Future work, including Codeforces

On this benchmark: hold out entire benchmark families to test generalisation to unseen structure; use repeated runs and more instances to tighten intervals; treat timeouts as censored in the model and add uncertainty estimates; budget-aware or learned feature extraction; live solver runs.

**Codeforces optimisation problems** are a possible later application of the same idea (choose among heuristics or solvers per problem), but they are **not part of this project**. They would need separate contest data (problems, a portfolio of candidate strategies with measured outcomes, and cheap startup features) and retraining:
a model trained on MAXSAT features cannot read contest inputs; the objective changes from PAR10 (lower is better) to a contest score (higher is better) plus validity and time limits; all runs of an instance or generator family must stay together across splits; and the comparison must be against the strongest fixed strategy.
Nothing in this repository has been run on Codeforces data.

## 16. References

* Bischl et al., *ASlib: A Benchmark Library for Algorithm Selection*, Artificial Intelligence 237 (2016). [arXiv:1506.02465](https://arxiv.org/abs/1506.02465).
* Scenario `MAXSAT12-PMS` in [coseal/aslib_data]({DATA_URL}), pinned to commit `{audit['source']['pinned_revision'][:12]}`.
* ASlib scenario catalogue: <https://coseal.github.io/aslib-r/scenario-pages/>.
* Project repository: [{REPO}]({REPO}).

## Appendix A: the {len(audit['checks'])} data-audit checks

All were evaluated by `python solvermatch.py audit` before any modelling (`outputs/audit_summary.json`).

{table(['#', 'Check', 'Result', 'Detail'], audit_rows, ['r', 'l', 'l', 'l'])}

## Appendix B: the {obs['n_features']} model inputs

Descriptive statistics on the development folds only (`outputs/feature_summary_development.csv`). "Distinct" counts distinct values; "Zero share" is the share of instances with value 0.

{table(['#', 'Feature', 'Min', 'Median', 'Max', 'Distinct', 'Zero share'], feat_rows, ['r', 'l', 'r', 'r', 'r', 'r', 'r'])}

## Appendix C: every holdout instance

*FINAL HOLDOUT, all {n} instances from `outputs/holdout_instance_results.csv`.* Costs are PAR10 seconds (the selector's include its feature overhead). "Selected" is the solver the frozen selector chose with its recorded outcome; "Oracle solver" is the best recorded solver ("none solves" = an unsolvable instance). The instance path includes the family.

{table(['#', 'Instance (benchmark path; the second path part is the family)', 'Selected (outcome)', 'Selector cost (s)', 'SBS cost (s)', 'Oracle solver', 'Selector − SBS (s)'], inst_rows, ['r', 'l', 'l', 'r', 'r', 'l', 'r'])}
""")

    text = "\n".join(R)
    (ROOT / "REPORT.md").write_text(text, encoding="utf-8")
    print(f"wrote REPORT.md ({len(text.splitlines())} lines, {len(text.split())} words)")


if __name__ == "__main__":
    main()
