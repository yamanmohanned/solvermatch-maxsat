#!/usr/bin/env python3
"""Independent end-to-end verification of ``outputs/`` (standard library only).

It does NOT import ``solvermatch``: the benchmark is re-read from the raw ARFF files with a naive
parser and every headline number is recomputed from first principles, then compared with the files the
pipeline wrote. It also exercises the CLI as a subprocess and (optionally) compares two output folders.

    python scripts/verify_outputs.py [--outputs outputs] [--data-dir DIR] [--compare OTHER_OUTPUTS]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS.append({"name": name, "passed": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    return bool(ok)


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def read_arff_rows(path: Path) -> list[list[str]]:
    rows, data = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if data:
            if line.strip() and not line.startswith("%"):
                rows.append([c.strip() for c in line.split(",")])
        elif line.strip().lower().startswith("@data"):
            data = True
    return rows


def par10(runtime: float, status: str, overhead: float, cutoff: float) -> float:
    """The scoring rule, written out by hand."""
    total = runtime + overhead
    return total if (status == "ok" and total <= cutoff) else 10.0 * cutoff


def verify_extended(out, ext_dir, hold, devm, frozen_path, hold_ids, dev_ids, rt, st, fcost, solvers, cutoff, penalty, cost, folds):
    """Recompute the extended search's headline numbers from the raw benchmark rows."""
    fz_path = ext_dir / "extended_frozen_selection.json"
    fz = json.loads(fz_path.read_text())
    cands = list(csv.DictReader((ext_dir / "extended_candidates.csv").open()))
    per_seed = list(csv.DictReader((ext_dir / "extended_per_seed.csv").open()))
    meta = json.loads((ext_dir / "extended_run_metadata.json").read_text())

    # -- selection evidence ---------------------------------------------------------------------------------
    seeds = fz["seeds"]
    check("extended: seeds recorded in the frozen file are consecutive from the run seed", seeds == [meta["seed"] + k for k in range(len(seeds))] and len(seeds) == meta["n_seeds"])
    check("extended: split manifest hash equals the primary one", fz["split_manifest_sha256"] == json.loads(frozen_path.read_text())["split_manifest_sha256"])
    check("extended: records the sha256 of the unchanged primary frozen file",
          fz["primary_frozen_selection_sha256"] == hashlib.sha256(frozen_path.read_bytes()).hexdigest()
          and fz["primary_chosen"] == hold["chosen_config"]["name"])
    check("extended: its frozen file states that fold 10 was not opened for this selection", fz["holdout_opened_for_this_selection"] is False and "post-hoc" in fz["status"])
    by_name = {r["candidate"]: r for r in cands}
    mean_by_hand = {}
    for name in by_name:
        vals = [float(r["val_par10"]) for r in per_seed if r["candidate"] == name]
        mean_by_hand[name] = sum(vals) / len(vals)
    check("extended: every candidate's ranking score is the mean over the seeds' per-seed scores",
          all(close(mean_by_hand[n], float(by_name[n]["val_par10"]), 1e-9) for n in by_name) and all(len([r for r in per_seed if r["candidate"] == n]) == len(seeds) for n in by_name))
    best = sorted(by_name, key=lambda n: (round(mean_by_hand[n], 6), int(by_name[n]["order"])))[0]
    check("extended: the chosen candidate has the lowest mean validation PAR10 (ties to the earlier candidate)",
          fz["chosen"]["name"] == best and fz["ranking"][0]["candidate"] == best, f"{best}: {mean_by_hand[best]:.4f}")
    check("extended: the four protocol candidates are included, unchanged", [r["candidate"] for r in cands[:4]] == [c["candidate"] for c in devm["candidates"]])
    prim = {c["candidate"]: c for c in devm["candidates"]}
    first = seeds[0]
    check("extended: the protocol candidates reproduce their primary development scores at the first seed",
          all(close(float(r["val_par10"]), prim[r["candidate"]]["val_par10"], 1e-9) for r in per_seed if int(r["seed"]) == first and r["candidate"] in prim))

    # -- the chosen candidate's out-of-fold decisions recomputed from the raw rows --------------------------------------
    dec = list(csv.DictReader((ext_dir / "extended_oof_decisions_chosen.csv").open()))
    mine = [r for r in dec if r["candidate"] == best]
    cd = [par10(rt[(r["instance_id"], r["chosen"])], st[(r["instance_id"], r["chosen"])], fcost[r["instance_id"]], cutoff) for r in mine]
    check("extended: 789 out-of-fold decisions of the chosen candidate, each development instance once",
          len(mine) == 789 and sorted(r["instance_id"] for r in mine) == dev_ids)
    check("extended: chosen candidate's first-seed validation PAR10 recomputed from raw runtimes",
          close(sum(cd) / len(cd), float(by_name[best]["val_par10_first_seed"]), 1e-9), f"{sum(cd)/len(cd):.4f}")
    check("extended: no decision uses an instance from fold 10", all(folds[r["instance_id"]] != 10 for r in dec))

    # -- post-hoc second look -----------------------------------------------------------------------------------
    ph = json.loads((ext_dir / "posthoc_holdout_metrics.json").read_text()) if (ext_dir / "posthoc_holdout_metrics.json").exists() else None
    if ph is None:
        return
    check("post-hoc: carries the post-hoc label", "POST-HOC" in ph["label"] and "not an untouched test" in ph["label"])
    if ph.get("same_configuration_as_primary"):
        check("post-hoc: the extended search picked the primary configuration, so no new fold-10 number exists", fz["chosen"]["name"] == hold["chosen_config"]["name"])
        return
    check("post-hoc: refers to the extended frozen file and the same split",
          ph["frozen_selection_sha256"] == hashlib.sha256(fz_path.read_bytes()).hexdigest() and ph["split_manifest_sha256"] == fz["split_manifest_sha256"])
    check("post-hoc: scored the extended choice", ph["chosen_config"]["name"] == fz["chosen"]["name"])
    check("post-hoc: extended frozen file is not newer than the post-hoc metrics (mtime order)", fz_path.stat().st_mtime <= (ext_dir / "posthoc_holdout_metrics.json").stat().st_mtime)
    rows = list(csv.DictReader((ext_dir / "posthoc_holdout_instance_results.csv").open()))
    check("post-hoc: per-instance CSV covers exactly the 87 holdout instances", sorted(r["instance_id"] for r in rows) == hold_ids)
    sel = {r["instance_id"]: par10(rt[(r["instance_id"], r["selected_solver"])], st[(r["instance_id"], r["selected_solver"])], fcost[r["instance_id"]], cutoff) for r in rows}
    check("post-hoc: row-level selector costs equal the by-hand costs", all(close(float(r["selector_cost"]), sel[r["instance_id"]]) for r in rows))
    mean_sel = sum(sel.values()) / len(sel)
    check("post-hoc: selector mean PAR10 recomputed", close(mean_sel, ph["policies"]["selector"]["mean_par10"]), f"{mean_sel:.4f}")
    check("post-hoc: SBS and VBS equal the primary holdout's (same instances, same SBS)",
          ph["policies"]["sbs"]["mean_par10"] == hold["policies"]["sbs"]["mean_par10"] and ph["policies"]["vbs"]["mean_par10"] == hold["policies"]["vbs"]["mean_par10"] and ph["sbs_solver"] == hold["sbs_solver"])
    prim_rows = {r["instance_id"]: float(r["selector_cost"]) for r in csv.DictReader((out / "holdout_instance_results.csv").open())}
    diff = sum(sel[i] - prim_rows[i] for i in hold_ids) / len(hold_ids)
    v = ph["vs_primary_selector"]
    check("post-hoc: difference to the primary selector recomputed per instance", close(diff, v["difference_posthoc_minus_primary"], 1e-9), f"{diff:+.4f}")
    check("post-hoc: paired counts versus the primary selector recomputed",
          (sum(sel[i] < prim_rows[i] - 1e-9 for i in hold_ids), sum(sel[i] > prim_rows[i] + 1e-9 for i in hold_ids))
          == (v["paired"]["a_cheaper"], v["paired"]["a_costlier"]))
    check("post-hoc: the primary headline is unchanged by the second look", v["primary_selector_mean_par10"] == hold["policies"]["selector"]["mean_par10"])
    bundle = ext_dir / "extended_selector_bundle.joblib"
    if bundle.exists():
        side = json.loads((ext_dir / "extended_selector_bundle.meta.json").read_text())
        check("extended bundle: sha256 matches its sidecar", hashlib.sha256(bundle.read_bytes()).hexdigest() == side["bundle_sha256"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--compare", default=None, help="another outputs folder that must reproduce these metrics")
    ap.add_argument("--label", default="other", help="name of the compared run, used in verification_compare_<label>.json")
    args = ap.parse_args()
    out = Path(args.outputs)
    meta = json.loads((out / "run_metadata.json").read_text())
    rev12 = meta["data_revision"][:12]
    data = Path(args.data_dir) if args.data_dir else ROOT / "data_cache" / "MAXSAT12-PMS" / rev12
    hold = json.loads((out / "holdout_metrics.json").read_text())
    devm = json.loads((out / "development_metrics.json").read_text())
    frozen_path = out / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())

    # ---- raw data, naive parser -------------------------------------------------------------------
    runs = read_arff_rows(data / "algorithm_runs.arff")
    fcost = {r[0]: float(r[2]) for r in read_arff_rows(data / "feature_costs.arff")}
    folds = {r[0]: int(float(r[2])) for r in read_arff_rows(data / "cv.arff")}
    cutoff = 2100.0
    check("description.txt cutoff is 2100", "algorithm_cutoff_time: 2100" in (data / "description.txt").read_text())
    penalty = 10 * cutoff
    rt, st = {}, {}
    for inst, rep, alg, runtime, status in runs:
        rt[(inst, alg)], st[(inst, alg)] = float(runtime), status
    insts = sorted(folds)
    solvers = sorted({a for _, a in rt})
    check("snapshot: 876 instances, 6 solvers, 5256 runs", (len(insts), len(solvers), len(runs)) == (876, 6, 5256),
          f"{len(insts)} / {len(solvers)} / {len(runs)}")
    check("snapshot: 3091 ok + 2165 timeouts", (sum(v == 'ok' for v in st.values()), sum(v == 'timeout' for v in st.values())) == (3091, 2165))
    check("every instance-solver pair recorded exactly once", len(rt) == 876 * 6 and len(runs) == len(rt))

    def cost(i: str, s: str) -> float:
        return par10(rt[(i, s)], st[(i, s)], 0.0, cutoff)

    allfail = [i for i in insts if all(st[(i, s)] != "ok" for s in solvers)]
    check("129 instances unsolved by every solver are kept in the data", len(allfail) == 129)

    # ---- split ------------------------------------------------------------------------------------
    man = list(csv.DictReader((out / "split_manifest.csv").open()))
    hold_ids = sorted(r["instance_id"] for r in man if r["role"] == "holdout")
    dev_ids = sorted(r["instance_id"] for r in man if r["role"] == "development")
    check("manifest holdout == raw fold 10", hold_ids == sorted(i for i in insts if folds[i] == 10) and len(hold_ids) == 87)
    check("manifest development == raw folds 1-9", dev_ids == sorted(i for i in insts if folds[i] != 10) and len(dev_ids) == 789)
    check("every instance appears exactly once in the manifest", len(man) == 876 and len({r["instance_id"] for r in man}) == 876)
    check("development partition == (fold - 1) % 3",
          all(int(r["dev_partition"]) == (folds[r["instance_id"]] - 1) % 3 for r in man if r["role"] == "development"))
    check("manifest sha256 matches the recorded value",
          hashlib.sha256((out / "split_manifest.csv").read_bytes()).hexdigest() == frozen["split_manifest_sha256"] == hold["split_manifest_sha256"])

    # ---- freeze before holdout ---------------------------------------------------------------------
    check("holdout metrics reference the sha256 of the frozen selection file",
          hold["frozen_selection_sha256"] == hashlib.sha256(frozen_path.read_bytes()).hexdigest())
    check("frozen file written before holdout metrics (mtime order)", frozen_path.stat().st_mtime <= (out / "holdout_metrics.json").stat().st_mtime)
    check("frozen config equals the config evaluated on the holdout", frozen["chosen"]["name"] == hold["chosen_config"]["name"])
    ranking = frozen["ranking"]
    check("frozen rank 1 has the lowest validation PAR10", ranking[0]["candidate"] == frozen["chosen"]["name"]
          and all(ranking[0]["val_par10"] <= r["val_par10"] + 1e-9 for r in ranking))

    # ---- SBS inside training data, recomputed -------------------------------------------------------
    means = {s: sum(cost(i, s) for i in dev_ids) / len(dev_ids) for s in solvers}
    sbs = sorted(solvers, key=lambda s: (round(means[s], 9), s))[0]
    check("SBS recomputed on the 789 development instances", sbs == hold["sbs_solver"], f"{sbs}: {means[sbs]:.2f}")

    # ---- holdout policy PAR10 recomputed from the chosen solvers --------------------------------------
    rows = list(csv.DictReader((out / "holdout_instance_results.csv").open()))
    check("per-instance CSV covers exactly the 87 holdout instances", sorted(r["instance_id"] for r in rows) == hold_ids)
    sel_costs, sel_solo, sbs_costs, vbs_costs, solved = [], [], [], [], {"sel": 0, "sbs": 0, "vbs": 0}
    ok_rows = True
    for r in rows:
        i, s = r["instance_id"], r["selected_solver"]
        c = par10(rt[(i, s)], st[(i, s)], fcost[i], cutoff)
        sel_costs.append(c)
        sel_solo.append(par10(rt[(i, s)], st[(i, s)], 0.0, cutoff))
        sbs_costs.append(cost(i, sbs))
        vbs_costs.append(min(cost(i, x) for x in solvers))
        solved["sel"] += c < penalty
        solved["sbs"] += cost(i, sbs) < penalty
        solved["vbs"] += min(cost(i, x) for x in solvers) < penalty
        ok_rows &= close(float(r["selector_cost"]), c) and close(float(r["sbs_cost"]), cost(i, sbs))
    n = len(rows)
    pol = hold["policies"]
    check("row-level costs in the CSV equal the by-hand costs", ok_rows)
    check("holdout mean PAR10: SBS", close(sum(sbs_costs) / n, pol["sbs"]["mean_par10"]), f"{sum(sbs_costs)/n:.4f}")
    check("holdout mean PAR10: selector (with feature cost)", close(sum(sel_costs) / n, pol["selector"]["mean_par10"]), f"{sum(sel_costs)/n:.4f}")
    check("holdout mean PAR10: selector (solver only)", close(sum(sel_solo) / n, pol["selector_solver_only"]["mean_par10"]))
    check("holdout mean PAR10: VBS", close(sum(vbs_costs) / n, pol["vbs"]["mean_par10"]), f"{sum(vbs_costs)/n:.4f}")
    check("solved counts (selector / SBS / VBS)", (solved["sel"], solved["sbs"], solved["vbs"]) ==
          (pol["selector"]["solved"], pol["sbs"]["solved"], pol["vbs"]["solved"]), f"{solved}")
    rel = 100 * (sum(sbs_costs) - sum(sel_costs)) / sum(sbs_costs)
    check("relative reduction formula", close(rel, hold["vs_sbs"]["relative_reduction_pct"]), f"{rel:.3f}%")
    diffs = [a - b for a, b in zip(sel_costs, sbs_costs)]
    check("paired counts (cheaper / costlier / tied)",
          (sum(d < -1e-9 for d in diffs), sum(d > 1e-9 for d in diffs), sum(abs(d) <= 1e-9 for d in diffs)) ==
          (hold["vs_sbs"]["paired"]["a_cheaper"], hold["vs_sbs"]["paired"]["a_costlier"], hold["vs_sbs"]["paired"]["tied"]))
    check("selector never beats the oracle on any instance", all(a >= b - 1e-9 for a, b in zip(sel_costs, vbs_costs)))
    check("all-fail holdout instances cost exactly the penalty for every policy",
          all(sel_costs[k] == penalty and sbs_costs[k] == penalty and vbs_costs[k] == penalty
              for k, r in enumerate(rows) if r["instance_id"] in set(allfail)) and hold["failure_analysis"]["all_solvers_failed_instances"] == sum(r["instance_id"] in set(allfail) for r in rows))

    # ---- development OOF decisions recomputed ----------------------------------------------------------
    dec = list(csv.DictReader((out / "development_oof_decisions.csv").open()))
    cand = hold["chosen_config"]["name"]
    mine = [r for r in dec if r["candidate"] == cand]
    c_dev = [par10(rt[(r["instance_id"], r["chosen"])], st[(r["instance_id"], r["chosen"])], fcost[r["instance_id"]], cutoff) for r in mine]
    tbl = {c["candidate"]: c for c in devm["candidates"]}
    check("development: 789 out-of-fold decisions, each development instance once",
          len(mine) == 789 and sorted(r["instance_id"] for r in mine) == dev_ids)
    check("development: chosen candidate's validation PAR10 recomputed", close(sum(c_dev) / len(c_dev), tbl[cand]["val_par10"]), f"{sum(c_dev)/len(c_dev):.4f}")
    check("development: pooled SBS PAR10 uses each partition's own training-selected solver",
          close(sum(cost(r["instance_id"], r["sbs_solver"]) for r in mine) / len(mine), devm["references"]["sbs"]["mean_par10"]))
    sbs_ok = True
    for p in range(3):
        tr = [i for i in dev_ids if (folds[i] - 1) % 3 != p]
        m_ = {s: sum(cost(i, s) for i in tr) / len(tr) for s in solvers}
        sbs_ok &= sorted(solvers, key=lambda s: (round(m_[s], 9), s))[0] == devm["references"]["sbs"]["per_partition_sbs"][str(p)]
    check("development: per-partition SBS recomputed from the training partitions", sbs_ok)
    check("development: VBS PAR10 recomputed", close(sum(min(cost(i, s) for s in solvers) for i in dev_ids) / 789, devm["references"]["vbs"]["mean_par10"]))

    # ---- hand-calculated PAR10 cases (success, timeout, overhead past the cutoff) -------------------------
    check("hand case: success 100 s + 0.05 s features -> 100.05", close(par10(100.0, "ok", 0.05, cutoff), 100.05))
    check("hand case: timeout -> 21,000 (feature cost not stacked)", par10(2100.0, "timeout", 0.05, cutoff) == 21000.0)
    check("hand case: 2095 s success + 10 s features = 2105 > 2100 -> 21,000", par10(2095.0, "ok", 10.0, cutoff) == 21000.0)
    check("hand case: same run with a fixed solver (no overhead) -> 2095", par10(2095.0, "ok", 0.0, cutoff) == 2095.0)
    check("hand case: 2090 + 10 = 2100 sits exactly on the budget -> solved", par10(2090.0, "ok", 10.0, cutoff) == 2100.0)
    over = sum(1 for (i, s), v in st.items() if v == "ok" and rt[(i, s)] + fcost[i] > cutoff)
    check("real data: no ok run is pushed past the cutoff by its feature cost", over == 0 and hold["failure_analysis"]["feature_overhead_pushed_a_success_past_cutoff"] == 0,
          "the overhead-past-cutoff case is therefore covered by the hand case/unit test, not by an observed instance")

    # ---- model inputs ---------------------------------------------------------------------------------------
    desc = (data / "description.txt").read_text().splitlines()
    start = desc.index("  group_basics:") + 2
    allow = []
    for line in desc[start:]:
        if line.startswith("    - "):
            allow.append(line[6:].strip())
        else:
            break
    side = json.loads((out / "selector_bundle.meta.json").read_text())
    names = side["schema"]["feature_names"]
    check("bundle schema == the 37 allowlisted features, in order", names == allow and len(names) == 37)
    check("no identifier, fold, solver, status or cost column is a model input",
          not ({"instance_id", "repetition", "fold", "group_basics", "runtime", "runstatus", "algorithm", "family"} | set(solvers)) & set(names))
    check("bundle sha256 matches its sidecar", hashlib.sha256((out / "selector_bundle.joblib").read_bytes()).hexdigest() == side["bundle_sha256"])
    inf = json.loads((out / "inference_check.json").read_text())
    check("reload reproduced every holdout recommendation and predicted cost", inf["reload_reproduces_all_holdout_recommendations_and_costs"])

    # ---- CLI reproduces the notebook/pipeline recommendation (fresh process) ---------------------------------------
    demo = json.loads((out / "demo_recommendation.json").read_text())
    reveal = json.loads((out / "demo_reveal.json").read_text())
    check("demo instance is the first holdout id in sorted order (chosen before outcomes)", demo["instance_id"] == hold_ids[0])
    base = [sys.executable, "-I", str(ROOT / "solvermatch.py"), "recommend", "--bundle", str(out / "selector_bundle.joblib"),
            "--cache-dir", str(data.parents[1]), "--offline", "--json"]
    r1 = json.loads(subprocess.run(base + ["--instance-id", demo["instance_id"]], capture_output=True, text=True, check=True).stdout)
    feats = out / "_verify_features.json"
    feats.write_text(json.dumps(demo["features"]))
    try:
        r2 = json.loads(subprocess.run(base + ["--features-json", str(feats)], capture_output=True, text=True, check=True).stdout)
    finally:
        feats.unlink(missing_ok=True)
    check("CLI by instance id == recorded demo recommendation", r1["ranking"] == demo["ranking"] and r1["recommended_solver"] == demo["recommended_solver"])
    check("CLI from a raw feature vector == recorded demo recommendation", r2["ranking"] == demo["ranking"])
    obs = {o["solver"]: o for o in reveal["observed"]}
    i = demo["instance_id"]
    check("reveal matches raw runs for the demo instance", all(close(obs[s]["runtime_seconds"], rt[(i, s)]) and obs[s]["status"] == st[(i, s)] for s in solvers))
    check("reveal's recommended-solver cost equals the by-hand cost",
          close(reveal["recommended_cost_with_feature_overhead"], par10(rt[(i, demo["recommended_solver"])], st[(i, demo["recommended_solver"])], fcost[i], cutoff)))

    # ---- extended search (opt-in): recomputed independently, only when its artifacts exist ----------------------------
    ext_dir = out / "extended"
    if ext_dir.exists():
        verify_extended(out, ext_dir, hold, devm, frozen_path, hold_ids, dev_ids, rt, st, fcost, solvers, cutoff, penalty, cost, folds)
        xgb_dir = out / "extended_xgboost_cpu"
        if xgb_dir.exists():
            xc = {r["candidate"]: r for r in csv.DictReader((xgb_dir / "extended_candidates.csv").open())}
            ec = {r["candidate"]: r for r in csv.DictReader((ext_dir / "extended_candidates.csv").open())}
            check("xgboost-cpu run: the 10 scikit-learn candidates reproduce the main extended run exactly",
                  all(close(float(xc[k]["val_par10"]), float(v["val_par10"]), 1e-9) for k, v in ec.items()))
            xf = json.loads((xgb_dir / "extended_frozen_selection.json").read_text())
            check("xgboost-cpu run: two XGBoost candidates were evaluated on cpu and the selection is unchanged",
                  sorted(k for k in xc if k not in ec) == ["xgb_depth4_lr05_cpu", "xgb_depth6_lr03_cpu"]
                  and xf["chosen"]["name"] == json.loads((ext_dir / "extended_frozen_selection.json").read_text())["chosen"]["name"])

    # ---- optional: another run (e.g. executed notebook) must reproduce the numbers ----------------------------------
    if args.compare:
        other = Path(args.compare)
        h2 = json.loads((other / "holdout_metrics.json").read_text())
        d2 = json.loads((other / "development_metrics.json").read_text())
        check("compare: holdout policies identical", h2["policies"] == hold["policies"])
        check("compare: paired statistics and bootstrap identical", h2["vs_sbs"] == hold["vs_sbs"])
        strip = lambda cs: [{k: v for k, v in c.items() if "seconds" not in k} for c in cs]  # noqa: E731
        check("compare: development candidate metrics identical", strip(d2["candidates"]) == strip(devm["candidates"]))
        a = list(csv.reader((out / "holdout_instance_results.csv").open()))
        b = list(csv.reader((other / "holdout_instance_results.csv").open()))
        check("compare: per-instance holdout CSV identical", a == b)
        check("compare: frozen selection file identical", (other / "frozen_selection.json").read_bytes() == frozen_path.read_bytes())
        d_rec = json.loads((other / "demo_recommendation.json").read_text())
        check("compare: demo recommendation identical", d_rec["ranking"] == demo["ranking"])
        if (other / "extended").exists() and (out / "extended").exists():
            def ext_rows(folder):
                return [{k: v for k, v in r.items() if "seconds" not in k}
                        for r in csv.DictReader((folder / "extended" / "extended_candidates.csv").open())]
            check("compare: extended candidate table identical (fit times aside)", ext_rows(other) == ext_rows(out))
            fa = json.loads((other / "extended" / "extended_frozen_selection.json").read_text())
            fb = json.loads((out / "extended" / "extended_frozen_selection.json").read_text())
            check("compare: extended frozen choice and ranking identical",
                  fa["chosen"] == fb["chosen"] and [(r["candidate"], r["val_par10"]) for r in fa["ranking"]]
                  == [(r["candidate"], r["val_par10"]) for r in fb["ranking"]])
            same = (other / "extended" / "extended_oof_decisions_chosen.csv").read_bytes() == (out / "extended" / "extended_oof_decisions_chosen.csv").read_bytes()
            check("compare: extended out-of-fold decisions of the chosen candidate identical", same)

    failed = [c for c in CHECKS if not c["passed"]]
    report = {"description": "Independent recomputation from the raw ARFF files (standard library only)",
              "n_checks": len(CHECKS), "n_failed": len(failed), "checks": CHECKS,
              "compared_with": f"outputs of the isolated notebook run ({args.label})" if args.label else "other run", "python": sys.version.split()[0]}
    target = f"verification_compare_{args.label}.json" if args.compare else "verification.json"
    (out / target).write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
