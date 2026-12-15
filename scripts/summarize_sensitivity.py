#!/usr/bin/env python3
"""Write ``outputs/sensitivity.json``: how fragile is the model choice?

Two measured checks, both run AFTER the primary result was frozen and neither used to change it:

1. ``--older-run DIR``: the same protocol executed in a different library stack (e.g. pandas 2.2 /
   scikit-learn 1.6, closer to Colab's preinstalled versions). Summarised from that run's own files.
2. A development-only seed check (folds 1-9 only; fold 10 is never read): the development ranking
   recomputed with several random seeds.

    python scripts/summarize_sensitivity.py --older-run /path/to/older/outputs --out outputs/sensitivity.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import solvermatch as sm  # noqa: E402


def summarize_run(run: Path) -> dict:
    meta = json.loads((run / "run_metadata.json").read_text())
    dev = json.loads((run / "development_metrics.json").read_text())
    hold = json.loads((run / "holdout_metrics.json").read_text())
    pol = hold["policies"]
    return {
        "libraries": meta["environment"]["libraries"],
        "development_validation_par10": {c["candidate"]: round(c["val_par10"], 2) for c in dev["candidates"]},
        "frozen_choice": hold["chosen_config"]["name"],
        "holdout": {
            "label": "FINAL HOLDOUT under this library stack (a repeat of the protocol, not a new selection)",
            "sbs_par10": pol["sbs"]["mean_par10"], "selector_par10": pol["selector"]["mean_par10"],
            "vbs_par10": pol["vbs"]["mean_par10"], "selector_solved": pol["selector"]["solved"],
            "sbs_solved": pol["sbs"]["solved"], "relative_reduction_vs_sbs_pct": hold["vs_sbs"]["relative_reduction_pct"],
            "bootstrap_relative_reduction_ci_pct": hold["vs_sbs"]["bootstrap"]["relative_reduction_ci_pct"],
        },
    }


def summarize_extended(run: Path) -> dict:
    """Development-only ranking of the opt-in extended search under another library stack (fold 10 not involved)."""
    meta = json.loads((run / "extended" / "extended_run_metadata.json").read_text())
    fz = json.loads((run / "extended" / "extended_frozen_selection.json").read_text())
    cands = json.loads((run / "extended" / "extended_development_metrics.json").read_text())["candidates"]
    prim = [c for c in cands if c["order"] < 4]
    best_prim = min(prim, key=lambda c: (c["val_par10"], c["order"]))
    return {
        "label": "DEVELOPMENT ONLY (extended search, folds 1-9, mean over seeds) under this library stack; fold 10 not read",
        "libraries": meta["environment"]["libraries"], "seeds": fz["seeds"],
        "chosen": fz["chosen"]["name"],
        "ranking": [{"candidate": r["candidate"], "val_par10": round(r["val_par10"], 2),
                     "range_over_seeds": [round(r["val_par10_min_over_seeds"], 2), round(r["val_par10_max_over_seeds"], 2)]}
                    for r in fz["ranking"]],
        "best_protocol_candidate_under_same_averaging": {"candidate": best_prim["candidate"], "val_par10": round(best_prim["val_par10"], 2)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", default=str(ROOT / "outputs"))
    ap.add_argument("--older-run", default=None)
    ap.add_argument("--older-extended", default=None, help="the older-stack run folder that also holds extended/")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "sensitivity.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--cache-dir", default=str(ROOT / "data_cache"))
    args = ap.parse_args()

    scn, _ = sm.load_scenario(args.cache_dir)
    split = sm.make_split(scn.folds)
    seeds = []
    for seed in args.seeds:
        dev = sm.run_development(scn, split, sm.get_candidates(), seed=seed)      # folds 1-9 only
        seeds.append({"seed": seed, "chosen": dev.chosen.name,
                      "val_par10": {c: round(v, 2) for c, v in zip(dev.table["candidate"], dev.table["val_par10"])}})
    names = [c.name for c in sm.get_candidates()]
    rng = {n: [min(s["val_par10"][n] for s in seeds), max(s["val_par10"][n] for s in seeds)] for n in names}
    report = {
        "label": "SENSITIVITY CHECKS run after the primary result was frozen; they did not change it",
        "primary_run": summarize_run(Path(args.primary)),
        "development_seed_check": {
            "label": "DEVELOPMENT ONLY (folds 1-9, out-of-fold); fold 10 not read",
            "note": "histogram boosting is deterministic here, so only the forests change with the seed",
            "runs": seeds, "val_par10_range_over_seeds": rng,
            "choices": {n: sum(s["chosen"] == n for s in seeds) for n in names},
        },
    }
    if args.older_run:
        report["older_library_stack_run"] = summarize_run(Path(args.older_run))
    if args.older_extended:
        report["older_library_stack_extended_search"] = summarize_extended(Path(args.older_extended))
        report["primary_stack_extended_search"] = summarize_extended(Path(args.primary))
    sm.write_json(args.out, report)
    print("wrote", args.out)
    print(json.dumps({"seed_choices": report["development_seed_check"]["choices"],
                      "older_stack_choice": report.get("older_library_stack_run", {}).get("frozen_choice")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
