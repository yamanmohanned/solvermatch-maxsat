"""Unit and integration tests for solvermatch.py.

Most tests use a tiny synthetic scenario built through the real ARFF parser and audit, so they run in
seconds without the network. ``TestRealData`` uses the pinned benchmark (cached after the first run) and is
skipped if it cannot be fetched.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import solvermatch as sm  # noqa: E402

CUTOFF = 100.0


# ----------------------------------------------------------------------------------------------
# helpers: build ARFF text -> parse -> audit, exactly like the real loader does
# ----------------------------------------------------------------------------------------------
def arff(relation: str, attrs: list[tuple[str, str]], rows: list[list]) -> str:
    head = [f"@RELATION {relation}", ""] + [f"@ATTRIBUTE {n} {t}" for n, t in attrs] + ["", "@DATA"]
    return "\n".join(head + [",".join(str(v) for v in r) for r in rows]) + "\n"


def make_tables(ids, X, runs, fcost, folds, feats, solvers, fstatus=None):
    """runs: dict (instance, solver) -> (runtime, status)."""
    nums = [(f, "NUMERIC") for f in feats]
    fv = arff("fv", [("instance_id", "STRING"), ("repetition", "NUMERIC")] + nums,
              [[i, 1] + [("?" if np.isnan(v) else v) for v in X[k]] for k, i in enumerate(ids)])
    rr = arff("runs", [("instance_id", "STRING"), ("repetition", "NUMERIC"), ("algorithm", "STRING"),
                       ("runtime", "NUMERIC"), ("runstatus", "{ok, timeout, memout, not_applicable, crash, other}")],
              [[i, 1, s, *runs[(i, s)]] for i in ids for s in solvers])
    fs = arff("fstat", [("instance_id", "STRING"), ("repetition", "NUMERIC"),
                        ("g", "{ok,timeout,memout,presolved,crash,other,unknown}")],
              [[i, 1, (fstatus or {}).get(i, "ok")] for i in ids])
    fc = arff("fc", [("instance_id", "STRING"), ("repetition", "NUMERIC"), ("g", "NUMERIC")],
              [[i, 1, fcost[k]] for k, i in enumerate(ids)])
    cv = arff("cv", [("instance_id", "STRING"), ("repetition", "NUMERIC"), ("fold", "NUMERIC")],
              [[i, 1, folds[k]] for k, i in enumerate(ids)])
    return fv, rr, fs, fc, cv


def build(ids, X, runs, fcost, folds, feats, solvers, cutoff=CUTOFF, fstatus=None):
    fv, rr, fs, fc, cv = make_tables(ids, X, runs, fcost, folds, feats, solvers, fstatus)
    desc = {"algorithm_cutoff_time": cutoff, "default_steps": ["g"], "feature_steps": {"g": {"provides": feats}},
            "features_deterministic": feats, "features_cutoff_time": 50,
            "metainfo_algorithms": {s: {"deterministic": True} for s in solvers}}
    tables = {"feature_values.arff": sm.parse_arff(fv, "fv"), "algorithm_runs.arff": sm.parse_arff(rr, "runs"),
              "feature_runstatus.arff": sm.parse_arff(fs, "fs"), "feature_costs.arff": sm.parse_arff(fc, "fc"),
              "cv.arff": sm.parse_arff(cv, "cv")}
    return sm.build_scenario(desc, tables, strict_snapshot=False)


def synthetic(n=80, seed=0, n_feat=4):
    """Solver a is fast when f0>0, b when f0<=0, c is always slow-but-sure (the SBS)."""
    rng = np.random.default_rng(seed)
    feats = [f"f{k}" for k in range(n_feat)]
    ids = [f"bench/fam{i % 3}/inst{i:03d}.wcnf" for i in range(n)]
    X = rng.normal(size=(n, n_feat))
    runs = {}
    for k, i in enumerate(ids):
        fast = float(rng.uniform(1, 10))
        runs[(i, "a")] = (fast, "ok") if X[k, 0] > 0 else (CUTOFF, "timeout")
        runs[(i, "b")] = (fast, "ok") if X[k, 0] <= 0 else (CUTOFF, "timeout")
        runs[(i, "c")] = (float(rng.uniform(50, 90)), "ok")
    folds = [k % 10 + 1 for k in range(n)]
    return build(ids, X, runs, rng.uniform(0, 0.1, n).round(2), folds, feats, ["a", "b", "c"])


@pytest.fixture(scope="module")
def syn():
    return synthetic()


# ----------------------------------------------------------------------------------------------
# ARFF parser
# ----------------------------------------------------------------------------------------------
class TestArff:
    def test_comments_quotes_nominal_missing_and_case(self):
        text = ("% comment\n@Relation 'my rel'\n@attribute 'inst id' STRING\n@ATTRIBUTE x numeric\n"
                "@attribute st {ok, 'time out'}\n% another\n@DATA\n\n'a,b',1.5,ok\n\"q'r\",?,'time out'\n")
        t = sm.parse_arff(text)
        assert t.relation == "my rel" and t.columns == ["inst id", "x", "st"]
        assert t.rows[0] == ["a,b", 1.5, "ok"]
        assert t.rows[1][0] == "q'r" and t.rows[1][1] is None and t.rows[1][2] == "time out"
        f = t.frame()
        assert np.isnan(f["x"].iloc[1]) and f["x"].dtype == float

    def test_quoted_question_mark_is_not_missing(self):
        t = sm.parse_arff("@relation r\n@attribute s string\n@data\n'?'\n?\n")
        assert t.rows[0][0] == "?" and t.rows[1][0] is None

    @pytest.mark.parametrize("bad", [
        "@relation r\n@attribute n numeric\n@data\nabc\n",                   # not numeric
        "@relation r\n@attribute s {a,b}\n@data\nc\n",                       # not in nominal set
        "@relation r\n@attribute a numeric\n@attribute b numeric\n@data\n1\n",   # wrong width
        "@relation r\n@attribute a numeric\n@data\n{0 1}\n",                 # sparse
        "@relation r\n@attribute a date\n@data\n1\n",                        # unsupported type
        "@relation r\n@attribute a numeric\n",                               # no data
    ])
    def test_malformed_input_is_rejected(self, bad):
        with pytest.raises(sm.ArffError):
            sm.parse_arff(bad)


# ----------------------------------------------------------------------------------------------
# PAR10 by hand
# ----------------------------------------------------------------------------------------------
def hand_scenario():
    """Cutoff 2100. a/b solvers, four instances with hand-chosen outcomes (see comments)."""
    ids = ["I1", "I2", "I3", "I4"]
    runs = {("I1", "a"): (100.0, "ok"), ("I1", "b"): (2100.0, "timeout"),
            ("I2", "a"): (2095.0, "ok"), ("I2", "b"): (50.0, "ok"),
            ("I3", "a"): (2100.0, "timeout"), ("I3", "b"): (2100.0, "timeout"),
            ("I4", "a"): (2090.0, "ok"), ("I4", "b"): (2100.0, "memout")}
    X = np.arange(4, dtype=float).reshape(4, 1)
    scn, _ = build(ids, X, runs, [0.05, 10.0, 3.0, 10.0], [1, 2, 3, 4], ["f0"], ["a", "b"], cutoff=2100.0)
    return scn


class TestScoringByHand:
    def test_cost_matrix(self):
        s = hand_scenario()
        assert s.penalty == 21000.0
        assert s.cost.loc["I1"].tolist() == [100.0, 21000.0]          # success / timeout
        assert s.cost.loc["I4"].tolist() == [2090.0, 21000.0]         # memout is an unsuccessful run
        assert s.cost.loc["I3"].tolist() == [21000.0, 21000.0]        # all-failure instance is kept
        assert len(s) == 4

    def test_success_pays_runtime_plus_feature_cost(self):
        s = hand_scenario()
        r = sm.replay(s, pd.Series("a", index=s.instance_ids), s.overhead)
        assert r.loc["I1", "solved"] and r.loc["I1", "cost"] == pytest.approx(100.05)

    def test_timeout_costs_the_penalty_without_stacking_overhead(self):
        s = hand_scenario()
        r = sm.replay(s, pd.Series("b", index=s.instance_ids), s.overhead)
        assert not r.loc["I1", "solved"] and r.loc["I1", "cost"] == 21000.0       # not 21000.05
        assert r.loc["I3", "cost"] == 21000.0                                      # all-fail

    def test_feature_overhead_can_push_a_success_past_the_cutoff(self):
        s = hand_scenario()
        learned = sm.replay(s, pd.Series("a", index=s.instance_ids), s.overhead)
        fixed = sm.replay(s, pd.Series("a", index=s.instance_ids), 0.0)
        assert fixed.loc["I2", "solved"] and fixed.loc["I2", "cost"] == 2095.0     # fixed solver, no overhead
        assert not learned.loc["I2", "solved"]                                      # 2095 + 10 = 2105 > 2100
        assert learned.loc["I2", "cost"] == 21000.0 and learned.loc["I2", "overhead_made_it_fail"]

    def test_exact_budget_boundary_counts_as_solved(self):
        s = hand_scenario()
        r = sm.replay(s, pd.Series("a", index=s.instance_ids), s.overhead)
        assert r.loc["I4", "solved"] and r.loc["I4", "cost"] == 2100.0             # 2090 + 10 == 2100

    def test_mean_and_summary(self):
        s = hand_scenario()
        r = sm.replay(s, pd.Series("a", index=s.instance_ids), s.overhead)
        # costs: 100.05, 21000, 21000, 2100 -> mean 11050.0125 ; solved 2
        summ = sm.summarize_policy(r)
        assert summ["mean_par10"] == pytest.approx((100.05 + 21000 + 21000 + 2100) / 4)
        assert summ["solved"] == 2 and summ["n"] == 4 and summ["median_time_solved_n"] == 2

    def test_vbs_and_sbs(self):
        s = hand_scenario()
        v = sm.replay(s, sm.vbs_choice(s), 0.0)
        assert v["cost"].tolist() == [100.0, 50.0, 21000.0, 2090.0]
        sbs, means = sm.select_sbs(s.cost)
        assert sbs == "a" and means["a"] == pytest.approx((100 + 2095 + 21000 + 2090) / 4)

    def test_relative_reduction_formula(self):
        assert sm.relative_reduction(4654.58, 3178.39) == pytest.approx(31.71, abs=0.01)
        assert sm.relative_reduction(100.0, 120.0) < 0

    def test_missing_run_is_an_audit_error_not_a_timeout(self):
        ids = ["I1", "I2"]
        runs = {("I1", "a"): (1.0, "ok"), ("I2", "a"): (2.0, "ok")}
        fv, rr, fs, fc, cv = make_tables(ids, np.zeros((2, 1)), {**runs, ("I1", "b"): (3.0, "ok"), ("I2", "b"): (4.0, "ok")},
                                         [0.0, 0.0], [1, 2], ["f0"], ["a", "b"])
        rr = rr.replace("I2,1,b,4.0,ok", "I2,1,b,?,ok")          # recorded run with a missing runtime
        desc = {"algorithm_cutoff_time": 100.0, "default_steps": ["g"], "feature_steps": {"g": {"provides": ["f0"]}},
                "features_deterministic": ["f0"], "metainfo_algorithms": {"a": {"deterministic": True}, "b": {"deterministic": True}}}
        tabs = {"feature_values.arff": sm.parse_arff(fv), "algorithm_runs.arff": sm.parse_arff(rr),
                "feature_runstatus.arff": sm.parse_arff(fs), "feature_costs.arff": sm.parse_arff(fc), "cv.arff": sm.parse_arff(cv)}
        with pytest.raises(sm.AuditError, match="missing"):
            sm.build_scenario(desc, tabs, strict_snapshot=False)

    def test_ok_run_beyond_cutoff_is_a_failure(self):
        ids = ["I1"]
        scn, audit = build(ids, np.zeros((1, 1)), {("I1", "a"): (150.0, "ok")}, [0.0], [1], ["f0"], ["a"], cutoff=100.0)
        assert scn.cost.loc["I1", "a"] == 1000.0 and not scn.success.loc["I1", "a"]
        assert any(c["name"].startswith("ok runs finish") and not c["passed"] for c in audit["checks"])


# ----------------------------------------------------------------------------------------------
# split, leakage and preprocessing
# ----------------------------------------------------------------------------------------------
class TestSplit:
    def test_fold10_locked_and_partitions(self, syn):
        scn, _ = syn
        sp = sm.make_split(scn.folds)
        assert set(sp.holdout_ids) == set(scn.folds.index[scn.folds == 10])
        assert not set(sp.dev_ids) & set(sp.holdout_ids)
        assert set(sp.dev_ids) | set(sp.holdout_ids) == set(scn.instance_ids)
        for i in sp.dev_ids:
            assert sp.partition[i] == (scn.folds[i] - 1) % 3
        assert sorted(sp.partition.unique()) == [0, 1, 2]

    def test_manifest_hash_is_stable_and_tamper_evident(self, syn):
        scn, _ = syn
        a, b = sm.make_split(scn.folds), sm.make_split(scn.folds)
        assert a.manifest_sha256 == b.manifest_sha256
        f2 = scn.folds.copy()
        f2.iloc[0] = 10 if f2.iloc[0] != 10 else 1
        assert sm.make_split(f2).manifest_sha256 != a.manifest_sha256

    def test_verify_split_catches_a_leak(self, syn):
        scn, _ = syn
        sp = sm.make_split(scn.folds)
        leaked = dataclasses.replace(sp, dev_ids=sp.dev_ids + [sp.holdout_ids[0]])
        with pytest.raises(sm.AuditError):
            sm.verify_split(leaked, scn.folds)


def _stable(table: pd.DataFrame) -> pd.DataFrame:
    return table.drop(columns=[c for c in table.columns if "seconds" in c]).reset_index(drop=True)


class TestNoLeakage:
    def test_development_results_ignore_every_holdout_value(self, syn):
        scn, _ = syn
        sp = sm.make_split(scn.folds)
        cands = sm.get_candidates(smoke=True)
        base = sm.run_development(scn, sp, cands)
        hold = sp.holdout_ids
        rng = np.random.default_rng(1)
        feats, cost, succ = scn.features.copy(), scn.cost.copy(), scn.success.copy()
        feats.loc[hold] = rng.normal(size=(len(hold), feats.shape[1])) * 1e6          # garbage features
        cost.loc[hold] = rng.uniform(0, 21000, size=(len(hold), cost.shape[1]))        # garbage outcomes
        succ.loc[hold] = ~succ.loc[hold]
        poisoned = dataclasses.replace(scn, features=feats, cost=cost, success=succ)
        again = sm.run_development(poisoned, sp, cands)
        pd.testing.assert_frame_equal(_stable(base.table), _stable(again.table))
        assert base.references["sbs"]["per_partition_sbs"] == again.references["sbs"]["per_partition_sbs"]
        assert base.chosen.name == again.chosen.name

    def test_sbs_is_selected_inside_each_training_split(self, syn):
        scn, _ = syn
        sp = sm.make_split(scn.folds)
        dev = sm.run_development(scn, sp, sm.get_candidates(smoke=True)[:1])
        dscn = scn.subset(sp.dev_ids)
        for p, name in dev.partition_sbs.items():
            tr = dscn.subset(sp.partition.index[sp.partition != p])
            assert name == sm.select_sbs(tr.cost)[0]

    def test_sbs_tie_break_is_by_name(self):
        cost = pd.DataFrame({"b": [1.0, 3.0], "a": [3.0, 1.0], "c": [9.0, 9.0]})
        assert sm.select_sbs(cost)[0] == "a"

    def test_imputer_statistics_come_from_the_training_partition_only(self):
        rng = np.random.default_rng(3)
        tr_X = pd.DataFrame(rng.normal(5, 1, size=(40, 3)), columns=list("xyz"), index=[f"t{i}" for i in range(40)])
        tr_X.iloc[::5, 0] = np.nan
        cost = pd.DataFrame(rng.uniform(0, 100, size=(40, 2)), columns=["a", "b"], index=tr_X.index)
        sel = sm.SolverSelector.fit(sm.get_candidates(smoke=True)[0], tr_X, cost, cutoff=100.0)
        assert sel.imputer.statistics_[0] == pytest.approx(tr_X["x"].median())
        # a held-out partition with very different values must not influence the stored medians
        far = pd.DataFrame(np.full((10, 3), 1e9), columns=list("xyz"))
        sel.predict_costs(far)
        assert sel.imputer.statistics_[0] == pytest.approx(tr_X["x"].median())

    def test_low_coverage_training_rows_do_not_shift_the_imputer(self):
        rng = np.random.default_rng(5)
        X = pd.DataFrame(rng.normal(0, 1, size=(30, 4)), columns=list("wxyz"), index=[f"r{i}" for i in range(30)])
        X.iloc[0, 1:] = np.nan                  # row r0: 1 of 4 finite -> below the 50% usability threshold
        X.iloc[0, 0] = 1e6                      # ...and extreme, so it would drag the median if it were used
        cost = pd.DataFrame(rng.uniform(0, 100, size=(30, 2)), columns=["a", "b"], index=X.index)
        sel = sm.SolverSelector.fit(sm.get_candidates(smoke=True)[0], X, cost, cutoff=100.0)
        assert sel.state["n_train_rows_used_for_regression"] == 29
        assert sel.imputer.statistics_[0] == pytest.approx(X["w"].iloc[1:].median())

    def test_input_allowlist_is_exactly_the_features(self, syn):
        scn, _ = syn
        assert list(scn.features.columns) == scn.feature_names
        for banned in ("instance_id", "repetition", "fold", "a", "b", "c", "g", "family"):
            assert banned not in scn.features.columns


# ----------------------------------------------------------------------------------------------
# selector, fallback, bundle
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fitted(syn):
    scn, _ = syn
    cand = sm.get_candidates(smoke=True)[1]
    return sm.SolverSelector.fit(cand, scn.features, scn.cost, cutoff=CUTOFF), scn


class TestSelector:
    def test_learns_the_planted_rule_and_beats_sbs(self, fitted):
        sel, scn = fitted
        _, dec = sel.decide(scn.features, scn.feature_ok)
        learned = sm.replay(scn, dec["chosen"], scn.overhead)["cost"].mean()
        sbs = sm.replay(scn, pd.Series(sel.sbs, index=scn.instance_ids), 0.0)["cost"].mean()
        assert sel.sbs == "c" and learned < 0.5 * sbs

    def test_predictions_are_bounded(self, fitted):
        sel, scn = fitted
        p = sel.predict_costs(scn.features * 1e9)
        assert p.to_numpy().min() >= 0 and p.to_numpy().max() <= sel.penalty

    def test_out_of_range_raw_predictions_are_clipped(self, fitted, monkeypatch):
        # A forest cannot extrapolate, so force raw outputs outside [0, penalty] to exercise the clip itself
        # (boosted models can overshoot in practice).
        sel, scn = fitted
        n = 4
        raw = np.tile([-50.0, 1e9, 5.0], (n, 1))
        monkeypatch.setattr(sel, "_raw_predict", lambda Z: raw[: len(Z)])
        p = sel.predict_costs(scn.features.iloc[:n])
        assert p["a"].eq(0.0).all() and p["b"].eq(sel.penalty).all() and p["c"].eq(5.0).all()

    def test_fallback_when_too_few_features_or_extraction_failed(self, fitted):
        sel, scn = fitted
        X = scn.features.iloc[:3].copy()
        X.iloc[0, :] = np.nan                                  # nothing usable
        X.iloc[1, :3] = np.nan                                 # 1 of 4 = 25% < 50%
        ok = pd.Series([True, True, False], index=X.index)     # row 2: extraction failed
        _, dec = sel.decide(X, ok)
        assert dec["used_fallback"].tolist() == [True, True, True]
        assert (dec["chosen"] == sel.sbs).all()
        assert dec["fallback_reason"].tolist() == ["insufficient_features", "insufficient_features", "feature_extraction_failed"]

    def test_partial_features_are_imputed_when_enough_remain(self, fitted):
        sel, scn = fitted
        X = scn.features.iloc[:5].copy()
        X.iloc[:, 3] = np.nan                                  # 3 of 4 present = 75%
        _, dec = sel.decide(X)
        assert not dec["used_fallback"].any()

    def test_fallback_still_pays_the_feature_attempt_in_the_replay(self, fitted):
        sel, scn = fitted
        sub = scn.subset(scn.instance_ids[:6])
        feat_ok = sub.feature_ok.copy()
        feat_ok.iloc[0] = False
        _, dec = sel.decide(sub.features, feat_ok)
        r = sm.replay(sub, dec["chosen"], sub.overhead)
        i0 = sub.instance_ids[0]
        assert dec.loc[i0, "chosen"] == sel.sbs
        assert r.loc[i0, "overhead"] == sub.overhead.loc[i0]
        assert r.loc[i0, "cost"] == pytest.approx(sub.runtime.loc[i0, sel.sbs] + sub.overhead.loc[i0])

    def test_identical_costs_tie_to_the_alphabetically_first_solver(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(30, 2)), columns=["u", "v"], index=[f"i{k}" for k in range(30)])
        cost = pd.DataFrame({"z": 5.0, "m": 5.0, "k": 5.0}, index=X.index)
        sel = sm.SolverSelector.fit(sm.get_candidates(smoke=True)[0], X, cost, cutoff=100.0)
        _, dec = sel.decide(X)
        assert set(dec["chosen"]) == {"k"} and sel.sbs == "k"


class TestBundle:
    def test_roundtrip_reproduces_predictions_and_schema_is_ordered(self, fitted, tmp_path):
        sel, scn = fitted
        side = sel.save(tmp_path / "b.joblib", {"note": "test"})
        loaded = sm.SolverSelector.load(tmp_path / "b.joblib")
        assert loaded.feature_names == scn.feature_names == side["schema"]["feature_names"]
        a, b = sel.recommend_many(scn.features), loaded.recommend_many(scn.features)
        pd.testing.assert_frame_equal(a, b)
        row = scn.features.iloc[[7]]
        assert loaded.recommend(row) == sel.recommend(row)
        # column order of the caller must not matter; the schema order is enforced
        shuffled = row[list(reversed(row.columns))]
        assert loaded.recommend(shuffled)["ranking"] == loaded.recommend(row)["ranking"]
        assert loaded.recommend(row.iloc[0].to_dict())["recommended_solver"] == loaded.recommend(row)["recommended_solver"]
        assert loaded.recommend(row.iloc[0].tolist())["recommended_solver"] == loaded.recommend(row)["recommended_solver"]

    def test_recommendation_ranking_is_sorted_and_bounded(self, fitted):
        sel, scn = fitted
        rec = sel.recommend(scn.features.iloc[[3]])
        costs = [r["predicted_par10"] for r in rec["ranking"]]
        assert costs == sorted(costs) and all(0 <= c <= sel.penalty for c in costs)
        assert rec["recommended_solver"] == rec["ranking"][0]["solver"] and len(rec["ranking"]) == 3

    @pytest.mark.parametrize("bad", [
        {"f0": 1.0, "not_a_feature": 2.0},          # unknown name
        {"f0": "abc"},                              # non-numeric
        [1.0, 2.0],                                 # wrong length
    ])
    def test_schema_violations_raise(self, fitted, bad):
        sel, _ = fitted
        with pytest.raises(sm.SchemaError):
            sel.recommend(bad)

    def test_duplicate_columns_and_multirow_are_rejected(self, fitted):
        sel, scn = fitted
        dup = pd.DataFrame([[1, 2]], columns=["f0", "f0"])
        with pytest.raises(sm.SchemaError):
            sm.validate_features(dup, scn.feature_names)
        with pytest.raises(sm.SchemaError):
            sel.recommend(scn.features.iloc[:2])

    def test_missing_and_infinite_values_become_nan(self, fitted):
        sel, scn = fitted
        d = {"f0": float("inf"), "f1": None, "f2": 0.3, "f3": 0.1}
        out = sm.validate_features(d, scn.feature_names)
        assert out.isna().iloc[0].tolist() == [True, True, False, False]
        assert sel.recommend(d)["n_missing_features"] == 2

    def test_tampered_bundle_is_refused(self, fitted, tmp_path):
        sel, _ = fitted
        sel.save(tmp_path / "b.joblib")
        with open(tmp_path / "b.joblib", "ab") as fh:
            fh.write(b"x")
        with pytest.raises(ValueError, match="SHA-256"):
            sm.SolverSelector.load(tmp_path / "b.joblib")


# ----------------------------------------------------------------------------------------------
# freeze gate and holdout
# ----------------------------------------------------------------------------------------------
class TestFreezeAndHoldout:
    def run(self, tmp_path, syn):
        scn, _ = syn
        sp = sm.make_split(scn.folds)
        cands = sm.get_candidates(smoke=True)
        dev = sm.run_development(scn, sp, cands)
        fr = tmp_path / "frozen.json"
        return scn, sp, cands, dev, fr

    def test_holdout_refuses_without_a_freeze_file(self, tmp_path, syn):
        scn, sp, cands, dev, fr = self.run(tmp_path, syn)
        with pytest.raises(sm.FreezeError):
            sm.evaluate_holdout(scn, sp, fr, cands)

    def test_holdout_refuses_a_freeze_for_a_different_split(self, tmp_path, syn):
        scn, sp, cands, dev, fr = self.run(tmp_path, syn)
        sm.freeze_selection(fr, sp, dev, cands, sm.SEED, "test", scn.penalty)
        other = dataclasses.replace(sp, manifest_sha256="0" * 64)
        with pytest.raises(sm.FreezeError):
            sm.evaluate_holdout(scn, other, fr, cands)

    def test_end_to_end_metrics_are_consistent(self, tmp_path, syn):
        scn, sp, cands, dev, fr = self.run(tmp_path, syn)
        frozen = sm.freeze_selection(fr, sp, dev, cands, sm.SEED, "test", scn.penalty)
        assert frozen["chosen"]["name"] == dev.chosen.name and frozen["holdout_opened"] is False
        assert dev.ranking.iloc[0]["candidate"] == dev.chosen.name
        res = sm.evaluate_holdout(scn, sp, fr, cands)
        m, inst = res.metrics, res.instances
        assert m["n_instances"] == len(sp.holdout_ids) == len(inst)
        pol = m["policies"]
        assert pol["vbs"]["mean_par10"] <= pol["selector_solver_only"]["mean_par10"] + 1e-9
        assert pol["selector"]["mean_par10"] >= pol["selector_solver_only"]["mean_par10"] - 1e-9   # overhead never helps
        assert m["vs_sbs"]["relative_reduction_pct"] == pytest.approx(
            100 * (pol["sbs"]["mean_par10"] - pol["selector"]["mean_par10"]) / pol["sbs"]["mean_par10"])
        p = m["vs_sbs"]["paired"]
        assert p["a_cheaper"] + p["a_costlier"] + p["tied"] == m["n_instances"]
        same, diff = m["vs_sbs"]["same_solver_as_sbs"]["n"], m["vs_sbs"]["different_solver_than_sbs_paired"]["n"]
        assert same + diff == m["n_instances"]
        assert m["frozen_selection_sha256"] and res.selector.sbs == sm.select_sbs(scn.subset(sp.dev_ids).cost)[0]
        lo, hi = m["vs_sbs"]["bootstrap"]["mean_diff_ci"]
        assert lo <= m["vs_sbs"]["bootstrap"]["mean_diff_selector_minus_sbs"] <= hi

    def test_bootstrap_is_seeded(self):
        a, b = np.array([1.0, 5, 3, 9, 2]), np.array([4.0, 5, 6, 9, 1])
        assert sm.paired_bootstrap(a, b, n_boot=500, seed=7) == sm.paired_bootstrap(a, b, n_boot=500, seed=7)
        assert sm.paired_bootstrap(a, b, n_boot=500, seed=7) != sm.paired_bootstrap(a, b, n_boot=500, seed=8)

    def test_paired_summary_counts(self):
        s = sm.paired_summary(np.array([1.0, 5, 3]), np.array([2.0, 5, 1]))
        assert (s["a_cheaper"], s["tied"], s["a_costlier"]) == (1, 1, 1)
        assert s["total_saved_by_a"] == 1.0 and s["total_lost_by_a"] == 2.0

    def test_demo_recommendation_does_not_need_outcomes(self, fitted, syn):
        sel, scn = fitted
        sp = sm.make_split(scn.folds)
        iid = sm.demo_instance_id(sp)
        assert iid == sorted(sp.holdout_ids)[0]
        rec = sm.recommend_instance(sel, scn.features, iid)
        assert "observed" not in rec and "recommended_solver" in rec
        rev = sm.reveal_instance(scn, iid, rec)
        assert rev["recommended_solver"] == rec["recommended_solver"] and len(rev["observed"]) == 3
        assert rev["verdict"]


# ----------------------------------------------------------------------------------------------
# real benchmark (pinned revision, cached)
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    try:
        return sm.load_scenario(Path(__file__).resolve().parents[1] / "data_cache")
    except ConnectionError as exc:  # pragma: no cover - offline
        pytest.skip(f"pinned data unavailable: {exc}")


class TestFamily:
    @pytest.mark.parametrize("iid,fam", [
        ("benchmarks/pms_crafted/frb/frb20-11-1.partial.wcnf", "frb"),
        ("benchmarks/pms_crafted/maxclicque/structured/hamming8-4.clq.wcnf", "maxclicque"),
        ("benchmarks/pms_industrial/bcp-syn/normalized-5xp1.b.wcnf", "bcp-syn"),
        ("loose/file.wcnf", "loose"), ("file.wcnf", "unknown")])
    def test_family_is_the_folder_under_the_track(self, iid, fam):
        assert sm.family_of(iid) == fam


class TestRealData:
    def test_snapshot_counts_and_allowlist(self, real):
        scn, audit = real
        obs = audit["snapshot_observed"]
        assert obs == sm.EXPECTED_SNAPSHOT and audit["all_hard_checks_passed"]
        assert len(scn.feature_names) == 37 and scn.feature_names[:3] == ["numVars", "numClauses", "perc_soft"]
        assert list(scn.features.columns) == scn.feature_names
        assert scn.cutoff == 2100.0 and scn.penalty == 21000.0
        assert (~scn.success.any(axis=1)).sum() == 129           # unsolved-by-all instances are kept
        assert audit["ok_runs_where_runtime_plus_feature_cost_exceeds_cutoff"] == 0

    def test_split_sizes(self, real):
        scn, _ = real
        sp = sm.make_split(scn.folds)
        assert (len(sp.dev_ids), len(sp.holdout_ids)) == (789, 87)
        assert sp.summary()["partition_sizes"] == {0: 262, 1: 264, 2: 263}

    def test_costs_match_the_raw_file_for_hand_picked_runs(self, real):
        scn, _ = real
        raw = (Path(__file__).resolve().parents[1] / "data_cache" / sm.SCENARIO_ID / sm.DATA_REVISION[:12] /
               "algorithm_runs.arff").read_text().splitlines()
        first = "benchmarks/pms_crafted/frb/frb20-11-1.partial.wcnf"
        line = next(l for l in raw if l.startswith(first + ",1,akmaxsat_ls,"))
        assert line.endswith(",167.52,ok")                      # success: cost == recorded runtime
        assert scn.cost.loc[first, "akmaxsat_ls"] == 167.52
        to = next(l for l in raw if l.endswith(",2100,timeout"))   # timeout: cost == penalty
        iid, _, solver, *_ = to.split(",")
        assert scn.cost.loc[iid, solver] == 21000.0 and not scn.success.loc[iid, solver]

    def test_hash_mismatch_is_refused(self, real, tmp_path):
        import shutil
        src = Path(__file__).resolve().parents[1] / "data_cache" / sm.SCENARIO_ID / sm.DATA_REVISION[:12]
        for f in sm.SCENARIO_FILES:
            shutil.copy(src / f, tmp_path / f)
        (tmp_path / "cv.arff").write_text((tmp_path / "cv.arff").read_text() + "\n% tampered\n")
        with pytest.raises(sm.AuditError, match="sha256"):
            sm.fetch_scenario_files(data_dir=tmp_path)
        folder, info = sm.fetch_scenario_files(data_dir=tmp_path, verify_hash=False)
        assert not info["files"]["cv.arff"]["matches_pinned_revision"]


class TestNotebookConsistency:
    def test_notebook_embeds_the_current_module_byte_for_byte(self):
        import json
        root = Path(__file__).resolve().parents[1]
        nb_path = root / "Algorithm_Selection_MAXSAT_Colab.ipynb"
        if not nb_path.exists():
            pytest.skip("notebook not built")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
        writer = next(c for c in cells if c.startswith("%%writefile solvermatch_work/src/solvermatch.py"))
        embedded = writer.split("\n", 1)[1] + "\n"
        assert embedded == (root / "solvermatch.py").read_text(encoding="utf-8")
