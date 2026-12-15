# SolverMatch: Learning to Choose the Best MaxSAT Solver

**Technical report: algorithm selection by regression on the ASlib scenario MAXSAT12-PMS (standard CPU)**

| | |
|:----|:----------------|
| Code, notebook, outputs | [https://github.com/yamanmohanned/solvermatch-maxsat](https://github.com/yamanmohanned/solvermatch-maxsat) |
| Software version | SolverMatch 1.1.0 (module SHA-256 `9760c1327eb6a800…`) |
| Data | ASlib `MAXSAT12-PMS`, pinned commit `551b22beef8df17de59286b4822ef720e0aa4d6f` |
| Run environment | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 logical CPUs, Python 3.13.18, no accelerator |
| Seed | 42 |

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
17. Appendix A: the 35 data-audit checks
18. Appendix B: the 37 model inputs
19. Appendix C: every holdout instance

## 1. Abstract

Partial MaxSAT solvers differ widely in which instances they solve quickly, so a portfolio of solvers plus a rule that picks
one per instance can beat any single solver. We ask whether a lightweight regression model, using only the 37 precomputed
structural features of an instance, can pick a solver that lowers timeout-penalised runtime (PAR10) relative to always running the best
fixed solver (the Single Best Solver, SBS). The model predicts a penalised cost for each of 6 solvers and recommends the cheapest.
On ASlib `MAXSAT12-PMS` (876 instances, 5,256 recorded runs, cutoff 2,100 s) the official fold 10 (87 instances)
was locked as the final holdout before any modelling; four configurations were compared on folds 1-9 by out-of-fold, feature-cost-aware PAR10;
the winner (a random forest) was frozen and scored once.

**On the final holdout** the selector reaches a mean PAR10 of **5,842.63 s** against **7,056.63 s** for the SBS, a relative
reduction of **17.2%** (approximate paired-bootstrap 95% interval 4.4% to 31.9%),
and it solves 63/87 instances against 58/87. The oracle (VBS) reaches 5,610.77 s (64/87). The selector closes
84.0% of the SBS-to-VBS gap. **The improvement is concentrated in 5 instances** where the SBS timed out and the
selector found a solver that finishes (97.7% of the PAR10 reduction); 23 of the 87 holdout instances are unsolvable by every solver. The model choice is a
near-tie among four candidates and changes with the scikit-learn version (an older stack freezes a different model and gives a 13.8% reduction).
A later, opt-in wider search found a candidate that is better on the development folds (3,023.29 against 3,195.55 s) but is
indistinguishable from the frozen model on a labelled post-hoc second look at fold 10 (5,840.49 against 5,842.63 s).
A GPU is not part of the method and no GPU benefit is claimed.

### 1.1 Findings at a glance

| Question | Answer (measured) | Label |
|:-------------------------------------|:-------------------------------------|:----------------------|
| Does the selector beat the best fixed solver on unseen data? | Yes on this fold: PAR10 5,842.63 s against 7,056.63 s (17.2% lower), 63/87 against 58/87 solved | FINAL HOLDOUT |
| How sure is that? | Approximate interval 4.4% to 31.9%; one fold of 87 instances; probably too narrow | FINAL HOLDOUT |
| Where does the gain come from? | 5 instances where the SBS timed out (97.7% of the reduction) | FINAL HOLDOUT |
| How close to the oracle? | 84.0% of the SBS-to-VBS gap closed; oracle 5,610.77 s | FINAL HOLDOUT |
| Does the feature cost matter? | 26.12 s in total; 0.03 s of mean PAR10 | FINAL HOLDOUT |
| Is the chosen model clearly the best of the four? | No: four candidates within 56.2 s; an older library stack picks another | DEVELOPMENT |
| Did the wider search help? | Better on development (3,023.29 against 3,195.55 s), no measurable change on fold 10 (-2.14 s) | DEVELOPMENT, POST-HOC |
| Does a GPU help? | Not measured; the cuda path was never run on a GPU | not measured |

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
  CPU in about 11 s (`python solvermatch.py run`) and in a Colab notebook.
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
| Solver / algorithm | One of the 6 recorded solvers: `DSWPM1_924`, `akmaxsat`, `akmaxsat_ls`, `pwbo2.1`, `qmaxsat0.21comp`, `qmaxsat0.21g2comp`. |
| Feature | One of the 37 numeric structural properties of an instance, computed once by the benchmark's `group_basics` step. |
| Cutoff | The time limit per run: 2,100 s. |
| PAR10 | Penalised average runtime with factor 10. A successful run costs its runtime in seconds; an unsuccessful run costs 10 × cutoff = 21,000 s. Lower is better. |
| SBS | *Single Best Solver*: the one fixed solver with the lowest mean PAR10 on the training data (selected inside each training split here). The practical baseline. |
| VBS | *Virtual Best Solver*: the best observed solver per instance. A retrospective oracle that cannot be deployed; an optimistic reference. |
| Feature overhead | The recorded cost of computing the features. The learned policy pays it; the SBS and VBS do not. |
| Replay | Scoring a decision by looking up the recorded run of the chosen solver instead of running it. It is not a live solver trial. |
| Censoring | A timed-out run's true completion time is unknown (it is only known to exceed the cutoff). The 21,000 s penalty is an evaluation convention, not a measured time. |
| Out-of-fold | A prediction made by a model that did not see that instance during fitting. |

Because the regression target mixes real runtimes with a large penalty, predicted values are *expected PAR10 costs*, not predicted runtimes.
Accuracy of the winner label alone is not used to judge the system, because near-tied solvers have interchangeable costs.

## 4. Data and exploratory analysis

### 4.1 Source and integrity

The data are the ASlib scenario `MAXSAT12-PMS` ([https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS](https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS)), pinned to commit `551b22beef8df17de59286b4822ef720e0aa4d6f`.
Only six small files are fetched (about 0.9 MB in total): `description.txt`, `feature_values.arff`,
`algorithm_runs.arff`, `feature_runstatus.arff`, `feature_costs.arff` and `cv.arff`. Each file's SHA-256 is verified against the recorded value
(`outputs/audit_summary.json`). The data are not redistributed in the repository; downloads are cached locally.

### 4.2 Audit

A strict ARFF parser (column names come from the file headers; `?` becomes a missing value) feeds an audit with 35 checks, all of which
passed. They cover key uniqueness for every table, identical instance sets across the five tables, one fold per
instance, complete instance × solver coverage, finite non-negative runtimes, that `ok` runs finish within the cutoff, that non-`ok` runs record
runtime = cutoff (censoring), that feature extraction succeeded for every instance, and agreement with the documented snapshot.
**A missing run is never silently converted into a timeout**; it would stop the audit.

| Quantity | Observed |
|:----|:----------------|
| Instances | 876 |
| Structural features | 37 |
| Solvers | 6 |
| Recorded runs (one repetition) | 5,256 (3,091 `ok`, 2,165 `timeout`) |
| Instances solved by no solver | 129 (kept in every evaluation) |
| Cutoff | 2,100 s |
| Official folds | 10 (sizes 87, 88, 88, 87, 88, 88, 88, 88, 87, 87) |
| Missing or infinite feature cells | 0 / 0 |
| Longest `ok` runtime | 2,094.69 s |
| `ok` runs whose runtime plus feature cost exceeds the cutoff | 0 |

### 4.3 Solvers (development folds 1-9, n = 789)

| Solver | Solved | Solved rate | Mean PAR10 (s) | Median time when solved (s) | Uniquely fastest on | Tied fastest on |
|:--------------------------------|-----------:|----------:|--------------:|----------:|-------------:|-----------:|
| `DSWPM1_924` | 374/789 | 47.4% | 11,127.56 | 9.63 | 66 | 10 |
| `akmaxsat` | 344/789 | 43.6% | 11,891.02 | 1.03 | 40 | 86 |
| `akmaxsat_ls` | 344/789 | 43.6% | 11,891.04 | 1.04 | 53 | 89 |
| `pwbo2.1` | 543/789 | 68.8% | 6,593.77 | 7.62 | 20 | 7 |
| `qmaxsat0.21comp` | 607/789 | 76.9% | 4,913.68 | 5.81 | 152 | 36 |
| `qmaxsat0.21g2comp` | 616/789 | 78.1% | 4,654.58 | 4.04 | 235 | 30 |

*Exploration used only the development folds.* Every one of the six solvers is the strictly fastest on some instances
(566 instances have a unique best solver, 117 have tied best solvers and
106 are solved by none). Of the 683 solvable instances, the SBS (`qmaxsat0.21g2comp`) is *not* a best
solver on 418. This complementarity is what makes selection worthwhile; it is the necessary condition, not
proof that a model can exploit it. Figure 1 shows each solver's success rate and mean PAR10.

![Figure 1 (DEVELOPMENT, folds 1-9): solver outcomes](outputs/figures/fig1_solver_outcomes_development.png)

### 4.4 Instance families

The 876 instances come from 17 benchmark families. Families are spread across all ten official folds, so fold 10 contains
families that also occur in folds 1-9 (all 87 holdout instances come from families seen in development).
The result therefore speaks to held-out *instances of this benchmark*, not to unseen families.

| Family | Instances (all folds) |
|:-------------------------------------|--------------:|
| `pbo-mqc` | 168 |
| `maxclicque` | 158 |
| `maxone` | 140 |
| `bcp-syn` | 74 |
| `bcp-msp` | 64 |
| `bcp-fir` | 59 |
| `bcp-hipp-yRa1` | 55 |
| `min-enc` | 42 |
| `bcp-mtg` | 40 |
| `frb` | 25 |
| `pbo-routing` | 15 |
| `protein_ins` | 12 |
| `aes` | 7 |
| `haplotype-assembly` | 6 |
| `pseudo` | 4 |
| `circuit-trace-compaction` | 4 |
| `job-shop` | 3 |

### 4.5 Features

The 37 model inputs, in schema order, are `numVars`, `numClauses`, `perc_soft`, `soft_mean`, `soft_std`, `soft_min`, `soft_max`, `var_clauses_ratio`, `vcg_var_mean`, `vcg_var_std`, `vcg_var_min`, `vcg_var_max`, `vcg_var_spread`, `vcg_cls_mean`, `vcg_cls_std`, `vcg_cls_min`, `vcg_cls_max`, `vcg_cls_spread`, `pnr_var_mean`, `pnr_var_std`, `pnr_var_min`, `pnr_var_max`, `pnr_var_spread`, `pnr_cls_mean`, `pnr_cls_std`, `pnr_cls_min`, `pnr_cls_max`, `pnr_cls_spread`, `unary`, `binary`, `trinary`, `horn_mean`, `horn_std`, `horn_min`, `horn_max`, `horn_spread`, `horn`. By their names they are
clause/variable counts, soft-clause weight statistics (`soft_*`), variable-clause-graph degree statistics (`vcg_*`),
positive/negative-literal ratio statistics (`pnr_*`), clause-length proportions (`unary`, `binary`, `trinary`) and Horn-clause statistics (`horn*`).
7 of the 37 features never vary on the development folds
(`soft_mean`, `soft_std`, `soft_min`, `soft_max`, `pnr_cls_min`, `pnr_cls_max`, `pnr_cls_spread`). On those folds every soft clause has weight 1 (`soft_min` = `soft_max` = `soft_mean` = 1 and `soft_std` = 0), which is why the weight statistics carry no information here;
tree models ignore constant inputs. Appendix B lists all 37 inputs with their development-fold ranges. Feature extraction is the `group_basics` step with a 500 s feature cutoff; its recorded cost is small
(mean 0.15 s, median 0.02 s, maximum 21.92 s).

![Figure 2 (DEVELOPMENT): two instances whose best solvers differ](outputs/figures/fig2_feature_examples_development.png)

## 5. Method

### 5.1 Inputs and leakage controls

Model inputs are restricted to the 37 structural features named in `description.txt` (an *allow-list*). Instance ids, repetitions, benchmark
families, folds, run statuses, solver runtimes and feature costs are used only for joining, splitting, reporting and scoring; they are never model inputs
(a unit test checks that none of these appears among the model's columns, and the saved bundle verifies the schema). All preprocessing is fitted inside the
training partition it is used for.

### 5.2 Split

* **Locked holdout:** official fold 10 (87 instances) is written to a hashed split manifest (`1eca0a66241a3944…`) before any modelling.
* **Development:** folds 1-9 (789 instances) are grouped into three partitions by `(fold − 1) mod 3` (sizes 262, 264, 263). Each partition is
  predicted once by a model fitted on the other two, giving 789 out-of-fold decisions per policy. All rows of an instance stay together.

### 5.3 Target

For each instance and solver the target is the *raw PAR10 cost*: the recorded runtime if the run succeeded within the cutoff, otherwise 21,000 s. No log transform is applied.
Predictions are clipped to [0, 21,000] s.

### 5.4 Models (four fixed candidates)

| Candidate | Model | Settings |
|:------------------------------------|:-------------------------------------|:-------------------------------------|
| `rf_depth6_leaf8` | Random forest (one multi-output forest for all six costs) | 96 trees, max_depth 6, min_samples_leaf 8 |
| `rf_depth10_leaf4` | Random forest | 96 trees, max_depth 10, min_samples_leaf 4 |
| `hgb_leaves8_leaf20` | Histogram gradient boosting (one regressor per solver) | 65 iterations, learning rate 0.10, max_leaf_nodes 8, min_samples_leaf 20, no early stopping |
| `hgb_leaves12_leaf12` | Histogram gradient boosting | 65 iterations, learning rate 0.10, max_leaf_nodes 12, min_samples_leaf 12, no early stopping |

The search is deliberately small (two settings per family) so that it can be listed, fixed in advance and repeated quickly. Median imputation with
missing-value indicators is fitted inside each training partition. Parallelism is capped at 2 workers and seed 42 is used throughout.

### 5.5 Decision rule and fallback

The selector recommends the solver with the lowest predicted cost. Ties go to the solver with the lower training PAR10, then to the solver name. If fewer than half
of the 37 features are usable (or extraction failed), the policy falls back to the training-selected SBS. The fallback never triggered on the holdout.

### 5.6 Scoring by replay

For an instance *i*, chosen solver *s*, recorded runtime *t*(*i*,*s*), status, and feature cost *c*(*i*):

* **Fixed solver (SBS) and oracle (VBS):** cost = *t* if the run succeeded (status `ok`), otherwise 21,000 s. No feature cost.
* **Learned policy:** the run counts as solved only if it succeeded **and** *t* + *c* ≤ 2,100 s; then cost = *t* + *c*, otherwise 21,000 s (the feature cost is *not* stacked on the penalty).
* **Relative reduction versus the SBS:** 100 × (PAR10<sub>SBS</sub> − PAR10<sub>selector</sub>) / PAR10<sub>SBS</sub>; positive favours the selector.

Worked cases (unit tests and an independent stdlib recomputation check them): a 100 s success with 0.05 s of features costs 100.05 s; a timeout costs 21,000 s; a
2,095 s success plus 10 s of features exceeds the cutoff and costs 21,000 s for the learned policy, but 2,095 s for a fixed solver with no overhead; 2,090 s + 10 s sits exactly on the
budget and counts as solved. In this snapshot no real `ok` run is pushed past the cutoff by its feature cost, so that rule is exercised by unit tests and a labelled what-if only.

### 5.7 Model selection and freezing

Among the four candidates the one with the lowest pooled out-of-fold, feature-cost-aware PAR10 on folds 1-9 is chosen; exact ties go to the lower-capacity candidate. The choice is written to
`outputs/frozen_selection.json` together with the split-manifest hash (`holdout_opened: false`). The holdout stage refuses to run if that file is missing or refers to a different split.
Only after that is the chosen configuration refit on all 789 development instances (with the SBS re-selected on the same instances) and replayed once on fold 10.

### 5.8 Statistics

Paired differences use the identical 87 instances for both policies. The bootstrap is a percentile bootstrap over instances (paired, 10,000 resamples, seed 42). It is **approximate and conditional on this single split**;
instances from the same family are correlated, so instance-level resampling understates uncertainty and the nominal 95% coverage is not guaranteed.
Train-versus-validation PAR10 is used to diagnose over- and under-fitting; RMSE and MAE of the penalised target are secondary diagnostics only because the target is censored.

### 5.9 Compute budget and reproducibility

Downloads are cached; the search is small; CPU parallelism is bounded; the seed and dependency versions are recorded; wall-clock time is measured per stage. The full pipeline took
10.6 s on 4 logical CPUs with a cold download cache (load and audit 1.8 s, development cross-validation 4.4 s, holdout refit and replay 0.30 s,
bundle save and reload 0.23 s, figures 1.4 s). No GPU or TPU is used.

## 6. Development results (model selection)

*DEVELOPMENT: pooled out-of-fold predictions on folds 1-9 (789 decisions per policy). This is selection evidence, not a final result.*

| Policy | Mean PAR10 (s) | Solved |
|---|---:|---:|
| SBS (selected inside each training split: `qmaxsat0.21g2comp` in all three) | 4,654.58 | 616/789 |
| VBS oracle (retrospective) | 2,853.39 | 683/789 |

| Candidate | Val PAR10 (s) | Solved | Train PAR10 (s) | Val − train (s) | Reduction vs SBS | Gap to VBS closed |
|:-------------------------------------|-------------:|-----------:|-------------:|--------:|--------------:|----------:|
| `rf_depth6_leaf8` | 3,231.54 | 669/789 | 2,993.96 | 237.6 | 30.6% | 79.0% |
| `rf_depth10_leaf4` **(chosen)** | 3,204.10 | 670/789 | 2,915.53 | 288.6 | 31.2% | 80.5% |
| `hgb_leaves8_leaf20` | 3,210.06 | 670/789 | 2,879.79 | 330.3 | 31.0% | 80.2% |
| `hgb_leaves12_leaf12` | 3,260.29 | 668/789 | 2,872.54 | 387.7 | 30.0% | 77.4% |

| Candidate | Model | Val RMSE (s) | Val MAE (s) | Fit time per fit (s) |
|:------------------------------------|:-------------------------------------|-----------:|-----------:|-------:|
| `rf_depth6_leaf8` | Random Forest (96 trees, max_depth=6, min_leaf=8) | 5,615.9 | 3,331.5 | 0.16 |
| `rf_depth10_leaf4` | Random Forest (96 trees, max_depth=10, min_leaf=4) | 5,165.0 | 2,748.0 | 0.18 |
| `hgb_leaves8_leaf20` | Hist. Gradient Boosting (65 iters, lr=0.1, leaves=8, min_leaf=20) | 4,936.9 | 2,474.9 | 0.33 |
| `hgb_leaves12_leaf12` | Hist. Gradient Boosting (65 iters, lr=0.1, leaves=12, min_leaf=12) | 4,817.1 | 2,260.3 | 0.44 |

![Figure 3 (DEVELOPMENT): model selection](outputs/figures/fig3_model_selection_development.png)

**Reading the table.**

* All four candidates beat the SBS out of fold. `rf_depth10_leaf4` was chosen (31.2% below the SBS, 80.5% of the SBS-to-VBS gap closed).
* **The four candidates are a near-tie:** they lie within 56.2 s PAR10 of each other, and `rf_depth10_leaf4` won by 6.0 s over the runner-up.
* **Over-fitting:** validation PAR10 is higher than training PAR10 for every candidate (gaps 237.6 to 387.7 s), so some over-fitting is present. The deeper forest has a larger gap than the shallow one
  but still validates better, i.e. the shallow forest is closer to under-fitting for this signal. Training PAR10 is measured on the rows each model was fitted on (pooled over the three fits), so it is optimistic by construction.
* Out-of-fold RMSE is large in absolute terms (thousands of penalised seconds) because the target contains 21,000 s penalties; this is why policy PAR10, not RMSE, drives the choice.

### 6.1 Sensitivity to the random seed (development folds only)

After freezing, the four candidates were re-scored on the development folds with seeds 1, 2, 3, 4, 5 (the holdout was not read). Boosting is deterministic here; only the forests move.

| Seed | Chosen | `rf_depth6_leaf8` | `rf_depth10_leaf4` | `hgb_leaves8_leaf20` | `hgb_leaves12_leaf12` |
|-------:|:-------------------------------|-----------------------------:|-------------------------------:|----------------------------------:|------------------------------------:|
| 1 | `rf_depth6_leaf8` | 3,178.88 | 3,234.43 | 3,210.06 | 3,260.29 |
| 2 | `rf_depth10_leaf4` | 3,232.49 | 3,204.76 | 3,210.06 | 3,260.29 |
| 3 | `rf_depth10_leaf4` | 3,232.65 | 3,152.03 | 3,210.06 | 3,260.29 |
| 4 | `rf_depth10_leaf4` | 3,237.63 | 3,103.10 | 3,210.06 | 3,260.29 |
| 5 | `rf_depth10_leaf4` | 3,202.25 | 3,151.29 | 3,210.06 | 3,260.29 |

The chosen forest's validation PAR10 ranges from 3,103.1 to 3,234.4 s over these seeds, a wider range than the 56.2 s between the four candidates at seed 42, and `rf_depth10_leaf4` is selected under 4 of 5 seeds.
**The choice among these four is therefore not statistically meaningful; it should be read as one reasonable member of a near-tie.**

### 6.2 Sensitivity to the library stack

The whole protocol was repeated in an older stack (numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1). The two forests reproduce to within 0.02 s of PAR10, but histogram boosting does not (it moves by up to 45.5 s), so the development ranking changes
and the frozen choice becomes `hgb_leaves8_leaf20`. Under that stack the holdout result is 6,079.75 s PAR10 (13.8% below the SBS, 62/87 solved; approximate interval
3.3% to 27.4%). The headline of this report is the pre-declared primary run (`requirements-lock.txt`), not the better of the two.

## 7. Final holdout results

*FINAL HOLDOUT: official fold 10, 87 instances. The frozen configuration `rf_depth10_leaf4` was refit on folds 1-9 and scored once.*

| Policy | Mean PAR10 (s) | Solved | Solved rate | Median time when solved (s) | Feature overhead, total (s) |
|:-------------------------------------|-------------:|----------:|----------:|----------:|--------------:|
| SBS `qmaxsat0.21g2comp` | 7,056.63 | 58/87 | 66.7% | 2.42 | 0.00 |
| Selector (pays feature cost) | 5,842.63 | 63/87 | 72.4% | 1.52 | 26.12 |
| Selector, solver time only (sensitivity) | 5,842.60 | 63/87 | 72.4% | 1.52 | 0.00 |
| VBS oracle (retrospective) | 5,610.77 | 64/87 | 73.6% | 0.75 | 0.00 |

![Figure 4 (FINAL HOLDOUT): mean PAR10 and solved count](outputs/figures/fig4_holdout_comparison.png)

**Headline.** Relative to the SBS the selector changes mean PAR10 by **-1,214.00 s** (17.2% relative reduction) and solves **5 more instances**;
it closes 84.0% of the SBS-to-VBS gap (development: 80.5%). The approximate paired bootstrap interval (10,000 resamples, seed 42) is
[-2,378.2, -269.5] s for the mean difference and [4.4%, 31.9%] for the relative reduction; it is conditional on this split and probably too narrow
because of within-family correlation. The regret against the oracle is 231.86 s PAR10.

**Feature overhead.** The selector pays 26.12 s of feature extraction in total over 87 instances, i.e. 0.03 s of mean PAR10. Scored on solver time alone it reaches
5,842.60 s (17.2% below the SBS), so the overhead does not drive the result. It never turned a success into a failure.

### 7.1 Paired analysis against the SBS

Over the 87 identical instances the selector is cheaper on **23**, costlier on **35** and tied on **29**. It picked the SBS's own solver on 35 instances; there the only
difference is 2.18 s of feature overhead in total (it is costlier on 26 of them for that reason alone). On the other 52 instances it is cheaper 23 times, costlier 9 times and tied 20 times, saving
105,793.91 s and losing 173.71 s in total. The savings are dominated by timeouts avoided, each valued at the 21,000 s penalty.

![Figure 5 (FINAL HOLDOUT): paired comparison](outputs/figures/fig5_holdout_paired.png)

### 7.2 Where the improvement comes from

| Group | Instances | Contribution to the mean paired difference (s) |
|:-------------------------------|--------------:|-------------------:|
| SBS timed out, selector solved | 5 | -1,185.68 |
| All other instances | 82 | -28.32 |
| Total (selector − SBS) | 87 | -1,214.00 |

The 5 instances where the SBS failed and the selector succeeded account for **97.7%** of the improvement. Moving one holdout instance between "solved quickly" and "timed out" changes the holdout
mean PAR10 by about 241.38 s (19.9% of the selector's advantage). **This is the most important caveat of the result.**

### 7.3 Failure analysis

* 23 of the 87 holdout instances (26.4%; development: 13.4%) are solved by no solver. Every policy pays 21,000 s on them, an irreducible floor of 5,551.72 s mean PAR10.
* The selector leaves 24 instances unsolved: 23 unsolvable ones and **1 avoidable timeout** (an instance that some solver solves). The SBS solves none of the avoidable cases either.
* The selector never timed out where the SBS succeeded (0 cases), and the SBS fallback never triggered (0).

Avoidable timeouts (solvable by some solver, missed by the selector):

| Instance (benchmark path) | Selected (outcome) | Selector cost (s) | SBS cost (s) | Oracle solver (cost) | Selector − SBS (s) |
|:-------------------------------------|:----------------------------------|--------------:|--------------:|:---------------------------|-------------:|
| `pms_industrial/bcp-msp/normalized-ii32d1.wcnf` | `qmaxsat0.21g2comp` (timeout) | 21,000.00 | 21,000.00 | `akmaxsat` (1,186.05 s) | +0.00 |

Largest losses against the SBS (the first row is the demo instance of Section 8):

| Instance (benchmark path) | Selected (outcome) | Selector cost (s) | SBS cost (s) | Oracle solver (cost) | Selector − SBS (s) |
|:-------------------------------------|:-----------------------------|-------------:|-------:|:---------------------------------|-------------:|
| `pms_crafted/frb/frb20-11-2.partial.wcnf` | `akmaxsat` (ok) | 137.44 | 0.28 | `qmaxsat0.21g2comp` (0.28 s) | +137.16 |
| `pms_crafted/maxclicque/structured/hamming8-4.clq.wcnf` | `akmaxsat` (ok) | 18.09 | 0.62 | `qmaxsat0.21comp` (0.53 s) | +17.47 |
| `pms_industrial/bcp-syn/normalized-5xp1.b.wcnf` | `DSWPM1_924` (ok) | 16.21 | 1.81 | `qmaxsat0.21g2comp` (1.81 s) | +14.40 |
| `pms_industrial/bcp-fir/normalized-f20c10b_028_area_delay.wcnf` | `DSWPM1_924` (ok) | 6.30 | 3.31 | `qmaxsat0.21g2comp` (3.31 s) | +2.99 |
| `pms_crafted/maxone/3sat/cnf3.150.550.009841.cnf.wcnf` | `qmaxsat0.21comp` (ok) | 3.42 | 2.47 | `akmaxsat` (1.75 s) | +0.95 |

Largest savings against the SBS:

| Instance (benchmark path) | Selected (outcome) | Selector cost (s) | SBS cost (s) | Oracle solver (cost) | Selector − SBS (s) |
|:-------------------------------------|:---------------------|-------------:|--------------:|:-------------------------------|----------------:|
| `pms_crafted/maxclicque/structured/san200_0.9_1.clq.wcnf` | `akmaxsat_ls` (ok) | 0.05 | 21,000.00 | `akmaxsat` (0.05 s) | -20,999.95 |
| `pms_crafted/maxclicque/structured/sanr200_0.7.clq.wcnf` | `akmaxsat` (ok) | 18.81 | 21,000.00 | `akmaxsat` (18.80 s) | -20,981.19 |
| `pms_industrial/bcp-msp/normalized-ii8a2.wcnf` | `akmaxsat` (ok) | 91.53 | 21,000.00 | `akmaxsat_ls` (90.86 s) | -20,908.47 |
| `pms_industrial/bcp-syn/normalized-m100_100_10_10.r.wcnf` | `akmaxsat` (ok) | 170.98 | 21,000.00 | `akmaxsat` (170.98 s) | -20,829.02 |
| `pms_crafted/min-enc/kbtree/kbtree9_7_3_5_90_1.wcsp.wcnf` | `akmaxsat` (ok) | 1,564.19 | 21,000.00 | `akmaxsat_ls` (1,545.69 s) | -19,435.81 |

### 7.4 Which solvers were chosen

| Solver | Chosen (all 87) | Chosen (64 solvable) | Uniquely fastest (oracle) | Tied fastest (oracle) |
|:--------------------------------|----------:|--------------:|-------------:|-------------:|
| `DSWPM1_924` | 5 | 2 | 5 | 2 |
| `akmaxsat` | 20 | 11 | 6 | 11 |
| `akmaxsat_ls` | 9 | 8 | 3 | 11 |
| `pwbo2.1` | 9 | 3 | 0 | 1 |
| `qmaxsat0.21comp` | 9 | 8 | 19 | 4 |
| `qmaxsat0.21g2comp` | 35 | 32 | 19 | 1 |

The oracle columns count only the 64 instances that some solver solves (23 are unsolvable). The selector spreads its choices over all six solvers rather than collapsing onto the SBS.

![Figure 6 (FINAL HOLDOUT): solver choices](outputs/figures/fig6_holdout_solver_choices.png)

### 7.5 Regression diagnostics and families

On the holdout the penalised-cost predictions have RMSE 5,131.7 s and MAE 2,723.9 s. These are large because the target is bimodal (small runtimes versus a 21,000 s penalty);
the model is useful for *ranking* solvers per instance, not for predicting runtimes. By family (**descriptive only**: groups are tiny and were not used for selection):

| Family | Holdout instances | SBS PAR10 (s) | Selector PAR10 (s) | VBS PAR10 (s) |
|:-------------------------|--------------:|--------------:|--------------:|--------------:|
| `aes` | 1 | 21,000.00 | 21,000.00 | 21,000.00 |
| `bcp-fir` | 4 | 0.94 | 1.69 | 0.90 |
| `bcp-hipp-yRa1` | 8 | 2,753.07 | 2,753.22 | 2,753.07 |
| `bcp-msp` | 7 | 18,001.53 | 15,014.61 | 12,183.87 |
| `bcp-mtg` | 4 | 0.06 | 0.12 | 0.04 |
| `bcp-syn` | 10 | 16,800.19 | 14,718.73 | 14,717.28 |
| `frb` | 4 | 5,319.95 | 5,354.27 | 5,319.91 |
| `maxclicque` | 13 | 9,698.18 | 6,464.53 | 6,463.17 |
| `maxone` | 15 | 66.73 | 9.74 | 0.70 |
| `min-enc` | 7 | 18,286.59 | 15,265.87 | 15,263.23 |
| `pbo-mqc` | 12 | 43.34 | 43.40 | 41.19 |
| `pbo-routing` | 1 | 2.38 | 2.41 | 0.70 |
| `pseudo` | 1 | 0.02 | 0.00 | 0.00 |

### 7.6 Why the holdout gain is smaller than the development gain

The relative reduction is 17.2% on the holdout against 31.2% on development (1,214.00 s against 1,450.48 s absolute).
Three reasons are visible in the data: fold 10 has proportionally more unsolvable instances (26.4% against 13.4%), which add the same floor to every policy and shrink relative differences; its SBS-to-VBS gap is smaller
(1,445.86 s against 1,801.19 s); and the development numbers were used to pick the model and are pooled over three partitions, so they carry selection effects. The *share of the gap closed* is similar
(84.0% against 80.5%). The holdout is the cleaner estimate, but it is a single fold of 87 instances.

## 8. Illustrative demo

*ILLUSTRATIVE (one holdout instance, not a result).* The demo instance is fixed by rule before any outcome is read: the first held-out instance id in sorted order, `benchmarks/pms_crafted/frb/frb20-11-2.partial.wcnf`.
**Step 1 (recommend, features only):** from its 37 feature values the selector ranks the solvers by predicted PAR10 and recommends `akmaxsat`.

| Rank | Solver | Predicted PAR10 (s) |
|-------:|:--------------------------------|--------------:|
| 1 | `akmaxsat` | 923.06 |
| 2 | `akmaxsat_ls` | 923.35 |
| 3 | `qmaxsat0.21comp` | 3,191.41 |
| 4 | `qmaxsat0.21g2comp` | 4,429.23 |
| 5 | `pwbo2.1` | 6,057.82 |
| 6 | `DSWPM1_924` | 19,665.70 |

**Step 2 (reveal, a separate step that reads the recorded runs):** akmaxsat solved it in 137.43 s (+0.01 s feature extraction). The best observed solver was qmaxsat0.21g2comp at 0.28 s.

| Solver | Status | Recorded runtime (s) | Recorded PAR10 cost (s) | Predicted PAR10 (s) |
|:--------------------------------|:-----------|-------------:|--------------:|--------------:|
| `DSWPM1_924` | timeout | 2,100.00 | 21,000.00 | 19,665.70 |
| `akmaxsat` | ok | 137.43 | 137.43 | 923.06 |
| `akmaxsat_ls` | ok | 136.91 | 136.91 | 923.35 |
| `pwbo2.1` | ok | 3.19 | 3.19 | 6,057.82 |
| `qmaxsat0.21comp` | ok | 0.39 | 0.39 | 3,191.41 |
| `qmaxsat0.21g2comp` | ok | 0.28 | 0.28 | 4,429.23 |

**This is a poor recommendation** (akmaxsat took 137.44 s while `qmaxsat0.21g2comp` needed 0.28 s), and it is the largest single loss against the SBS in the holdout. It is shown on purpose because it
is what the fixed rule produced. In PAR10 terms it is small next to one timeout (21,000 s). The recommendation path and the reveal path are separate functions, and the command-line and notebook recommendations are identical (checked).

## 9. Extended search and the optional GPU experiment (post-hoc)

### 9.1 What this is, and what it is not

After the protocol result was frozen and scored, a wider search was added on request (a more accurate model that can also be trained on a GPU in Colab). It is a separate opt-in command (`python solvermatch.py extend`, notebook step 10) that never rewrites the protocol's frozen file or results.
**Fold 10 had already been scored once, so everything selected here is a post-hoc selection. The holdout result in Section 7 remains the headline.** The extended selection rule, seeds and output folder (`outputs/extended/`, with its own `extended_frozen_selection.json`) are fixed before the post-hoc stage runs,
and that stage refuses to run unless the protocol's holdout result exists.

### 9.2 Development-only search

*DEVELOPMENT (extended): folds 1-9 only, pooled out-of-fold, feature-cost-aware PAR10, mean over seeds 42, 43, 44; fold 10 is not read.* The four protocol candidates plus six more: a 300-tree forest, a 300-tree forest that sees half of the features per split,
Extra Trees, boosting with half the learning rate and twice the iterations, the average of a forest and a boosting model, and a *hurdle* model (predicted probability of solving × predicted runtime-if-solved + (1 − probability) × penalty). Candidates whose fit does not depend on the seed are fitted once.

| Rank | Candidate | Mean val PAR10 (s) | Range over seeds | Solved (mean) | Gap to VBS closed | Fit time per fit (s) |
|-------:|:-------------------------------------|-------------:|-------------------:|--------------:|----------:|-------:|
| 1 | `et_depth14_leaf2_t300` **(chosen)** | 3,023.29 | 3,014.1 to 3,040.9 | 676.7/789 | 90.6% | 0.27 |
| 2 | `hurdle_rf_depth10_leaf4` | 3,067.45 | 3,040.6 to 3,093.2 | 675.0/789 | 88.1% | 1.33 |
| 3 | `rf_depth14_leaf2_mf05_t300` | 3,102.24 | 3,091.9 to 3,120.4 | 673.7/789 | 86.2% | 0.37 |
| 4 | `ens_rf10_t300_hgb8_leaf20` | 3,152.18 | 3,151.9 to 3,152.7 | 672.0/789 | 83.4% | 0.77 |
| 5 | `hgb_leaves8_leaf20_lr05` | 3,160.50 | 3,160.5 to 3,160.5 | 672.0/789 | 82.9% | 0.55 |
| 6 | `rf_depth10_leaf4` (protocol) | 3,195.55 | 3,178.8 to 3,204.1 | 670.3/789 | 81.0% | 0.17 |
| 7 | `rf_depth10_leaf4_t300` | 3,205.23 | 3,179.8 to 3,230.5 | 670.0/789 | 80.5% | 0.49 |
| 8 | `hgb_leaves8_leaf20` (protocol) | 3,210.06 | 3,210.1 to 3,210.1 | 670.0/789 | 80.2% | 0.33 |
| 9 | `rf_depth6_leaf8` (protocol) | 3,259.51 | 3,207.5 to 3,339.4 | 668.0/789 | 77.5% | 0.14 |
| 10 | `hgb_leaves12_leaf12` (protocol) | 3,260.29 | 3,260.3 to 3,260.3 | 668.0/789 | 77.4% | 0.43 |

* **Winner:** `et_depth14_leaf2_t300` (3,023.29 s, 35.0% below the SBS) against the best protocol candidate `rf_depth10_leaf4` under the same averaging (3,195.55 s): **172.26 s lower (5.4%)**, about 6.3 more solved instances out of 789.
  Seed noise does not explain it: the winner's worst seed (3,040.94 s) is below the best of the five check seeds of Section 6.1 for the protocol forest (3,103.10 s). Under the older library stack the same candidate wins with the same score (3,023.29 s).
* **Caveats:** ten candidates were compared on the same development folds, so the winner's score is optimistic (a winner's curse); no interval for the development difference was computed. The comparison is exploratory evidence, not a test.

### 9.3 Post-hoc second look at fold 10

*POST-HOC SECOND LOOK (not an untouched test).* `et_depth14_leaf2_t300` was refit on folds 1-9 and replayed once on the same 87 instances (`outputs/extended/posthoc_holdout_metrics.json`, labelled in the file):

| Policy | Mean PAR10 (s) | Solved |
|:-------------------------------------|-------------:|----------:|
| Frozen protocol selector `rf_depth10_leaf4` (the headline) | 5,842.63 | 63/87 |
| Post-hoc selector `et_depth14_leaf2_t300` | 5,840.49 | 63/87 |
| SBS `qmaxsat0.21g2comp` | 7,056.63 | 58/87 |
| VBS oracle | 5,610.77 | 64/87 |

The difference is -2.14 s PAR10 (7 instances cheaper, 10 costlier, 70 tied; approximate paired bootstrap interval of the difference
[-7.15, 1.61] s, which includes zero). **The wider search did not move the holdout result.** That is also what to expect: the development gain is about 6.3 solved instances in 789, which scales to roughly
0.7 instance in an 87-instance fold, so this holdout could not have shown it. "No measurable change" is what the data support; it is neither evidence of a benefit nor of harm.

### 9.4 The optional XGBoost / GPU experiment

`--with-xgboost cpu|cuda` adds two per-solver XGBoost candidates (installed through `requirements-gpu.txt`). What was and was not measured:

| Candidate (run on CPU, development folds 1-9) | Mean val PAR10 (s) | Range over seeds | Solved (mean) | Fit time per fit (s) |
|:------------------------------------|-------------:|-------------------:|--------------:|-------:|
| `xgb_depth4_lr05_cpu` | 3,184.08 | 3,156.2 to 3,238.1 | 671.0/789 | 0.69 |
| `xgb_depth6_lr03_cpu` | 3,210.86 | 3,185.3 to 3,237.5 | 670.0/789 | 1.97 |

* Neither XGBoost candidate beats `et_depth14_leaf2_t300` on development (3,023.29 s), which fits in 0.27 s per fit on the CPU. The models are small (789 development rows, 37 features, 6 solvers), so there is no reason to expect a GPU to improve accuracy, and scikit-learn's
  forests and boosting (the protocol's models) have no GPU path. **Whether `cuda` is faster has not been measured.**
* **The `cuda` path was never executed on GPU hardware** (this environment has no GPU: `accelerator.nvidia_smi` is null in `outputs/extended/extended_run_metadata.json`). Testing it without a GPU exposed a hazard: XGBoost 3.x silently trains on the CPU when asked for `cuda` and no GPU is found, which would have
  mislabelled a CPU run as a GPU run. The code therefore reads back the device the booster actually used, before the run and after every fit, and stops with a clear message otherwise (unit-tested). Trained XGBoost models are switched to CPU inference before saving, so bundles stay portable.
* Run time: `extend` took 42 s on 4 CPUs (the protocol's `run` takes 11 s); the XGBoost experiment run on its own took 66 s.

## 10. Deployment: model bundle, command line and notebook

**Bundle.** `outputs/selector_bundle.joblib` (766 KiB, SHA-256 `20565c069c8c02b6…`) stores the fitted imputer, the regressors, the ordered feature schema (37 names, dtype float64, missing marker NaN),
the solver order, the tie order, the training-selected SBS (`qmaxsat0.21g2comp`), the cutoff and penalty, the usable-feature threshold (50%), the chosen configuration, the number of training rows and a hash of the training-instance list, the data revision, the hashes of the frozen selection and split manifest, and the library versions used for training; a `.meta.json` sidecar carries the same information and the bundle hash.
Inference reorders features to the saved schema and rejects unknown names, duplicate columns, wrong lengths and non-numeric values with a clear error; features that are merely missing are imputed (training medians) as long as at least 50% of the 37 remain, and below that the recommendation falls back to the training-selected SBS and says so. Reloading the bundle reproduces all 87 holdout recommendations and predicted costs exactly.
*Security note:* joblib files are pickles; only load bundles you trust (the sidecar hash helps).

**Latency.** Single-row inference takes a median 10.1 ms (95th percentile 11.2 ms, 200 calls) and a batch of 87 rows a median 11.1 ms on this machine.
The replay itself excludes inference latency.

**One implementation.** The same `SolverSelector.recommend` logic backs the Python API, the command line (`python solvermatch.py recommend|reveal`) and the Colab notebook. The notebook (57 cells) writes the module in 14 annotated section cells and checks its SHA-256 before importing it,
so notebook and repository share one prediction implementation (a test rebuilds the module from the notebook cells byte for byte). The notebook was executed end to end in an empty temporary directory on a standard CPU in 55.2 s including the download, with no error outputs;
**it has not been opened in Google Colab by the author of this report.**

## 11. Verification and testing

| Check | Result |
|:----|:----------------|
| Unit tests, primary stack (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0), XGBoost not installed | 99 passed, 2 skipped (the two XGBoost tests) of 101 |
| Unit tests, primary stack with XGBoost 3.4.1 (CPU build) | 101/101 passed |
| Unit tests, older stack (numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1) | 99 passed, 2 skipped of 101 |
| Independent recomputation from the raw ARFF files (`scripts/verify_outputs.py`, standard library only) | 71/71 checks passed |
| Same checks on the isolated notebook run plus 9 notebook-versus-command-line comparisons | 80/80 checks passed |
| Bundle save and reload | reproduces all 87 holdout recommendations and costs |
| Slide deck (13 slides, speaker notes on every slide) | rendered to PDF with LibreOffice and inspected slide by slide for overflow and overlap; not opened in PowerPoint |

The unit tests include hand-calculated PAR10 cases (success, timeout, success pushed past the cutoff by feature overhead, exact boundary, all-fail, SBS/VBS), split integrity, a leakage test in which poisoned holdout features and outcomes leave every development result identical (for the protocol and for the extended search),
imputer statistics fitted on the training partition only, bundle round trips for every model family, a hand-calculated hurdle-model cost, guards that the post-hoc stage refuses to run without the protocol result or with a mismatched freeze, and notebook-consistency checks.
The independent verifier does not import the project code: it re-reads the raw ARFF files with a naive parser and recomputes SBS, VBS, per-policy PAR10, solved counts, paired counts, the development out-of-fold scores, the extended search's seed-mean ranking and post-hoc costs, and compares them with the files the pipeline wrote.

## 12. Discussion

### 12.1 What the results mean

On held-out instances of this benchmark, a small regression selector that reads 37 cheap structural features lowers mean PAR10 and solves more instances than the best fixed solver, recovering most of the gap to the oracle (84.0%). The mechanism is visible in the paired analysis:
for most instances the selector behaves like the SBS (same solver on 35 of 87), and its value comes from the few instances on which the SBS fails and another solver does not. This is the situation algorithm selection is meant for: avoiding expensive failures matters far more than shaving seconds from easy instances.

### 12.2 Mixed and negative findings

* **The gain rests on 5 instances** (97.7% of the PAR10 reduction). The other 82 contribute -28.32 s.
* **The selector is not uniformly better.** It is costlier than the SBS on 35 of 87 instances: 26 only through feature overhead for the same solver (2.18 s in total) and 9 by picking a slower solver (173.71 s in total). It left 1 avoidable timeout.
* **The holdout gain is smaller than the development gain** (17.2% against 31.2%), for the reasons in Section 7.6.
* **The model choice is fragile.** The candidates are a near-tie, the chosen forest's seed-to-seed range exceeds the spread between candidates, and an older library stack freezes a different model with a smaller holdout gain (13.8%).
* **Not a test on unseen families.** All 87 holdout instances come from families present in development.
* **The wider search did not improve the holdout.** `et_depth14_leaf2_t300` looked clearly better on folds 1-9 but is within 2.14 s PAR10 of the frozen model on the post-hoc look (an interval that includes zero); the holdout is too small and too close to the oracle
  (229.72 s above the VBS) to resolve a gain of that size.
* **No GPU benefit is claimed.** The only GPU-capable family did not beat the CPU winner on development, and its `cuda` path has not been run on a GPU.
* **Feature overhead never decided an outcome** in this snapshot, so that rule is covered by unit tests and a what-if rather than by real data.

### 12.3 Threats to validity

* **Replay, not live solving.** Outcomes are one recorded repetition per run; solver nondeterminism, other hardware and current solver versions are not modelled. Feature cost is the recorded cost of the `group_basics` step on the benchmark machine, not the cost of running a feature extractor on a new instance.
* **Small data.** 876 instances in total, 87 in the holdout, 23 of which no selector can help. Intervals are wide.
* **Related instances.** Same-family instances in different folds make the holdout optimistic for unseen families and make instance-level intervals too narrow.
* **Censored targets.** Timeouts enter the regression as the 21,000 s penalty; predicted values are not runtimes.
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
python solvermatch.py recommend --instance-id "benchmarks/pms_crafted/frb/frb20-11-2.partial.wcnf"
python solvermatch.py reveal    --instance-id "benchmarks/pms_crafted/frb/frb20-11-2.partial.wcnf"
python solvermatch.py extend --posthoc-holdout     # optional wider search plus ONE labelled post-hoc look
pip install -r requirements-gpu.txt && python solvermatch.py extend --with-xgboost cpu    # optional; use cuda on a GPU runtime
pip install -r requirements-dev.txt && python -m pytest -q tests && python scripts/verify_outputs.py
```

In Colab: open `Algorithm_Selection_MAXSAT_Colab.ipynb`, keep the CPU runtime, *Runtime → Run all*. Results can differ with other library versions (Section 6.2); the notebook always reports what it measured.

### 14.2 Environment of the recorded results

| | |
|:----|:----------------|
| Machine | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 logical CPUs, no accelerator |
| OS / Python | Linux-6.18.44-fc-v1782-x86_64-with-glibc2.39 / 3.13.18 |
| Libraries | numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, scipy 1.18.1, joblib 1.6.0, matplotlib 3.11.2, pyyaml 6.0.5 |
| Data revision | `551b22beef8df17de59286b4822ef720e0aa4d6f` |
| Split manifest SHA-256 | `1eca0a66241a39445bf3998b756587fdf02d37156856c140f5cc04c1a4bc08bc` |
| Frozen selection SHA-256 | `44eecccca7c57ce85969f65ada2aced77bcc574c8b7abd2328ad298077be8d63` |
| Seed / workers | 42 / at most 2 |

### 14.3 File map

| Path | Purpose |
|:----|:----------------|
| `solvermatch.py` | The single module: parsing, audit, split, scoring, models, bundle, figures, command line |
| `Algorithm_Selection_MAXSAT_Colab.ipynb` | Executed Colab notebook (14 annotated module cells, hash check, optional step 10) |
| `Algorithm_Selection_MAXSAT.pptx` | Presentation (13 slides with speaker notes) |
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
* Scenario `MAXSAT12-PMS` in [coseal/aslib_data](https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS), pinned to commit `551b22beef8d`.
* ASlib scenario catalogue: <https://coseal.github.io/aslib-r/scenario-pages/>.
* Project repository: [https://github.com/yamanmohanned/solvermatch-maxsat](https://github.com/yamanmohanned/solvermatch-maxsat).

## Appendix A: the 35 data-audit checks

All were evaluated by `python solvermatch.py audit` before any modelling (`outputs/audit_summary.json`).

| # | Check | Result | Detail |
|------:|:-------------------------------------|:----------|:-------------------------------------|
| 1 | cutoff parsed from description.txt | pass | 2100.0 s |
| 2 | default feature steps present | pass | ['group_basics'] |
| 3 | feature allowlist has no duplicates | pass | 37 |
| 4 | allowlist equals features_deterministic | pass | 37 provided vs 37 deterministic |
| 5 | all solvers deterministic | pass |  |
| 6 | feature_values header = ids + allowlist (any order) | pass | 37 feature columns |
| 7 | runs header | pass | ['instance_id', 'repetition', 'algorithm', 'runtime', 'runstatus'] |
| 8 | feature_runstatus header | pass | ['instance_id', 'repetition', 'group_basics'] |
| 9 | feature_costs header | pass | ['instance_id', 'repetition', 'group_basics'] |
| 10 | cv header | pass | ['instance_id', 'repetition', 'fold'] |
| 11 | feature_values: no missing ids/repetition | pass |  |
| 12 | feature_values: unique (instance_id, repetition) | pass |  |
| 13 | feature_runstatus: no missing ids/repetition | pass |  |
| 14 | feature_runstatus: unique (instance_id, repetition) | pass |  |
| 15 | feature_costs: no missing ids/repetition | pass |  |
| 16 | feature_costs: unique (instance_id, repetition) | pass |  |
| 17 | cv: no missing ids/repetition | pass |  |
| 18 | cv: unique (instance_id, repetition) | pass |  |
| 19 | runs: no missing ids/repetition/algorithm | pass |  |
| 20 | runs: unique (instance_id, repetition, algorithm) | pass |  |
| 21 | single repetition | pass | [1.0] |
| 22 | identical instance sets across all five tables | pass | {'runs': 876, 'status': 876, 'costs': 876, 'cv': 876} |
| 23 | one fold per instance | pass |  |
| 24 | folds are integers in 1..max | pass | [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] |
| 25 | solver set equals metainfo_algorithms | pass | ['DSWPM1_924', 'akmaxsat', 'akmaxsat_ls', 'pwbo2.1', 'qmaxsat0.21comp', 'qmaxsat0.21g2comp |
| 26 | complete instance x solver coverage | pass | 5256 runs vs 876 x 6 |
| 27 | no missing runtime or status (never converted into a timeout) | pass | 0 missing runtimes, 0 missing statuses |
| 28 | finite non-negative runtimes for ok runs | pass |  |
| 29 | ok runs finish within the cutoff | pass | 0 over cutoff (treated as failures) |
| 30 | non-ok runs record runtime == cutoff (censoring) | pass | 0 differ |
| 31 | feature missingness recorded | pass | 0 missing/non-finite cells (0 infinite); 0 rows below the 50% usable threshold |
| 32 | feature extraction succeeded for every instance | pass | 0 not ok |
| 33 | observed feature costs are finite and non-negative | pass | 0 missing |
| 34 | joined tables keep exactly one row per instance | pass | 876 |
| 35 | matches the documented snapshot (876 / 37 / 6 / 5256 / 3091 / 2165 / 129) | pass | all ten snapshot counts equal |

## Appendix B: the 37 model inputs

Descriptive statistics on the development folds only (`outputs/feature_summary_development.csv`). "Distinct" counts distinct values; "Zero share" is the share of instances with value 0.

| # | Feature | Min | Median | Max | Distinct | Zero share |
|------:|:--------------------------------|-----------:|-----------:|--------------:|-------------:|----------:|
| 1 | `numVars` | 26 | 808 | 9.139e+05 | 404 | 0.0% |
| 2 | `numClauses` | 46 | 9,312 | 3.848e+06 | 524 | 0.0% |
| 3 | `perc_soft` | 1e-05 | 0.05297 | 0.9817 | 476 | 0.0% |
| 4 | `soft_mean` | 1 | 1 | 1 | 1 | 0.0% |
| 5 | `soft_std` | 0 | 0 | 0 | 1 | 100.0% |
| 6 | `soft_min` | 1 | 1 | 1 | 1 | 0.0% |
| 7 | `soft_max` | 1 | 1 | 1 | 1 | 0.0% |
| 8 | `var_clauses_ratio` | 0.00078 | 0.2302 | 0.9817 | 512 | 0.0% |
| 9 | `vcg_var_mean` | 0 | 0.00324 | 0.54 | 304 | 0.1% |
| 10 | `vcg_var_std` | 0 | 0.5821 | 7.316 | 703 | 7.2% |
| 11 | `vcg_var_min` | 0 | 0.00072 | 0.4867 | 272 | 3.2% |
| 12 | `vcg_var_max` | 0.00061 | 0.0122 | 0.5933 | 491 | 0.0% |
| 13 | `vcg_var_spread` | 0 | 0.00473 | 0.2174 | 484 | 1.0% |
| 14 | `vcg_cls_mean` | 0 | 0.00324 | 0.54 | 306 | 0.1% |
| 15 | `vcg_cls_std` | 0 | 0.3531 | 7.338 | 545 | 0.4% |
| 16 | `vcg_cls_min` | 0 | 0.00124 | 0.03846 | 177 | 0.4% |
| 17 | `vcg_cls_max` | 0 | 0.01333 | 0.9 | 307 | 0.1% |
| 18 | `vcg_cls_spread` | 0 | 0.00667 | 0.89 | 312 | 0.1% |
| 19 | `pnr_var_mean` | 0.0004 | 0.5255 | 0.9987 | 717 | 0.0% |
| 20 | `pnr_var_std` | 0 | 0.224 | 1.144 | 728 | 3.4% |
| 21 | `pnr_var_min` | 0 | 0.25 | 0.9983 | 197 | 25.0% |
| 22 | `pnr_var_max` | 0.00105 | 0.9697 | 1 | 207 | 0.0% |
| 23 | `pnr_var_spread` | 0 | 0.6364 | 1 | 363 | 1.0% |
| 24 | `pnr_cls_mean` | 2e-05 | 0.5688 | 0.9974 | 614 | 0.0% |
| 25 | `pnr_cls_std` | 0 | 0.5488 | 232.8 | 640 | 0.3% |
| 26 | `pnr_cls_min` | 0 | 0 | 0 | 1 | 100.0% |
| 27 | `pnr_cls_max` | 1 | 1 | 1 | 1 | 0.0% |
| 28 | `pnr_cls_spread` | 1 | 1 | 1 | 1 | 0.0% |
| 29 | `unary` | 0 | 0.04575 | 0.9817 | 481 | 1.9% |
| 30 | `binary` | 0.07178 | 0.6713 | 1 | 427 | 0.0% |
| 31 | `trinary` | 0.07178 | 0.9472 | 1 | 398 | 0.0% |
| 32 | `horn_mean` | 0 | 0.00034 | 0.02414 | 269 | 0.6% |
| 33 | `horn_std` | 0 | 0 | 1.414 | 76 | 90.5% |
| 34 | `horn_min` | 0 | 0.00013 | 0.02174 | 144 | 8.7% |
| 35 | `horn_max` | 0 | 0.00168 | 0.1175 | 340 | 1.0% |
| 36 | `horn_spread` | 0 | 0.00132 | 0.1174 | 282 | 29.2% |
| 37 | `horn` | 0.00264 | 0.5969 | 1 | 593 | 0.0% |

## Appendix C: every holdout instance

*FINAL HOLDOUT, all 87 instances from `outputs/holdout_instance_results.csv`.* Costs are PAR10 seconds (the selector's include its feature overhead). "Selected" is the solver the frozen selector chose with its recorded outcome; "Oracle solver" is the best recorded solver ("none solves" = an unsolvable instance). The instance path includes the family.

| # | Instance (benchmark path; the second path part is the family) | Selected (outcome) | Selector cost (s) | SBS cost (s) | Oracle solver | Selector − SBS (s) |
|------:|:-------------------------------------|:----------------------------------|--------------:|--------------:|:--------------------------------|----------------:|
| 1 | `pms_crafted/frb/frb20-11-2.partial.wcnf` | `akmaxsat` (ok) | 137.44 | 0.28 | `qmaxsat0.21g2comp` | +137.16 |
| 2 | `pms_crafted/frb/frb30-15-2.partial.wcnf` | `qmaxsat0.21g2comp` (ok) | 20.20 | 20.17 | `qmaxsat0.21comp` | +0.03 |
| 3 | `pms_crafted/frb/frb40-19-2.partial.wcnf` | `qmaxsat0.21g2comp` (ok) | 259.44 | 259.37 | `qmaxsat0.21g2comp` | +0.07 |
| 4 | `pms_crafted/frb/frb40-19-4.partial.wcnf` | `qmaxsat0.21g2comp` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 5 | `pms_crafted/maxclicque/random/max_clq_150-14-6705-1.clq.wcnf` | `akmaxsat` (ok) | 0.91 | 33.32 | `akmaxsat` | -32.41 |
| 6 | `pms_crafted/maxclicque/random/max_clq_150-14-6705-3.clq.wcnf` | `akmaxsat` (ok) | 0.70 | 40.41 | `akmaxsat` | -39.71 |
| 7 | `pms_crafted/maxclicque/random/max_clq_150-2-1341-1.clq.wcnf` | `qmaxsat0.21comp` (ok) | 0.11 | 0.29 | `akmaxsat` | -0.18 |
| 8 | `pms_crafted/maxclicque/random/max_clq_150-6-3129-3.clq.wcnf` | `akmaxsat_ls` (ok) | 0.10 | 0.84 | `akmaxsat` | -0.74 |
| 9 | `pms_crafted/maxclicque/random/max_clq_150-7-3576-2.clq.wcnf` | `akmaxsat` (ok) | 0.13 | 0.83 | `akmaxsat` | -0.70 |
| 10 | `pms_crafted/maxclicque/structured/brock400_2.clq.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 11 | `pms_crafted/maxclicque/structured/brock400_3.clq.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 12 | `pms_crafted/maxclicque/structured/hamming6-2.clq.wcnf` | `akmaxsat` (ok) | 0.00 | 0.02 | `akmaxsat` | -0.02 |
| 13 | `pms_crafted/maxclicque/structured/hamming8-4.clq.wcnf` | `akmaxsat` (ok) | 18.09 | 0.62 | `qmaxsat0.21comp` | +17.47 |
| 14 | `pms_crafted/maxclicque/structured/san200_0.7_2.clq.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 15 | `pms_crafted/maxclicque/structured/san200_0.9_1.clq.wcnf` | `akmaxsat_ls` (ok) | 0.05 | 21,000.00 | `akmaxsat` | -20,999.95 |
| 16 | `pms_crafted/maxclicque/structured/san400_0.7_3.clq.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 17 | `pms_crafted/maxclicque/structured/sanr200_0.7.clq.wcnf` | `akmaxsat` (ok) | 18.81 | 21,000.00 | `akmaxsat` | -20,981.19 |
| 18 | `pms_crafted/maxone/3sat/cnf3.150.300.195561.cnf.wcnf` | `akmaxsat_ls` (ok) | 0.10 | 21.31 | `DSWPM1_924` | -21.21 |
| 19 | `pms_crafted/maxone/3sat/cnf3.150.300.195568.cnf.wcnf` | `qmaxsat0.21comp` (ok) | 129.80 | 467.24 | `DSWPM1_924` | -337.44 |
| 20 | `pms_crafted/maxone/3sat/cnf3.150.300.195570.cnf.wcnf` | `akmaxsat_ls` (ok) | 0.06 | 5.73 | `DSWPM1_924` | -5.67 |
| 21 | `pms_crafted/maxone/3sat/cnf3.150.400.921279.cnf.wcnf` | `akmaxsat_ls` (ok) | 0.12 | 265.43 | `akmaxsat` | -265.31 |
| 22 | `pms_crafted/maxone/3sat/cnf3.150.450.284128.cnf.wcnf` | `akmaxsat_ls` (ok) | 0.26 | 220.62 | `akmaxsat` | -220.36 |
| 23 | `pms_crafted/maxone/3sat/cnf3.150.550.009841.cnf.wcnf` | `qmaxsat0.21comp` (ok) | 3.42 | 2.47 | `akmaxsat` | +0.95 |
| 24 | `pms_crafted/maxone/3sat/cnf3.150.550.009843.cnf.wcnf` | `qmaxsat0.21comp` (ok) | 1.52 | 1.02 | `akmaxsat` | +0.50 |
| 25 | `pms_crafted/maxone/3sat/cnf3.150.600.372695.cnf.wcnf` | `qmaxsat0.21comp` (ok) | 0.19 | 0.23 | `qmaxsat0.21comp` | -0.04 |
| 26 | `pms_crafted/maxone/structured/3col120_5_9.shuffled.cnf.wcnf` | `qmaxsat0.21g2comp` (ok) | 0.92 | 0.92 | `qmaxsat0.21comp` | +0.00 |
| 27 | `pms_crafted/maxone/structured/3col140_5_2.shuffled.cnf.wcnf` | `qmaxsat0.21g2comp` (ok) | 3.16 | 3.16 | `qmaxsat0.21comp` | +0.00 |
| 28 | `pms_crafted/maxone/structured/3col140_5_3.shuffled.cnf.wcnf` | `qmaxsat0.21g2comp` (ok) | 2.81 | 2.81 | `qmaxsat0.21comp` | +0.00 |
| 29 | `pms_crafted/maxone/structured/3col140_5_4.shuffled.cnf.wcnf` | `qmaxsat0.21g2comp` (ok) | 3.38 | 3.38 | `qmaxsat0.21comp` | +0.00 |
| 30 | `pms_crafted/maxone/structured/cnt06.shuffled.cnf.wcnf` | `qmaxsat0.21g2comp` (ok) | 0.16 | 0.15 | `qmaxsat0.21comp` | +0.01 |
| 31 | `pms_crafted/maxone/structured/dp02s02.shuffled.cnf.wcnf` | `qmaxsat0.21comp` (ok) | 0.01 | 0.05 | `qmaxsat0.21comp` | -0.04 |
| 32 | `pms_crafted/maxone/structured/ezfact32_3.shuffled.cnf.wcnf` | `qmaxsat0.21comp` (ok) | 0.13 | 6.50 | `qmaxsat0.21comp` | -6.37 |
| 33 | `pms_crafted/min-enc/kbtree/kbtree9_7_3_5_30_6.wcsp.wcnf` | `akmaxsat` (ok) | 296.92 | 2,006.15 | `akmaxsat` | -1,709.23 |
| 34 | `pms_crafted/min-enc/kbtree/kbtree9_7_3_5_50_3.wcsp.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 35 | `pms_crafted/min-enc/kbtree/kbtree9_7_3_5_60_4.wcsp.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 36 | `pms_crafted/min-enc/kbtree/kbtree9_7_3_5_80_2.wcsp.wcnf` | `pwbo2.1` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 37 | `pms_crafted/min-enc/kbtree/kbtree9_7_3_5_80_5.wcsp.wcnf` | `pwbo2.1` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 38 | `pms_crafted/min-enc/kbtree/kbtree9_7_3_5_90_1.wcsp.wcnf` | `akmaxsat` (ok) | 1,564.19 | 21,000.00 | `akmaxsat_ls` | -19,435.81 |
| 39 | `pms_crafted/min-enc/kbtree/kbtree9_7_3_5_90_2.wcsp.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 40 | `pms_crafted/pseudo/miplib/normalized-mps-v2-20-10-stein9.opb.msat.wcnf` | `akmaxsat_ls` (ok) | 0.00 | 0.02 | `DSWPM1_924` | -0.02 |
| 41 | `pms_industrial/aes/sbox_8.wcnf` | `pwbo2.1` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 42 | `pms_industrial/bcp-fir/normalized-f20c10b_006_area_delay.wcnf` | `qmaxsat0.21g2comp` (ok) | 0.43 | 0.41 | `qmaxsat0.21comp` | +0.02 |
| 43 | `pms_industrial/bcp-fir/normalized-f20c10b_028_area_delay.wcnf` | `DSWPM1_924` (ok) | 6.30 | 3.31 | `qmaxsat0.21g2comp` | +2.99 |
| 44 | `pms_industrial/bcp-fir/normalized-fir01_area_delay.wcnf` | `akmaxsat_ls` (ok) | 0.00 | 0.01 | `DSWPM1_924` | -0.01 |
| 45 | `pms_industrial/bcp-fir/normalized-fir05_area_partials.wcnf` | `qmaxsat0.21g2comp` (ok) | 0.02 | 0.02 | `qmaxsat0.21comp` | +0.00 |
| 46 | `pms_industrial/bcp-hipp-yRa1/simp/simp-ibd_50.05.wcnf` | `qmaxsat0.21g2comp` (ok) | 0.62 | 0.55 | `qmaxsat0.21g2comp` | +0.07 |
| 47 | `pms_industrial/bcp-hipp-yRa1/simp/simp-test_chr10_YRI_75.wcnf` | `qmaxsat0.21g2comp` (ok) | 0.14 | 0.11 | `qmaxsat0.21g2comp` | +0.03 |
| 48 | `pms_industrial/bcp-hipp-yRa1/su/SU1__simp-genos.haps.58.wcnf` | `qmaxsat0.21g2comp` (ok) | 1.34 | 1.17 | `qmaxsat0.21g2comp` | +0.17 |
| 49 | `pms_industrial/bcp-hipp-yRa1/su/SU1__simp-genos.haps.85.wcnf` | `qmaxsat0.21g2comp` (ok) | 0.71 | 0.52 | `qmaxsat0.21g2comp` | +0.19 |
| 50 | `pms_industrial/bcp-hipp-yRa1/su/SU3__simp-genos.haps.27.wcnf` | `qmaxsat0.21g2comp` (ok) | 15.44 | 15.23 | `qmaxsat0.21g2comp` | +0.21 |
| 51 | `pms_industrial/bcp-hipp-yRa1/su/SU3__simp-genos.haps.63.wcnf` | `qmaxsat0.21g2comp` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 52 | `pms_industrial/bcp-hipp-yRa1/su/SU3__simp-genos.haps.74.wcnf` | `qmaxsat0.21g2comp` (ok) | 4.45 | 4.28 | `qmaxsat0.21g2comp` | +0.17 |
| 53 | `pms_industrial/bcp-hipp-yRa1/su/SU3__simp-genos.haps.88.wcnf` | `qmaxsat0.21g2comp` (ok) | 1,003.04 | 1,002.70 | `qmaxsat0.21g2comp` | +0.34 |
| 54 | `pms_industrial/bcp-msp/normalized-g125.17.wcnf` | `qmaxsat0.21g2comp` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 55 | `pms_industrial/bcp-msp/normalized-g250.29.wcnf` | `qmaxsat0.21comp` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 56 | `pms_industrial/bcp-msp/normalized-ii32d1.wcnf` | `qmaxsat0.21g2comp` (timeout) | 21,000.00 | 21,000.00 | `akmaxsat` | +0.00 |
| 57 | `pms_industrial/bcp-msp/normalized-ii32e4.wcnf` | `qmaxsat0.21g2comp` (ok) | 10.73 | 10.71 | `qmaxsat0.21comp` | +0.02 |
| 58 | `pms_industrial/bcp-msp/normalized-ii8a2.wcnf` | `akmaxsat` (ok) | 91.53 | 21,000.00 | `akmaxsat_ls` | -20,908.47 |
| 59 | `pms_industrial/bcp-msp/normalized-ii8c2.wcnf` | `akmaxsat_ls` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 60 | `pms_industrial/bcp-msp/normalized-par32-5-c.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 61 | `pms_industrial/bcp-mtg/c1355_F1001gat@1.wcnf` | `pwbo2.1` (ok) | 0.12 | 0.06 | `qmaxsat0.21comp` | +0.06 |
| 62 | `pms_industrial/bcp-mtg/c1355_F106gat-409gat@1.wcnf` | `pwbo2.1` (ok) | 0.19 | 0.06 | `qmaxsat0.21g2comp` | +0.13 |
| 63 | `pms_industrial/bcp-mtg/c1355_F176gat-1278gat@1.wcnf` | `pwbo2.1` (ok) | 0.08 | 0.03 | `qmaxsat0.21comp` | +0.05 |
| 64 | `pms_industrial/bcp-mtg/c1355_F71gat@1.wcnf` | `qmaxsat0.21g2comp` (ok) | 0.10 | 0.08 | `qmaxsat0.21comp` | +0.02 |
| 65 | `pms_industrial/bcp-syn/normalized-5xp1.b.wcnf` | `DSWPM1_924` (ok) | 16.21 | 1.81 | `qmaxsat0.21g2comp` | +14.40 |
| 66 | `pms_industrial/bcp-syn/normalized-alu2.b.wcnf` | `pwbo2.1` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 67 | `pms_industrial/bcp-syn/normalized-apex7.b.wcnf` | `pwbo2.1` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 68 | `pms_industrial/bcp-syn/normalized-bench1.pi.wcnf` | `DSWPM1_924` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 69 | `pms_industrial/bcp-syn/normalized-e64.b.wcnf` | `akmaxsat` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 70 | `pms_industrial/bcp-syn/normalized-exam.pi.wcnf` | `pwbo2.1` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 71 | `pms_industrial/bcp-syn/normalized-m100_100_10_10.r.wcnf` | `akmaxsat` (ok) | 170.98 | 21,000.00 | `akmaxsat` | -20,829.02 |
| 72 | `pms_industrial/bcp-syn/normalized-m50_100_90_90.r.wcnf` | `qmaxsat0.21comp` (ok) | 0.06 | 0.07 | `akmaxsat_ls` | -0.01 |
| 73 | `pms_industrial/bcp-syn/normalized-pdc.r.wcnf` | `DSWPM1_924` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 74 | `pms_industrial/bcp-syn/normalized-test1.r.wcnf` | `DSWPM1_924` (timeout) | 21,000.00 | 21,000.00 | none solves | +0.00 |
| 75 | `pms_industrial/pbo-mqc/nencdr/10tree1005p.wcnf` | `qmaxsat0.21g2comp` (ok) | 8.61 | 8.55 | `qmaxsat0.21comp` | +0.06 |
| 76 | `pms_industrial/pbo-mqc/nencdr/10tree315p.wcnf` | `qmaxsat0.21g2comp` (ok) | 20.11 | 20.06 | `qmaxsat0.21comp` | +0.05 |
| 77 | `pms_industrial/pbo-mqc/nencdr/10tree420p.wcnf` | `qmaxsat0.21g2comp` (ok) | 52.55 | 52.50 | `qmaxsat0.21g2comp` | +0.05 |
| 78 | `pms_industrial/pbo-mqc/nencdr/10tree725p.wcnf` | `qmaxsat0.21g2comp` (ok) | 124.75 | 124.70 | `qmaxsat0.21comp` | +0.05 |
| 79 | `pms_industrial/pbo-mqc/nencdr/15tree1001p.wcnf` | `qmaxsat0.21g2comp` (ok) | 239.02 | 238.69 | `qmaxsat0.21g2comp` | +0.33 |
| 80 | `pms_industrial/pbo-mqc/nlogencdr/10tree1005p.wcnf` | `qmaxsat0.21g2comp` (ok) | 1.25 | 1.21 | `DSWPM1_924` | +0.04 |
| 81 | `pms_industrial/pbo-mqc/nlogencdr/10tree1020p.wcnf` | `qmaxsat0.21g2comp` (ok) | 16.03 | 15.99 | `qmaxsat0.21comp` | +0.04 |
| 82 | `pms_industrial/pbo-mqc/nlogencdr/10tree225p.wcnf` | `qmaxsat0.21g2comp` (ok) | 13.12 | 13.08 | `qmaxsat0.21g2comp` | +0.04 |
| 83 | `pms_industrial/pbo-mqc/nlogencdr/10tree525p.wcnf` | `qmaxsat0.21g2comp` (ok) | 24.49 | 24.46 | `qmaxsat0.21g2comp` | +0.03 |
| 84 | `pms_industrial/pbo-mqc/nlogencdr/10tree705posib.wcnf` | `qmaxsat0.21g2comp` (ok) | 1.05 | 1.01 | `qmaxsat0.21g2comp` | +0.04 |
| 85 | `pms_industrial/pbo-mqc/nlogencdr/10tree720p.wcnf` | `qmaxsat0.21g2comp` (ok) | 17.74 | 17.70 | `qmaxsat0.21g2comp` | +0.04 |
| 86 | `pms_industrial/pbo-mqc/nlogencdr/10tree810p.wcnf` | `qmaxsat0.21g2comp` (ok) | 2.11 | 2.08 | `qmaxsat0.21g2comp` | +0.03 |
| 87 | `pms_industrial/pbo-routing/normalized-s4-4-3-10pb.wcnf` | `qmaxsat0.21g2comp` (ok) | 2.41 | 2.38 | `DSWPM1_924` | +0.03 |
