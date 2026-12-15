# SolverMatch: learning to choose the best MaxSAT solver (CPU only)

Algorithm selection on the ASlib scenario **MAXSAT12-PMS** (Partial MaxSAT). A small regression model reads 37
structural features of an instance, predicts a **penalised cost (PAR10, seconds) for each of six solvers**, and
recommends the solver with the lowest prediction. Everything runs on a standard CPU (about 11 s for the
full pipeline on the machine listed under [Hardware, timing and reproducibility](#hardware-timing-and-reproducibility)).

> **Research question.** Can a lightweight model use the structure of an unseen Partial MaxSAT instance to pick a
> solver that lowers timeout-penalised runtime (PAR10) compared with always running the best fixed solver (the
> Single Best Solver, SBS)?

**Short answer (final holdout, fold 10, 87 instances, one frozen configuration scored once):** the selector's mean
PAR10 is **5,842.63 s** against **7,056.63 s** for the SBS, a relative reduction of
**17.2%** (approximate bootstrap 95% interval 4.4% to
31.9%), and it solves 63/87 instances against 58/87.
The oracle (VBS) reaches 5,610.77 s (64/87 solved). **That improvement is concentrated
in 5 instances** where the SBS timed out and the selector found a solver that finishes, and the
result is sensitive to the scikit-learn version (see [Mixed and negative findings](#mixed-and-negative-findings)).
Scores are *replays of recorded benchmark runs*; no solver was executed.

**Added later, clearly separate (opt-in, post-hoc):** a wider development-only search
([details](#extended-search-and-the-optional-gpu-experiment-added-after-the-protocol-result)) found a candidate (`et_depth14_leaf2_t300`) that is better on the
development folds (3,023.29 against 3,195.55 PAR10 for the best protocol candidate under the same averaging), but on a labelled
post-hoc second look at fold 10 it is indistinguishable from the frozen model (5,840.49 against 5,842.63 PAR10). The headline above is unchanged.
A GPU is not part of the method, and the optional XGBoost experiment did not beat that CPU candidate on development.

## Links

| What | Where |
|---|---|
| Repository | [https://github.com/yamanmohanned/solvermatch-maxsat](https://github.com/yamanmohanned/solvermatch-maxsat) |
| Colab notebook (this branch) | [Open in Colab](https://colab.research.google.com/github/yamanmohanned/solvermatch-maxsat/blob/claude/dazzling-hawking-gxhwld/Algorithm_Selection_MAXSAT_Colab.ipynb) |
| Dataset (pinned commit) | [https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS](https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS) |
| Dataset paper | [arXiv:1506.02465](https://arxiv.org/abs/1506.02465) |

The Colab link points at the pull-request branch `claude/dazzling-hawking-gxhwld`; after the branch is merged, replace the branch name in the
URL with `main`. The notebook was executed locally (see [Verification](#verification)); **it has not been opened in Colab by
the author of this change.** The slide deck is `Algorithm_Selection_MAXSAT.pptx` (13 slides with speaker notes; every number and chart comes from `outputs/`).

## Quick start

### Colab (no setup)

1. Open the notebook through the link above (or upload `Algorithm_Selection_MAXSAT_Colab.ipynb` to Colab).
2. Keep the default CPU runtime (*Runtime → Change runtime type → Hardware accelerator: None*).
3. *Runtime → Run all.* No GPU, login, Drive mount or path edits are needed (the code is written to the runtime in fourteen short, annotated
   section cells that a hash check verifies; step 10 is an optional wider search with flags `RUN_EXTENDED_SEARCH`, `XGB_DEVICE` and `POSTHOC_HOLDOUT`). The notebook downloads six small files
   (about 0.9 MB) from the pinned dataset commit, verifies their SHA-256 hashes, and writes everything under
   `solvermatch_work/`. The last cell zips the outputs and, inside Colab, offers a download.

### Local Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # numpy, pandas, scikit-learn, matplotlib, pyyaml
python solvermatch.py run                  # audit, split, develop, freeze, holdout, bundle, demo, figures -> outputs/
```

Optional extras (neither is needed for the default workflow):

```bash
python solvermatch.py extend                      # wider development-only search (about 42 s on this machine), writes outputs/extended/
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
python solvermatch.py recommend --instance-id "benchmarks/pms_crafted/frb/frb20-11-2.partial.wcnf"
# or from your own 37 feature values (JSON object keyed by feature name)
python solvermatch.py recommend --features-json my_features.json
# afterwards, reveal what the benchmark recorded for that instance
python solvermatch.py reveal --instance-id "benchmarks/pms_crafted/frb/frb20-11-2.partial.wcnf"
```

From Python: `SolverSelector.load("outputs/selector_bundle.joblib").recommend({...})` returns the ranked solvers with
predicted PAR10. The notebook calls the same code. The bundle validates feature names, order and dtype
(schema in `outputs/selector_bundle.meta.json`) and refuses missing or extra features. Only load bundles you trust:
joblib files are pickles.

```bash
pip install -r requirements-dev.txt        # adds pytest, nbformat, nbclient, ipykernel, python-pptx
python -m pytest -q tests                  # 101 tests, including hand-calculated PAR10 cases
python scripts/verify_outputs.py           # independent recomputation from the raw ARFF files (stdlib only)
python scripts/build_notebook.py && python scripts/execute_notebook.py   # rebuild and execute the notebook
```

## Data

ASlib `MAXSAT12-PMS` at commit `551b22beef8df17de59286b4822ef720e0aa4d6f`: 876 instances, 37 structural features,
6 solvers, 5,256 recorded runs (3,091 `ok`, 2,165 `timeout`),
cutoff 2100 s, one repetition, ten official folds. 129 instances are
solved by no solver; they stay in every mean. The audit checks key uniqueness, full instance × solver coverage, status
values, and cost/feature coverage, and never turns a missing run into a timeout. The data are not redistributed in this
repository.

**Citation.** Bischl et al., *ASlib: A Benchmark Library for Algorithm Selection*, Artificial Intelligence 237 (2016),
[arXiv:1506.02465](https://arxiv.org/abs/1506.02465) (see the arXiv page for the full author list). Scenario: `MAXSAT12-PMS` in
[coseal/aslib_data](https://github.com/coseal/aslib_data), pinned to commit `551b22beef8d`.

| Solver (development folds 1-9, n=789) | Solved | Mean PAR10 (s) | Uniquely fastest on |
|---|---|---|---|
| `DSWPM1_924` | 374/789 (47.4%) | 11,127.56 | 66 |
| `akmaxsat` | 344/789 (43.6%) | 11,891.02 | 40 |
| `akmaxsat_ls` | 344/789 (43.6%) | 11,891.04 | 53 |
| `pwbo2.1` | 543/789 (68.8%) | 6,593.77 | 20 |
| `qmaxsat0.21comp` | 607/789 (76.9%) | 4,913.68 | 152 |
| `qmaxsat0.21g2comp` | 616/789 (78.1%) | 4,654.58 | 235 |

## Protocol

* **Inputs.** Only the 37 structural features listed in `description.txt`. Instance ids, family, fold, runtimes,
  statuses and feature cost are used for joining, splitting, reporting and scoring, never as model inputs.
* **Split.** Official fold 10 (87 instances) is locked as the final holdout before any modelling. Folds 1-9
  (789 instances) form three development partitions by `(fold - 1) % 3`
  (sizes 262, 264, 263); each partition is predicted once by a model fitted on the other two.
  Split manifest hash: `1eca0a66241a3944…`.
* **Target.** Raw PAR10 cost per solver: the recorded runtime if the run succeeded within the cutoff, otherwise
  10 × 2100 = 21,000 s. Timeouts are censored measurements, so the regression
  predicts *penalised cost*, not a true runtime; RMSE/MAE are diagnostics only.
* **Candidates (fixed in advance, four).** Random forest, 96 trees, `(max_depth, min_samples_leaf)` = (6, 8) or (10, 4);
  histogram gradient boosting with one regressor per solver, 65 iterations, learning rate 0.10,
  `(max_leaf_nodes, min_samples_leaf)` = (8, 20) or (12, 12). Median imputation (with missing-value indicators) is fitted inside
  each training partition. Seed 42; at most 2 CPU workers.
* **Selection.** Lowest pooled out-of-fold, feature-cost-aware PAR10 on folds 1-9; the choice is written to
  `outputs/frozen_selection.json` (with the split-manifest hash) before the holdout stage, which refuses to run
  without it.
* **Scoring.** Replay of recorded runs. A choice is solved only if its recorded run succeeded **and** runtime + feature
  overhead ≤ cutoff; otherwise it costs 21,000 s (no feature cost is stacked on the penalty). The learned
  policy pays the recorded feature-extraction cost; SBS and VBS pay none. The SBS is the fixed solver with the lowest mean
  PAR10 *inside each training split*; the VBS is a retrospective oracle. All-failure instances are kept. If fewer than half of
  the features are usable, the policy falls back to the SBS (never triggered on the holdout).

## Results

### Development (folds 1-9, pooled out-of-fold; used for model selection)

| Policy | Mean PAR10 (s) | Solved |
|---|---|---|
| SBS (chosen inside each training split: `qmaxsat0.21g2comp`) | 4,654.58 | 616/789 |
| VBS (oracle, retrospective) | 2,853.39 | 683/789 |

| Candidate | Validation PAR10 (s) | Solved | Train PAR10 (s) | Val − train | Val RMSE | Fit time, 3 fits (s) |
|---|---|---|---|---|---|---|
| `rf_depth6_leaf8` | 3,231.54 | 669/789 | 2,993.96 | 237.6 | 5,615.9 | 0.49 |
| `rf_depth10_leaf4` **(chosen)** | 3,204.10 | 670/789 | 2,915.53 | 288.6 | 5,165.0 | 0.53 |
| `hgb_leaves8_leaf20` | 3,210.06 | 670/789 | 2,879.79 | 330.3 | 4,936.9 | 1.00 |
| `hgb_leaves12_leaf12` | 3,260.29 | 668/789 | 2,872.54 | 387.7 | 4,817.1 | 1.32 |

The four candidates lie within 56.2 PAR10 of each other: this is a near-tie, and `rf_depth10_leaf4` won by
6.0 PAR10 over the runner-up. On the development folds it cuts PAR10 by
31.2% versus the SBS and closes 80.5% of the SBS-to-VBS gap.
Validation PAR10 is higher than training PAR10 for every candidate (gaps 237.6
to 387.7), i.e. some overfitting; the deeper forest overfits more than the shallow one
but still validates better. "Train" PAR10 is measured on the rows each model was fitted on (pooled over the three fits), so it is
optimistic by construction.

### Final holdout (fold 10, 87 instances; frozen `rf_depth10_leaf4`, scored once)

| Policy | Mean PAR10 (s) | Solved | Median solved time (s) | Feature overhead, total (s) | |
|---|---|---|---|---|---|
| SBS `qmaxsat0.21g2comp` | 7,056.63 | 58/87 (66.7%) | 2.42 | 0.00 | fixed solver |
| Selector (pays feature cost) | 5,842.63 | 63/87 (72.4%) | 1.52 | 26.12 | the result |
| Selector, solver time only | 5,842.60 | 63/87 (72.4%) | 1.52 | 0.00 | sensitivity |
| VBS oracle | 5,610.77 | 64/87 (73.6%) | 0.75 | 0.00 | retrospective |

* Selector vs SBS: **-1,214.00 s PAR10** (17.2% relative reduction),
  **+5 solved**; 84.0% of the SBS-to-VBS gap closed (development: 80.5%).
* Approximate paired bootstrap, 10,000 resamples over instances, seed 42: mean difference 95% interval
  [-2,378.2, -269.5] s; relative reduction [4.4%, 31.9%].
  Conditional on this one split; instances from the same family are correlated, so the interval is probably too narrow.
* Regret versus the oracle: 231.86 s PAR10. Feature overhead adds 26.12 s in total
  (0.03 s of mean PAR10).
* Holdout regression diagnostics on the censored target: RMSE 5,131.7 s, MAE 2,723.9 s.

**Paired view** (selector vs SBS, 87 instances): cheaper on 23, costlier on 35, tied on 29.
On 35 instances the selector picked the SBS's solver, so the only difference is 2.18 s of feature overhead in total.
On the other 52 it was cheaper 23 times, costlier 9 times and tied 20 times, saving 105,793.91 s
and losing 173.71 s in total (the savings are dominated by timeouts avoided, valued at the 21,000 s penalty).

Which solver the selector chose, over all 87 holdout instances. 23 of them are unsolvable by every solver, so the oracle
columns count only the 64 solvable ones:

| Solver | Chosen | Uniquely fastest (oracle) | Tied fastest (oracle) |
|---|---|---|---|
| `DSWPM1_924` | 5 | 5 | 2 |
| `akmaxsat` | 20 | 6 | 11 |
| `akmaxsat_ls` | 9 | 3 | 11 |
| `pwbo2.1` | 9 | 0 | 1 |
| `qmaxsat0.21comp` | 9 | 19 | 4 |
| `qmaxsat0.21g2comp` | 35 | 19 | 1 |

Figures (all drawn from the artifacts above): `outputs/figures/fig1_solver_outcomes_development.png`,
`fig2_feature_examples_development.png`, `fig3_model_selection_development.png`, `fig4_holdout_comparison.png`,
`fig5_holdout_paired.png`, `fig6_holdout_solver_choices.png`. Per-instance holdout results (predictions, choices, recorded
outcomes, costs): `outputs/holdout_instance_results.csv`.

### Demo (illustrative, not a result)

The demo instance is fixed by rule (the first held-out instance id in sorted order, `benchmarks/pms_crafted/frb/frb20-11-2.partial.wcnf`);
it was not chosen for its outcome. From features alone the selector recommends **`akmaxsat`**
(predicted PAR10 923.1 s). The reveal step then shows the recorded runs: akmaxsat solved it in 137.43 s (+0.01 s feature extraction). The best observed solver was qmaxsat0.21g2comp at 0.28 s.
**This is a poor recommendation** (and the largest single loss against the SBS in the holdout, 137.16 s),
shown on purpose because it is what the rule produced. In PAR10 terms it is small next to a single timeout.

## Extended search and the optional GPU experiment (added after the protocol result)

**What this is, and what it is not.** After the result above was frozen and scored, a wider search was added on request (the request: a more
accurate model that can also be trained on a GPU in Colab). It is a separate opt-in command (`python solvermatch.py extend`, notebook step 10) and never rewrites the protocol's
frozen file or results. **Fold 10 had already been scored once, so everything selected here is a post-hoc selection: the holdout result above
remains the headline.** The extended selection rule, the seeds and the output folder (`outputs/extended/`, with its own
`extended_frozen_selection.json`) are fixed before the post-hoc stage runs, and that stage refuses to run unless the primary holdout result exists.

**Search (DEVELOPMENT: folds 1-9 only, pooled out-of-fold, feature-cost-aware PAR10, mean over seeds 42, 43, 44).** The four protocol
candidates plus six: a 300-tree forest, a forest with 300 trees that sees half of the features per split (`mf05`), Extra Trees, boosting with
half the learning rate and twice the iterations, the average of a forest and a boosting model, and a *hurdle* model (predicted solve probability
× predicted runtime-if-solved + (1 − probability) × penalty). Candidates that do not depend on the seed are fitted once.

| Rank | Candidate | Mean val PAR10 (s) | Range over seeds | Solved (mean) | Gap to VBS closed | Fit time per fit (s) |
|---|---|---|---|---|---|---|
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

* **Winner:** `et_depth14_leaf2_t300` (3,023.29 s, 35.0% below the SBS) against the best protocol candidate `rf_depth10_leaf4`
  under the same averaging (3,195.55 s): **172.26 s lower (5.4%)**, about
  6.3 more solved instances out of 789. Seed noise does not explain it: its worst seed
  (3,040.94 s) is below the best of five other seeds for the protocol forest (3,103.10 s). The same candidate wins with the same score
  under the older library stack (`outputs/sensitivity.json`: forests and Extra Trees reproduce across the two stacks, boosting does not).
* **Caveats.** Ten candidates were compared on the same development folds, so the winner's score is optimistic (a winner's curse), and no
  interval for the development difference was computed. The comparison is exploratory evidence, not a test.

**Post-hoc second look at fold 10 (POST-HOC, not an untouched test).** `et_depth14_leaf2_t300` was refit on folds 1-9 and replayed once on the same 87 instances
(`outputs/extended/posthoc_holdout_metrics.json`, labelled in the file):

| Policy | Mean PAR10 (s) | Solved |
|---|---|---|
| Frozen protocol selector `rf_depth10_leaf4` (the headline) | 5,842.63 | 63/87 |
| Post-hoc selector `et_depth14_leaf2_t300` | 5,840.49 | 63/87 |

The difference is -2.14 s PAR10 (7 instances cheaper, 10 costlier, 70 tied;
approximate paired bootstrap interval of the difference [-7.15, 1.61] s, which includes zero). **The wider search
did not move the holdout result.** That is also what to expect: the development gain is about 6.3 solved instances in 789, which
scales to roughly 0.7 instance in an 87-instance fold, so this holdout could not have shown it. "No measurable change" is what the data support; it is neither
evidence of a benefit nor of harm.

**Optional XGBoost / GPU experiment.** `--with-xgboost cpu|cuda` adds two XGBoost candidates (per-solver gradient boosting, installed through
`requirements-gpu.txt`). What was and was not measured:

| Candidate (run on CPU, development folds 1-9) | Mean val PAR10 (s) | Range over seeds | Solved (mean) | Fit time per fit (s) |
|---|---|---|---|---|
| `xgb_depth4_lr05_cpu` | 3,184.08 | 3,156.2 to 3,238.1 | 671.0/789 | 0.69 |
| `xgb_depth6_lr03_cpu` | 3,210.86 | 3,185.3 to 3,237.5 | 670.0/789 | 1.97 |

* Neither XGBoost candidate beats `et_depth14_leaf2_t300` on development (3,023.29 s), and `et_depth14_leaf2_t300` fits in 0.27 s per fit on the CPU. The
  models are small (789 development rows, 37 features, 6 solvers), so there is no reason to expect a GPU to improve accuracy, and
  scikit-learn's forests and boosting (the protocol's models) have no GPU path. **Whether `cuda` is faster has not been measured.**
* **The `cuda` path was never executed on GPU hardware** (this environment has no GPU: `accelerator.nvidia_smi` is null in `outputs/extended/extended_run_metadata.json`). It is code-reviewed and
  its failure mode is tested: XGBoost silently falls back to the CPU when it cannot find a GPU, which would have mislabelled a CPU run as a GPU run, so the
  device actually used is verified before and after every fit and the run stops with a clear message otherwise. Trained models are switched to CPU
  inference before saving, so bundles stay portable.
* Run time: `extend` took 42 s on 4 CPUs (the protocol's `run` takes 11 s); the XGBoost experiment run on its own took
  66 s.

## Mixed and negative findings

* **The gain rests on 5 instances.** 5 of 87 instances account for
  1,185.68 of the 1,214.00 s mean PAR10 reduction (97.7%); the other
  82 instances contribute -28.32 s. Moving a single holdout instance between "solved quickly" and "timed out" changes the holdout mean PAR10 by about
  241.38 s (19.9% of the selector's advantage).
* **The selector is not uniformly better.** It is costlier than the SBS on 35 of 87 instances: 26 only because it paid
  feature overhead for the same solver (small amounts, 2.18 s in total), 9 because it picked a slower solver
  (those cost 173.71 s in total). It left 1 avoidable timeout
  (`normalized-ii32d1.wcnf`: it chose `qmaxsat0.21g2comp`, which timed out, while
  `akmaxsat` solved it in 1,186.05 s).
* **The holdout gain is smaller than the development gain** (17.2% vs 31.2% relative;
  1,214.00 s vs 1,450.48 s absolute). Fold 10 has more unsolvable instances
  (23/87 = 26.4% against 13.4% in development), which add the same
  5,551.72 s PAR10 floor to every policy and shrink relative differences, and a smaller
  SBS-to-VBS gap (1,445.86 s against 1,801.19 s); the share of that gap the selector closes is similar
  (84.0% vs 80.5%). Development numbers are pooled over three validation partitions
  and were used to pick the model, so they carry selection effects; the holdout is the cleaner estimate but a single, small fold.
* **The model choice is fragile.** The development spread between the four candidates (56.2 s PAR10) is smaller than the
  spread of the chosen forest across random seeds alone (3,103.1 to 3,234.4 s over seeds 1-5, development folds only;
  it was picked in 4 of 5 seeds). Histogram boosting is seed-independent but
  library-version dependent: with an older stack (numpy 2.1.3, pandas 2.2.3, scikit-learn
  1.6.1) the development ranking changes, the frozen choice becomes `hgb_leaves8_leaf20`, and the holdout result is
  6,079.75 s PAR10 (13.8% below the SBS, 62/87 solved;
  approximate interval 3.3% to 27.4%). The headline above is the
  pre-declared primary run (`requirements-lock.txt`), not the better of the two. Details: `outputs/sensitivity.json`.
* **Not a test on new families.** All 87 holdout instances come from benchmark families that also appear in
  development folds. The claim is about held-out instances of this benchmark, not about unseen families or other MaxSAT suites.
* **Feature overhead never decided an outcome here.** No recorded `ok` run plus its feature cost exceeds the cutoff in this snapshot (largest feature cost
  21.92 s; largest `ok` runtime 2,094.69 s), so the "overhead pushes a success past the cutoff" rule is exercised only by hand-calculated unit tests and a labelled what-if in
  the notebook, not by real data.
* **The wider search did not improve the holdout.** The best development candidate (`et_depth14_leaf2_t300`) looked clearly better on folds 1-9 but is within
  2.14 s PAR10 of the frozen model on the post-hoc fold-10 look (an interval that includes zero); the holdout is too small and too
  close to the oracle (229.72 s above the VBS) to resolve a development gain of this size. Fold 10 is no longer untouched for the extended selection.
* **No GPU benefit is claimed.** The only GPU-capable family (XGBoost) did not beat the CPU winner on development, and its `cuda` path has not been run on a GPU.

## Verification

Environment for all verification below: **a local clean-virtualenv CPU run on Linux, Python 3.13.18 (not Google Colab).**

| Check | Result |
|---|---|
| Unit tests (`python -m pytest -q tests`), primary stack, XGBoost not installed | 99 passed, 2 skipped (the two XGBoost tests) of 101, in 16.18 s |
| Unit tests, primary stack with XGBoost 3.4.1 (CPU build) installed | 101/101 passed |
| Unit tests, older stack (numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1) | 99 passed, 2 skipped of 101 (`99 passed, 2 skipped, 13 warnings in 20.66s`) |
| Independent recomputation from raw ARFF (`scripts/verify_outputs.py`, stdlib only: SBS, VBS, PAR10 per policy, paired counts, development out-of-fold scores, hand cases, schema, bundle hash, CLI reproduction of the demo, and the extended search: seed-mean ranking, the chosen candidate's out-of-fold score and the post-hoc costs recomputed from raw runtimes) | 71/71 checks passed |
| Same checks on the outputs of the isolated notebook run, plus 9 notebook-vs-CLI comparisons | 80/80 checks passed |
| Notebook executed end to end in an empty temporary directory, standard CPU, no project files | 55.2 s including download, no error outputs |
| Bundle save and reload reproduces all 87 holdout recommendations and costs | yes |
| Slide deck (13 slides, speaker notes on every slide) rendered to PDF with LibreOffice and inspected slide by slide for overflow and overlap | done; not opened in PowerPoint |

Hand-calculated PAR10 cases (success, timeout, a success pushed past the cutoff by feature overhead, exact boundary, all-fail,
SBS/VBS) are unit tests in `tests/test_solvermatch.py`. Leakage checks include a test in which poisoned holdout outcomes leave
every development result identical. The notebook embeds the repository module byte for byte (hash recorded in
`outputs/run_metadata.json`), so the notebook and `python solvermatch.py` share one prediction implementation.

## Hardware, timing and reproducibility

| | |
|---|---|
| Machine | Intel(R) Xeon(R) Processor @ 2.30GHz, 4 logical CPUs, no accelerator |
| OS / Python | Linux-6.18.44-fc-v1782-x86_64-with-glibc2.39 / 3.13.18 |
| Libraries | numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, scipy 1.18.1, joblib 1.6.0, matplotlib 3.11.2, pyyaml 6.0.5 |
| Command | `python solvermatch.py run` (cold download cache) |
| Seed / workers | 42 / at most 2 |
| Data revision | `551b22beef8df17de59286b4822ef720e0aa4d6f` (six files hash-checked; hashes in `outputs/audit_summary.json`) |
| Wall clock, `run` | 10.6 s total: load and audit 1.8 s, development CV 4.4 s, holdout refit and replay 0.30 s, bundle save/reload 0.23 s, figures 1.4 s |
| Wall clock, `extend --posthoc-holdout` | 42.1 s total: wider development search 41.1 s, post-hoc refit and replay 0.42 s |
| Wall clock, notebook | 55.2 s including download |
| Bundle | selector_bundle.joblib, 766 KiB, sha256 `20565c069c8c02b6…`; single-row inference median 10.1 ms |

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
* **Small data.** 876 instances in total, 87 in the final holdout, with 23 unsolvable ones that no selector can help. Intervals are wide.
* **Censored targets.** Timeouts enter the regression as the 21,000 s penalty, so predicted values are not runtimes and the
  RMSE-type metrics are only diagnostics.
* **Seven of the 37 features are constant on the development folds** (`soft_mean`, `soft_std`, `soft_min`, …),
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
