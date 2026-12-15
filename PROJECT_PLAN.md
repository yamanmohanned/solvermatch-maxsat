# Learning to Choose the Best Algorithm
## Project plan for a Python machine learning assignment

**Research question.** Can a lightweight model use the structure of an unseen Partial MaxSAT instance to select a solver that reduces timeout-penalized runtime compared with always using the best fixed solver?

**Project pitch.** Partial MaxSAT instances have hard clauses that must be satisfied and soft clauses that the solver tries to satisfy as far as possible. The benchmark records how six existing solvers performed on the same instances. We train a regression model to estimate each solver's cost from structural features, recommend the solver with the lowest estimated cost, and check whether the decision saves time on unseen instances.

**Assignment fit.** This is supervised regression in Python using a public benchmark. The project covers dataset inspection, model training, overfitting and underfitting diagnostics, and final evaluation. The presentation reports the comparison against a practical baseline and an ideal reference.

## Data and reproducibility

- Dataset: [ASlib MAXSAT12-PMS](https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS).
- Reference: [Bischl et al., ASlib: A Benchmark Library for Algorithm Selection](https://arxiv.org/abs/1506.02465).
- Benchmark metadata: [ASlib scenario catalogue](https://coseal.github.io/aslib-r/scenario-pages/).
- Verified snapshot: 876 instances, 37 numerical input features, six solvers, 5,256 recorded runs, one repetition, ten supplied folds, and a solver cutoff of 2,100 seconds. At this snapshot, 3,091 runs succeeded and 2,165 timed out. For 129 instances every solver timed out. Keep them in the evaluation.
- The model uses precomputed features. The recorded solver runs provide training targets and evaluation outcomes. The notebook can train and evaluate without executing any MaxSAT solver.
- Cite the source and fetch the six pinned files. Keep downloaded data outside tracked project files unless redistribution terms have been checked.

## Experiment plan

| Stage | What to do | What to save |
|---|---|---|
| 1. Inspect | Parse the original ARFF files and scenario metadata. Verify instance joins, solver coverage, run statuses, folds, feature costs, and missing values. | Audit summary and source revision |
| 2. Split | Reserve supplied fold 10 for final testing. Use folds 1–9 as three development partitions by grouping on `(fold - 1) % 3`. Keep every row for an instance together. | Split manifest |
| 3. Train | Fit a multioutput Random Forest and six small histogram gradient boosting regressors. Each method estimates a penalized cost per solver from the same allowed inputs. | Training and validation metrics, configurations, and measured fit time |
| 4. Select | Choose the model by pooled out-of-fold, cost-aware mean PAR10. Monitor train and validation scores, including shallow and more flexible configurations. Freeze model and decision rules before opening the holdout. | Chosen configuration and comparison table |
| 5. Evaluate | Refit on the 789 development instances and evaluate on the 87 held-out instances. Compare against the training-selected Single Best Solver (SBS) and a per-instance oracle (VBS). | Holdout metrics, instance-level results, charts, limitations |
| 6. Use | Save the model and reload it. Recommend a solver from a feature row, then reveal recorded outcomes for a held-out example. | Model bundle, demo and English PowerPoint |

### How to score a decision

The regression target is raw PAR10 cost in penalized seconds. A successful solver run costs its recorded runtime. A timeout or other unsuccessful run costs ten times the cutoff, or 21,000 for this dataset. This penalty represents the evaluation cost assigned to a failure. The true completion time of a timed-out run is unknown.

For the main system comparison, the learned selector pays the recorded feature extraction cost. Count a selected run as solved only if it succeeded and its recorded runtime plus feature cost fits the 2,100-second budget. A fixed solver can start without calculating features. Report its cost with zero feature overhead. Report the retrospective VBS with zero feature overhead as an optimistic reference. Optionally show solver-only scores to illustrate how much the feature overhead changes the comparison. Measure inference latency separately on the current machine. The comparison replays historical runtimes and uses benchmark hardware measurements for feature extraction, so it cannot establish a live end-to-end speedup on another computer.

Report mean PAR10, solved count and rate, and paired differences from SBS on identical instances. Use the formula `100 * (PAR10_SBS - PAR10_selector) / PAR10_SBS` for the relative reduction. A positive value favors the selector. If useful, add median runtime for solved cases with its denominator and label. Show where the policy lost, including avoidable timeouts and cases where every solver timed out. Avoid judging the system by winner-label accuracy alone, since nearly tied solvers may have interchangeable costs.

To diagnose model fit, compare train and validation policy PAR10 for the lower and higher capacity settings. A large generalization gap suggests overfitting. Weak results on both may indicate underfitting or limited signal. Preprocessing must fit within each training partition. Related instance families can appear across the supplied folds, so scope the headline claim to held-out instances from this benchmark. A future or optional family-grouped test can assess performance on unseen families.

## CPU budget and preliminary evidence

Use Colab's standard CPU runtime, with **Hardware accelerator = None** and standard RAM. The workflow requires neither GPU nor TPU. Cache the six small scenario files locally, use at most two CPU workers, and cap the search at two settings per model family. Aim for under 60 seconds for cached training and evaluation and under three minutes for an ordinary run. These are engineering targets, and the final notebook should measure actual timings. Local CPU execution is an alternative if you want to avoid opening a Colab session. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)

A local CPU pilot used one configuration per family across the three development partitions. It evaluated 789 validation decisions per policy. The final test fold was excluded from fitting, scoring, and model selection in this pilot.

| Policy | Development mean PAR10 | Solved out of 789 |
|---|---:|---:|
| Training-selected fixed solver | 4,654.58 | 616 |
| Random Forest selector | 3,178.39 | 671 |
| Histogram Gradient Boosting selector | 3,268.33 | 668 |
| Retrospective oracle | 2,853.39 | 683 |

The Random Forest selector reduced development PAR10 by 31.7% and solved 55 more development cases than the fixed policy. Evaluation of these pilot configurations took 1.4 seconds on the workspace CPU, excluding data transfer and ingestion. These are development results from the pilot. Generate the submission's headline numbers from the separate holdout evaluation. Colab runtime and paid unit use were not measured.

## Presentation and hand-in

Build an English PowerPoint of about ten slides. Use the first eight content sections below to cover the assignment and add the title and resource slides. Populate charts and result statements from actual notebook output.

1. Title and a concrete example of two instances preferring different solvers.
2. Introduction to Partial MaxSAT and why a solver portfolio is useful.
3. Dataset overview with feature examples, solver outcomes and the cutoff.
4. Problem statement and the research question.
5. Objectives and what counts as improvement.
6. Proposed methodology including fold use, regression and fit diagnostics.
7. Results and discussion with the SBS, model and VBS comparison, solved counts, and at least one failure analysis.
8. Conclusion scoped to the measured benchmark.
9. Future work including unseen families and competition transfer.
10. Resource links for the code repository, the original dataset and, if available, the Colab notebook.

For the live demo, choose a reproducible holdout case before inspecting its solver runtimes, such as the first instance ID in sorted order. Show its feature profile, predicted costs and recommended solver. Then reveal observed runtimes and timeouts. A reproducible example that exposes a bad recommendation is also informative.

Deliver a runnable notebook and Python implementation, an English README, a PowerPoint file, and real links to the code and dataset. If the code is still local, mark the project repository and Colab URLs as pending until a verified destination exists.

## Later application to Codeforces optimization challenges

Reuse the decision method and evaluation structure. Retrain the selector on the target contest problem, using its inputs, candidate solver strategies and scores. A model trained on MAXSAT feature vectors cannot interpret contest input features.

1. Choose a small portfolio from your existing C++ strategies, for example different initializers or search schedules. Freeze source revisions and settings before benchmarking.
2. Extract cheap features available at startup, such as instance size, precedence density, and the tightness of scheduling windows. Measure extraction and dispatch overhead against the time limit.
3. Run each strategy on authorized local test data and seeds through the same local scorer. Record instance family or generator group, instance ID, solver revision, seed, score, validity, runtime, and timeout status. Check scores against the actual contest metric.
4. Group all strategy measurements and seeds for an instance together across splits. Where related generated cases share a family, reserve families or configurations to test broader generalization.
5. Predict score and, if needed, the probability of producing a valid solution on time. Choose the predicted best eligible strategy given the time budget. Compare with the strongest fixed strategy using held-out cases and the contest's actual score aggregation.
6. If the selector is useful, export a small rule set, tree, or lookup policy to C++. Verify that C++ recommendations agree with Python and benchmark the final single executable end to end. Keep this as future work for the university submission.
