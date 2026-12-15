# Build and deliver the project

Implement **Learning to Choose the Best Algorithm: CPU-Based Solver Selection on ASlib MAXSAT12-PMS**. Read the adjacent project instructions and plan first, then build, run, verify and package the project. Produce the notebook, Python code, measured results, README and PowerPoint in English. Treat the development pilot as context and independently calculate all submission metrics from your implementation.

## Outputs

- `Algorithm_Selection_MAXSAT_Colab.ipynb`: a clean CPU notebook with explanatory Markdown before every major code cell. The downloaded notebook itself should be runnable in a fresh Colab runtime. Inline the small project module through a deterministic notebook build step if needed for standalone use. Keep one canonical implementation shared by the notebook and CLI.
- Reusable Python code for loading, training, scoring, and inference, with a simple documented local command and a minimal dependency file.
- `README.md`: research question, reproducible CPU quick start for Colab and local Python, commands for training and inference, file map, dataset citation, real measured results, hardware and timing, known limits, and links. Include a GitHub/Colab link only if the destination actually exists and is accessible as intended.
- `outputs/`: audit and split metadata, machine-readable development and holdout metrics, a per-instance policy comparison CSV, legible figures, and the trained selector bundle with schema and version metadata. Provide a save/download mechanism from Colab.
- `Algorithm_Selection_MAXSAT.pptx`: approximately ten slides covering Introduction, Dataset Overview, Problem Statement, Objectives, Proposed Methodology, Results and Discussion, Conclusion, and Future Work. Add speaker notes where they help explain PAR10, the two baselines, and the demo. Use readable chart labels and measured data. Package the notebook and deck for immediate hand-in.

## Load the exact benchmark

Use `https://github.com/coseal/aslib_data/tree/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS`. The pinned raw base is `https://raw.githubusercontent.com/coseal/aslib_data/551b22beef8df17de59286b4822ef720e0aa4d6f/MAXSAT12-PMS/`. Fetch only `description.txt`, `feature_values.arff`, `algorithm_runs.arff`, `feature_runstatus.arff`, `feature_costs.arff`, and `cv.arff`. Use the local cache first and provide an override for a user-supplied copy of the same scenario if the network is unavailable. Cite the [ASlib benchmark paper](https://arxiv.org/abs/1506.02465) and the pinned data directory.

Read metadata safely. Derive attribute names from the ARFF headers and handle the string fields, nominal fields, comments, numeric casts and ARFF missing marker. Validate uniqueness on instance ID and repetition, or instance ID, repetition and solver for outcomes. Verify complete joins, no accidental row multiplication, one fold per instance, finite eligible runtimes and feature costs, and complete instance–solver coverage. Audit against the known dimensions of 876 instances, 37 structural features, six solvers and 5,256 runs. Parse the cutoff of 2,100 seconds from metadata. Compare counts to the snapshot in the plan and explain genuine differences before training. Never silently convert a missing run into a timeout. Keep all 876 instances, including instances unsolved by every solver.

## Train a cost-aware selector

1. Create a raw cost matrix indexed by instance and solver. A run with status `ok` and finite recorded runtime within the cutoff has cost equal to that runtime. Assign the PAR10 failure penalty of `10 * cutoff` to unsuccessful runs. The predicted target is penalized cost, with the same units for every solver. Keep original status and solver time alongside the target matrix. Use bounded predictions and deterministic tie-breaking by a documented solver order.
2. Use an explicit input allowlist from `description.txt` for the 37 numeric pre-solve features. Examples include `numVars`, `numClauses`, and `perc_soft`. Exclude all identifiers, metadata used for splitting, feature costs, and observed solver outcomes from model inputs. Fit a median imputer, with missingness indicators where helpful, within each training partition. Allow benchmark feature rows with missing numeric values when enough inputs exist to make a recommendation. If feature generation fails or usable features are absent, use the training-selected SBS. Preserve that policy in the saved bundle and evaluation.
3. Reserve official fold 10 as a locked holdout. For development, group official folds 1–9 by `(fold - 1) % 3`. Each partition provides validation predictions once and never participates in its own fit. Preprocessing and SBS selection happen inside each training partition. Use fixed seeds. Treat any test-time feature family audit as descriptive and keep it outside model selection.
4. Compare these small candidate configurations. For Random Forest, use one multioutput estimator with 96 trees and consider `(max_depth, min_samples_leaf)` of `(6, 8)` and `(10, 4)`. For histogram gradient boosting, fit one estimator per solver with 65 iterations, learning rate 0.10, and `(max_leaf_nodes, min_samples_leaf)` of `(8, 20)` and `(12, 12)`. Use at most two CPU workers or native threads and avoid nested parallelism. Set or document deterministic training settings. A brief fast smoke check may use a smaller budget, but submission numbers must come from the intended full protocol.
5. Evaluate policy choices on each development validation partition. Use pooled, feature-cost-aware mean PAR10 to choose settings and record training PAR10, validation PAR10 and fit time to discuss overfitting and underfitting. Rank candidates before viewing holdout outcomes and use a documented deterministic tie-break. Freeze the chosen setup, then refit on folds 1–9 and evaluate once on fold 10. A negative or inconclusive holdout result is an acceptable finding. Keep the test split fixed and document it.

## Evaluate the recommendation

The selector recommends the lowest predicted penalized cost. For the replay, a selected solver succeeds only if its recorded run succeeded and its runtime plus feature extraction cost is within the cutoff. This includes the cost of a feature attempt before an SBS fallback. A failed selection costs 21,000 penalized seconds, with no extra feature cost stacked onto the penalty. Use the actual recorded `group_basics` feature costs. Distinguish an explicitly documented hypothetical missing-cost convention from observed cost data. Measure model inference latency separately and explain that the replay excludes it.

For the Single Best Solver, choose the fixed solver with lowest mean PAR10 on the corresponding training data and score it on the validation or test instances with zero feature overhead. For the Virtual Best Solver, use the best observed solver on each evaluation instance with zero feature overhead. Label it as an oracle. Score all policies on identical instance sets.

Report holdout mean PAR10 with units, solved count and denominator, solved rate, absolute and relative change versus SBS, and timings. Include a paired analysis that shows where the selector saves cost and where it loses to SBS. A bootstrap interval for paired mean PAR10 difference is useful if clearly labeled as approximate and conditional on this split. If reported, include coverage and acknowledge that correlations within benchmark families limit inference from instance-level resampling. Include a solver-only sensitivity table if it helps explain feature overhead. Do not imply that benchmark replay is a live solver trial.

## Build the notebook and presentation

Organize the notebook in this order. Provide short Markdown explanations of the purpose and interpretation of each step.

1. Project question, CPU setup, dependencies, seed, output paths, and execution mode.
2. Download/cache, parse and audit the six files.
3. Explore feature distributions and solver successes, failure rates, and winner diversity.
4. Build the feature and cost matrices and verify the frozen split.
5. Score the SBS and oracle within development and fit the candidate configurations.
6. Compare training and validation metrics and freeze the model settings.
7. Refit, assess the final holdout, and render exportable charts. Show mean PAR10 and solved counts, plus a paired cost or timeout analysis. Save metrics with clear development and holdout labels.
8. Save and reload the model and perform the same prediction through both code and notebook. Validate feature names, order and types at inference.
9. Demonstrate greedy selection on a reproducible held-out case, without reading its outcomes during inference. Show solver names in ranked order and their predicted penalized costs, then reveal the benchmark runs and explain any error.
10. Export artifacts and present the submission links and limitations.

Use the slide outline in the plan. Show how a model predicts a cost for each solver and chooses the minimum. Feature the measured comparison with the fixed solver and the oracle. Include a concrete case, one limitation, and what would change for a score-based Codeforces portfolio. Use clear English and readable graphics with enough detail to defend the methodology.

## Verify and report completion

Execute the notebook or its equivalent end to end on CPU using the real dataset. Confirm isolated notebook execution without depending on the current working directory having project files. Verify split integrity and expected instance counts, calculate a few PAR10 cases by hand (success, timeout, feature overhead pushing a success past cutoff), and confirm the saved model reproduces a recommendation after reload. Open or render the final deck to check layout. Record the Python and package versions, command used, actual wall-clock timing, data revision, holdout outcomes and any unfinished item. Clearly state which environment was used for verification. If you cannot run Colab directly, verify in a clean local CPU environment and supply the Colab notebook as a runnable deliverable. Use standard CPU resources and keep paid accelerator use at zero.

Complete work in the current project directory. Supply exact paths for the outputs and a short explanation of the measured result, including any material limitations. Keep publishing separate unless the user has provided an authorized destination.
