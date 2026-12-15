# Learning to Choose the Best Algorithm

Follow `PROMPT.md` for the implementation and acceptance criteria. Read `PROJECT_PLAN.md` for the rationale, assignment mapping, preliminary evidence, and Codeforces transfer. Use English for all deliverables and user-facing project text.

- Implement the ASlib `MAXSAT12-PMS` regression project on standard CPU. Train from the recorded runs and precomputed features. Keep the Colab notebook usable from a clean runtime with no accelerator, optional logins, or manual path edits for the default workflow.
- Reproducibility matters. Pin the data revision, record dependency versions and the random seed, validate keys and file coverage, and measure wall-clock time. Cache downloads. Keep the search small and CPU parallelism bounded.
- Restrict model inputs to the 37 structural features in the scenario metadata. IDs, repetitions, families, folds, recorded outcomes, solver runtimes, and feature cost are for joining, splitting, reporting, or evaluation. Fit preprocessing inside each training partition.
- Lock fold 10 before any model choice. Use folds 1–9 for development and choose settings using out-of-fold policy PAR10. Select the SBS within the corresponding training split. VBS is retrospective. Use the held-out results only to assess the frozen policy.
- Evaluate actual choices using recorded success and solver time under the budget. Include feature overhead for the learned policy and keep all-failure cases. Scores predicted by regression represent penalized cost, and timeout measurements are censored.
- Export the deployable pipeline with an ordered schema and metadata. Keep the demo recommendation separate from the reveal of ground truth. Use the same prediction logic in the notebook and the reusable Python entry point.
- Source every result table and figure in the presentation from measured artifacts. Label development, final holdout, and illustrative examples accurately. Report mixed or negative findings with the same precision as improvements.
- The semester project covers MAXSAT. Document Codeforces optimization as a future application that requires separate contest data and retraining. Keep project files local unless the user provides or authorizes a GitHub destination.
