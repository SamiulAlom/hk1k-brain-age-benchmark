# D8 (registered 2026-12-12, after test scoring and before any of these values was computed): additional common metrics

Deviation D8 of `analysis_plan.md` section 10, kept here because executed notebooks pin the plan's hash.

- **Reason:** the first draft reported MAE, RMSE, R2 and Pearson r. Readers also expect error spread, accuracy within a tolerance, and classification metrics by age group.
- **Input:** the frozen test predictions `outputs/final/pred_T.csv` and released ages in `outputs/g0/split.csv`. No model is refitted and nothing is selected.
- **Regression metrics, all 20 arms:** median absolute error; mean error (bias); SD of the error; Lin's concordance correlation; share of children with absolute error at most 0.5 y and at most 1 y.
- **Age-group metrics, all 20 arms:** predicted and released ages are put into the six age bands of the registered split (the same edges). Reported: accuracy, accuracy within one band, macro-averaged sensitivity, specificity, precision and F1 (a class never predicted has precision and F1 of 0), and quadratic weighted kappa. Confusion matrices for the six arms of the primary contrasts.
- AUROC and calibration of probabilities are not computed: the models output an age, not class probabilities.
- **Intervals:** pointwise percentile 95% from the registered 10,000 stratified child draws (seed 20261202), for accuracy within 1 y, CCC, median absolute error, age-group accuracy and macro F1.
- **Status:** descriptive and post hoc; labelled so in the paper. No test, no ranking and no change to P1-P4 or any conclusion about them.
