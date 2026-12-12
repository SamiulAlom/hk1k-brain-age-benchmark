# D5 (registered 2026-12-02, before any explainability analysis or any T signal): common-metric figures and explainability

This file is deviation D5 of `analysis_plan.md` §10. It is written here, not in the plan, because the plan's hash is pinned by the recipe-search notebooks still running (06a). It is copied verbatim into §10 when the search ends, and notebook 07 then pins the new plan hash. Its commit time precedes every XAI computation.

**Source:** the human's standing orders of 2026-12-02 (`playbook/standing-orders.md`): "always use common metrics and diagram then your additional", and "add xai in all paper also attractive diagram".

**D5.1 Common metrics first (reporting order only).**
- MAE, RMSE, R² and Pearson r on T are already registered (6.6). They are reported first, before the other secondary metrics.
- Two figures are added for the four primary-contrast arms (D*, F*, e*, S_all):
  - predicted versus true age, with the identity line;
  - a Bland-Altman plot (prediction − age against the mean of the two, with the mean bias and the 95% limits of agreement).
- These are descriptive only. No test and no change to any registered result.

**D5.2 Explainability (secondary; never used to select arms, change recipes or alter any registered result).**
- **Models:** the final models fitted on all of Dev, computed after the single T scoring run has been written and hashed. XAI is computed on T children only; Dev is not used.
- **Feature arms (F* and A3-x):**
  - TreeSHAP for LightGBM arms, or permutation importance for GPR arms;
  - mean |SHAP| per feature, aggregated to band × region and to EEG vs ECG (HRV, morphology).
- **Neural arms (D* and e*):** integrated gradients (50 steps, zero baseline in the model's input space), averaged per input channel and per 1-s segment over clean epochs. The output is a channel map and a time profile.
- **Quantitative check (one, registered):** a deletion test on T.
  - Zero the top-k channels by attribution (k = 2, 4, 6) and compare the MAE increase with zeroing k random channels (100 draws, seed 20261204).
  - Report the difference with a bootstrap 95% interval (seed 20261205).
  - This is descriptive: it shows whether the attributions point to channels the model depends on.
- **Budget:** at most 3 Colab units in total. If the projection is higher, XAI is cut to F* and D* only and reported as such.

**D5.3 Figures.** Overview and method diagrams (Toni leads, Jack draws, house style) are made at drafting. They are not analyses.
