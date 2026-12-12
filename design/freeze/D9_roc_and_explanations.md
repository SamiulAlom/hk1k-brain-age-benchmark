# D9 (registered 2026-12-12, after test scoring and before any of these values was computed): ROC curves, per-group metrics and added explanations

Deviation D9 of `analysis_plan.md` section 10. It replaces the sentence of D8 that said AUROC would not be computed.

- **Reason:** readers of this field expect ROC curves, precision, recall and F1 per group, and explanations that cover more than two models.
- **Status:** descriptive and post hoc, labelled so in the paper. No model is fitted, selected or changed. No change to P1-P4, the ranking or any conclusion about them. All results are reported, whatever they show.

## Part A (notebook 11, CPU), from `outputs/final/pred_T.csv` and `outputs/g0/split.csv`
1. ROC: for each of the five registered cut points c, the question is "is the child at least c years old?" The score is the predicted age. AUROC is the Mann-Whitney statistic with ties counted one half. Reported for all 20 models per cut point, and as the unweighted mean of the five. Intervals: pointwise percentile 95% from the registered 10,000 stratified draws (seed 20261202).
2. Per age group, all 20 models: precision, recall, specificity, F1, and support; confusion matrices for all 20 models. Same group rules as D8.

## Part B (notebook 12, Colab T4, at most 6 units), test children, frozen weights
1. Band occlusion: EEG ResNet and fine-tuned LaBraM. One frequency band at a time (0.5-4, 4-8, 8-12, 12-16, 16-30 Hz; also 30-75 Hz for LaBraM, whose input holds it) is set to zero in the Fourier transform of each 30-s input epoch. Outcome: mean over children of |prediction with the band removed - age| minus |original prediction - age|, with predictions averaged over the five seeds; 95% interval from the registered stratified draws; also per age group.
2. Region occlusion: the same outcome after the input channels of one region are set to zero. ResNet regions: left temporal, right temporal, left parasagittal, right parasagittal, midline derivations. LaBraM regions, by electrode: F7 T3 T5; F8 T4 T6; Fp1 F3 C3 P3 O1; Fp2 F4 C4 P4 O2; Fz Cz Pz.
3. TreeSHAP: EEG LightGBM and EEG+ECG LightGBM, exact tree SHAP values from LightGBM (`pred_contrib`), averaged over the five seeds, for the test children scored by each model itself. Check: the values and the base value must add up to the saved prediction. Feature importance is the mean absolute SHAP value.
4. Example maps: integrated gradients (the D5.2 method, 50 steps, zero baseline, five seeds averaged) of the EEG ResNet for one epoch of two children, chosen by a fixed rule: in the youngest and in the oldest age group, the child whose age is closest to the group's median age (ties: first file code) and the middle accepted epoch. They are illustrations.
5. If the 6-unit limit is reached, the parts finished by then, in the order 3, 4, 1 and 2 for ResNet, 1 and 2 for LaBraM, are reported and the rest is named as not done.

Occlusion moves the input away from the training data; a rise in error shows that the model uses the removed part, not that the part is the biological cause.
