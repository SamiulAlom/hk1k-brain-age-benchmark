| file | notebook | cell | description |
|---|---|---|---|
| bench/fold0_predictions.csv | 05_hk1k_step1_T4.ipynb | 9 G1 | per-subject fold-0 predictions of every step-1 arm (trained on Dev folds 1-4, default recipes, 1 seed) |
| bench/step1_verdict.json | 05_hk1k_step1_T4.ipynb | every cell | benchmark step-1 verdict: G1, budget, fold-0 MAEs, selections, timing summary, notes, errors |
| bench/timing.json | 05_hk1k_step1_T4.ipynb | 9 G1 | T4 timing per family (steps, seconds per step, planned run hours) and the design v3 section 6 unit projection with cuts |
| crossfit/crossfit_feat.json | 07b_hk1k_crossfit_feat_CPU.ipynb | every cell | Dev cross-fit, shard feat: status, recipes, timings, fallback counts |
| crossfit/crossfit_neural.json | 07a_hk1k_crossfit_neural_T4.ipynb | every cell | Dev cross-fit, shard neural: status, recipes, timings, fallback counts |
| crossfit/crossfit_neural_full.json | 07d_hk1k_crossfit_full_T4.ipynb | every cell | Dev cross-fit, shard neural_full: status, recipes, timings, fallback counts |
| crossfit/oof_feat.csv | 07b_hk1k_crossfit_feat_CPU.ipynb | Final | held-out Dev predictions, folds 1-4, one row per child (selection and precision only, never a claim) |
| crossfit/oof_neural.csv | 07a_hk1k_crossfit_neural_T4.ipynb | Final | held-out Dev predictions, folds 1-4, one row per child (selection and precision only, never a claim) |
| crossfit/oof_neural_full.csv | 07d_hk1k_crossfit_full_T4.ipynb | Final | held-out Dev predictions, folds 1-4, one row per child (selection and precision only, never a claim) |
| crossfit/selection.json | 07c_hk1k_select_CPU.ipynb | 1 | D*, F*, x, e*, stack coefficients, precision table and residual quantiles from Dev folds 1-4 |
| final/FREEZE_T.json | 08c_hk1k_predict_T_T4.ipynb | 4c Freeze | hashes of every frozen input, written before any T signal was opened |
| final/common_metrics_T.json | 10_common_metrics_CPU.ipynb | 1 | additional common metrics on the frozen test predictions (D8) |
| final/extended_metrics_T.json | 11_extended_metrics_CPU.ipynb | 1 | ROC curves, AUROC and per-group metrics on the frozen test predictions (D9) |
| final/figdata_T_common.csv | 08d_hk1k_score_T_CPU.ipynb | 3 Scoring | predicted vs true and Bland-Altman figure data for D*, F*, e*, S_all (D5.1) |
| final/final_feat.json | 08b_hk1k_final_feat_CPU.ipynb | every cell | final Dev fits, final_feat: status, recipes, seeds, fitted-object hashes |
| final/final_neural.json | 08a_hk1k_final_neural_T4.ipynb | every cell | final Dev fits, final_neural: status, recipes, seeds, weight hashes |
| final/pred_T.csv | 08c_hk1k_predict_T_T4.ipynb | Final | one prediction per T child per arm (seed means, stacks, window and reference variants, per-seed columns); no ages |
| final/pred_T_record.json | 08c_hk1k_predict_T_T4.ipynb | Final | pred_T.csv sha256 and the FREEZE_T hash it was made under |
| final/pred_T_run.json | 08c_hk1k_predict_T_T4.ipynb | every cell | T predictions: freeze hash, counts, fallbacks, status (no ages) |
| final/score_T.json | 08d_hk1k_score_T_CPU.ipynb | 3 Scoring | locked-test results: P1-P4 simultaneous intervals and decisions, per-arm metrics, subgroups, rank sets, coverage, sensitivities |
| final/score_T_run.json | 08d_hk1k_score_T_CPU.ipynb | every cell | scoring run status |
| final/score_attempt.json | 08d_hk1k_score_T_CPU.ipynb | 2 Inputs | scoring attempt record, written before the T ages were read |
| final/subject_qc_T.csv | 08c_hk1k_predict_T_T4.ipynb | 6 T table | T per-recording QC (duration, epochs, masked epochs, R peaks, valid RR, ECG usable); no ages |
| final/weights/A0__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A0__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-G__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-G__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w0_300__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w0_300__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w0_300__s1.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w0_300__s1 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w0_300__s2.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w0_300__s2 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w0_300__s3.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w0_300__s3 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w0_300__s4.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w0_300__s4 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w150_450__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w150_450__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w150_450__s1.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w150_450__s1 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w150_450__s2.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w150_450__s2 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w150_450__s3.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w150_450__s3 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w150_450__s4.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w150_450__s4 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w300_600__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w300_600__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w300_600__s1.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w300_600__s1 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w300_600__s2.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w300_600__s2 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w300_600__s3.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w300_600__s3 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L-w300_600__s4.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L-w300_600__s4 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L__s1.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L__s1 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L__s2.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L__s2 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L__s3.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L__s3 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1-L__s4.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1-L__s4 (pickled fitted model; T predictions only in 08c) |
| final/weights/A1__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A1__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A2__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A2__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A3-G__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A3-G__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A3-L__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A3-L__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A3-L__s1.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A3-L__s1 (pickled fitted model; T predictions only in 08c) |
| final/weights/A3-L__s2.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A3-L__s2 (pickled fitted model; T predictions only in 08c) |
| final/weights/A3-L__s3.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A3-L__s3 (pickled fitted model; T predictions only in 08c) |
| final/weights/A3-L__s4.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A3-L__s4 (pickled fitted model; T predictions only in 08c) |
| final/weights/A4b__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A4b__s0 (weights; T predictions only in 08c) |
| final/weights/A4b__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A4b__s1 (weights; T predictions only in 08c) |
| final/weights/A4b__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A4b__s2 (weights; T predictions only in 08c) |
| final/weights/A4b__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A4b__s3 (weights; T predictions only in 08c) |
| final/weights/A4b__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A4b__s4 (weights; T predictions only in 08c) |
| final/weights/A5-w0_300__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w0_300__s0 (weights; T predictions only in 08c) |
| final/weights/A5-w0_300__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w0_300__s1 (weights; T predictions only in 08c) |
| final/weights/A5-w0_300__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w0_300__s2 (weights; T predictions only in 08c) |
| final/weights/A5-w0_300__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w0_300__s3 (weights; T predictions only in 08c) |
| final/weights/A5-w0_300__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w0_300__s4 (weights; T predictions only in 08c) |
| final/weights/A5-w150_450__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w150_450__s0 (weights; T predictions only in 08c) |
| final/weights/A5-w150_450__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w150_450__s1 (weights; T predictions only in 08c) |
| final/weights/A5-w150_450__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w150_450__s2 (weights; T predictions only in 08c) |
| final/weights/A5-w150_450__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w150_450__s3 (weights; T predictions only in 08c) |
| final/weights/A5-w150_450__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w150_450__s4 (weights; T predictions only in 08c) |
| final/weights/A5-w300_600__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w300_600__s0 (weights; T predictions only in 08c) |
| final/weights/A5-w300_600__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w300_600__s1 (weights; T predictions only in 08c) |
| final/weights/A5-w300_600__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w300_600__s2 (weights; T predictions only in 08c) |
| final/weights/A5-w300_600__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w300_600__s3 (weights; T predictions only in 08c) |
| final/weights/A5-w300_600__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5-w300_600__s4 (weights; T predictions only in 08c) |
| final/weights/A5__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5__s0 (weights; T predictions only in 08c) |
| final/weights/A5__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5__s1 (weights; T predictions only in 08c) |
| final/weights/A5__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5__s2 (weights; T predictions only in 08c) |
| final/weights/A5__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5__s3 (weights; T predictions only in 08c) |
| final/weights/A5__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A5__s4 (weights; T predictions only in 08c) |
| final/weights/A6__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A6__s0 (weights; T predictions only in 08c) |
| final/weights/A6__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A6__s1 (weights; T predictions only in 08c) |
| final/weights/A6__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A6__s2 (weights; T predictions only in 08c) |
| final/weights/A6__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A6__s3 (weights; T predictions only in 08c) |
| final/weights/A6__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A6__s4 (weights; T predictions only in 08c) |
| final/weights/A6r__s0.pkl | 08b_hk1k_final_feat_CPU.ipynb | Final | final Dev fit A6r__s0 (pickled fitted model; T predictions only in 08c) |
| final/weights/A7-CBraMod-frozen-average__s0.pkl | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-CBraMod-frozen-average__s0 (weights; T predictions only in 08c) |
| final/weights/A7-CBraMod-frozen-recorded__s0.pkl | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-CBraMod-frozen-recorded__s0 (weights; T predictions only in 08c) |
| final/weights/A7-CBraMod-ft__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-CBraMod-ft__s0 (weights; T predictions only in 08c) |
| final/weights/A7-CBraMod-ft__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-CBraMod-ft__s1 (weights; T predictions only in 08c) |
| final/weights/A7-CBraMod-ft__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-CBraMod-ft__s2 (weights; T predictions only in 08c) |
| final/weights/A7-CBraMod-ft__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-CBraMod-ft__s3 (weights; T predictions only in 08c) |
| final/weights/A7-CBraMod-ft__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-CBraMod-ft__s4 (weights; T predictions only in 08c) |
| final/weights/A7-LaBraM-frozen-average__s0.pkl | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-LaBraM-frozen-average__s0 (weights; T predictions only in 08c) |
| final/weights/A7-LaBraM-frozen-recorded__s0.pkl | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-LaBraM-frozen-recorded__s0 (weights; T predictions only in 08c) |
| final/weights/A7-LaBraM-ft__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-LaBraM-ft__s0 (weights; T predictions only in 08c) |
| final/weights/A7-LaBraM-ft__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-LaBraM-ft__s1 (weights; T predictions only in 08c) |
| final/weights/A7-LaBraM-ft__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-LaBraM-ft__s2 (weights; T predictions only in 08c) |
| final/weights/A7-LaBraM-ft__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-LaBraM-ft__s3 (weights; T predictions only in 08c) |
| final/weights/A7-LaBraM-ft__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A7-LaBraM-ft__s4 (weights; T predictions only in 08c) |
| final/weights/A8-Seq__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8-Seq__s0 (weights; T predictions only in 08c) |
| final/weights/A8-Seq__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8-Seq__s1 (weights; T predictions only in 08c) |
| final/weights/A8-Seq__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8-Seq__s2 (weights; T predictions only in 08c) |
| final/weights/A8-Seq__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8-Seq__s3 (weights; T predictions only in 08c) |
| final/weights/A8-Seq__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8-Seq__s4 (weights; T predictions only in 08c) |
| final/weights/A8__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8__s0 (weights; T predictions only in 08c) |
| final/weights/A8__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8__s1 (weights; T predictions only in 08c) |
| final/weights/A8__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8__s2 (weights; T predictions only in 08c) |
| final/weights/A8__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8__s3 (weights; T predictions only in 08c) |
| final/weights/A8__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A8__s4 (weights; T predictions only in 08c) |
| final/weights/A9__s0.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A9__s0 (weights; T predictions only in 08c) |
| final/weights/A9__s1.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A9__s1 (weights; T predictions only in 08c) |
| final/weights/A9__s2.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A9__s2 (weights; T predictions only in 08c) |
| final/weights/A9__s3.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A9__s3 (weights; T predictions only in 08c) |
| final/weights/A9__s4.pt | 08a_hk1k_final_neural_T4.ipynb | Final | final Dev fit A9__s4 (weights; T predictions only in 08c) |
| final/weights_manifest_feat.json | 08b_hk1k_final_feat_CPU.ipynb | Final | sha256 and identity of every final feature fit |
| final/weights_manifest_neural.json | 08a_hk1k_final_neural_T4.ipynb | Final | sha256 and identity of every final neural fit |
| g0/features_dev.csv | 03_hk1k_g0_CPU.ipynb | 7 Tables | Dev features: qEEG (per derivation and region, pre/post/pooled/diff), HRV, ECG morphology, beat-locked EEG, trajectory |
| g0/oof_predictions_dev.csv | 03_hk1k_g0_CPU.ipynb | 8 Arms | per-subject out-of-fold predictions on Dev (5 fixed folds) for R1, R1-pooled, R2, R3, R3-GPR, R3+, L_late, L_joint |
| g0/split.csv | 03_hk1k_g0_CPU.ipynb | 4 Split | fixed T/Dev assignment and Dev 5-fold partition (seed 20261201), written before any signal |
| g0/split_sha256.txt | 03_hk1k_g0_CPU.ipynb | 4 Split | SHA-256 of g0/split.csv |
| g0/subject_qc_dev.csv | 03_hk1k_g0_CPU.ipynb | 7 Tables | Dev per-recording QC: duration, epochs, masked epochs (>500 uV), R peaks, valid RR, ECG usable, near-flat reference channels, units, label set |
| g0/verdict.json | 01_g0_headroom_CPU.ipynb | 13 Early stop | G0 verdict when discovery failed (archive, folds or members) or subject overlap stopped the gate before any signal was opened |
| g0/verdict_cpu.json | 03_hk1k_g0_CPU.ipynb | every cell | G0 verdict for this notebook: rows, values, thresholds, statuses, notes, errors |
| g0/zip_tree.txt | 01_g0_headroom_CPU.ipynb | 3-4 Discovery | Every member of the HealthRing V2.1.0 zip with its size (file names only) |
| hk1k_listing/edf_headers.csv | 02_hk1k_listing_CPU.ipynb | 4 Headers | per-EDF header fields (channels, rates, duration); no signal values |
| hk1k_listing/listing_report.json | 02_hk1k_listing_CPU.ipynb | 5 Report | archive integrity, EDF count/readability, header summary, CSV join, age counts |
| hk1k_listing/zip_tree.txt | 02_hk1k_listing_CPU.ipynb | 3 Archive | member list of edf_files.zip with sizes |
| search/search_cbramod.json | 06e_hk1k_search_cbramod_T4.ipynb | every cell | recipe search, shard cbramod: per-arm trial MAEs on fold 0, pass curves, selected row and pass |
| search/search_ecg.json | 06c_hk1k_search_ecg_T4.ipynb | every cell | recipe search, shard ecg: per-arm trial MAEs on fold 0, pass curves, selected row and pass |
| search/search_eeg.json | 06b_hk1k_search_eeg_T4.ipynb | every cell | recipe search, shard eeg: per-arm trial MAEs on fold 0, pass curves, selected row and pass |
| search/search_feat.json | 06a_hk1k_search_feat_CPU.ipynb | every cell | recipe search, shard feat: per-arm trial MAEs on fold 0, pass curves, selected row and pass |
| search/search_labram.json | 06f_hk1k_search_labram_T4.ipynb | every cell | recipe search, shard labram: per-arm trial MAEs on fold 0, pass curves, selected row and pass |
| search/search_tcn.json | 06d_hk1k_search_tcn_T4.ipynb | every cell | recipe search, shard tcn: per-arm trial MAEs on fold 0, pass curves, selected row and pass |
| search/selected_A1-G.json | 06a_hk1k_search_feat_CPU.ipynb | 7 Runner | fold-0 predictions of the selected A1-G trial with run identity (recipe-selection data only) |
| search/selected_A1-L.json | 06a_hk1k_search_feat_CPU.ipynb | 7 Runner | fold-0 predictions of the selected A1-L trial with run identity (recipe-selection data only) |
| search/selected_A2.json | 06a_hk1k_search_feat_CPU.ipynb | 7 Runner | fold-0 predictions of the selected A2 trial with run identity (recipe-selection data only) |
| search/selected_A3-G.json | 06a_hk1k_search_feat_CPU.ipynb | 7 Runner | fold-0 predictions of the selected A3-G trial with run identity (recipe-selection data only) |
| search/selected_A3-L.json | 06a_hk1k_search_feat_CPU.ipynb | 7 Runner | fold-0 predictions of the selected A3-L trial with run identity (recipe-selection data only) |
| search/selected_A4b.json | 06b_hk1k_search_eeg_T4.ipynb | 7 Runner | fold-0 predictions of the selected A4b trial with run identity (recipe-selection data only) |
| search/selected_A5.json | 06b_hk1k_search_eeg_T4.ipynb | 7 Runner | fold-0 predictions of the selected A5 trial with run identity (recipe-selection data only) |
| search/selected_A6.json | 06d_hk1k_search_tcn_T4.ipynb | 7 Runner | fold-0 predictions of the selected A6 trial with run identity (recipe-selection data only) |
| search/selected_A7-CBraMod-ft.json | 06e_hk1k_search_cbramod_T4.ipynb | 7 Runner | fold-0 predictions of the selected A7-CBraMod-ft trial with run identity (recipe-selection data only) |
| search/selected_A7-LaBraM-ft.json | 06f_hk1k_search_labram_T4.ipynb | 7 Runner | fold-0 predictions of the selected A7-LaBraM-ft trial with run identity (recipe-selection data only) |
| search/selected_A8-Seq.json | 06c_hk1k_search_ecg_T4.ipynb | 7 Runner | fold-0 predictions of the selected A8-Seq trial with run identity (recipe-selection data only) |
| search/selected_A8.json | 06c_hk1k_search_ecg_T4.ipynb | 7 Runner | fold-0 predictions of the selected A8 trial with run identity (recipe-selection data only) |
| search/selected_A9.json | 06c_hk1k_search_ecg_T4.ipynb | 7 Runner | fold-0 predictions of the selected A9 trial with run identity (recipe-selection data only) |
| xai/deletion.json | 09_hk1k_xai_T4.ipynb | D5.2 | deletion.json |
| xai/ig_channel_map.csv | 09_hk1k_xai_T4.ipynb | D5.2 | ig_channel_map.csv |
| xai/ig_time_profile.csv | 09_hk1k_xai_T4.ipynb | D5.2 | ig_time_profile.csv |
| xai/perm_importance.csv | 09_hk1k_xai_T4.ipynb | D5.2 | perm_importance.csv |
| xai/scope.json | 09_hk1k_xai_T4.ipynb | D5.2 | scope.json |
| xai/xai_feat.json | 09_hk1k_xai_T4.ipynb | D5.2 | xai_feat.json |
| xai/xai_neural.json | 09_hk1k_xai_T4.ipynb | D5.2 | xai_neural.json |
