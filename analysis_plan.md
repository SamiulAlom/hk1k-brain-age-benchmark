# Analysis plan: p5 HK1K paediatric brain age from EEG + ECG

Registered 2026-12-01 before any HK1K signal is analysed (integrity rule 4). The earlier HealthRing plan is archived as analysis_plan_healthring_archived.md (gap blocked, decision 007). Design source: design/003-hk1k-design-v2.md (Toni v2 after method board hk1k-v1-board). This version registers the split, step Z outcome and gate G0. G0g, the pilot and the claim analysis are added before they run.

## 1. Data
HK1K, Zenodo 10.5281/zenodo.17138539 (CC BY 4.0): edf_files.zip (md5 37caeab7b2d36449eed218fbb9d9b033) and anon_codex_age_sex.csv (md5 ccae32c94adbb38c3ca3d0dd460dbd77); verified 1032 readable EDFs (decision 008). Raw files read-only. Label = quantized age (years) from the CSV.

## 2. Split (fixed before any signal is read)
Test set T = 40% (n = 413) and development set Dev (n = 619), stratified by six age bands (quantiles of quantized age) and sex, numpy default_rng(20261201); the assignment file is written and SHA-256 hashed before signals are loaded. Dev has one fixed 5-fold subject-level partition (same seed). G0 reads Dev signals only; T signals are never loaded in G0. This supersedes decision 009's 25% design set (accepted at the v2 decision post).

## 3. Step Z outcome (2026-12-01, zero units)
- No published EEG+ECG fused age model found (PubMed 6 hits, Lacuna 226 checked top 10): P not stopped. Iyer 2026 BSPC [4] (ECG-only HRV model on this cohort) is paywalled and unread: [CHECK] before any pilot or claim; it does not affect G0 measurements.
- N2 onset for files shorter than 890 s cannot be determined from the release. Written rule for all arms: onset = 300 s from file start; pre-onset = [0, 300) s, post-onset = [300, end) s.
- Channels: strip "EEG ", "ECG ", "-REF"; EKG = ECG; 19 EEG channels in the order Fp1..O2. For foundation models: upper-case, T3/T4/T5/T6 renamed T7/T8/P7/P8, resampled to 200 Hz, 1-s patches. A near-flat reference-like channel is reported, not dropped silently.

## 4. Gate G0 (Dev only, 5 fixed folds; about 4 Colab units: CPU + one short T4 session)
| Gate | Quantity (Dev out-of-fold) | Rule |
|---|---|---|
| G0-t timing | 1% CPU test; one fold of R4b, R5, R7 timed on T4 | projected total above 180 units: apply the cut order; above 200 after cuts: stop and ask |
| G0b fusion | MAE(R1) - MAE(R3); correlation rho of EEG-only and ECG-only residuals | under 0.06 y or rho above 0.4: **STOP P** |
| G0d projection | best linear fusion from **measured** quantized-age RMSEs of R1, R2 and rho (v1's published 0.82 y and 1.6 y are dropped) | projected gain under 0.04 y: **STOP P** |
| G0f interaction (Carbon) | MAE(L_late) - MAE(L_joint); G0c transition gain as v1 | both under 0.02 y: joint and trajectory terms are dead (already removed from P); reported in the benchmark |
| G0h beat-locked headroom | MAE(R3) - MAE(R3+), LightGBM, paired | under 0.03 y: **STOP P** |
| G0e foundation | MAE(frozen encoder + ridge) - MAE(R3) | better by 0.05 y: that encoder is offered to R7 and P's EEG member |

G0g (about 2 more units) runs only if G0b, G0d and G0h all pass, after a separate registration. Arms in G0 (design v2 §2, default recipes, no searched tuning beyond the registered menu on Dev folds): R1 qEEG GPR, R2 HRV GPR, R3 fused qEEG+HRV LightGBM/GPR, R3+ (R3 + beat-locked EEG amplitude features), L_late and L_joint, frozen CBraMod and LaBraM embeddings + ridge (G0e), and the G0-t timing runs. Epochs over 500 uV masked for every arm; EEG cached at 64 Hz, ECG at 125 Hz. Metric: MAE vs quantized age, out-of-fold over Dev; paired differences by subject. Rows within 0.01 y of a threshold: Taha decides. A stop row with a missing value is UNEVALUATED, never PASS.

## 5. Benchmark stage 1 and gate G1 (registered 2026-12-01, before step 1; decisions 011-013; design/004-hk1k-benchmark-v3.md)
The proposed model P is dropped (decision 010). The paper is a locked-test benchmark; arms, contrasts P1-P4 (P1 = D* - F*, P4 = e* - D*), per-family 12-trial menus, seed rule (1 seed in Dev cross-fit, 5 in final fit), margin +-0.10 y and licence rule are as design v3 §1-§3; A6 (Gemein 2024 TCN rebuilt from the paper, scratch on HK1K) is added. The full claim analysis is registered at the freeze, after G1, [4] and the remaining readings.
Step 1 (Dev only, fold 0 as validation, default recipes): train each neural family once (A4b, A5, A6, both A7 encoders frozen+ridge and fine-tuned) and the feature arms; time every family (T4); write fold-0 predictions.
G1 (Taha's ruling: both, not either): provisional D* and e* = lowest fold-0 MAE in their families; paired SD of absolute-error differences for P1 and P4 on fold 0; projected simultaneous half-width = 0.123 x paired SD (multiplier 2.5). GO only if BOTH half-widths <= 0.075 y; otherwise stop and return to the human with the table (point estimate decides; bootstrap 80% upper bound shown). G1 says nothing about which arm is better.
Budget rule (replaces D2's G0-t thresholds): projected total T4-equivalent (Colab + Kaggle) <= 110 units: go; > 110: cut order (trials 12->8 for all arms; then fine-tune only the encoder chosen on frozen Dev score; then 3 seeds outside P1-P4) and report; > 130 after cuts, or Colab units > 90 (human's approval): stop and ask.

## 6. Full claim analysis — proposed for freeze after G1 (decision 014; readings decision 015; [4] gap accepted by the human)
After Codex review, the method board and the human checkpoint, this section, D4, `design/freeze/trial_rows.json` (generated by `design/freeze/make_trial_rows.py`) and the statistical rules are committed before the first affected fit. The commit, SHA-256 digests and UTC time go into the run manifest; each run verifies its inputs against it. G1 keeps its original plan hash and recipes.
Before any T signal is opened, all Dev fits are finished, including the window and reference sensitivities. Then the following are hashed: selected arms and recipes, fitted preprocessing, model weights for every seed, stack coefficients, residual quantiles, the precision table, the retained contrasts and the scoring code. The original split hash is verified. One prediction per T child per evaluated arm is generated and hashed before outcomes are joined for the single scoring run. Split metadata already used for stratification is permitted. A retry uses the same frozen inputs and records its reason. Any later change prompted by a T result is exploratory.

**6.1 Outcome and estimand.**
- The outcome is released quantised chronological age at recording, in years. HK1K used non-uniform, data-dependent bins with at least ten children per released age level. The observed adjacent label spacings in Dev are reported.
- Unquantised ages are unavailable for evaluation. MAE against the released target can be zero, and a paired mean difference can be smaller than one label step.
- The primary estimand is the difference in expected absolute error between the frozen predictors for children from this cohort and protocol, conditional on Dev and the test stratum allocation.
- Fold-0 step-1 numbers (decision 014) are design data only.

**6.2 Arms (design v3 §2).**
- **Feature arms:**
  - A0 (Dev median).
  - A1 (G0 region qEEG GPR, fixed reference recipe).
  - A1-G, A1-L (per-derivation qEEG GPR, LightGBM).
  - A2 (HRV + morphology GPR).
  - A3-G, A3-L (fused twins).
  - A6r (filterbank tangent-space ridge).
- **A4a:** rebuilt from the published specification:
  - fresh initialisation, 18 bipolar derivations, 0.5-15 Hz, 32 Hz;
  - 60-s segments at 30-s strides, median segment prediction;
  - a segment is accepted only when both of its D1 epochs are clean; a child with no accepted segment gets the training-partition mean (count reported);
  - untuned.
- **Scratch neural arms:**
  - A4b, A5 (Res-NN, Res-NN-Seq).
  - A6 (braindecode TCN, BSD-3; trial 1 = 53 filters, 5 blocks, kernel 9, dropout 0.0196, the values in the authors' code decode_tueg.py; Codex review 015 reports the same values in the arXiv preprint's supplement Table S1 (arXiv 2310.07029), not checked by Taha; the journal's Table S3 is unread).
- **Foundation models (A7):**
  - CBraMod and LaBraM, each frozen + ridge and fine-tuned.
  - Input: recorded-reference EEG at 200 Hz, divided by 100 µV, with the common 0.3-75 Hz passband and the HK1K 50 Hz notch. These are benchmark adaptations (LaBraM's lower cutoff, CBraMod's notch).
  - CBraMod gets the literal 19-channel permutation FP1, FP2, F3, F4, C3, C4, P3, P4, O1, O2, F7, F8, T3, T4, T5, T6, FZ, CZ, PZ. Pinned LaBraM (c431221) gets channel-name-to-position indices from its standard_1020 list.
  - The recorded reference-like channel is retained.
- **ECG arms:** A8, A8-Seq, A9 (ECG CNN, ECG sequence, early fusion).
- **Stacks:** S_EEG and S_all (6.3).
- **Not built:** any arm that cannot be built is listed "not evaluated", with the reason.

**6.3 Tuning, selection and stacks.**
- **Trial tables:** the freeze includes an ordered table of 12 fully specified trial rows for each tunable arm (`design/freeze/trial_rows.json`).
  - Arms in the same family share the candidate rows, and each arm selects its own winner.
  - A0, A1 and A4a are fixed. A6r, the frozen A7 ridge arms and the stacks use their registered fitting procedures.
  - Trial 1 is the stated default. A budget cut retains rows 1-8.
  - Each row has a stable identifier, and the committed rows govern execution.
- **Running a trial:**
  - Each trial trains on folds 1-4 with seed 0. It is scored by unrounded MAE in years over the 124 fold-0 children, one prediction per child.
  - Neural trials are evaluated after each pass. The earliest pass with the minimum MAE is kept. Training stops after five consecutive passes without strict improvement, or at the cap: 30 passes for A4b, A5, A6, A8, A8-Seq and A9; 3 for each A7 fine-tune.
  - Feature trials use their registered fitting procedure.
  - The lowest-MAE completed trial is selected; exact ties go to the lower row number.
  - Failures are logged. An infrastructure failure is retried with the identical configuration.
- **Schedule horizon:** the learning-rate schedule horizon is always the family cap (30 passes, or 3 for A7 fine-tunes), in trials and refits alike. A refit stops at the selected pass. How often a winner reached the cap is reported per arm.
- **Carrying recipes forward:** the selected settings and pass count go unchanged into every cross-fit and final fit. Seed 0 is used for cross-fitting and seeds 0-4 for final stochastic fits, subject to §5. Predictions are averaged in years before errors are computed.
- **Selection:**
  - Pool the 495 children in folds 1-4, with equal child weights and one fresh out-of-fold prediction per child.
  - Candidate sets: D* from [A4b, A5, A6]; F* from [A1, A1-G, A1-L, A6r]; x from [A3-G, A3-L], using the fused arm's MAE; e* from the two fine-tuned A7 arms. P2 uses the matching A1-G or A1-L comparator.
  - Preferred choices: A5, A1-L, A3-L and CBraMod. A preferred candidate is chosen only if its unrounded MAE minus the minimum is strictly below 0.005 y. Otherwise the minimum is taken; an exact tie goes by list order, with CBraMod first for A7.
  - Only technical exclusions documented before T apply. An unexplained missing prediction invalidates that selection until it is repaired.
  - Candidate scores, exclusions and winners are stored.
- **Role of fold 0:** fold 0 may supply training observations when another fold is held out. Its validation predictions and scores contribute to none of arm selection, stack fitting, residual calibration or the precision table. Dev summaries are conditional on recipe selection and serve development only. All performance claims use T.
- **Stacks:** two separate non-negative ridge regressions in years.
  - Columns: S_EEG = [A5, A1-L, A6r]; S_all = [A5, A1-L, A6r, A8-Seq, A2].
  - Objective: minimise the sum of squared errors + 1.0 × sum(w²), with non-negative slopes, an unpenalised intercept and unscaled prediction columns.
  - The EEG stack is fitted on eligible EEG rows, and the full stack on rows eligible for both modalities. The 6.7 fallbacks apply to every held-out child.
  - For each fold k in 1-4, the coefficients are fitted on base out-of-fold predictions from the other three folds and predict fold k. These held-out stack predictions serve the P3 precision table and any Dev stack summary. The base predictions are not re-fitted in a nested way (the cost would be a second neural cross-fit), so fold k's labels can reach its stack coefficients through the base models. The P3 precision row and Dev stack summaries are therefore labelled optimistic. The locked-test P3 is unaffected.
  - The deployment coefficients are fitted on all eligible folds 1-4 out-of-fold rows and applied to the final base-arm seed means on T.

**6.4 Primary contrasts (family of 4).**

| Contrast | Definition | What it compares |
|---|---|---|
| P1 | D* − F* | the selected scratch EEG pipeline and the selected EEG-feature pipeline |
| P2 | A3-x − A1-x | adding ECG features within the selected learner, under the registered missing-input policy |
| P3 | S_all − S_EEG | adding ECG members to the EEG stack |
| P4 | e* − D* | the selected fine-tuned pretrained EEG pipeline against the selected scratch EEG pipeline, on paediatric sleep-onset recordings |

Effects are reported for these fitted pipelines and this cohort.

- **P4 scope:** P4 compares end-to-end pipelines that differ in pretraining, architecture, input (200 Hz recorded-reference 19 channels against 64 Hz 18 bipolar derivations) and training budget (3 against 30 passes). No claim may say that P4 isolates the value of pretraining.
- **Unavailable contrast:** if a primary contrast cannot be formed because an arm is not evaluated for a documented technical reason (fixed before T), that contrast is listed as unevaluable with the reason. The max-|t| family and its multiplier are then taken over the remaining primary contrasts. No contrast is replaced by another.

- **Per-child difference:** for each child and contrast A−B, d_i = |ŷ_Ai − y_i| − |ŷ_Bi − y_i|. The estimate is the mean over all 413 children.
- **Standard error:**
  - Use the age-band × sex strata of the original split. For stratum h, let n_h be its size, w_h = n_h/413, and s_h² its sample variance of d.
  - SE² = Σ_h w_h² s_h²/n_h.
- **Bootstrap:**
  - In each of 10,000 replicates, draw n_h children with replacement within each stratum.
  - Carry each sampled child's entire row of predictions through every contrast.
  - Use PCG64 seed 20261202, sorted strata and sorted child IDs. Models, weights and selections stay fixed.
  - Recompute the estimate and SE in each replicate: t* = (d̄* − d̄)/SE*.
- **Intervals:**
  - Let c be the 9,500th ordered value of the replicate maxima of |t*| over P1-P4. Report d̄ ± c·SE.
  - Pointwise intervals use each contrast's 95th percentile of |t*|.
- **Zero or undefined SE:**
  - An observed zero or undefined SE gives an uninformative interval, with no direction or equivalence finding.
  - In a replicate with zero SE, the studentised value is 0 for a zero numerator and ∞ otherwise. Every replicate is kept.
  - An incomplete T prediction vector is a scoring failure. It cannot justify dropping children or selecting another arm.
- **Decisions on the unrounded simultaneous endpoints [L, U]:**
  - U < 0: A has lower MAE. L > 0: B has lower MAE. When the advantage is expressed as a positive number, both endpoints are transformed.
  - Equivalence only if L > −0.10 and U < 0.10. Both findings are reported when both hold.
  - If neither holds: "The simultaneous interval was [L, U] years. Direction and equivalence within 0.10 years were unresolved."
  - 0.05 and 0.15 are supplementary margins only.
- No p-values appear in the main text.

**6.5 Precision table before T.**
- **Input:** the four-column matrix of paired error differences on folds 1-4 after selection, with held-out stack predictions for P3.
- **Covariance:** with within-stratum covariance matrices S_h from Dev and the planned T stratum counts, V = Σ_h w_h² S_h/n_h, and s_j = √V_jj.
- **Multiplier:** c = the 95th percentile of max_j |Z_j| from 100,000 centred multivariate-normal draws with the correlation matrix of V (PCG64 seed 20261203).
- **Reported per contrast:**
  - the projected half-width c·s_j;
  - the 80% correct-direction difference (c + Φ⁻¹(0.80))·s_j;
  - the probability of an equivalence finding at a true difference of zero, max[0, 2Φ(0.10/s_j − c) − 1].
- **Handling:** non-estimable rows are flagged. The table is hashed before T and labelled a Dev-based normal approximation conditional on the selected arms. It triggers no change to the analysis.

**6.6 Secondary (descriptive; pointwise percentile intervals from the shared stratified child draws).**
- **Per-arm metrics on T:** MAE, RMSE, Pearson r (undefined for constant predictions such as A0), R², band-weighted MAE (arithmetic mean of the six band MAEs), the age-bias slope from OLS with intercept, and the per-seed MAE spread.
- **Subgroups:** MAE by age band and by sex (TRIPOD+AI item 14). P1 and P4 by age band, and as equal-band-weighted differences.
- **Paired secondary contrasts:**
  - A4a − A4b; A5 − A4b; A9 − A5;
  - fine-tuned − frozen, for each encoder;
  - best frozen − F*, with best frozen selected on folds 1-4 by the 6.3 rule, CBraMod preferred;
  - A5 − F*, when D* differs from A5.
- **A4a reproduction diagnostic:**
  - Fresh, pooled 5-fold Dev predictions are used.
  - If |MAE_Dev − 0.56| ≤ 0.10 y: "within the prespecified numerical reproduction tolerance". Otherwise the signed difference from 0.56 y is reported.
  - The label, sample and split differences are stated. A4a is scored on T in either case.
- **Rank sets:**
  - The rank roster is frozen before T: A0, A1, A1-G, A1-L, A2, A3-G, A3-L, A6r, A4a, A4b, A5, A6, A7-CBraMod-frozen, A7-CBraMod-ft, A7-LaBraM-frozen, A7-LaBraM-ft, A8, A8-Seq, A9, S_EEG, S_all (each once if evaluable; no window or reference variants, no aliases such as D*).
  - Menu asymmetries are stated next to the claims they affect: LightGBM trains on years only, while the neural and GPR menus include log(1+age); A4a is untuned by design, against 12 trials for A4b; frozen A7 arms and A6r use their registered ridge procedure.
  - For K arms, a separate 6.4 max-|t| calculation over all K(K−1)/2 MAE differences.
  - Rank set = 1 + the number of arms demonstrably better, to K − the number demonstrably worse (strictly signed simultaneous intervals).
  - An arm is "uniquely best" only for the rank set [1, 1]. Descriptive rank-1 frequencies split credit equally among exact ties.
- **Residual intervals:**
  - For A1, A1-G, A1-L, A2, A3-G, A3-L, A6r and A5: the 10th and 90th percentiles of signed folds 1-4 residuals y − ŷ (linear interpolation), added to each final prediction.
  - Reported: T coverage with numerator, denominator and Wilson 90% intervals, overall and by band.
  - The residuals come from single-seed cross-fits, while deployment uses the final fits; coverage is assessed empirically.
- **Windows:**
  - The windows are [0, 300), [300, 600) and [150, 450) s.
  - A child is included in a window comparison only with ten whole, clean 30-s epochs in each window. Those common eligible children are used for both window training and paired evaluation, and both denominators are reported.
  - All three pairs are compared, for A1-L and A5. Epochs stay in place, and the frozen full-record recipe is used with 5 seeds.
  - All 413 children stay in the primary analyses.
- **A7 reference sensitivity:**
  - Both frozen-embedding ridge arms are refitted with only the reference changed, to the 19-channel average reference.
  - The corrected channel order, filters and ridge recipe stay as in the primary input.
- **No age-bias correction** is applied anywhere.

**6.7 Missing input and exclusions.**
- Every child stays in the primary denominator.
- The D1 clean-epoch mask applies, and the ECG rule: at least 100 valid RR intervals over at least 60% clean time.
- **Unusable ECG:**
  - A2, A8 and A8-Seq return the mean age of the current training partition.
  - A3-G returns A1-G, A3-L returns A1-L, A9 returns A5, and S_all returns S_EEG, for that same child and fit.
  - ECG-dependent branches are fitted on usable training inputs.
- **No clean EEG epoch:** an EEG-dependent arm returns the training-partition mean, including the fused arms and the EEG stack. Where both inputs fail, this rule returns the mean.
- **A0** always returns the training-partition median.
- **For T,** the training partition is all 619 Dev children.
- **Feature handling:** feature medians, scaling and covariance references are learned inside each training partition. A feature that is entirely missing there is dropped, and that column decision is kept at prediction.
- **Reporting:** per-arm counts and denominators for each failure and fallback, in Dev and T, plus EEG and ECG QC pass rates by sex and age band.
- **Technical model failures** are logged separately and cannot be replaced with a child-level mean.

**6.8 Not planned.**
- X1 (the HBN awake transfer) is dropped.
- There is no external validation, no clinical use claim, and no class or band weighting.

**6.9 Compute and budget.**
- §5 is the controlling budget rule.
- **Projection:** before each stage, project spent units plus the remaining work. The remaining work includes corrected preprocessing, sensitivities, scoring and previous attempts. Step 1 gives 36.39 total and 17.83 Colab units at no cuts, under the original assumptions. The A4a, A8, A8-Seq and A9 proxies are updated once measured.
- **Kaggle:** used only after a Dev-only disk smoke test that shows space for the full Dev extraction and cache. Only the disposable runtime archive copy is deleted. On Colab fallback, the remaining stages are charged to Colab.
- **Stop rules:**
  - A projected Colab total above 90 triggers STOP/ASK before launch.
  - At or below 110 total T4-equivalent units: proceed without cuts.
  - Above 130 after cuts: stop and ask.
- **Cut order above 110** (reproject after each cut):
  1. keep 8 rows per tunable arm;
  2. fine-tune only the encoder selected on corrected frozen-arm folds 1-4 MAE (6.3 tie rule);
  3. 3 final seeds, only outside the primary arms and their contributing stochastic members, with the 5-seed window analysis protected.
- **Reporting:** the cuts and their timing are reported. If cut 2 occurs, P4 is described as the comparison for the single encoder selected on frozen performance.

**6.10 Reporting and sample size (TRIPOD+AI 2024; `tripod_ai_map.md`).**
- **Cohort:** HK1K derives from retrospective screening in 2011-2016 within the paediatric clinical neurophysiology service of Helsinki University Central Hospital, Finland. Eligibility: a normal clinical EEG, typical neurodevelopment on record review, and no medication known to affect brain activity. The release has no individual treatment or sedation field.
- **Sample size:**
  - The cohort is fixed at 1,032 children, with 619 in Dev and 413 in T.
  - The G1 projected half-widths (0.065 and 0.050 y, for provisional P1 and P4) are the design-stage sample-size justification. The 6.5 table gives the pre-T projection for all four contrasts.
- **Registration:**
  - Protocol access and registration are the time-stamped repository commit and the deviation history. No external registration is planned.
  - The manuscript identifies the separate dates of the original split, G1, and the freeze.
- **Deferred to writing:** the manuscript locations of the checklist, the original ethics citation and the participant-flow narrative.
- **Ethics:** public de-identified data (CC BY 4.0); no new data collection.

## 10. Deviations
D1 (2026-12-01, before any signal read): G0 implementation choices (also in verdict implementation_notes).
- Split: age bands at 1/6..5/6 quantiles (ties kept together); 413 test places allotted to band x sex strata by largest remainder; one default_rng(20261201) shuffles each stratum; Dev dealt round-robin into 5 folds.
- EEG: 18 double-banana bipolar derivations; an epoch is masked for all arms if any bipolar sample > 500 uV. Post-onset = all whole 30-s epochs from 300 s.
- qEEG: 5 regions x (5 log relative band powers + log total power) + SEF95 + 5th-centile amplitude per period; R1 and R3 use pre, post and post-pre. R1 pooled reported as sensitivity.
- HRV/ECG: own R-peak detector; RR valid 0.25-2.0 s and <30% change; ECG usable with >=100 valid RR over >=60% clean time; unusable ECG -> R2 predicts the training-fold mean; rho and G0d on ECG-usable subjects only. ECG morphology: median-beat R amplitude, QRS width at 50%, beat RMS (PR/QT not implemented).
- R3 primary = LightGBM, fixed defaults (no search); R3_gpr sensitivity.
- Beat-locked (R3+): window -0.203..+0.594 s at 64 Hz, beats inside one clean epoch, >=50 beats; per derivation RMS 0-0.1 s, mean 0.2-0.6 s, peak-to-peak.
- L_late: NNLS 2-weight stack of inner-OOF LightGBM EEG and ECG trajectory members (6 time bins + post slopes); L_joint adds 36 band x HR terms.
- G0d: unconstrained linear fusion weights from measured RMSEs and rho (weights reported). The 0.01 near band also applies to rho.
- Foundation models: 0.3-75 Hz band-pass, 50 Hz notch, 200 Hz, /100; CBraMod on 30-s epochs, LaBraM on 10-s windows; subject embedding = clean pre mean ++ post mean; RidgeCV alphas 1e-2..1e5 inside folds. A model that fails to load -> its G0e entry UNEVALUATED.
- G0-t: projection from timed steps of stand-in R4b/R5 shapes and R7 fine-tune under stated assumptions (ASSUME block); indicative only. G0c uses the G0f 0.02 y threshold.

D2 (2026-12-01, after Codex review 010, before any signal read): G0d uses the best linear fusion of the paired out-of-fold residuals a (EEG-only) and b (ECG-only) on ECG-usable subjects: w = -mean(b(a-b))/mean((a-b)^2), fused RMSE = sqrt(mean((b+w(a-b))^2)), projected MAE gain = (min RMSE - fused RMSE) x sqrt(2/pi); Pearson rho stays the G0b quantity. G0-t has no near band: PASS if projected units <= 180, CUT_ORDER if > 180 and <= 200 after cuts, STOP_ASK if > 200 after cuts. Any gate row with a missing input, or computed on fewer subjects than the registered set, is UNEVALUATED.

D3 (2026-12-01, before step 1): plan section 5 added; G0-t thresholds of D2 superseded by the section 5 budget rule; equivalence margin +-0.10 y (design v3 §3), sensitivity +-0.05 and +-0.15 y.

D4 (2026-12-01, freeze, before recipe search, cross-fit or any T signal; Codex review 015 applied): section 6 added. Changes against design v3 and step 1:
- A6 trial 1 = 53 filters, 5 blocks, kernel 9, dropout 0.0196 (authors' code decode_tueg.py, read for settings only per decision 015; Codex review 015 reports matching values in the arXiv preprint's Table S1, not checked by Taha; journal Table S3 unread), using the permissively licensed braindecode implementation. HK1K adaptations (64 Hz, 18 derivations, 30-s epochs, mean aggregation, our pass cap) are documented. Step 1 used remembered values (55 filters, kernel 16, dropout 0.05).
- A7 primary input = recorded reference in each encoder's channel order (literal permutations in 6.2), 0.3-75 Hz, 50 Hz notch, /100 uV. Step 1 used the 19-channel average reference and a different CBraMod order; the average reference becomes a sensitivity with the same corrected order. The affected caches and fits are rebuilt under new hashes; G1 describes the earlier configurations.
- New-arm fallbacks of 6.7: A9 -> A5, S_all -> S_EEG, A8/A8-Seq -> training mean.
- Cut 2 selects the encoder on corrected frozen-arm folds 1-4 MAE, not on the historical fold-0 winner.
- X1 dropped; [4] stays unread by the human's acceptance; no age-bias correction.
- Step-1 fold-0 results are design data only.
- Council hk1k-freeze-plan (Codex, Gemini 4 Hydrogen in the Argon seat; both APPROVE WITH CHANGES) applied: schedule horizon = family cap; P3 Dev stack rows labelled optimistic (not nested); unavailable-contrast rule; P4 scope rule; A4a no-segment fallback; explicit rank roster; menu asymmetries stated; Table S1 provenance corrected.
- Clarification of section 3: the T3/T4/T5/T6 -> T7/T8/P7/P8 renaming applies to LaBraM (standard_1020) only; CBraMod keeps T3, T4, T5, T6 in its pretraining order (6.2).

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

# D6 (registered 2026-12-04, after the Dev cross-fit 07a, before any full-schedule refit and before any T signal): full-schedule refits of the scratch networks

Deviation D6 of `analysis_plan.md` section 10. Kept here until notebook 07b ends (it pins the plan hash), then copied verbatim into section 10. Approved by the human on 2026-12-04 ("Yes, refit them"; decision 019).

- **What was seen first:** under 6.3 (refits stop at the search's best pass) the development error of some scratch networks rose sharply on fresh folds: A4b 0.497 to 0.866 y, A9 0.501 to 0.772 y. Their validation curves move by 0.2-0.7 y between neighbouring passes, and the stop falls where the learning rate is still high.
- **Change:** A4b, A5, A6, A8, A8-Seq and A9 are refitted for the full registered schedule (30 passes, the family cap), with their selected trial rows unchanged and no early stopping, in the cross-fit and in the final fits. A9 falls back on the refitted A5.
- **Unchanged:** every trial row, the schedule horizon, seeds, folds, fallbacks, candidate sets, tie rule, contrasts and statistics. Feature arms and both A7 encoders are not affected (the fine-tunes already run their full 3 passes).
- **Used whatever it shows:** the D6 predictions replace the 07a predictions of these six arms in every selection, stack and final fit, better or worse. No further change to these arms' training is made after this.
- **Reported:** the development errors under both rules go in the supplement, and the paper says the change was made after seeing development results and before the test set was opened.

# D7 (registered 2026-12-09, after the 09 budget stop, before any explainability result exists): XAI compute budget

The first full 09 run on a Colab T4 (2026-12-09, logs/ps-p5-signal-09-hk1k-xai-t4-20261209070555-4518) stopped at its own budget guard before computing any attribution: setup and pilot timing used about 56 min (3,366 s) of the D5.2 budget of 3 units (at an assumed 1.8 units/h), leaving 2,454 s, while the projected cost was 11,253 s for the restricted scope (F* and D*) and 161,775 s for the full scope (outputs_failed/xai/scope.json; not results, only timings).
- Change: the D5.2 budget becomes at most 10 Colab units for notebook 09 (elapsed time since the notebook's first cell, same 1.8 units/h and 180 s reserve). Both guards, the scope projection and the hard alarm (100 s before the budget ends), now read one constant, XAI_BUDGET_S. Nothing else changes: the scope rule, methods, seeds, deletion test and bootstrap stay as registered, so with the measured rates the run takes the D5.2 fallback (F* and D* only) and is reported as such.
- Reason: the 3-unit figure was a guess made before the costs were timed; the restricted scope is the plan's own fallback, and 10 units keeps the projected Colab total well below the 90-unit STOP/ASK threshold of section 5 (about 49 units spent before this change).
- No attribution, deletion or permutation result existed when this was written; the change cannot be informed by XAI results. XAI stays secondary and never alters a registered result.

This file is deviation D7 of `analysis_plan.md` section 10. It is kept here, not in the plan, because notebook 09 checks the plan's frozen hash (dd2facba...). It is copied verbatim into section 10 after 09 ends. It was first committed inside the plan in 0410953e4 (2026-12-09), before any XAI result existed.

# D8 (registered 2026-12-12, after test scoring and before any of these values was computed): additional common metrics

Deviation D8 of `analysis_plan.md` section 10, kept here because executed notebooks pin the plan's hash.

- **Reason:** the first draft reported MAE, RMSE, R2 and Pearson r. Readers also expect error spread, accuracy within a tolerance, and classification metrics by age group.
- **Input:** the frozen test predictions `outputs/final/pred_T.csv` and released ages in `outputs/g0/split.csv`. No model is refitted and nothing is selected.
- **Regression metrics, all 20 arms:** median absolute error; mean error (bias); SD of the error; Lin's concordance correlation; share of children with absolute error at most 0.5 y and at most 1 y.
- **Age-group metrics, all 20 arms:** predicted and released ages are put into the six age bands of the registered split (the same edges). Reported: accuracy, accuracy within one band, macro-averaged sensitivity, specificity, precision and F1 (a class never predicted has precision and F1 of 0), and quadratic weighted kappa. Confusion matrices for the six arms of the primary contrasts.
- AUROC and calibration of probabilities are not computed: the models output an age, not class probabilities.
- **Intervals:** pointwise percentile 95% from the registered 10,000 stratified child draws (seed 20261202), for accuracy within 1 y, CCC, median absolute error, age-group accuracy and macro F1.
- **Status:** descriptive and post hoc; labelled so in the paper. No test, no ranking and no change to P1-P4 or any conclusion about them.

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
