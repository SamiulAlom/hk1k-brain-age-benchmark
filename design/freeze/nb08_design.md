# Notebook 08 design (Taha, 2026-12-07): final fits, sensitivities, locked-T scoring

Governs: analysis_plan.md (plan hash dd2facba…, D1–D6). Inputs: 07c `outputs/crossfit/selection.json` (D*=A4b, F*=A1-G, A3-x=A3-G, A1-x=A1-G, e*=A7-LaBraM-ft, best frozen=A7-LaBraM-frozen), trial rows, search verdicts (selected row and pass), D6 (six scratch arms run the full 30 passes).

## Split into four notebooks, in order; each pins the previous one's hashes

| nb | runtime | reads T signals? | reads T ages? | does |
|---|---|---|---|---|
| 08a final neural | T4 | no | no | all Dev (619): A4b, A5, A6, A8, A8-Seq, A9 (D6 full schedule), A7-CBraMod-ft, A7-LaBraM-ft, seeds 0-4; frozen A7 embeddings + ridge (recorded and average reference, 6.6); A5 window variants ×3 windows ×5 seeds (6.6). Saves weights; writes `final/weights_manifest.json` (sha256 per file) |
| 08b final features | CPU | no | no | all Dev: A0, A1, A1-G, A1-L, A2, A3-G, A3-L, A6r (LightGBM seeds 0-4; GPR/ridge deterministic), A1-L window variants; stack deployment coefficients come from selection.json. Saves fitted objects + manifest |
| 08c freeze + T predictions | T4 | **yes** | no | verifies split hash and 08a/08b manifests; writes `final/FREEZE_T.json` (hashes of arms, recipes, weights, preprocessing, stack coefficients, residual quantiles, precision table, scoring code `score_functions.py`) **before** the first T file is opened; extracts T (same cell code as Dev extraction, set = T); one prediction per T child per arm (seed means in years) incl. stacks, fallbacks (6.7, T training partition = all 619 Dev), window and reference variants; writes `final/pred_T.csv` and its hash. The age column is dropped from the split table in this notebook |
| 08d scoring | CPU | no (predictions only) | **yes** | asserts FREEZE_T and pred_T hashes; joins released T ages; 6.4 primary family (stratified bootstrap 10,000, PCG64 20261202, max-|t|), 6.6 secondaries, rank sets, residual-interval coverage, D5.1 common metrics and figures; writes `final/score_T.json` + figure data. Run once; any retry uses the same frozen inputs and records its reason |

XAI (D5.2, ≤3 units) is a later notebook 09, after score_T.json is hashed.

## Not evaluated
A4a (decision 018): listed "not evaluated" with the reason; the A4a−A4b secondary and the A4a reproduction diagnostic are reported unevaluable.

## Compute projection (plan 6.9; T4 1.8 u/h, CPU 0.08 u/h)
Spent to date (colab-runs.jsonl): T4 17.2 h, CPU 49.1 h → about 35 units.
- 08a: 6 scratch arms × 5 seeds at ~6.3 min/fit (07d: 24 fits in 2.0 h, ×619/495) ≈ 3.2 h; 2 fine-tunes × 5 seeds ≈ 1.5 h; frozen embeddings ×2 references ≈ 0.5 h; A5 windows 15 fits (shorter input) ≈ 1.0 h; cache build ≈ 0.5 h → ~6.7 h T4 ≈ 12 u
- 08b: ARD GPR arms on 619 (07b: ~16 h for 28 fits; final 1 fit each + LightGBM ×5) ≈ 5 h CPU ≈ 0.4 u
- 08c: T extraction + inference ≈ 1.5 h T4 ≈ 2.7 u
- 08d: < 0.5 h CPU
- 09 XAI ≤ 3 u
Projected total ≈ 53 units: below the 90-unit stop, no cuts (6.9).

## Review
Codex reviews 08a/08b together, then 08c/08d together, before any run. Tests: data-free branch tests as for 06/07, plus a T-guard test (08a/08b/08d never open a T signal; 08c opens none before FREEZE_T is written).
