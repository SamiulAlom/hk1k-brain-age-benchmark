# Feature, deep and foundation models for paediatric brain age from sleep-onset EEG and ECG: a locked-test benchmark

Code, prespecified analysis plan and derived results for the paper of the same title.

Authors: Md Samiul Alom (corresponding), Rukaiya Taha

## What the study is

We compared 20 predictors of a child's age (19 models and a median baseline) from EEG and ECG recorded around sleep
onset. The data are the public Helsinki Kids 1K (HK1K) dataset: 1,032 children aged 2 months to 16 years. All
training and model choice used 619 development children ("Dev"). The 413 test children ("T") were scored once, after
the models, weights and scoring code had been fixed and hashed. This is research code, not a clinical tool.

## Data

HK1K is on Zenodo, https://doi.org/10.5281/zenodo.17138539 (CC BY 4.0). The notebooks download `edf_files.zip` and
`anon_codex_age_sex.csv` from there. The MD5 sums used are in section 1 of `analysis_plan.md`. No raw EEG or ECG is in
this repository. Per-child tables are keyed by the file codes of the public release.

## Contents

| Path | What it holds |
|---|---|
| `analysis_plan.md` | The analysis plan with its deviations D1 to D9, unedited |
| `design/freeze/` | Freeze manifest and plan hashes, the table of tuning trials, deviations D5 to D9, the scoring-attempt ledger |
| `COMMIT_LOG.md` | Dates, hashes and subjects of the commits that touched the plan, notebooks and final outputs. The hashes belong to the private working repository |
| `NOTEBOOK_HASHES.csv` | For each notebook: when the reported run started, the SHA-256 of the file that ran, and where that file is |
| `notebooks/*.ipynb` | The analysis notebooks, without saved cell outputs |
| `notebooks/as_executed/` | The exact files that ran, for the seven notebooks whose main copy was rebuilt later (see below) |
| `notebooks/build_*.py` | Scripts that generate notebooks 06 to 09 |
| `notebooks/feat_models.py`, `select_functions.py`, `score_functions.py` | Feature models, model selection, and test statistics |
| `notebooks/launch_08d.py` | Launcher that registers a scoring attempt and audits it |
| `notebooks/common_metrics.py`, `extended_metrics.py` | Added descriptive metrics (deviations D8 and D9) |
| `notebooks/build_11_12.py` | Generates notebook 11, and notebook 12 for the added explanations of D9 |
| `notebooks/paper_tables.py`, `paper_figs.py`, `paper_names.py` | Tables 2 to 7 and the result figures of the paper, and the model names |
| `notebooks/results_figs.py`, `results_figs_xai.py` | Earlier versions of the result tables and figures |
| `drafts/build_supplement.py` | Builds the supplementary tables from the saved outputs |
| `drafts/tables/` | Tables M0 to M5 and M7 of the paper, M6 of the supplement, and the earlier tables T1 to T3 |
| `figures/` | Figures 1 to 3 (source, PDF, PNG) and the result figures in `figures/results/` |
| `outputs/final/FREEZE_T.json` | Hashes of every frozen input, written before any test signal was opened |
| `outputs/final/weights_manifest_*.json` | SHA-256 of every fitted model |
| `outputs/final/pred_T.csv`, `score_T.json` | Test predictions per child, and all test results |
| `outputs/crossfit/`, `outputs/search/`, `outputs/bench/`, `outputs/g0/` | Development results: cross-fit, model selection, tuning, first benchmark step, features and split |
| `outputs/final/common_metrics_T.json` | Added descriptive metrics for all 20 models |
| `outputs/final/extended_metrics_T.json` | ROC curves, areas under the curve and metrics per age group |
| `outputs/xai/` | Explainability results |
| `outputs/MANIFEST.md` | Which notebook made each output file. It also lists files that are not shipped here |

Notebooks 03, 06b to 06f and 09 were rebuilt after their reported run. In 03 the change creates an output folder; in
06b to 06f it changes how trials are scheduled within the time limit; in 09 it adds a text cell. The files that ran are
in `notebooks/as_executed/`. The main copies are the ones the build scripts expect. Notebooks 05 and 06a were finished
over several runs from saved checkpoints; `NOTEBOOK_HASHES.csv` gives the last run.

## Software

Versions recorded in the output files: Python 3.13 (3.13.16 on GPU, 3.13.18 on CPU), NumPy 2.4.6, pandas 2.2.3,
SciPy 1.16.3, scikit-learn 1.6.1, LightGBM 4.6.0, PyTorch 2.14.1 (CUDA 13.0), braindecode 2.1.0. The runs used Google
Colab, with an NVIDIA T4 for the notebooks whose names end in `T4`. The CBraMod and LaBraM code and weights are
downloaded by the notebooks from pinned versions and are not included.

## Run order

| Step | Notebook | What it does |
|---|---|---|
| 1 | `02_hk1k_listing_CPU` | Checks the archive and reads the file headers |
| 2 | `03_hk1k_g0_CPU` | Makes the split, computes features, runs the development screen |
| 3 | `05_hk1k_step1_T4` | First benchmark step on one development fold |
| 4 | `06a` to `06f` | Tuning: features, EEG networks, ECG networks, TCN, CBraMod, LaBraM |
| 5 | `07a`, `07b`, `07d` | Development cross-fit; `07d` refits the scratch networks for the full schedule (deviation D6) |
| 6 | `07c_hk1k_select_CPU` | Chooses the models that enter the main comparisons |
| 7 | `08a`, `08b` | Final fits on all development children |
| 8 | `08c_hk1k_predict_T_T4` | Freezes all inputs, then predicts the test children |
| 9 | `08d_hk1k_score_T_CPU` | Scores the test set once |
| 10 | `09_hk1k_xai_T4` | Permutation importance, integrated gradients and the deletion test |
| 11 | `10_common_metrics_CPU` | Added descriptive metrics from the saved test predictions |
| 11 | `11_extended_metrics_CPU` | ROC curves and metrics per age group from the same predictions |
| 12 | `paper_tables.py`, `paper_figs.py`, `build_supplement.py` | Tables, figures and supplement |

Notebook 04 (a planned neural check) was never run, and 01 belongs to an earlier study on another dataset. Neither is
included.

Part B of deviation D9 (removal of bands and regions, SHAP values and example maps; notebook 12) is in progress. Its
notebook and outputs will be added here.

**Without the raw data.** Step 12 needs only the files in this repository and NumPy, pandas and Matplotlib. From the
repository root:

```
python notebooks/paper_tables.py
python notebooks/paper_figs.py
python drafts/build_supplement.py
```

**With the raw data.** Each notebook reads its inputs from the folder in `PAPER_ROOT` (default `/content/p5`). It expects
`analysis_plan.md`, `design/` and `notebooks/` there, and earlier outputs under `prior_outputs/`. The first cell of
notebooks 06 to 08 lists the inputs; for 09 they are in the `launch` entry of the notebook metadata. Three points matter:

- Notebooks check the hash of the plan as it stood when they ran. Later deviations were added at the end, so the earlier
  versions are the first lines of `analysis_plan.md`: lines 1 to 244 for notebooks 06a to 06f, 1 to 271 for 07a, 07b and
  07d, and 1 to 281 for 07c and 08a onwards. `design/freeze/` gives the hashes. They are taken with LF line ends,
  keeping the newline after the last line.
- The fitted weights are not included, only their SHA-256 values. Notebooks 08c and 09 need them, so 08a and 08b must
  be run first; refitted weights will not have the same hashes, and the hash checks must then be updated.
- `launch_08d.py` and the run commands in the notebooks call `scripts/colab-run.mjs`, a job runner that is not included.
  The notebooks can be opened in Colab directly instead.

`figures/fig123_v2_gen.py` reads icon files from Tabler Icons 3.50.0 (MIT licence) through a folder path set
near the top of that script and of `toni_draw.py`. Change both paths to your own copy of the icons.

## Which output gives which table or figure

| Item in the paper | Made by | Source |
|---|---|---|
| Table 1, earlier studies | written by hand (`drafts/tables/M0_studies.md`) | The cited papers |
| Table 2, cohort | `paper_tables.py` (`M1.md`) | `outputs/g0/` |
| Table 3, models and settings | `paper_tables.py` (`M2.md`) | `design/freeze/trial_rows.json`, `outputs/search/` |
| Tables 4 and 5, accuracy and age-group classification | `paper_tables.py` (`M3.md`, `M4.md`) | `outputs/final/score_T.json`, `common_metrics_T.json` |
| Table 6, area under the ROC curve | `paper_tables.py` (`M7.md`) | `outputs/final/extended_metrics_T.json` |
| Table 7, main comparisons | `paper_tables.py` (`M5.md`) | `outputs/final/score_T.json` |
| Figure 1, design | `figures/fig1_design_v4.py` | `outputs/g0/split.csv` |
| Figures 2 and 3, preprocessing, architectures | `figures/fig123_v2_gen.py` | Drawings, no results |
| Figures 4 to 11 | `paper_figs.py` (`figures/results/P1` to `P8`) | `outputs/final/`, `outputs/xai/` |
| Tables S1 and S2, deviations and TRIPOD+AI checklist | `build_supplement.py` | Text, from `analysis_plan.md` section 10 |
| Table S3, tuning of the foundation encoders | `build_supplement.py` | `outputs/search/` |
| Table S4, development error under both stopping rules | `build_supplement.py` | `outputs/crossfit/` |
| Table S5, fallback predictions | `build_supplement.py` | `outputs/final/pred_T_record.json`, `subject_qc_T.csv` |
| Table S6, projected and realised precision | `build_supplement.py` | `outputs/crossfit/selection.json`, `outputs/final/score_T.json` |
| Table S7, interval coverage | `build_supplement.py` | `outputs/final/score_T.json` |
| Table S9, model names and code labels | `build_supplement.py` | `notebooks/paper_names.py` |
| Table S8, secondary outcomes, long form | `build_supplement.py` | `outputs/final/score_T.json`, `outputs/g0/split.csv` |
| Table S10, metrics per age group | `build_supplement.py` | `outputs/final/extended_metrics_T.json` |

## Notes on the files

The plan, notebooks and scripts are released as they were used. Their comments contain internal working references,
such as decision and review numbers, names of roles in the workflow, and the AI tools used.
AI language models (Claude, GPT and Gemini) helped to write and review this code. "Taha" in file comments and status
names (for example `RETURN_TO_TAHA`) is the label of an AI assistant in that workflow, not the co-author Rukaiya Taha.

## Licence

Code: MIT (see `LICENSE`). The derived tables come from HK1K, which is CC BY 4.0: cite the dataset when you use them.
