"""Main tables of the paper from saved outputs. Returns header, rows and layout; also writes drafts/tables/M1-M5.md."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paper_names import GROUPS, NAMES

ROOT = Path(__file__).resolve().parents[1]
F, G = ROOT / "outputs/final", ROOT / "outputs/g0"
ORDER_FAMILY = ["A1-G", "A1", "A1-L", "A6r", "A4b", "A5", "A6", "A7-CBraMod-frozen", "A7-CBraMod-ft", "A7-LaBraM-frozen", "A7-LaBraM-ft",
                "A2", "A8", "A8-Seq", "A3-G", "A3-L", "A9", "S_EEG", "S_all", "A0"]


def num(x, d=2):
    s = f"{x:.{d}f}"
    return ("0." + "0" * d if float(s) == 0 else s).replace("-", "−")


def ci(v, b, d=2):
    return f"{num(v, d)} ({num(b[0], d)}–{num(b[1], d)})" if b[0] >= 0 else f"{num(v, d)} ({num(b[0], d)} to {num(b[1], d)})"


def cohort():
    s = pd.read_csv(G / "split.csv")
    q = pd.concat([pd.read_csv(G / "subject_qc_dev.csv"), pd.read_csv(F / "subject_qc_T.csv")])
    d = s.merge(q[["file", "duration_s", "n_epochs", "n_masked", "ecg_usable"]], on="file", validate="one_to_one"); assert len(d) == 1032
    d["ok"] = d["n_epochs"] - d["n_masked"]
    parts = [d[d["set"] == "Dev"], d[d["set"] == "T"], d]
    iqr = lambda x, k: f"{x.median():.{k}f} ({x.quantile(.25):.{k}f}–{x.quantile(.75):.{k}f})"
    share = lambda m: f"{int(m.sum())} ({100 * m.mean():.1f})"
    rows = [["Children, n"] + [str(len(p)) if len(p) < 1000 else f"{len(p):,}" for p in parts],
            ["Age, mean ± SD (years)"] + [f"{p.age.mean():.2f} ± {p.age.std():.2f}" for p in parts],
            ["Age, median (IQR) (years)"] + [iqr(p.age, 2) for p in parts],
            ["Age, range (years)"] + [f"{p.age.min():.2f}–{p.age.max():.2f}" for p in parts],
            ["Girls, n (%)"] + [share(p.sex == "Female") for p in parts], ["Boys, n (%)"] + [share(p.sex == "Male") for p in parts]]
    rows += [[f"Age group {k + 1}: {g} years, n (%)"] + [share(p.band == k) for p in parts] for k, g in enumerate(GROUPS)]
    rows += [["Recording length, median (IQR) (min)"] + [iqr(p.duration_s / 60, 1) for p in parts],
             ["Accepted 30-s epochs, median (IQR)"] + [iqr(p.ok, 0) for p in parts], ["Usable ECG, n (%)"] + [share(p.ecg_usable) for p in parts]]
    return ["Characteristic", "Development set", "Test set", "All children"], rows


def models():
    """Selected settings: outputs/search/selected_*.json joined to design/freeze/trial_rows.json."""
    r = [["EEG GPR", "432 spectral features", "GPR, ARD Matérn", "ν = 0.5; age in years"],
         ["Regional EEG GPR", "Spectral features, 5 regions", "GPR, isotropic Matérn", "ν = 2.5; fixed, not tuned"],
         ["EEG LightGBM", "432 spectral features", "Gradient-boosted trees", "500 trees, 31 leaves of ≥ 5, rate 0.03"],
         ["Riemannian ridge", "Band covariances", "Tangent-space ridge", "Penalty by inner folds"],
         ["EEG ResNet", "Bipolar EEG epochs", "Residual CNN, median", "Rate 0.0003, decay 0.01, augm., log age"],
         ["EEG ResNet-LSTM", "Sequence of EEG epochs", "Residual CNN + BiLSTM", "Rate 0.003, decay 0.05, log age"],
         ["EEG TCN", "Bipolar EEG epochs", "Temporal CNN, mean", "Rate 0.00047, 5 blocks, 53 filters of width 9, dropout 0.02; age in years"],
         ["CBraMod / LaBraM, frozen", "Referential EEG, 200 Hz", "Frozen encoder + ridge", "Penalty by inner folds"],
         ["CBraMod / LaBraM, fine-tuned", "Referential EEG, 200 Hz", "Encoder + linear layer", "Encoder rate 0.0001, linear layer 0.003, decay 0.05, 3 passes"],
         ["ECG GPR", "Heart rate, HRV, beat shape", "GPR, ARD Matérn", "ν = 1.5; log age"],
         ["ECG ResNet", "ECG epochs, 125 Hz", "Residual CNN, median", "Rate 0.003, decay 0.01, augm., log age"],
         ["RR-LSTM", "RR series, 4 Hz", "Residual CNN + BiLSTM", "Rate 0.0003, decay 0.01, augm., log age"],
         ["EEG+ECG GPR", "EEG and ECG features", "GPR, ARD Matérn", "ν = 0.5; log age"],
         ["EEG+ECG LightGBM", "EEG and ECG features", "Gradient-boosted trees", "300 trees, 7 leaves of ≥ 20, rate 0.1"],
         ["EEG+ECG ResNet", "EEG epochs + ECG channel", "Residual CNN, median", "Rate 0.001, decay 0.01, augm.; age in years"],
         ["EEG stack", "3 model predictions", "Non-negative ridge", "Penalty 1"], ["EEG+ECG stack", "5 model predictions", "Non-negative ridge", "Penalty 1"],
         ["Median baseline", "None", "Median training age", "None"]]
    return ["Model", "Input", "Learner", "Selected settings"], r


def _load():
    return json.loads((F / "score_T.json").read_text(encoding="utf-8")), json.loads((F / "common_metrics_T.json").read_text(encoding="utf-8"))["arms"]


def accuracy():
    s, x = _load(); per = s["secondary"]["per_arm"]; rows = []
    for a in sorted(x, key=lambda a: per[a]["MAE"]):
        p, e = per[a], x[a]
        rows.append([NAMES[a], ci(p["MAE"], p["intervals"]["MAE"]), ci(p["RMSE"], p["intervals"]["RMSE"]), num(p["R2"], 3),
                     "–" if a == "A0" else num(p["pearson_r"], 3), num(e["ccc"], 3), num(e["median_abs_error"]), num(e["mean_error"]), num(100 * e["within_1y"], 1)])
    return ["Model", "MAE (95% CI)", "RMSE (95% CI)", "R²", "r", "CCC", "MedAE", "Bias", "≤ 1 y (%)"], rows


def groups():
    s, x = _load(); per = s["secondary"]["per_arm"]; rows = []
    for a in sorted(x, key=lambda a: per[a]["MAE"]):
        e = x[a]
        rows.append([NAMES[a], ci(e["accuracy"], e["intervals"]["accuracy"]), num(e["sensitivity"]), num(e["specificity"]), num(e["precision"]),
                     ci(e["f1"], e["intervals"]["f1"]), num(e["weighted_kappa"])])
    return ["Model", "Accuracy (95% CI)", "Sensitivity", "Specificity", "Precision", "F1 score (95% CI)", "Weighted κ"], rows


def comparisons():
    s, _ = _load(); per = s["secondary"]["per_arm"]; rows = []
    for k in ("P1", "P2", "P3", "P4"):
        c = s["primary"][k]; d = c["decision"]
        say = [w for w, on in (("A more accurate", d["direction"] == "A lower MAE"), ("equivalent", d["equivalence"])) if on]
        iv = lambda b: f"{num(b[0])} to {num(b[1]) if abs(b[1]) >= .005 else num(b[1], 3)}"
        rows.append([k, NAMES[c["A"]], NAMES[c["B"]], num(per[c["A"]]["MAE"]), num(per[c["B"]]["MAE"]), num(c["estimate"]), iv(c["sim"]),
                     (" and ".join(say)[0].upper() + " and ".join(say)[1:])])
    return ["", "Model A", "Model B", "MAE A", "MAE B", "A − B", "Simultaneous 95% CI", "Conclusion"], rows


SIX = ["A7-LaBraM-ft", "A4b", "A9", "S_all", "A1-G", "A8-Seq"]


def _more():
    return json.loads((F / "extended_metrics_T.json").read_text(encoding="utf-8"))["arms"]


def by_group():
    """Precision, recall and F1 per age group for the six models shown in the figures."""
    x = _more(); rows = []
    for a in SIX:
        for label, k in (("Precision", "precision"), ("Recall", "recall"), ("F1 score", "f1")):
            rows.append([NAMES[a] if k == "precision" else "", label] + [num(v) for v in x[a]["per_group"][k]])
    return ["Model", "Measure"] + [f"{g} y" for g in GROUPS], rows


def auroc():
    """AUROC at each age cut point for all models."""
    s, _ = _load(); per = s["secondary"]["per_arm"]; x = _more(); rows = []
    for a in sorted(x, key=lambda a: per[a]["MAE"]):
        rows.append([NAMES[a]] + [num(r["auroc"], 3) for r in x[a]["roc"]] + [ci(x[a]["mean_auroc"], x[a]["mean_auroc_ci95"], 3)])
    return ["Model"] + [f"≥ {r['cut']:.2f} y" for r in x["A4b"]["roc"]] + ["Mean (95% CI)"], rows


TABLES = {1: cohort, 2: models, 3: accuracy, 4: groups, 5: comparisons, 6: by_group, 7: auroc}
if __name__ == "__main__":
    for n, f in TABLES.items():
        h, rows = f(); line = lambda r: "| " + " | ".join(r) + " |"
        (ROOT / f"drafts/tables/M{n}.md").write_text("\n".join([line(h), line(["---"] * len(h))] + [line(r) for r in rows]) + "\n", encoding="utf-8")
        print(n, len(rows))
