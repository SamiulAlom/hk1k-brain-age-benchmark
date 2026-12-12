"""Additional common metrics on the frozen test predictions (deviation D8). Descriptive; no model is fitted or selected."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_functions import boot_index, metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/final"
PRIMARY = ["A7-LaBraM-ft", "A4b", "A1-G", "A3-G", "S_EEG", "S_all"]
K = 6


def load():
    """Test predictions joined to released age, sex and band, in child-ID order."""
    split = pd.read_csv(ROOT / "outputs/g0/split.csv")
    edges = np.quantile(split["age"].to_numpy(float), [k / K for k in range(1, K)])
    assert (np.searchsorted(edges, split["age"], side="right") == split["band"]).all(), "band edges do not match the split"
    pred = pd.read_csv(OUT / "pred_T.csv", float_precision="round_trip")
    assert set(pred["file"]) == set(split.loc[split["set"] == "T", "file"]), "prediction IDs differ from the test split"
    data = pred.merge(split, on="file", validate="one_to_one").sort_values("file").reset_index(drop=True)
    assert len(data) == 413 and (data["set"] == "T").all()
    assert data["band"].nunique() == K and data["sex"].notna().all()
    return data, edges


def concordance(p, y):
    """Lin's concordance correlation with population (n) moments; the last axis runs over children."""
    mp, my = p.mean(-1), y.mean(-1)
    cov = (p * y).mean(-1) - mp * my
    return 2 * cov / (p.var(-1) + y.var(-1) + (mp - my) ** 2)


def confusion(true, pred):
    """6 x 6 counts, rows = released band, columns = predicted band."""
    return np.bincount(K * true + pred, minlength=K * K).reshape(K, K)


def group_metrics(cm):
    """Age-group metrics from one confusion matrix (macro = unweighted mean over the six bands)."""
    n = cm.sum(); tp = np.diag(cm); support = cm.sum(1); predicted = cm.sum(0)
    sens = tp / support
    spec = (n - support - predicted + tp) / (n - support)
    prec = np.divide(tp, predicted, out=np.zeros(K), where=predicted > 0)
    f1 = 2 * tp / (support + predicted)
    i, j = np.indices((K, K)); w = (i - j) ** 2 / (K - 1) ** 2
    kappa = 1 - (w * cm).sum() / (w * np.outer(support, predicted) / n).sum()
    return {"accuracy": tp.sum() / n, "accuracy_within_one_band": cm[np.abs(i - j) <= 1].sum() / n, "sensitivity": sens.mean(),
            "specificity": spec.mean(), "precision": prec.mean(), "f1": f1.mean(), "weighted_kappa": kappa}


def main():
    data, edges = load()
    score = json.loads((OUT / "score_T.json").read_text(encoding="utf-8"))
    arms = list(score["secondary"]["rank_sets"]["rank_set"])
    assert len(arms) == 20
    y = data["age"].to_numpy(float); band = data["band"].to_numpy(int)
    strata = list(zip(data["band"], data["sex"]))
    idx = boot_index(strata)
    out = {"note": "post hoc, descriptive (D8)", "n": len(y), "band_edges": edges.tolist(), "arms": {}, "confusion": {}}
    interval = lambda x: [float(v) for v in np.quantile(x, [0.025, 0.975])]
    for arm in arms:
        p = data[arm].to_numpy(float); assert np.isfinite(p).all()
        saved = score["secondary"]["per_arm"][arm]["MAE"]
        assert abs(metrics(p, y, band)["MAE"] - saved) < 1e-9, arm
        err = p - y; ae = np.abs(err); pb = np.searchsorted(edges, p, side="right"); cm = confusion(band, pb)
        res = {"median_abs_error": np.median(ae), "mean_error": err.mean(), "sd_error": err.std(ddof=1), "ccc": concordance(p, y),
               "within_0.5y": (ae <= 0.5).mean(), "within_1y": (ae <= 1.0).mean(), **group_metrics(cm)}
        ab = ae[idx]
        boots = [group_metrics(confusion(band[r], pb[r])) for r in idx]
        res = {k: float(v) for k, v in res.items()}
        res["intervals"] = {"median_abs_error": interval(np.median(ab, 1)), "within_1y": interval((ab <= 1.0).mean(1)),
                            "ccc": interval(concordance(p[idx], y[idx])), "accuracy": interval([b["accuracy"] for b in boots]),
                            "f1": interval([b["f1"] for b in boots])}
        out["arms"][arm] = res
        if arm in PRIMARY:
            out["confusion"][arm] = cm.tolist()
    (OUT / "common_metrics_T.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(pd.DataFrame(out["arms"]).T.drop(columns="intervals").astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
