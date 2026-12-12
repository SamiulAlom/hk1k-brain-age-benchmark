"""ROC curves and per-group metrics on the frozen test predictions (deviation D9, part A). Descriptive; nothing is fitted or selected."""
import json

import numpy as np

from common_metrics import K, OUT, confusion, load
from score_functions import boot_index


def auroc_counts(score, positive, weights):
    """AUROC (ties count one half) for every row of `weights` (replicates x children)."""
    values, group = np.unique(score, return_inverse=True)
    pos = np.zeros((len(weights), len(values))); neg = np.zeros_like(pos)
    for g in range(len(values)):
        members = group == g
        pos[:, g] = weights[:, members & positive].sum(1)
        neg[:, g] = weights[:, members & ~positive].sum(1)
    below = np.cumsum(neg, 1) - neg
    return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def roc_points(score, positive):
    """False- and true-positive rates of the rule score >= t, from the strictest threshold to the loosest."""
    t = np.unique(score)[::-1]
    tpr = [(score[positive] >= v).mean() for v in t]; fpr = [(score[~positive] >= v).mean() for v in t]
    return [0.0, *map(float, fpr)], [0.0, *map(float, tpr)]


def per_group(cm):
    n = cm.sum(); tp = np.diag(cm); support = cm.sum(1); predicted = cm.sum(0)
    return {"recall": (tp / support).tolist(), "specificity": ((n - support - predicted + tp) / (n - support)).tolist(),
            "precision": np.divide(tp, predicted, out=np.zeros(K), where=predicted > 0).tolist(),
            "f1": (2 * tp / (support + predicted)).tolist(), "support": support.tolist()}


def main():
    data, edges = load()
    score = json.loads((OUT / "score_T.json").read_text(encoding="utf-8"))
    arms = list(score["secondary"]["rank_sets"]["rank_set"]); assert len(arms) == 20
    y = data["age"].to_numpy(float); band = data["band"].to_numpy(int); n = len(y)
    idx = boot_index(list(zip(data["band"], data["sex"])))
    weights = np.vstack([np.ones(n), np.array([np.bincount(row, minlength=n) for row in idx])])
    interval = lambda x: [float(v) for v in np.quantile(x, [0.025, 0.975])]
    saved = json.loads((OUT / "common_metrics_T.json").read_text(encoding="utf-8"))
    out = {"note": "post hoc, descriptive (D9 part A)", "n": n, "cut_points": edges.tolist(), "arms": {}}
    for arm in arms:
        p = data[arm].to_numpy(float); cm = confusion(band, np.searchsorted(edges, p, side="right")); res = per_group(cm)
        assert abs(np.mean(res["f1"]) - saved["arms"][arm]["f1"]) < 1e-9 and abs(np.mean(res["recall"]) - saved["arms"][arm]["sensitivity"]) < 1e-9
        boots, rocs = [], []
        for c in edges:
            positive = y >= c; a = auroc_counts(p, positive, weights); boots.append(a)
            fpr, tpr = roc_points(p, positive); assert abs(np.trapezoid(tpr, fpr) - a[0]) < 1e-9
            rocs.append({"cut": float(c), "positives": int(positive.sum()), "auroc": float(a[0]), "ci95": interval(a[1:]), "fpr": fpr, "tpr": tpr})
        mean = np.mean(boots, 0)
        out["arms"][arm] = {"per_group": res, "confusion": cm.tolist(), "roc": rocs, "mean_auroc": float(mean[0]), "mean_auroc_ci95": interval(mean[1:])}
    (OUT / "extended_metrics_T.json").write_text(json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
