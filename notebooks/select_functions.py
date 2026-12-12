"""Pure functions for notebook 07c (analysis_plan.md 6.3-6.5): selection, stacks, precision table. Development data only."""
import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm

TIE_Y = 0.005

def pick(mae, cands, preferred):
    """6.3: the preferred candidate if its unrounded MAE minus the minimum is strictly below 0.005 y, else the minimum (exact ties by list order)."""
    if preferred not in cands: raise ValueError(f"{preferred} not in {cands}")
    v = {c: float(mae[c]) for c in cands}
    if not all(np.isfinite(x) for x in v.values()): raise ValueError(f"non-finite MAE among {cands}")
    m = min(v.values())
    return preferred if v[preferred] - m < TIE_Y else min(cands, key=lambda c: (v[c], cands.index(c)))

def nn_ridge(X, y, lam=1.0):
    """non-negative slopes, unpenalised intercept, unscaled columns: minimise the sum of squared errors + lam * sum(w^2)."""
    X = np.asarray(X, float); y = np.asarray(y, float); mx, my = X.mean(0), y.mean()
    A = np.vstack([X - mx, np.sqrt(lam) * np.eye(X.shape[1])]); b = np.concatenate([y - my, np.zeros(X.shape[1])])
    w = nnls(A, b)[0]
    return w, float(my - mx @ w)

def stacks(P, y, fold, usable, eeg_ok, folds=(1, 2, 3, 4)):
    """held-out S_EEG and S_all predictions per fold, plus the deployment coefficients.
    P: dict arm -> vector. Unusable ECG -> S_all returns S_EEG; no clean EEG -> mean age of the other folds' children (6.7)."""
    ce, ca = ["A5", "A1-L", "A6r"], ["A5", "A1-L", "A6r", "A8-Seq", "A2"]
    XE, XA = np.column_stack([P[c] for c in ce]), np.column_stack([P[c] for c in ca])
    se, sa = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for k in folds:
        te, tr = fold == k, fold != k
        w, b = nn_ridge(XE[tr & eeg_ok], y[tr & eeg_ok]); se[te] = XE[te] @ w + b; se[te & ~eeg_ok] = y[tr].mean()
        w, b = nn_ridge(XA[tr & eeg_ok & usable], y[tr & eeg_ok & usable]); sa[te] = XA[te] @ w + b
        m = te & (~usable | ~eeg_ok); sa[m] = se[m]
    we, be = nn_ridge(XE[eeg_ok], y[eeg_ok]); u = eeg_ok & usable; wa, ba = nn_ridge(XA[u], y[u])
    return se, sa, {"S_EEG": {"columns": ce, "weights": we.tolist(), "intercept": be, "n": int(eeg_ok.sum())},
                    "S_all": {"columns": ca, "weights": wa.tolist(), "intercept": ba, "n": int(u.sum())}}

def precision(D, strata, t_counts, names, n_draws=100_000, seed=20261203, margin=0.10):
    """6.5: projected precision on T from Dev paired differences D (n x contrasts), with the planned T stratum counts."""
    D = np.asarray(D, float); n_t = sum(t_counts.values()); V = np.zeros((D.shape[1],) * 2); bad = []
    for h, nh in sorted(t_counts.items()):
        rows = D[[s == h for s in strata]]
        if len(rows) < 2: bad.append(h); continue
        V += (nh / n_t) ** 2 * np.cov(rows, rowvar=False) / nh
    if bad: return {"status": "NOT ESTIMABLE", "strata_with_fewer_than_2_dev_children": [list(b) for b in bad]}
    s = np.sqrt(np.diag(V))
    good = np.isfinite(s) & (s > 0)
    if not good.any(): return {"status": "NOT ESTIMABLE", "se": s.tolist()}
    flagged = [nm for nm, g in zip(names, good) if not g]; names = [nm for nm, g in zip(names, good) if g]; V = V[np.ix_(good, good)]; s = s[good]
    Z = np.random.Generator(np.random.PCG64(seed)).multivariate_normal(np.zeros(len(s)), V / np.outer(s, s), size=n_draws)
    c = float(np.quantile(np.abs(Z).max(1), 0.95))
    return {"status": "OK" if not flagged else "PARTIAL", "not_estimable": flagged, "multiplier_over": names, "multiplier": c, "n_dev": int(len(D)), "n_T": int(n_t), "contrasts": {nm: {
        "se": float(sj), "half_width": float(c * sj), "difference_80pct_direction": float((c + norm.ppf(0.80)) * sj),
        "p_equivalence_at_zero": float(max(0.0, 2 * norm.cdf(margin / sj - c) - 1))} for nm, sj in zip(names, s)},
        "note": "Dev-based normal approximation conditional on the selected arms; the P3 row is optimistic (base predictions not nested)"}
