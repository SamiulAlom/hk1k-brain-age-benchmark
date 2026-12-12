"""Locked-test scoring for notebook 08d (analysis_plan.md 6.4, 6.6, D5.1). Pure numpy. Hashed into FREEZE_T by 08c before any
test signal is opened; 08d checks the hash before it joins test ages. Nothing here selects or changes a model."""
import math
import numpy as np

B_REPS = 10_000
SEED_BOOT = 20261202
MARGIN = 0.10
SUPP_MARGINS = (0.05, 0.15)
Z_LOA = 1.96

def strata_index(strata):
    """sorted unique strata and, for each, the positions of its members (children are pre-sorted by ID by the caller)."""
    keys = sorted(set(map(tuple, strata)))
    pos = {k: np.flatnonzero([tuple(s) == k for s in strata]) for k in keys}
    return keys, pos

def boot_index(strata, reps=B_REPS, seed=SEED_BOOT):
    """(reps, n) indices: in each replicate, n_h children drawn with replacement within each stratum (sorted strata, sorted IDs).
    One shared draw matrix carries each child's whole row of predictions through every contrast and statistic."""
    keys, pos = strata_index(strata); n = len(strata)
    rng = np.random.Generator(np.random.PCG64(seed)); out = np.empty((reps, n), int)
    for r in range(reps):
        j = 0
        for k in keys:
            p = pos[k]; out[r, j:j + len(p)] = p[rng.integers(0, len(p), len(p))]; j += len(p)
    return out

def _blocks(strata):
    """slices of the stratum blocks in boot_index layout (sorted strata; inside a block, children in ID order)."""
    keys, pos = strata_index(strata); out = []; j = 0
    for k in keys: out.append((k, pos[k], slice(j, j + len(pos[k])))); j += len(pos[k])
    return out

def _se_blocks(Db, blocks, n):
    """SE of every column of Db (rows in block layout) by the 6.4 formula; nan when a stratum has fewer than two children."""
    v = np.zeros(Db.shape[1])
    for _, _, sl in blocks:
        x = Db[sl]; nh = x.shape[0]
        if nh < 2: return np.full(Db.shape[1], np.nan)
        var = x.var(0, ddof=1); var[np.ptp(x, 0) == 0] = 0.0          # an exactly constant stratum has variance exactly 0 (no roundoff)
        v += (nh / n) ** 2 * var / nh
    return np.sqrt(v)

def strat_se(d, strata):
    """6.4: SE^2 = sum_h w_h^2 s_h^2 / n_h, w_h = n_h / n, s_h^2 the sample variance (ddof 1) of d in stratum h."""
    d = np.asarray(d, float).reshape(len(d), -1); bl = _blocks(strata)
    Db = np.concatenate([d[p] for _, p, _ in bl]); return float(_se_blocks(Db, bl, len(d))[0])

def tstar(num, se):
    """studentised replicate value; zero SE: 0 for a zero numerator, inf otherwise (6.4); every replicate is kept."""
    num = np.asarray(num, float); se = np.asarray(se, float); out = np.empty_like(num)
    z = ~(se > 0)
    out[~z] = num[~z] / se[~z]
    out[z] = np.where(num[z] == 0, 0.0, np.inf)
    return out

def ordered_9500(x):
    """the 9,500th ordered value of 10,000 replicate values (0.95 x reps-th, 1-based); inf values sort last."""
    x = np.sort(np.asarray(x, float)); k = int(round(0.95 * len(x)))
    return float(x[k - 1])

def family(D, strata, idx):
    """6.4 max-|t| family over the columns of D (n x K paired differences, rows in child-ID order); idx from boot_index.
    Returns per column: estimate, SE, simultaneous and pointwise intervals, and the multiplier c."""
    D = np.asarray(D, float); n, K = D.shape; bl = _blocks(strata)
    est = D.mean(0); se = _se_blocks(np.concatenate([D[p] for _, p, _ in bl]), bl, n)
    T = np.empty((idx.shape[0], K))
    for r in range(idx.shape[0]):
        Dr = D[idx[r]]; se_r = _se_blocks(Dr, bl, n); num = Dr.mean(0) - est
        for j in np.flatnonzero(~(se_r > 0)):                    # zero SE: the signed numerator in ONE exactly rounded sum
            num[j] = math.fsum(np.concatenate([Dr[:, j], -D[:, j]])) / n
        T[r] = tstar(num, se_r)
    A = np.abs(T); c = ordered_9500(A.max(1)); cj = np.array([ordered_9500(A[:, j]) for j in range(K)])
    res = []
    for j in range(K):
        ok = bool(np.isfinite(se[j]) and se[j] > 0)
        res.append({"estimate": float(est[j]), "se": float(se[j]),
                    "sim": [float(est[j] - c * se[j]), float(est[j] + c * se[j])] if ok else None,
                    "pointwise": [float(est[j] - cj[j] * se[j]), float(est[j] + cj[j] * se[j])] if ok else None,
                    "c_pointwise": float(cj[j])})
    return {"c": c, "rows": res}

def decide(iv, margin=MARGIN):
    """6.4 decisions on the unrounded simultaneous endpoints [L, U] of A - B (each criterion on its own).
    None (zero or undefined SE): uninformative, no direction or equivalence finding."""
    if iv is None: return {"direction": None, "equivalence": None, "unresolved": True, "uninformative": True}
    L, U = iv
    direction = "A lower MAE" if U < 0 else "B lower MAE" if L > 0 else None
    equiv = bool(L > -margin and U < margin)
    return {"direction": direction, "equivalence": equiv, "unresolved": direction is None and not equiv, "uninformative": False}

def flip(iv):
    """an advantage of B over A shown as a positive number: [L, U] -> [-U, -L]."""
    return None if iv is None else [-iv[1], -iv[0]]

def abs_err(p, y): return np.abs(np.asarray(p, float) - np.asarray(y, float))

def metrics(p, y, band):
    """6.6 per-arm metrics (D5.1 order: MAE, RMSE, R2, Pearson r first)."""
    p = np.asarray(p, float); y = np.asarray(y, float); e = p - y
    r = float(np.corrcoef(p, y)[0, 1]) if np.ptp(p) > 0 and np.ptp(y) > 0 else float("nan")     # undefined for a constant vector
    bands = sorted(set(band)); bm = [float(np.mean(np.abs(e[np.asarray(band) == b]))) for b in bands]
    X = np.column_stack([np.ones_like(y), y]); slope = float(np.linalg.lstsq(X, e, rcond=None)[0][1])
    return {"MAE": float(np.mean(np.abs(e))), "RMSE": float(np.sqrt(np.mean(e ** 2))), "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
            "pearson_r": r, "band_weighted_MAE": float(np.mean(bm)), "age_bias_slope": slope}

def pct_interval(stat_reps):
    """pointwise percentile interval (2.5th, 97.5th, linear interpolation) from the shared stratified child draws."""
    x = np.asarray(stat_reps, float); x = x[np.isfinite(x)]
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))] if len(x) else None

def rank_sets(P, y, strata, idx, arms):
    """6.6 rank sets: a separate max-|t| family over all K(K-1)/2 MAE differences; rank set of arm a =
    [1 + #arms demonstrably better, K - #arms demonstrably worse] (strictly signed simultaneous intervals)."""
    K = len(arms); E = {a: abs_err(P[a], y) for a in arms}
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    D = np.column_stack([E[arms[i]] - E[arms[j]] for i, j in pairs])
    fam = family(D, strata, idx); better = {a: 0 for a in arms}; worse = {a: 0 for a in arms}
    for (i, j), row in zip(pairs, fam["rows"]):
        iv = row["sim"]                                          # d = |e_i| - |e_j|
        if iv is None: continue
        if iv[1] < 0: better[arms[j]] += 1; worse[arms[i]] += 1  # i has the lower MAE
        if iv[0] > 0: better[arms[i]] += 1; worse[arms[j]] += 1  # j has the lower MAE
    rs = {a: [1 + better[a], K - worse[a]] for a in arms}
    M = np.column_stack([E[a] for a in arms]); freq = np.zeros(K)
    for r in range(idx.shape[0]):
        m = M[idx[r]].mean(0); best = np.flatnonzero(m == m.min()); freq[best] += 1.0 / len(best)
    return {"K": K, "pairs": len(pairs), "c": fam["c"], "rank_set": rs, "unique_best": [a for a in arms if rs[a] == [1, 1]],
            "rank1_frequency": {a: float(f / idx.shape[0]) for a, f in zip(arms, freq)}}

def wilson(k, n, z=1.6448536269514722):
    """Wilson interval (90% by default) for k successes in n."""
    if n == 0: return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]

def coverage(p, y, q10, q90, band):
    """6.6 residual intervals: [p + q10, p + q90] with q from signed folds 1-4 residuals y - yhat; coverage overall and by band."""
    p = np.asarray(p, float); y = np.asarray(y, float); cov = (y >= p + q10) & (y <= p + q90); band = np.asarray(band)
    out = {"overall": {"covered": int(cov.sum()), "assessed": int(len(cov)), "wilson90": wilson(int(cov.sum()), len(cov))}}
    for b in sorted(set(band.tolist())):
        m = band == b; out[f"band_{b}"] = {"covered": int(cov[m].sum()), "assessed": int(m.sum()), "wilson90": wilson(int(cov[m].sum()), int(m.sum()))}
    return out

def bland_altman(p, y):
    """D5.1: prediction - age against the mean of the two; mean bias and 95% limits of agreement."""
    p = np.asarray(p, float); y = np.asarray(y, float); d = p - y; m = d.mean(); s = d.std(ddof=1)
    return {"mean_bias": float(m), "sd": float(s), "loa": [float(m - Z_LOA * s), float(m + Z_LOA * s)]}
