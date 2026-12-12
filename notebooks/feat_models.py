"""Final feature models for notebooks 08b (fit on all Dev) and 08c (predict T). The 06/07 recipes, split into fit and predict so every
fitted object (preprocessing included) can be pickled and hashed before any T signal is read. Pure numpy / scikit-learn / LightGBM."""
import numpy as np

def fwd_t(y, target): return np.log1p(y) if target == "log1p_years" else y
def inv_t(z, target): return np.expm1(z) if target == "log1p_years" else z

HRV_DIFF = ["meanrr", "hr", "sdnn", "rmssd", "pnn50", "loglf", "loghf", "loghfw", "lfhf"]
def g0_diffs(F, REGIONS, FEATS):
    """the post - pre columns notebook 03 (cell 7) adds after extract_from_arrays: regional qEEG and HRV."""
    F = F.copy()
    for r in list(REGIONS) + ["G"]:
        for k in list(FEATS) + ["sef95", "amp5"]:
            a, b = f"q_pre_{r}_{k}", f"q_post_{r}_{k}"
            if a in F and b in F: F[f"q_diff_{r}_{k}"] = F[b] - F[a]
    for k in HRV_DIFF: F[f"h_diff_{k}"] = F[f"h_post_{k}"] - F[f"h_pre_{k}"]
    return F

def feature_table(F, IQR, FEATS, BIP_NAMES):
    """the 06/07 feature table: G0 columns + per-derivation epoch IQR + qc post - pre (copy of notebook 06 cell 8)."""
    D = F.copy()
    IQ = np.vstack([IQR[f].ravel() for f in D.index])
    for j, (k, nm) in enumerate([(k, nm) for k in FEATS for nm in BIP_NAMES]): D[f"qc_iqr_{nm}_{k}"] = IQ[:, j]
    for c in [c for c in D.columns if c.startswith("qc_post_")]: D["qc_diff_" + c[8:]] = D[c] - D["qc_pre_" + c[8:]]
    cols = lambda pre: [c for c in D.columns if any(c.startswith(p) for p in pre)]
    return D, {"QC": cols(["qc_pre_", "qc_post_", "qc_diff_", "qc_iqr_"]), "H": cols(["h_pre_", "h_post_", "h_diff_"]), "M": cols(["m_"]),
               "QR": [c for c in D.columns if c.startswith(("q_pre_", "q_post_", "q_diff_"))]}

def window_table(W, ids, FEATS, BIP_NAMES):
    """A1-L window features: W[f] is (3, len(FEATS), 18) = pre mean, post mean, epoch IQR over the window's clean epochs; same names as QC."""
    rows = []
    for f in ids:
        a = W[f]; r = {}
        for p, part in enumerate(("pre", "post")):
            for ki, k in enumerate(FEATS):
                for j, nm in enumerate(BIP_NAMES): r[f"qc_{part}_{nm}_{k}"] = float(a[p, ki, j])
        for ki, k in enumerate(FEATS):
            for j, nm in enumerate(BIP_NAMES): r[f"qc_iqr_{nm}_{k}"] = float(a[2, ki, j])
        for c in [c for c in r if c.startswith("qc_post_")]: r["qc_diff_" + c[8:]] = r[c] - r["qc_pre_" + c[8:]]
        rows.append(r)
    import pandas as pd
    D = pd.DataFrame(rows, index=list(ids))
    return D, [c for c in D.columns if c.startswith(("qc_pre_", "qc_post_", "qc_diff_", "qc_iqr_"))]

def prep_fit(Xtr, scale):
    """training-only column decision and median fill (6.7); z-scoring with training moments when `scale`."""
    keep = np.isfinite(Xtr).any(0); X = Xtr[:, keep]
    med = np.nanmedian(X, 0); X = np.where(np.isfinite(X), X, med)
    st = {"keep": keep, "med": med, "mu": None, "sd": None}
    if scale:
        mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1; st["mu"], st["sd"] = mu, sd; X = (X - mu) / sd
    return st, X

def prep_apply(st, X):
    X = X[:, st["keep"]]; X = np.where(np.isfinite(X), X, st["med"])
    return X if st["mu"] is None else (X - st["mu"]) / st["sd"]

def fit_gpr(row, Xtr, ytr, cols=None):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    st, Z = prep_fit(Xtr, True); d = Z.shape[1]
    ls = np.full(d, np.sqrt(d)) if row.get("ard") else np.sqrt(d)
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=ls, length_scale_bounds=(1e-1, 1e4), nu=row["matern_nu"]) + WhiteKernel(0.1, (1e-5, 10))
    m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(Z, fwd_t(ytr, row["target"]))
    return {"kind": "gpr", "prep": st, "model": m, "target": row["target"], "cols": None if cols is None else list(cols)}

def fit_lgbm(row, Xtr, ytr, seed, n_jobs, cols=None):
    import lightgbm as lgb
    st, Z = prep_fit(Xtr, False)
    m = lgb.LGBMRegressor(n_estimators=row["n_estimators"], learning_rate=row["learning_rate"], num_leaves=row["num_leaves"],
                          min_child_samples=row["min_child_samples"], subsample=0.8, subsample_freq=1, colsample_bytree=row["colsample_bytree"],
                          reg_lambda=1.0, random_state=seed, n_jobs=n_jobs, verbose=-1).fit(Z, ytr)
    return {"kind": "lgbm", "prep": st, "model": m, "target": "years", "cols": None if cols is None else list(cols)}

def predict(obj, X):
    """predictions in years; refuses a wrong shape or a non-finite value."""
    if obj["kind"] == "const": return np.full(len(X), float(obj["value"]))
    if len(X) == 0: return np.zeros(0)
    raw = np.asarray(obj["model"].predict(prep_apply(obj["prep"], X)))
    if raw.dtype.kind != "f" or raw.shape != (len(X),) or not np.isfinite(raw).all(): raise ValueError(f"{obj['kind']} output not finite ({len(X)},)")
    p = inv_t(raw.astype(float), obj["target"])
    if not np.isfinite(p).all(): raise ValueError(f"{obj['kind']} prediction not finite after the inverse transform")
    return p

def predict_df(obj, D):
    """predict from a feature frame by the column names saved at fit time (order-safe)."""
    if obj["kind"] == "const": return np.full(len(D), float(obj["value"]))
    missing = [c for c in obj["cols"] if c not in D.columns]
    if missing: raise ValueError(f"feature columns missing: {missing[:5]}")
    return predict(obj, D[obj["cols"]].to_numpy(float))

# A6r: filterbank tangent-space ridge (notebook 07 _extra_feat), fit and predict separated
def _spd(C, fn):
    from scipy.linalg import eigh
    w, V = eigh(C); return (V * fn(w)) @ V.T
IU = np.triu_indices(18); WTS = np.where(IU[0] == IU[1], 1.0, np.sqrt(2))
def _regcov(C): return C + 1e-3 * np.trace(C) / 18 * np.eye(18)
def _ref(CB_logs, sel):
    return [_spd(_spd(np.mean([L for L, q in zip(Ls, sel) if q], 0), np.exp), lambda w: w ** -0.5) for Ls in CB_logs]
def _tangent(Ris, covs_by_band):
    return np.hstack([np.array([_spd(Ri @ C @ Ri, np.log)[IU] * WTS for C in Cs]) for Ri, Cs in zip(Ris, covs_by_band)])
def _pipe(alpha):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
def fit_a6r(COV, ec, y, fold, inner_folds=(1, 2, 3, 4)):
    """COV: list per child of (n_bands, 18, 18); ec: clean-EEG mask; alpha by inner folds (fold 0 always trains, never validates)."""
    nb = len(COV[0]); alphas = np.logspace(-2, 5, 15)
    CB = [[_regcov(C[b]) if e else np.eye(18) for C, e in zip(COV, ec)] for b in range(nb)]
    LB = [[_spd(C, np.log) for C in Cs] for Cs in CB]
    mse = np.zeros(len(alphas))
    for v in inner_folds:
        a_tr, a_va = ec & (fold != v), ec & (fold == v); X = _tangent(_ref(LB, a_tr), CB)
        mse += [np.mean((_pipe(a).fit(X[a_tr], y[a_tr]).predict(X[a_va]) - y[a_va]) ** 2) for a in alphas]
    Ris = _ref(LB, ec); X = _tangent(Ris, CB); alpha = float(alphas[int(np.argmin(mse))])
    return {"kind": "a6r", "ref": Ris, "model": _pipe(alpha).fit(X[ec], y[ec]), "alpha": alpha}
def predict_a6r(obj, COV):
    if len(COV) == 0: return np.zeros(0)
    CB = [[_regcov(C[b]) for C in COV] for b in range(len(obj["ref"]))]
    p = np.asarray(obj["model"].predict(_tangent(obj["ref"], CB)), float)
    if not np.isfinite(p).all(): raise ValueError("A6r output not finite")
    return p
