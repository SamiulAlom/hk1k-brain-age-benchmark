"""Builds notebooks 07a-07c: Dev cross-fit with the selected recipes (analysis_plan.md 6.3) and the pre-T selections.
07a neural (T4), 07b features (CPU), 07c selection, stacks and precision table (CPU, no signals).
The signal code, cache, feature arms and trainers are notebook 06's reviewed cells, changed only where rep() says so:
settings and pass count are fixed, nothing is scored until the selected pass, and run_arm stores one held-out prediction per child.
Folds 1-4 are held out in turn; fold 0 only ever supplies training children. T signals are never read.
Run:  python notebooks/build_07.py   (from the project folder)"""
import json, ast, copy, hashlib

nb6 = json.load(open("notebooks/06b_hk1k_search_eeg_T4.ipynb", encoding="utf-8"))
C6 = ["".join(c["source"]) for c in nb6["cells"] if c["cell_type"] == "code"]
def inner(i): return ast.literal_eval(C6[i].split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0])
def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:80], s.count(a)); return s.replace(a, b)
def lf_sha(p): return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
def drop_run(s):
    """definitions only: removes the cell's own final run_cell(...) line."""
    L = s.rstrip().split("\n"); assert L[-1].startswith("run_cell("), L[-1]; return "\n".join(L[:-1]) + "\n"

PLAN = json.load(open("design/freeze/PLAN_AFTER_D5.json"))
assert lf_sha("analysis_plan.md") == json.load(open("design/freeze/PLAN_AFTER_D6.json"))["plan_with_d6_sha256_lf"]   # D6 appended after 07a/07b/07d; 07a/07b still pin the plan with D5
SEARCH = {s: lf_sha(f"outputs/search/search_{s}.json") for s in ("feat", "eeg", "ecg", "tcn", "cbramod", "labram")}
OLD_PLAN = PLAN["frozen_plan_sha256_lf"]

setup = C6[0]
a = setup.index('SHARD = "'); b = setup.index("IMPL = ")
setup = setup[:a] + 'SHARD = "__SHARD__"; ARMS = []; NEEDS_GPU = __GPU__\n' + setup[b:]
i = setup.index("IMPL = "); j = setup.index("NOTEBOOK = ")
setup = setup[:i] + 'IMPL = "nb07-v3"; SCHED = "cross-fit"\n' + setup[j:]
i = setup.index("NOTEBOOK = "); j = setup.index("def manifest(")
setup = setup[:i] + 'NOTEBOOK = "__NBNAME__"; MANIFEST = f"{OUT}/MANIFEST.md"; VERDICT_FILE = f"crossfit/crossfit_{SHARD}.json"\n' + setup[j:]
setup = rep(setup, 'B = f"{OUT}/" + ("search_smoke" if SMOKE_TEST else "search"); TRIALS = f"{CK}/" + ("trials_smoke" if SMOKE_TEST else "trials")',
            'B = f"{OUT}/crossfit"; TRIALS = f"{CK}/crossfit"')
setup = rep(setup, "BUDGET_S = 3.6 * 3600", "BUDGET_S = 11.4 * 3600")
setup = rep(setup, f'PLAN_SHA256 = "{OLD_PLAN}"', f'PLAN_SHA256 = "{PLAN["plan_with_d5_sha256_lf"]}"; FROZEN_PLAN_SHA256 = "{OLD_PLAN}"')
setup = rep(setup, 'f"recipe search, shard {SHARD}: per-arm trial MAEs on fold 0, pass curves, selected row and pass"', 'f"Dev cross-fit, shard {SHARD}: status, recipes, timings, fallback counts"')
setup = rep(setup, 'search_verdict_latest', 'crossfit_verdict_latest')

frozen = rep(inner(4), 'man.get("analysis_plan_sha256_lf") != PLAN_SHA256', 'man.get("analysis_plan_sha256_lf") != FROZEN_PLAN_SHA256')
cache = inner(6)
cache = rep(cache, 'NEED_E64 = SHARD in ("eeg", "ecg", "tcn"); NEED_ECG = SHARD == "ecg"; NEED_E200 = SHARD in ("cbramod", "labram"); NEED_IQR = SHARD == "feat"',
            'NEED_E64 = NEED_ECG = NEED_E200 = NEEDS_GPU; NEED_IQR = not NEEDS_GPU\nSOS_FB = {b: sps.butter(4, [lo, hi], btype="band", fs=FS_EEG, output="sos") for b, (lo, hi) in BANDS.items()}')
cache = rep(cache, '        else: out["iqr"] = np.full((len(FEATS), 18), np.nan)\n', '''        else: out["iqr"] = np.full((len(FEATS), 18), np.nan)
        covs = []                                                # A6r: filterbank covariances over clean epochs (notebook 05)
        for b_, sos in SOS_FB.items():
            ef = sps.sosfiltfilt(sos, bip, axis=1)
            eb = np.stack([ef[:, int(s * FS_EEG): int(s * FS_EEG) + 1920] for s, _, _ in w])[clean]
            covs.append(np.mean([e @ e.T / e.shape[1] for e in eb], 0) if len(eb) else np.full((18, 18), np.nan))
        out["cov"] = np.stack(covs)
''')
cache = rep(cache, "disk_check(6e9 if NEED_E200 else 3e9", "disk_check(14e9 if NEED_E200 else 3e9")
cache = rep(cache, '    if NEED_IQR: S["IQR"] = {}\n', '    if NEED_IQR: S["IQR"] = {}; S["COV"] = {}\n    S["period"] = {}\n')
cache = rep(cache, '            if NEED_IQR: S["IQR"][f] = z["iqr"]\n', '            if NEED_IQR: S["IQR"][f] = z["iqr"]; S["COV"][f] = z["cov"]\n            S["period"][f] = z["period"][c]\n')

runner = inner(8)
runner = runner[:runner.index("class CheckpointRefused")]          # mae, assemble, validate_result (unused), _ident, _paths
runner += r'''
class CheckpointRefused(RuntimeError): pass
class RowFailure(Exception): pass
def good_t(x): return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
def set_fold(k):
    """hold out Dev fold k: the trainers' S["fold0"]/S["yte"] now mean the held-out children, S["train"] the other four folds."""
    sp = S["split"].set_index("file"); order = list(S["F"].index); fk = {f: int(sp.loc[f, "fold"]) for f in order}
    S["k"] = k; S["fold0"] = [f for f in order if fk[f] == k]; S["train"] = [f for f in order if fk[f] != k]
    S["ytr"] = np.array([S["age"][f] for f in S["train"]], float); S["yte"] = np.array([S["age"][f] for f in S["fold0"]], float)
    S["mean_tr"] = float(S["ytr"].mean()); S["sel_pred"] = {}
PARENT = {"A3-G": "A1-G", "A3-L": "A1-L", "A9": "A5"}
def digest(v): return hashlib.sha256(np.ascontiguousarray(np.asarray(v, dtype="<f8")).tobytes()).hexdigest()
def _id7(arm, k):
    par = PARENT.get(arm)
    return {"parent": None if par is None else [par, digest(S["sel_pred"][par])], "impl": IMPL, "plan": PLAN_SHA256, "split": SPLIT_SHA, "inputs": S["inputs_digest"], "arm": arm, "fold": k, "recipe": SEL[arm]}
def check_fallbacks(arm, vec):
    """6.7: in a fused arm, no clean EEG -> training mean, else unusable ECG -> the same-fold parent's prediction, exactly."""
    if arm not in PARENT: return
    par = S["sel_pred"][PARENT[arm]]
    for i, f in enumerate(S["fold0"]):
        want = S["mean_tr"] if f in S["noclean"] else (None if S["usable"][f] else par[i])
        if want is not None and float(vec[i]) != float(want): raise CheckpointRefused(f"{arm} fold {S['k']}: fallback prediction for {f} differs from the registered rule")
def run_arm(arm, fit_row, neural, ctx=None):
    """one cross-fit of `arm` on the current fold with its selected recipe. Valid saved fits reload; a refused one stops the notebook."""
    k = S["k"]; p = f"{TRIALS}/{arm}__f{k}.json"; ids = S["fold0"]
    if os.path.exists(p):
        rec = json.load(open(p, encoding="utf-8")); pr = rec.get("pred")
        if rec.get("id") != json.loads(json.dumps(_id7(arm, k))) or rec.get("files") != ids or len(pr) != len(ids) or not np.isfinite(np.array(pr, float)).all():
            raise CheckpointRefused(f"{p} refused: delete checkpoints/crossfit and rerun")
        check_fallbacks(arm, pr); S["sel_pred"][arm] = np.array(pr, float); VERDICT["fits"][f"{arm}__f{k}"] = round(rec["seconds"], 1); return
    if time.time() - T0 + 1.3 * SEL[arm]["est_s"] > BUDGET_S:
        VERDICT["pending"].append(f"{arm}__f{k}"); return
    row = dict(SEL[arm]["row"])
    if neural: row["_stop"] = SEL[arm]["pass"]
    t = time.monotonic(); out = fit_row(row); sec = time.monotonic() - t
    if set(out["pred_by_id"]) != set(ids): raise ValueError(f"{arm} fold {k}: prediction IDs differ from the held-out fold")
    vec = np.array([out["pred_by_id"][f] for f in ids], float)
    if vec.shape != (len(ids),) or not np.isfinite(vec).all(): raise RowFailure(f"{arm} fold {k}: non-finite predictions")
    if neural and out["passes_run"] != SEL[arm]["pass"]: raise ValueError(f"{arm} fold {k}: ran {out['passes_run']} passes, selected {SEL[arm]['pass']}")
    check_fallbacks(arm, vec)
    _atomic(p, json.dumps({"id": _id7(arm, k), "files": ids, "pred": vec.tolist(), "seconds": sec}))
    S["sel_pred"][arm] = vec; VERDICT["fits"][f"{arm}__f{k}"] = round(sec, 1); write_verdict()
    print(f"{arm} fold {k}: {sec:.0f}s", flush=True)
def upstream(arm): return {"arm": arm} if arm in S["sel_pred"] else None
def import_winner(arm, folder): pass                            # A5 of the same fold is already in S["sel_pred"], or pending (A9 is then deferred)
'''
select = r'''SEARCH_SHA = __SEARCH__
def _csel():
    """selected row, pass and fit time of every searched arm, from the COMPLETE search verdicts (hashes pinned at build time)."""
    global SEL
    SEL = {}; VERDICT["fits"] = {}; VERDICT["pending"] = []; VERDICT["fallbacks"] = {}
    for s, want in SEARCH_SHA.items():
        p = os.path.join(ROOT, "prior_outputs", "search", f"search_{s}.json"); raw = open(p, "rb").read().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != want: raise RuntimeError(f"search_{s}.json differs from the one this notebook was built for")
        v = json.loads(raw)
        if v["status"] != "COMPLETE": raise RuntimeError(f"search_{s} is {v['status']}")
        for arm, x in v["arms"].items():
            if x.get("source") == "imported": continue
            row = next(r for r in S["rows"][arm]["rows"] if r["row"] == x["selected_row"]); t = x["trials"][x["selected_row"]]
            SEL[arm] = {"row": row, "pass": x["selected_pass"], "est_s": float(t["seconds"])}
    for arm, est in (("A1", 60), ("A6r", 60), ("A7-CBraMod-frozen", 60), ("A7-LaBraM-frozen", 60)):
        SEL[arm] = {"row": {"row": "fixed"}, "pass": None, "est_s": float(est)}
    VERDICT["recipes"] = SEL; VERDICT["inputs_digest"] = S["inputs_digest"]
run_cell("7b Selected recipes", _csel)
'''
feat = drop_run(inner(9))
trainers = inner(10)
# the only training changes: no scoring before the selected pass, and training stops there; the schedule horizon stays the registered cap
trainers = rep(trainers, "        model.eval(); pe = []\n", '        if ps < row["_stop"]: continue\n        model.eval(); pe = []\n')
trainers = rep(trainers, "        model.eval(); pr = []\n", '        if ps < row["_stop"]: continue\n        model.eval(); pr = []\n')
trainers = rep(trainers, "        if bad >= 5: break\n", '        break                                                   # the selected pass is the last one\n', 2)
selftest = inner(11)
selftest = rep(selftest, 'r0 = {"target": "years", "_wd": 0.0}', 'r0 = {"target": "years", "_wd": 0.0, "_stop": 1}')
selftest = rep(selftest, 'fb, {"target": "years"}, 1, FS_EEG', 'fb, {"target": "years", "_stop": 1}, 1, FS_EEG')
scratch, fm = drop_run(inner(12)), drop_run(inner(13))
scratch = rep(scratch, "        a9_fb = {", '        if "A5" not in S["sel_pred"]: return                     # A5 pending: A9 deferred\n        a9_fb = {')

drive_feat = r'''def _extra_feat():
    """A1 (G0 region qEEG GPR, fixed recipe) and A6r (filterbank tangent-space ridge), as notebook 05; every fit inside the training folds."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from scipy.linalg import eigh
    D = S["F"]; ids = list(D.index); trs = set(S["train"]); tr = np.array([f in trs for f in ids]); y = np.array([S["age"][f] for f in ids])
    ec = np.array([f not in S["noclean"] for f in ids]); m = ~tr & ec; mf = {f: S["mean_tr"] for f in S["fold0"]}; tids = [f for f, q in zip(ids, m) if q]
    out = lambda p: {"pred_by_id": dict(zip(S["fold0"], assemble(tids, p, mf).tolist()))}
    def a1(row):
        X = D[[c for c in D.columns if c.startswith(("q_pre_", "q_post_", "q_diff_"))]].to_numpy(float); t = tr & ec
        keep = np.isfinite(X[t]).any(0); X = X[:, keep]; med = np.nanmedian(X[t], 0); X = np.where(np.isfinite(X), X, med)
        mu, sd = X[t].mean(0), X[t].std(0); sd[sd == 0] = 1; Z = (X - mu) / sd
        k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.sqrt(Z.shape[1]), length_scale_bounds=(1e-1, 1e4), nu=2.5) + WhiteKernel(0.1, (1e-5, 10))
        return out(GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(Z[t], y[t]).predict(Z[m]))
    def a6r(row):
        def spd(C, fn): w, V = eigh(C); return (V * fn(w)) @ V.T
        iu = np.triu_indices(18); wts = np.where(iu[0] == iu[1], 1.0, np.sqrt(2)); t = tr & ec
        fold = S["split"].set_index("file").loc[ids, "fold"].to_numpy(int); alphas = np.logspace(-2, 5, 15)
        CB = [[(lambda C: C + 1e-3 * np.trace(C) / 18 * np.eye(18))(S["COV"][f][b]) if e else np.eye(18) for f, e in zip(ids, ec)] for b in range(len(BANDS))]
        LB = [[spd(C, np.log) for C in Cs] for Cs in CB]
        def tangent(ref):                                        # reference mean from the `ref` children only
            Ts = []
            for Cs, Ls in zip(CB, LB):
                Ri = spd(spd(np.mean([L for L, q in zip(Ls, ref) if q], 0), np.exp), lambda w: w ** -0.5)
                Ts.append(np.array([spd(Ri @ C @ Ri, np.log)[iu] * wts for C in Cs]))
            return np.hstack(Ts)
        pipe = lambda a_: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=a_))
        mse = np.zeros(len(alphas)); inner_folds = [v for v in (1, 2, 3, 4) if v != S["k"]]       # fold 0 always trains, never validates
        for v in inner_folds:
            a_tr, a_va = t & (fold != v), t & (fold == v); X = tangent(a_tr)
            mse += [np.mean((pipe(a_).fit(X[a_tr], y[a_tr]).predict(X[a_va]) - y[a_va]) ** 2) for a_ in alphas]
        X = tangent(t); return out(pipe(alphas[int(np.argmin(mse))]).fit(X[t], y[t]).predict(X[m]))
    run_arm("A1", a1, neural=False); run_arm("A6r", a6r, neural=False)
def _drive():
    for k in (1, 2, 3, 4):
        set_fold(k); _extra_feat()
    for k in (1, 2, 3, 4):                                       # slow ARD refits last, fold by fold
        set_fold(k); _c8(); VERDICT["fallbacks"][f"fold{k}"] = VERDICT.pop("fallback_counts_fold0", None); write_verdict()
run_cell("8 Cross-fit", _drive)
'''
drive_gpu = r'''def _frozen():
    """A7 frozen embeddings + ridge (recorded reference): pre mean, post mean, post - pre, epoch IQR per child; alpha by inner folds."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "timm", "huggingface_hub"], check=True)
    ids = list(S["F"].index); fold = S["split"].set_index("file").loc[ids, "fold"].to_numpy(int); y = np.array([S["age"][f] for f in ids])
    ec = np.array([f not in S["noclean"] for f in ids])
    for name, load in (("CBraMod", load_cbramod), ("LaBraM", load_labram)):
        arm = f"A7-{name}-frozen"
        if all(os.path.exists(f"{TRIALS}/{arm}__f{k}.json") for k in (1, 2, 3, 4)):
            for k in (1, 2, 3, 4): set_fold(k); run_arm(arm, None, neural=False)            # all four saved: verify and reload only
            continue
        m = load()[0].to(DEV_T).eval(); E = []
        with torch.no_grad():
            for f in ids:
                s0, n = S["idx"][f]; z = []
                for j in range(s0, s0 + n, 16):
                    x = torch.from_numpy(np.asarray(S["E200"][j:min(j + 16, s0 + n)], np.float32)).to(DEV_T)
                    with torch.autocast(device_type="cuda", dtype=torch.float16): z.append(fm_forward(name, m, x).float().cpu().numpy())
                if not z: E.append(np.full(800, np.nan)); continue
                z = np.concatenate(z); per = S["period"][f]; q75, q25 = np.percentile(z, [75, 25], axis=0)
                a_ = z[per == "pre"].mean(0) if (per == "pre").any() else np.full(200, np.nan); b_ = z[per == "post"].mean(0) if (per == "post").any() else np.full(200, np.nan)
                E.append(np.concatenate([a_, b_, b_ - a_, q75 - q25]))
        del m; torch.cuda.empty_cache(); X = np.vstack(E)
        for k in (1, 2, 3, 4):
            set_fold(k); t, h = (fold != k) & ec, (fold == k) & ec
            def fit(row):
                g = GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()), {"ridge__alpha": np.logspace(-2, 5, 15)},
                                 cv=PredefinedSplit(np.where(fold[t] == 0, -1, fold[t])), scoring="neg_mean_squared_error").fit(X[t], y[t])     # fold 0 always trains
                return {"pred_by_id": dict(zip(S["fold0"], assemble([f for f, q in zip(ids, h) if q], g.predict(X[h]), {f: S["mean_tr"] for f in S["fold0"]}).tolist()))}
            run_arm(arm, fit, neural=False)
def _drive():
    global SHARD, ARMS
    name = SHARD
    try:
        _frozen()
        for k in (1, 2, 3, 4):
            set_fold(k); fb = VERDICT["fallbacks"].setdefault(f"fold{k}", {})
            for s, arms in (("eeg", ["A4b", "A5"]), ("ecg", ["A8", "A8-Seq", "A9"]), ("tcn", ["A6"]), ("cbramod", ["A7-CBraMod-ft"]), ("labram", ["A7-LaBraM-ft"])):
                SHARD, ARMS = s, arms
                if s in ("cbramod", "labram") and os.path.exists(f"{TRIALS}/{arms[0]}__f{k}.json"):
                    run_arm(arms[0], None, neural=True); continue      # saved fit: verify and reload, no model download
                (_c10 if s in ("eeg", "ecg", "tcn") else _c11)()
                fb[s] = VERDICT.pop("fallback_counts_fold0", None)
    finally:
        SHARD = name
run_cell("12 Cross-fit", _drive)
'''
final = r'''# Final: one held-out prediction per child (folds 1-4); raises unless every registered fit exists
FEAT = ["A1", "A1-G", "A1-L", "A2", "A3-G", "A3-L", "A6r"]
NEURAL = ["A4b", "A5", "A6", "A8", "A8-Seq", "A9", "A7-CBraMod-frozen", "A7-CBraMod-ft", "A7-LaBraM-frozen", "A7-LaBraM-ft"]
def _cfinal():
    arms = NEURAL if NEEDS_GPU else FEAT; parts = []; missing = []
    for k in (1, 2, 3, 4):
        set_fold(k); d = {"file": S["fold0"], "fold": k, "age": S["yte"]}
        for a_ in arms:
            p = f"{TRIALS}/{a_}__f{k}.json"
            if not os.path.exists(p) or (a_ in PARENT and PARENT[a_] not in S["sel_pred"]): missing.append(f"{a_}__f{k}"); continue
            rec = json.load(open(p, encoding="utf-8"))
            if rec["files"] != S["fold0"] or rec["id"] != json.loads(json.dumps(_id7(a_, k))): raise CheckpointRefused(p)
            check_fallbacks(a_, rec["pred"]); d[a_] = rec["pred"]; S["sel_pred"][a_] = np.array(rec["pred"], float)
        parts.append(pd.DataFrame(d))
    VERDICT["missing"] = missing
    if missing: VERDICT["status"] = "INCOMPLETE"; return
    O = pd.concat(parts, ignore_index=True)
    if len(O) != 495 or O.file.duplicated().any() or O.isna().any().any(): raise RuntimeError("cross-fit table is not 495 complete children")
    O.to_csv(f"{B}/oof_{SHARD}.csv", index=False, float_format="%.17g")
    manifest(f"crossfit/oof_{SHARD}.csv", "Final", "held-out Dev predictions, folds 1-4, one row per child (selection and precision only, never a claim)")
    VERDICT["oof_sha256"] = _sha_file(f"{B}/oof_{SHARD}.csv"); VERDICT["status"] = "COMPLETE"
run_cell("Final", _cfinal)
print("STATUS", VERDICT["status"], VERDICT.get("missing"))
if VERDICT["status"] != "COMPLETE": raise RuntimeError(f"cross-fit {SHARD}: {VERDICT['status']} (saved fits kept; rerun with --resume)")
'''

def wr(name, src): return f"# {name}\n_SRC = {src!r}\nrun_src({name!r}, _SRC)\n"
common = [wr("2a Packages", inner(1)), wr("2 Core functions", inner(2)), wr("2b Signal functions", inner(3)), wr("3 Frozen inputs", frozen),
          wr("4 Plan, split, Dev extraction", inner(5)), wr("5 Cache", cache), wr("6 Folds and labels", inner(7)),
          wr("7 Cross-fit runner", runner), wr("7b Selected recipes", select.replace("__SEARCH__", repr(SEARCH)))]
I = "--input analysis_plan.md --input design/freeze/trial_rows.json --input design/freeze/FREEZE_MANIFEST.json --input outputs/g0/split.csv --input outputs/g0/features_dev.csv --input outputs/g0/subject_qc_dev.csv " + \
    " ".join(f"--input outputs/search/search_{s}.json" for s in SEARCH)
def save(name, title, cells, gpu, cmd):
    rt = "GPU T4 (standard RAM) - do NOT pick L4/A100, do NOT pick High-RAM" if gpu else "CPU (standard) - do NOT pick a GPU, do NOT pick High-RAM"
    md = f"# RUNTIME: {rt}\n\n{title}\n\nRun: `node scripts/colab-run.mjs projects/project-2/p5-signal notebooks/{name} {cmd} --hours 12`"
    cs = [{"cell_type": "markdown", "metadata": {}, "source": md.splitlines(keepends=True)}]
    cs += [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.replace("__NBNAME__", name).splitlines(keepends=True)} for s in cells]
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
    if gpu: meta["accelerator"] = "GPU"
    json.dump({"cells": cs, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, open(f"notebooks/{name}", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", name, len(cs), "cells")
def st(shard, gpu): return setup.replace("__SHARD__", shard).replace("__GPU__", repr(gpu))
T = "p5 HK1K benchmark: **Dev cross-fit** with the selected recipes (analysis_plan.md 6.3), folds 1-4 held out in turn. T signals are never read."
save("07a_hk1k_crossfit_neural_T4.ipynb", T, [st("neural", True)] + common + [wr("9 Trainers", trainers), wr("9b Self-tests", selftest), wr("10 Scratch arms", scratch),
     wr("11 Foundation models", fm), wr("12 Cross-fit", drive_gpu), final], True, "--gpu T4 " + I)
save("07b_hk1k_crossfit_feat_CPU.ipynb", T, [st("feat", False)] + common + [wr("8a Feature arms", feat), wr("8 Cross-fit", drive_feat), final], False, I)

P6 = json.load(open("design/freeze/PLAN_AFTER_D6.json"))
sel_nb = open("notebooks/select_functions.py", encoding="utf-8").read()
c07 = r'''# 1. Selections, stacks and precision table (Dev held-out predictions only)
import os, json, hashlib, numpy as np, pandas as pd
ROOT = os.environ.get("PAPER_ROOT", "/content/p5"); OUT = f"{ROOT}/outputs"; B = f"{OUT}/crossfit"; P = f"{ROOT}/prior_outputs"; os.makedirs(B, exist_ok=True)
PLAN_SHA256 = "__PLAN6__"; SHARD_PLAN = "__PLAN__"; D6_SHA = "__D6__"; SPLIT_SHA = "__SPLIT__"   # 07c runs under the plan with D6; the three shards ran under the plan with D5
lf = lambda p: hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
assert lf(f"{ROOT}/analysis_plan.md") == PLAN_SHA256, "analysis_plan.md differs from the registered plan"
assert lf(f"{P}/g0/split.csv") == SPLIT_SHA, "split.csv differs"
assert lf(f"{ROOT}/design/freeze/D6_full_schedule.md") == D6_SHA, "D6 text differs from the registered one"
V = {s: json.load(open(f"{P}/crossfit/crossfit_{s}.json")) for s in ("neural", "feat", "neural_full")}
O = {}
for s, v in V.items():
    assert v["status"] == "COMPLETE" and v["plan_sha256_found"] == SHARD_PLAN, f"{s} cross-fit not COMPLETE under the plan with D5"
    p = f"{P}/crossfit/oof_{s}.csv"; assert hashlib.sha256(open(p, "rb").read()).hexdigest() == v["oof_sha256"], f"{p} differs from its verdict"
    O[s] = pd.read_csv(p, float_precision="round_trip")
assert V["neural_full"]["d6_sha256"] == D6_SHA and not V["neural_full"]["missing"], "07d shard: other D6 text or missing fits"
SIX = ["A4b", "A5", "A6", "A8", "A8-Seq", "A9"]
assert list(O["neural_full"].columns) == ["file", "fold", "age"] + SIX, "07d columns differ from the six D6 arms"
sp = pd.read_csv(f"{P}/g0/split.csv"); want = set(zip(*sp[(sp.set == "Dev") & (sp.fold > 0)][["file", "fold"]].to_numpy().T)); qp = f"{P}/g0/subject_qc_dev.csv"
for s in O:
    assert len(O[s]) == 495 and set(zip(O[s].file, O[s].fold)) == want, f"{s}: child-fold pairs differ from the registered Dev folds 1-4"
    assert V[s]["inputs_digest"]["subject_qc_dev.csv"] == hashlib.sha256(open(qp, "rb").read()).hexdigest(), f"{s}: another ECG quality table"
Fu = O["neural"][["file", "fold", "age"] + SIX].merge(O["neural_full"], on=["file", "fold", "age"], suffixes=("_stop", ""), validate="one_to_one"); assert len(Fu) == 495
assert np.isfinite(Fu[[c + "_stop" for c in SIX]].to_numpy(float)).all(), "07a predictions of the six arms are not all finite"
mae_stop = {a: float(np.mean(np.abs(Fu[a + "_stop"].to_numpy(float) - Fu.age.to_numpy(float)))) for a in SIX}   # 6.3 rule, reported only (D6)
O["neural"] = O["neural"].drop(columns=SIX).merge(Fu[["file", "fold", "age"] + SIX], on=["file", "fold", "age"], validate="one_to_one")   # D6: full-schedule predictions replace the six arms
D = O["neural"].merge(O["feat"], on=["file", "fold", "age"], validate="one_to_one"); qc = pd.read_csv(qp)[["file", "ecg_usable"]]   # exact released ages, identical in both shards
D = D.merge(sp[["file", "sex", "band", "set"]], on="file", validate="one_to_one").merge(qc, on="file", validate="one_to_one")
assert len(D) == 495 and (D.set == "Dev").all() and set(D.fold) == {1, 2, 3, 4} and not D.isna().any().any()
y = D.age.to_numpy(float); fold = D.fold.to_numpy(int); usable = D.ecg_usable.astype(bool).to_numpy()
noclean = set(V["neural"]["cache"]["subjects_without_clean_epochs"]); eeg_ok = ~D.file.isin(noclean).to_numpy()
arms = [c for c in D.columns if c not in ("file", "fold", "age", "sex", "band", "set", "ecg_usable")]
pred = {a: D[a].to_numpy(float) for a in arms}; mae = {a: float(np.mean(np.abs(pred[a] - y))) for a in arms}
sel = {"D*": pick(mae, ["A4b", "A5", "A6"], "A5"), "F*": pick(mae, ["A1", "A1-G", "A1-L", "A6r"], "A1-L"), "A3-x": pick(mae, ["A3-G", "A3-L"], "A3-L"),
       "e*": pick(mae, ["A7-CBraMod-ft", "A7-LaBraM-ft"], "A7-CBraMod-ft"), "best_frozen": pick(mae, ["A7-CBraMod-frozen", "A7-LaBraM-frozen"], "A7-CBraMod-frozen")}
sel["A1-x"] = sel["A3-x"].replace("A3", "A1")
pred["S_EEG"], pred["S_all"], coef = stacks(pred, y, fold, usable, eeg_ok)
C = {"P1": (sel["D*"], sel["F*"]), "P2": (sel["A3-x"], sel["A1-x"]), "P3": ("S_all", "S_EEG"), "P4": (sel["e*"], sel["D*"])}
diff = np.column_stack([np.abs(pred[a] - y) - np.abs(pred[b] - y) for a, b in C.values()])
t_counts = {(int(b), s): int(n) for (b, s), n in sp[sp.set == "T"].groupby(["band", "sex"]).size().items()}
prec = precision(diff, list(zip(D.band.astype(int), D.sex)), t_counts, list(C))
q = {a: np.quantile(y - pred[a], [0.1, 0.9], method="linear").tolist() for a in ["A1", "A1-G", "A1-L", "A2", "A3-G", "A3-L", "A6r", "A5"]}
R = {"status": "COMPLETE", "plan_sha256": PLAN_SHA256, "n_children": 495, "dev_oof_mae": {**mae, "S_EEG": float(np.mean(np.abs(pred["S_EEG"] - y))), "S_all": float(np.mean(np.abs(pred["S_all"] - y)))},
     "dev_oof_mae_stop_at_best_pass_6_3": mae_stop, "d6": "A4b, A5, A6, A8, A8-Seq, A9 from the full-schedule refits (07d)", "shard_plan_sha256": SHARD_PLAN,
     "dev_oof_note": "S_EEG and S_all are optimistic: base predictions are not nested (6.3)",
     "fallbacks": {"n": 495, "ecg_unusable": int((~usable).sum()), "no_clean_eeg": int((~eeg_ok).sum()), "S_all_returns_S_EEG": int((~usable | ~eeg_ok).sum())},
     "selected": sel, "contrasts": {k: list(v) for k, v in C.items()}, "stack_coefficients": coef, "precision_table": prec, "residual_quantiles_10_90": q,
     "not_evaluated": {"A4a": "published Res-NN layer sizes and training options are not in the article text"},
     "inputs": {s: v["oof_sha256"] for s, v in V.items()}, "note": "Development data: conditional on recipe selection, never a performance claim (6.3). No T signal was read."}
json.dump(R, open(f"{B}/selection.json", "w"), indent=1)
open(f"{OUT}/MANIFEST.md", "w").write("| file | notebook | cell | description |\n|---|---|---|---|\n| crossfit/selection.json | __NBNAME__ | 1 | D*, F*, x, e*, stack coefficients, precision table and residual quantiles from Dev folds 1-4 |\n")
print(json.dumps({k: R[k] for k in ("selected", "dev_oof_mae", "precision_table")}, indent=1))
'''.replace("__PLAN6__", P6["plan_with_d6_sha256_lf"]).replace("__D6__", P6["d6_sha256_lf"]).replace("__PLAN__", PLAN["plan_with_d5_sha256_lf"]).replace("__SPLIT__", PLAN["split_sha256"])
save("07c_hk1k_select_CPU.ipynb", "p5 HK1K benchmark: **pre-T selections** (analysis_plan.md 6.3-6.5) from the Dev cross-fit. No signal is read.", ["# 0. Functions (notebooks/select_functions.py)\n" + sel_nb, c07], False,
     "--input analysis_plan.md --input design/freeze/D6_full_schedule.md --input outputs/g0/split.csv --input outputs/g0/subject_qc_dev.csv " + " ".join(f"--input outputs/crossfit/{f}" for f in ("crossfit_neural.json", "crossfit_feat.json", "crossfit_neural_full.json", "oof_neural.csv", "oof_feat.csv", "oof_neural_full.csv")))
