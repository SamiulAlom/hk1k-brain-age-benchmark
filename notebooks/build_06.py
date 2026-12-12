"""Builds notebooks 06a-06f: registered recipe search on fold 0 (analysis_plan.md 6.3), one shard per notebook.
v2 after Codex review 016 (NO-GO): ECG scoring with fallbacks inside every pass; A8-Seq on the RR tachogram (design v3);
A9 as the frozen epoch recipe (19 channels, batch 64, median); fail-fast runner (decision 016: no retries, refused saved trial stops the shard), budget = pending rows,
non-COMPLETE raises; dependent checkpoints bound to the upstream winner; strict result validation; piecewise warm-up then
cosine over ceil(n/batch) x cap updates incl. the partial batch; packed sequences (no padding through the encoder);
split hash pinned; no-clean-EEG override and train-only column drop for feature arms; pinned CBraMod/braindecode.
Reuses notebook 05 cells 2, 2b, 4 (Codex-reviewed) with the plan hash and split pin changed.
Run:  python notebooks/build_06.py   (from the project folder)"""
import json, ast, copy

nb5 = json.load(open("notebooks/05_hk1k_step1_T4.ipynb", encoding="utf-8"))
def inner(i):
    s = "".join(nb5["cells"][i]["source"])
    return ast.literal_eval(s.split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0])
core, sigf, plan4 = inner(3), inner(4), inner(6)
def rep(s, a, b):
    assert s.count(a) == 1, a[:60]; return s.replace(a, b)
plan4 = rep(plan4, 'if h != PLAN_SHA256: raise RuntimeError(f"analysis_plan.md sha256 {h} != registered {PLAN_SHA256}")',
            'if h != PLAN_SHA256: raise RuntimeError(f"analysis_plan.md sha256 {h} != frozen {PLAN_SHA256}")')
plan4 = rep(plan4, '    if hs != ph: raise RuntimeError(f"split {hs} != 03\'s split.csv {ph}")\n',
            '    if hs != ph: raise RuntimeError(f"split {hs} != 03\'s split.csv {ph}")\n    if hs != SPLIT_SHA: raise RuntimeError(f"split {hs} != frozen {SPLIT_SHA}")\n')
plan4 = rep(plan4, '            d = sp[sp.set == "Dev"]; dev = sorted(sum([sorted(d.file[d.fold == k])[:8] for k in range(5)], []))\n',
            '            d = sp[sp.set == "Dev"]; dev = sorted(sum([sorted(d.file[d.fold == k])[:8] for k in range(5)], []))\n'
            '        need_x = sum(z.getinfo(base[f]).file_size for f in dev if not os.path.exists(os.path.join(EX, base[f])))\n'
            '        disk_check(need_x + 1e9, f"before extraction ({need_x / 1e9:.2f} GB of selected members + 1 GB)")\n')

SHARDS = {  # tag: (shard, runtime, arms)
    "06a": ("feat", "CPU", ["A1-G", "A1-L", "A2", "A3-G", "A3-L"]),
    "06b": ("eeg", "T4", ["A4b", "A5"]),
    "06c": ("ecg", "T4", ["A8", "A8-Seq", "A9"]),
    "06d": ("tcn", "T4", ["A6"]),
    "06e": ("cbramod", "T4", ["A7-CBraMod-ft"]),
    "06f": ("labram", "T4", ["A7-LaBraM-ft"]),
}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
def wrapped(name, src): code(f"# {name}\n_SRC = {src!r}\nrun_src({name!r}, _SRC)\n")

md("""# RUNTIME: __RUNTIME_LINE__

p5 HK1K benchmark: **registered recipe search on fold 0** (analysis_plan.md 6.3; plan frozen, design/freeze/FREEZE_MANIFEST.json). Shard **__SHARD__**: __ARMS__.
Each trial trains on Dev folds 1-4 (seed 0) and is scored on the 124 fold-0 children. Every finished trial is saved in checkpoints/trials/ and reloaded on `--resume`. T signals are never loaded (assert_dev before every read). The notebook raises at the end unless every arm is COMPLETE, so partial outputs are quarantined by the runner.
Run: `node scripts/colab-run.mjs projects/project-2/p5-signal notebooks/__NBNAME__ __GPUFLAG__--input analysis_plan.md --input design/freeze/trial_rows.json --input design/freeze/FREEZE_MANIFEST.json --input outputs/g0/split.csv --input outputs/g0/features_dev.csv --input outputs/g0/subject_qc_dev.csv __EXTRA_INPUT__--hours 4`""")

code(r'''# 1. Setup (standard library only)
import os, sys, json, time, math, hashlib, platform, datetime, re, zipfile, socket, subprocess, urllib.request, traceback, pickle, shutil
ROOT = os.environ.get("PAPER_ROOT", "/content/p5")
RAW = f"{ROOT}/data/raw"; EX = f"{ROOT}/data/edf_dev"; CACHE = f"{ROOT}/data/cache"; CK = f"{ROOT}/checkpoints"
SMOKE_TEST = False      # production notebook: smoke mode is not available here (runner keys checkpoints and outputs by notebook path)
OUT = f"{ROOT}/outputs"; B = f"{OUT}/" + ("search_smoke" if SMOKE_TEST else "search"); TRIALS = f"{CK}/" + ("trials_smoke" if SMOKE_TEST else "trials")
for d in (RAW, EX, CACHE, CK, OUT, B, TRIALS): os.makedirs(d, exist_ok=True)
SHARD = "__SHARD__"; ARMS = __ARMLIST__; NEEDS_GPU = __NEEDSGPU__
IMPL = "nb06-v15"          # trial identity; unchanged by the v16 scheduling-only change
SCHED = "v17: per-cost-class budget estimate; unseen class in an arm uses the same class from earlier arms of the shard"
NOTEBOOK = "__NBNAME__"; MANIFEST = f"{OUT}/MANIFEST.md"; VERDICT_FILE = ("search_smoke" if SMOKE_TEST else "search") + f"/search_{SHARD}.json"
def manifest(fname, cell, desc):
    rows = {}
    if os.path.exists(MANIFEST):
        for line in open(MANIFEST, encoding="utf-8").read().splitlines()[2:]:
            if line.startswith("| "): rows[line.split("|")[1].strip()] = line
    rows[fname] = f"| {fname} | {NOTEBOOK} | {cell} | {desc} |"
    with open(MANIFEST, "w", encoding="utf-8") as f:
        f.write("| file | notebook | cell | description |\n|---|---|---|---|\n" + "\n".join(rows.values()) + "\n")
T0 = time.time(); BUDGET_S = 3.6 * 3600
socket.setdefaulttimeout(300)
PLAN_SHA256 = "acde1eb25af67f41d2b3ccb505f7fbdc4b0e10e1af85b4ac52a958ef4e4964e6"
TRIALS_SHA256 = "b945a0dcc2f74f6799a19c1da5fe14959a0493fb2afad7f7dffb7a6618b18a4c"
SPLIT_SHA = "9832002a73957e74da99500f4823d5dbf008a218db6cd652ff85cd392782e7a3"
ZENODO = "17138539"; ZIP_MD5 = "37caeab7b2d36449eed218fbb9d9b033"; CSV_MD5 = "ccae32c94adbb38c3ca3d0dd460dbd77"
NOTES = []; S = {"failed": None, "errors": []}
VERDICT = {"notebook": NOTEBOOK, "shard": SHARD, "arms_registered": ARMS, "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "plan_sha256_expected": PLAN_SHA256, "status": "RUNNING", "arms": {}, "resumed_trials": [], "implementation": IMPL, "scheduler": SCHED,
           "implementation_notes": NOTES, "errors": S["errors"], "smoke_test": SMOKE_TEST, "disk": {},
           "env": {"python": platform.python_version(), "cpus": os.cpu_count()}}
def _std_clean(o):
    if isinstance(o, dict): return {str(k): _std_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)): return [_std_clean(v) for v in o]
    if isinstance(o, bool) or o is None or isinstance(o, (str, int)): return o
    if isinstance(o, float): return o if math.isfinite(o) else None
    if hasattr(o, "tolist"): return _std_clean(o.tolist())
    if hasattr(o, "item"): return _std_clean(o.item())
    return str(o)
def _atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f: f.write(text)
    os.replace(tmp, path)
def write_verdict():
    VERDICT["elapsed_s"] = round(time.time() - T0, 1)
    if S["failed"]: VERDICT["status"] = "FAILED at " + S["failed"]
    txt = json.dumps(_std_clean(VERDICT), indent=2, allow_nan=False)
    _atomic(f"{OUT}/{VERDICT_FILE}", txt); _atomic(f"{CK}/search_verdict_latest{'_smoke' if SMOKE_TEST else ''}.json", txt)
    manifest(VERDICT_FILE, "every cell", f"recipe search, shard {SHARD}: per-arm trial MAEs on fold 0, pass curves, selected row and pass")
def disk_check(need_bytes, where):
    free = shutil.disk_usage(ROOT).free; VERDICT["disk"][where] = free
    if free < need_bytes: raise RuntimeError(f"not enough disk {where}: {free / 1e9:.1f} GB free, {need_bytes / 1e9:.1f} GB needed")
def run_cell(name, fn):
    if S["failed"]:
        print("SKIPPED", name, "- earlier failure:", S["failed"]); write_verdict(); return
    try:
        fn(); print("done", name, f"{time.time() - T0:.0f}s")
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt): raise
        S["failed"] = name; S["errors"].append({"cell": name, "error": repr(e), "traceback": traceback.format_exc()[-4000:]})
        print("FAILED", name, repr(e))
    write_verdict()
def run_src(name, src):
    run_cell(name, lambda: exec(compile(src, name, "exec"), globals()))
write_verdict()
print("ROOT", ROOT, "| shard", SHARD, "| smoke", SMOKE_TEST)
''')

wrapped("2a Packages", 'import numpy as np, pandas as pd, scipy\nnp.random.seed(0)\nVERDICT["env"].update({"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__})\n')
wrapped("2 Core functions (from notebook 05)", core)
wrapped("2b Signal feature functions (from notebook 05)", sigf)

wrapped("3 Frozen inputs", r'''def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def _c3():
    tp = os.path.join(ROOT, "design", "freeze", "trial_rows.json"); mp = os.path.join(ROOT, "design", "freeze", "FREEZE_MANIFEST.json")
    for p in (tp, mp):
        if not os.path.isfile(p): raise RuntimeError(f"missing input {p} (--input design/freeze/...)")
    th = hashlib.sha256(open(tp, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
    man = json.load(open(mp, encoding="utf-8"))
    if th != TRIALS_SHA256 or man.get("trial_rows_sha256_lf") != TRIALS_SHA256: raise RuntimeError(f"trial_rows.json {th} != frozen {TRIALS_SHA256}")
    if man.get("analysis_plan_sha256_lf") != PLAN_SHA256 or man.get("split_sha256") != SPLIT_SHA: raise RuntimeError("freeze manifest differs from this notebook's frozen hashes")
    TR = json.load(open(tp, encoding="utf-8")); S["rows"] = {}
    for fam, f in TR["families"].items():
        for arm in f["arms"]: S["rows"][arm] = {"family": fam, "cap": f["cap_passes"], "fixed": f["fixed"], "rows": f["rows"]}
    VERDICT["frozen"] = {"plan": PLAN_SHA256, "trial_rows": th, "manifest_commit": man.get("plan_commit"), "frozen_utc": man.get("frozen_utc")}
    missing = [a for a in ARMS if a not in S["rows"]]
    if missing: raise RuntimeError(f"arms without trial rows: {missing}")
    g0 = os.path.join(ROOT, "prior_outputs", "g0")
    S["inputs_digest"] = {f: _sha_file(os.path.join(g0, f)) for f in ("features_dev.csv", "subject_qc_dev.csv") if os.path.isfile(os.path.join(g0, f))}
    if SHARD == "ecg":
        pa = os.path.join(ROOT, "prior_outputs", "search_smoke" if SMOKE_TEST else "search")
        for f in ("search_eeg.json", "selected_A5.json"):
            if not os.path.isfile(os.path.join(pa, f)): raise RuntimeError(f"06c needs {pa}/{f} from 06b (--input outputs/search/{f})")
    if NEEDS_GPU and not SMOKE_TEST:
        import torch
        if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0): raise RuntimeError("production neural shard needs a T4")
run_cell("3 Frozen inputs", _c3)
''')

wrapped("4 Plan, split, Dev extraction (from notebook 05; split pinned)", plan4)

wrapped("5 Shard cache", r'''# Per Dev subject, clean epochs only (D1 mask): 18 bipolar at 64 Hz in uV (eeg, tcn, ecg/A9); ECG epochs at 125 Hz in mV (A8);
# ECG at 64 Hz in uV (A9); 4-Hz RR tachogram per epoch in s (A8-Seq); recorded-reference 19 channels at 200 Hz /100 (A7);
# per-derivation IQR features (feat).
from joblib import Parallel, delayed
NEED_E64 = SHARD in ("eeg", "ecg", "tcn"); NEED_ECG = SHARD == "ecg"; NEED_E200 = SHARD in ("cbramod", "labram"); NEED_IQR = SHARD == "feat"
SOS_FM = sps.butter(4, [0.3, 75], btype="band", fs=250, output="sos"); B_N, A_N = sps.iirnotch(50, 30, fs=250)
def tachogram(c125, dur, w, clean):
    """4-Hz RR tachogram (s) over [0, dur) with the D1 rules of extract_from_arrays: R peaks with the threshold on clean samples only,
    valid RR 0.25-2.0 s, both beats inside clean epochs, < 30% change; linear interpolation of valid RR, held at the ends.
    Returns (tachogram or None, usable by the D1 rule)."""
    starts = np.array([s for s, _, _ in w]); cm = np.zeros(len(c125), bool)
    for (s0, _, _), cl in zip(w, clean):
        if cl: cm[int(s0 * FS_ECG): int((s0 + EPOCH_S) * FS_ECG)] = True
    pk = rpeaks(c125, clean_mask=cm); t = pk / FS_ECG
    ep_idx = np.array([np.searchsorted(starts, x, side="right") - 1 for x in t], int) if len(w) else np.zeros(0, int)
    in_clean = np.array([(0 <= i < len(w)) and (t[j] < starts[i] + EPOCH_S) and clean[i] for j, i in enumerate(ep_idx)], bool)
    rr = np.diff(t); rt = t[1:]
    ok = (rr >= 0.25) & (rr <= 2.0) & in_clean[1:] & in_clean[:-1] if len(rr) else np.zeros(0, bool)
    if len(rr) > 1: ok &= ~np.r_[False, np.abs(np.diff(rr)) / rr[:-1] > 0.3]
    usable = bool(ok.sum() >= 100 and rr[ok].sum() >= 0.6 * clean.sum() * EPOCH_S)
    if ok.sum() < 2: return None, usable
    return np.interp(np.arange(0, dur, 0.25), rt[ok], rr[ok]).astype(np.float32), usable
def prep_subject(f, path, dev, test, out_dir):
    o = f"{out_dir}/{f}.npz"
    if os.path.exists(o): return f
    eeg, ecg = load_edf(f, path, dev, test)
    dur = eeg.shape[1] / 250; bip, c125 = preprocess(eeg, ecg); w, ep, clean = epoch_eeg(bip, dur)
    out = {"clean": clean, "period": np.array([p for _, p, _ in w])}
    if NEED_E64: out["e64"] = ep.astype(np.float16)
    if NEED_ECG:
        n125 = int(EPOCH_S * FS_ECG)
        out["ecg125"] = (np.stack([c125[int(s * FS_ECG): int(s * FS_ECG) + n125] for s, _, _ in w]) / 1000.0).astype(np.float32) if w else np.zeros((0, n125), np.float32)
        c64 = sps.resample_poly(c125.astype(np.float64), 64, 125)
        out["ecg64"] = np.stack([c64[int(s * FS_EEG): int(s * FS_EEG) + 1920] for s, _, _ in w]).astype(np.float32) if w else np.zeros((0, 1920), np.float32)
        tg, usable = tachogram(c125.astype(np.float64), dur, w, clean); out["ecg_usable_d1"] = np.array(usable)
        out["tach"] = (np.stack([tg[int(s * 4): int(s * 4) + 120] for s, _, _ in w]).astype(np.float32) if (w and tg is not None) else np.full((len(w), 120), np.nan, np.float32))
    if NEED_IQR:
        if clean.sum() >= 2:
            bfc = _band_feats(ep[clean]); out["iqr"] = np.stack([np.percentile(bfc[k], 75, axis=0) - np.percentile(bfc[k], 25, axis=0) for k in FEATS])
        else: out["iqr"] = np.full((len(FEATS), 18), np.nan)
    if NEED_E200:
        x = sps.filtfilt(B_N, A_N, sps.sosfiltfilt(SOS_FM, eeg, axis=1), axis=1)          # recorded reference, no re-referencing
        x = (sps.resample_poly(x, 4, 5, axis=1) / 100.0).astype(np.float32)
        out["e200"] = np.stack([x[:, int(s * 200): int(s * 200) + 6000] for s, _, _ in w]).astype(np.float16) if w else np.zeros((0, 19, 6000), np.float16)
    np.savez(o, **out)
    return f
def _c5():
    t = time.time(); disk_check(6e9 if NEED_E200 else 3e9, "before cache")
    Parallel(n_jobs=os.cpu_count(), verbose=2)(delayed(prep_subject)(f, S["path"][f], S["DEV"], S["TEST"], CACHE) for f in S["subjects"])
    idx = []; n = 0
    for f in S["subjects"]:
        with np.load(f"{CACHE}/{f}.npz") as z: c = z["clean"]
        idx.append((f, n, int(c.sum()))); n += int(c.sum())
    N = max(n, 1)
    shapes = {"E64": ("e64", np.float16, (18, 1920), NEED_E64), "ECG125": ("ecg125", np.float32, (3750,), NEED_ECG),
              "ECG64": ("ecg64", np.float32, (1920,), NEED_ECG), "TACH": ("tach", np.float32, (120,), NEED_ECG),
              "E200": ("e200", np.float16, (19, 6000), NEED_E200)}
    need_b = sum(N * int(np.prod(shp)) * np.dtype(dt).itemsize for K, (key, dt, shp, need) in shapes.items() if need)
    disk_check(need_b + 2e9, f"before consolidation ({need_b / 1e9:.2f} GB + 2 GB for weights and temporaries)")
    for K, (key, dt, shp, need) in shapes.items():
        if need: S[K] = np.lib.format.open_memmap(f"{CACHE}/{key}.npy", "w+", dt, (N,) + shp)
    if NEED_IQR: S["IQR"] = {}
    if NEED_ECG: S["usable_d1"] = {}
    for f, s0, k in idx:
        with np.load(f"{CACHE}/{f}.npz") as z:
            c = z["clean"]
            if NEED_ECG: S["usable_d1"][f] = bool(z["ecg_usable_d1"])
            for K, (key, dt, shp, need) in shapes.items():
                if need: S[K][s0:s0 + k] = z[key][c]
            if NEED_IQR: S["IQR"][f] = z["iqr"]
    for K in shapes:
        if K in S: S[K].flush()
    for f, _, _ in idx: os.remove(f"{CACHE}/{f}.npz")          # per-child files are disposable once consolidated and flushed
    S["idx"] = {f: (s0, k) for f, s0, k in idx}
    VERDICT["cache"] = {"subjects": len(idx), "clean_epochs": n, "subjects_without_clean_epochs": [f for f, _, k in idx if k == 0], "seconds": time.time() - t}

run_cell("5 Shard cache", _c5)
''')

wrapped("6 Folds, labels, ECG usability", r'''def _c6():
    sp = S["split"].set_index("file")
    F = pd.read_csv(os.path.join(ROOT, "prior_outputs", "g0", "features_dev.csv"))
    Q = pd.read_csv(os.path.join(ROOT, "prior_outputs", "g0", "subject_qc_dev.csv"))[["file", "ecg_usable"]]
    if F.file.duplicated().any() or Q.file.duplicated().any(): raise RuntimeError("duplicate subject IDs in features or QC")
    if not (set(Q.file) == set(F.file) == set(S["DEV"])): raise RuntimeError("features_dev.csv / subject_qc_dev.csv are not exactly the Dev set")
    order = [f for f in F.file if f in set(S["subjects"])]
    S["fold0"] = [f for f in order if int(sp.loc[f, "fold"]) == 0]; S["train"] = [f for f in order if int(sp.loc[f, "fold"]) != 0]
    S["F"] = F.merge(Q, on="file", validate="one_to_one").set_index("file").loc[order]
    S["age"] = sp.age.to_dict(); S["usable"] = S["F"].ecg_usable.astype(bool).to_dict()
    if "usable_d1" in S:
        dis = sorted(f for f in S["usable_d1"] if S["usable_d1"][f] != S["usable"][f])
        VERDICT["ecg_usability_disagreements"] = dis
        if dis: raise RuntimeError(f"tachogram D1 usability disagrees with subject_qc_dev.csv for {len(dis)} children")
    S["ytr"] = np.array([S["age"][f] for f in S["train"]], float); S["yte"] = np.array([S["age"][f] for f in S["fold0"]], float)
    S["mean_tr"] = float(S["ytr"].mean())                       # mean age of all training children (6.7 fallback)
    S["noclean"] = {f for f, (s0, k) in S["idx"].items() if k == 0}
    VERDICT["n_train"] = len(S["train"]); VERDICT["n_fold0"] = len(S["fold0"])
    VERDICT["ecg_unusable"] = {"train": int(sum(not S["usable"][f] for f in S["train"])), "fold0": int(sum(not S["usable"][f] for f in S["fold0"]))}
    VERDICT["no_clean_eeg"] = {"train": int(sum(f in S["noclean"] for f in S["train"])), "fold0": int(sum(f in S["noclean"] for f in S["fold0"]))}
    if not SMOKE_TEST and len(S["fold0"]) != 124: raise RuntimeError(f"fold 0 has {len(S['fold0'])} children, registered 124")
run_cell("6 Folds, labels, ECG usability", _c6)
''')

wrapped("7 Trial store, validation and runner", r'''def mae(vec):
    v = np.asarray(vec, float)
    if v.shape != (len(S["fold0"]),): raise ValueError(f"prediction vector shape {v.shape} != ({len(S['fold0'])},)")
    m = float(np.mean(np.abs(v - S["yte"])))
    if not math.isfinite(m): raise ValueError("MAE is not finite")
    return m
def assemble(ids, preds, fallback):
    """full fold-0 vector: fallback for every child, overwritten by model predictions for `ids`; ordered by S['fold0']."""
    full = {f: float(fallback[f]) for f in S["fold0"]}
    preds = np.asarray(preds, float)
    if preds.shape != (len(ids),): raise ValueError(f"model predictions shape {preds.shape} != ({len(ids)},)")
    for f, p in zip(ids, preds): full[f] = float(p)
    vec = np.array([full[f] for f in S["fold0"]], float)
    if vec.shape != (len(S["fold0"]),) or not np.isfinite(vec).all(): raise ValueError("assembled fold-0 vector not finite or wrong length")
    return vec
def validate_result(res, neural, arm=None):
    """one finite scalar per fold-0 ID; for neural rows a finite curve whose earliest minimum is best_pass and equals the MAE."""
    if "row_failure" in res: raise ValueError("a success record must not carry row_failure")
    if "seconds" in res and not good_t(res["seconds"]): raise ValueError("invalid duration")
    pr = res.get("pred_by_id")
    if not isinstance(pr, dict) or set(pr) != set(S["fold0"]): raise ValueError("pred_by_id keys differ from fold 0")
    for f in S["fold0"]:
        v = pr[f]
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)): raise ValueError(f"prediction for {f} is not a numeric scalar")
        if not math.isfinite(float(v)): raise ValueError(f"prediction for {f} is not finite (non-finite outputs must be caught as RowFailure in the trainer)")
    m = mae([pr[f] for f in S["fold0"]])
    if neural:
        c = res.get("curve")
        if not isinstance(c, list) or not c or not all(isinstance(x, float) and math.isfinite(x) for x in c): raise ValueError("invalid pass curve")
        bp = res.get("best_pass"); pr_ = res.get("passes_run"); cap_ = res.get("cap")
        want_cap = (1 if SMOKE_TEST else S["rows"][arm]["cap"]) if arm is not None else cap_
        ints = all(isinstance(x, int) and not isinstance(x, bool) for x in (bp, pr_, cap_))
        if not ints or cap_ != want_cap: raise ValueError(f"pass fields must be integers and the cap must be the frozen {want_cap}")
        if not all(isinstance(res.get(k), bool) for k in ("best_at_cap", "ran_to_cap")): raise ValueError("cap flags must be booleans")
        best, bad, stop, ebp = None, 0, None, None              # replay the registered stopping rule from pass 1
        for i, x in enumerate(c, 1):
            if best is None or x < best: best, bad, ebp = x, 0, i
            else: bad += 1
            if bad >= 5 or i == want_cap: stop = i; break
        if stop != len(c) or pr_ != len(c) or bp != ebp: raise ValueError("curve does not end at the first patience stop or the cap, or best_pass is not the earliest minimum")
        if not math.isfinite(m) or abs(c[bp - 1] - m) > 1e-12: raise ValueError("best-pass MAE differs from the saved predictions")
        if res["best_at_cap"] != (bp == cap_) or res["ran_to_cap"] != (pr_ == cap_): raise ValueError("cap flags inconsistent")
        return c[bp - 1]                                          # neural rows are summarised and ranked by the replayed minimum
    return m
def _ident(arm, ctx):
    return {"plan": PLAN_SHA256, "trial_rows": TRIALS_SHA256, "split": SPLIT_SHA, "smoke": SMOKE_TEST, "impl": IMPL,
            "inputs": S.get("inputs_digest"), "arm": arm, "ctx": ctx}
def _paths(arm, row): return f"{TRIALS}/{arm}__{row}.pkl", f"{TRIALS}/{arm}__{row}.att.json"
class CheckpointRefused(RuntimeError):
    """a saved trial exists but is refused (identity, schema or rule); the shard stops and is rerun from scratch."""
FAIL_KEYS = {"row_failure", "seconds", "identity", "row"}
def valid_reason(x): return isinstance(x, str) and x.startswith("RowFailure: ") and x[len("RowFailure: "):].strip() != ""
def trial_load(arm, row, ctx, neural):
    p, _ = _paths(arm, row)
    try:
        fh = open(p, "rb")
    except FileNotFoundError:
        return None                                              # only a missing file means "not run yet"; other I/O errors propagate
    try:
        with fh:
            try: rec = pickle.load(fh)
            except OSError: raise                               # an I/O error while reading is not a corrupt record
        if not isinstance(rec, dict) or rec.get("identity") != _ident(arm, ctx) or rec.get("row") != row: raise ValueError("identity differs")
        if "row_failure" in rec:
            if set(rec) != FAIL_KEYS or not valid_reason(rec["row_failure"]) or not good_t(rec["seconds"]): raise ValueError("invalid failure record")
            return rec
        if not good_t(rec.get("seconds")): raise ValueError("success record without a valid duration")
        validate_result(rec, neural, arm); return rec
    except OSError: raise
    except Exception as e:
        VERDICT.setdefault("checkpoint_errors", {})[f"{arm}__{row}"] = "refused: " + repr(e)
        raise CheckpointRefused(f"saved trial {arm} {row} refused ({e!r}); delete checkpoints/trials and rerun this shard from scratch")
def trial_save(arm, row, ctx, rec):
    p, _ = _paths(arm, row); rec = dict(rec, identity=_ident(arm, ctx), row=row)
    with open(p + ".tmp", "wb") as fh: pickle.dump(rec, fh)
    os.replace(p + ".tmp", p)
class RowFailure(Exception):
    """row-specific technical failure allowed by 6.3: the model's outputs were non-finite (training diverged)."""
def good_t(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
def digest(vec): return hashlib.sha256(np.ascontiguousarray(np.asarray(vec, dtype="<f8")).tobytes()).hexdigest()
def run_arm(arm, fit_row, neural, ctx=None):
    """fail fast (decision 016): registered rows in order; valid saved trials reload; a refused saved trial or any error stops the
    shard (rerun from scratch); a documented row failure (non-finite model outputs, 6.3) is saved as a failure record; rows that
    cannot start in the remaining time stay pending (arm INCOMPLETE); selection = lowest MAE among completed rows, exact ties to the
    lower row number."""
    info = S["rows"][arm]; rows = info["rows"][:2] if SMOKE_TEST else info["rows"]
    S.get("sel_pred", {}).pop(arm, None)                       # a restarted arm exposes no earlier winner
    a = {"trials": {}, "pending": [], "failed_rows": {}, "ctx": ctx}; VERDICT["arms"][arm] = a
    res, durs, saved = {}, [], {}
    cls = lambda row: ("ard", bool(row.get("ard"))) if "ard" in row else ("all",)       # cost class: ARD GPR rows are much slower
    rowmap = {r["row"]: r for r in info["rows"]}
    known = {f"{arm}__{r['row']}.pkl" for r in info["rows"]}
    extra = sorted(f for f in os.listdir(TRIALS) if f.startswith(f"{arm}__") and f.endswith(".pkl") and f not in known)
    if extra:
        VERDICT.setdefault("checkpoint_errors", {})[arm] = f"unregistered saved trials {extra}"
        raise CheckpointRefused(f"{arm}: unregistered saved trials {extra}; delete checkpoints/trials and rerun this shard from scratch")
    for r in rows:                                              # every saved trial is checked before any launch
        rec = trial_load(arm, r["row"], ctx, neural)
        if rec is not None:
            saved[r["row"]] = rec
            durs.append(((("failure",) if "row_failure" in rec else cls(r)), float(rec["seconds"])))
    S.setdefault("class_durs", [])
    for r in rows:
        rid = r["row"]; got = saved.get(rid)
        if got is not None:
            VERDICT["resumed_trials"].append(f"{arm}__{rid}")
        else:
            same = [d for c, d in durs if c == cls(r)]
            shard_same = [d for c, d in S.get("class_durs", []) if c == cls(r)]
            est = max(same + shard_same) if (same or shard_same) else (max(d for _, d in durs) if durs else 0.0)   # longest same-class time in arm or shard
            # same cost class in this arm, else the same class in earlier arms of this shard, else all of this arm's trials
            if time.time() - T0 + 1.1 * est > BUDGET_S: a["pending"].append(rid); continue
            t = time.monotonic()                                # durations from a monotonic clock (never negative)
            try:
                out = fit_row(dict(r)); out["seconds"] = time.monotonic() - t
            except RowFailure as e:                             # documented row failure: saved, so a rerun does not repeat it
                msg = str(e).strip() or "non-finite model outputs"
                got = {"row_failure": "RowFailure: " + msg, "seconds": time.monotonic() - t}
                if not valid_reason(got["row_failure"]) or not good_t(got["seconds"]): raise RuntimeError(f"invalid failure record for {arm} {rid}")
                trial_save(arm, rid, ctx, got); durs.append((("failure",), got["seconds"]))   # failures do not set a class estimate
            else:
                validate_result(out, neural, arm); trial_save(arm, rid, ctx, out); got = out; durs.append((cls(r), out["seconds"]))
        if got is not None and "row_failure" in got:
            a["failed_rows"][rid] = got["row_failure"]; got = None
        if got is not None:
            res[rid] = got
            a["trials"][rid] = {"mae": validate_result(got, neural, arm), "best_pass": got.get("best_pass"), "passes_run": got.get("passes_run"),
                                "curve": got.get("curve"), "seconds": got.get("seconds"), "best_at_cap": got.get("best_at_cap"), "ran_to_cap": got.get("ran_to_cap")}
        write_verdict()
    S["class_durs"] = S["class_durs"] + [(c, d) for c, d in durs if c != ("failure",)]   # shard-wide timing history for later arms
    a["n_completed"] = len(res); a["n_registered"] = len(rows)
    a["complete"] = not a["pending"] and len(res) >= 1 and len(res) + len(a["failed_rows"]) == len(rows)
    a["status"] = "COMPLETE" if a["complete"] else ("INCOMPLETE" if a["pending"] else "FAILED")
    if res:
        order = [r["row"] for r in rows if r["row"] in res]
        best = min(order, key=lambda k: (a["trials"][k]["mae"], order.index(k)))
        vec = np.array([res[best]["pred_by_id"][f] for f in S["fold0"]], float)
        a.update({"selected_row": best, "selected_mae": a["trials"][best]["mae"], "selected_pass": res[best].get("best_pass"), "selected_digest": digest(vec)})
        if a["status"] == "COMPLETE":
            S.setdefault("sel_pred", {})[arm] = vec                 # exposed to dependent arms only when the search is settled
            sub = os.path.basename(B)
            hand = {"identity": _ident(arm, ctx), "arm": arm, "row": best, "pass": res[best].get("best_pass"), "selected_mae": a["selected_mae"],
                    "fold0": S["fold0"], "pred": [float(x) for x in vec]}            # JSON floats round-trip exactly
            txt = json.dumps(hand, indent=1); _atomic(f"{B}/selected_{arm}.json", txt)
            a["handoff_sha256"] = hashlib.sha256(open(f"{B}/selected_{arm}.json", "rb").read()).hexdigest()       # bytes actually written
            manifest(f"{sub}/selected_{arm}.json", "7 Runner", f"fold-0 predictions of the selected {arm} trial with run identity (recipe-selection data only)")
    write_verdict()
def upstream(arm):
    """context of a dependent arm: the settled upstream winner; None unless the upstream search is COMPLETE."""
    a = VERDICT["arms"].get(arm, {})
    if arm not in S.get("sel_pred", {}) or a.get("status") != "COMPLETE": return None
    return {"arm": arm, "row": a["selected_row"], "pass": a["selected_pass"], "digest": a["selected_digest"]}
def import_winner(arm, folder):
    """lossless handoff from another shard: same plan, trial rows, split, inputs, implementation and run mode; registered row,
    pass inside the cap, ordered fold-0 IDs, finite values, MAE recomputed; the exact file hash is checked against that shard's verdict."""
    vj = json.load(open(f"{folder}/search_{SHARD_OF[arm]}.json", encoding="utf-8"))
    raw = open(f"{folder}/selected_{arm}.json", "rb").read(); hand = json.loads(raw)
    av = vj["arms"][arm]
    if vj.get("status") != ("SMOKE" if SMOKE_TEST else "COMPLETE") or av.get("status") != "COMPLETE": raise RuntimeError(f"{arm} search not COMPLETE in its shard (mode-matched)")
    if hashlib.sha256(raw).hexdigest() != av.get("handoff_sha256"): raise RuntimeError(f"selected_{arm}.json differs from its shard verdict")
    want = _ident(arm, None)
    if hand["identity"] != want: raise RuntimeError(f"{arm} handoff identity differs: {hand['identity']} vs {want}")
    ip = lambda x: isinstance(x, int) and not isinstance(x, bool)
    rows_ = [r["row"] for r in S["rows"][arm]["rows"]][:2 if SMOKE_TEST else None]
    if hand["row"] not in rows_ or hand["row"] != av["selected_row"]: raise RuntimeError(f"{arm} handoff row not registered (in this mode) or not the selected row")
    cap_ = 1 if SMOKE_TEST else S["rows"][arm]["cap"]; tr_ = av["trials"][hand["row"]]
    if not (ip(hand["pass"]) and ip(tr_.get("best_pass")) and ip(av.get("selected_pass")) and 1 <= hand["pass"] <= cap_ and hand["pass"] == tr_["best_pass"] == av["selected_pass"]): raise RuntimeError(f"{arm} handoff pass invalid")
    if hand["fold0"] != S["fold0"]: raise RuntimeError(f"{arm} handoff fold-0 IDs differ")
    if not isinstance(hand["pred"], list) or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in hand["pred"]): raise RuntimeError(f"{arm} handoff predictions are not plain numbers")
    vec = np.array(hand["pred"], float)
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    ms = [hand.get("selected_mae"), av.get("selected_mae"), tr_.get("mae")]
    if not all(num(x) for x in ms): raise RuntimeError(f"{arm} handoff MAEs not finite numbers")
    curve = tr_.get("curve") or []
    if not curve or not all(num(x) for x in curve): raise RuntimeError(f"{arm} selected trial curve invalid")
    best_, bad_, stop_, ebp_ = None, 0, None, None
    for i, x in enumerate(curve, 1):
        if best_ is None or x < best_: best_, bad_, ebp_ = x, 0, i
        else: bad_ += 1
        if bad_ >= 5 or i == cap_: stop_ = i; break
    if stop_ != len(curve) or ebp_ != hand["pass"]: raise RuntimeError(f"{arm} selected trial violates the stopping rule")
    done = set(av.get("trials", {})); failed = set(av.get("failed_rows", {}))
    if not all(valid_reason(x) for x in av.get("failed_rows", {}).values()): raise RuntimeError(f"{arm} failed rows lack a documented RowFailure reason")
    if (done | failed) != set(rows_) or done & failed or not done: raise RuntimeError(f"{arm} not every registered row is accounted for")
    if av.get("pending") != [] or not ip(av.get("n_completed")) or av["n_completed"] != len(done) or not ip(av.get("n_registered")) or av["n_registered"] != len(rows_) or av.get("complete") is not True:
        raise RuntimeError(f"{arm} pending rows, inconsistent counts or not complete")
    replayed = {}
    for k in done:                                           # every completed curve replayed against the frozen cap
        t_ = av["trials"][k]; c_ = t_.get("curve") or []
        if not c_ or not all(num(x) for x in c_) or not num(t_.get("mae")): raise RuntimeError(f"{arm} trial {k} curve or MAE invalid")
        b_, bd_, st_, e_ = None, 0, None, None
        for i, x in enumerate(c_, 1):
            if b_ is None or x < b_: b_, bd_, e_ = x, 0, i
            else: bd_ += 1
            if bd_ >= 5 or i == cap_: st_ = i; break
        if st_ != len(c_) or not ip(t_.get("best_pass")) or t_["best_pass"] != e_ or not ip(t_.get("passes_run")) or t_["passes_run"] != len(c_): raise RuntimeError(f"{arm} trial {k} violates the stopping rule")
        if not (isinstance(t_.get("best_at_cap"), bool) and isinstance(t_.get("ran_to_cap"), bool)) or t_["best_at_cap"] != (e_ == cap_) or t_["ran_to_cap"] != (len(c_) == cap_): raise RuntimeError(f"{arm} trial {k} cap flags inconsistent")
        if c_[e_ - 1] != t_["mae"]: raise RuntimeError(f"{arm} trial {k} MAE differs from its replayed minimum")
        replayed[k] = c_[e_ - 1]
    order_ = [r for r in rows_ if r in done]; win = min(order_, key=lambda k: (replayed[k], order_.index(k)))
    if win != hand["row"]: raise RuntimeError(f"{arm} recomputed winner {win} != handoff row {hand['row']}")
    if not np.isfinite(vec).all() or vec.shape != (len(S["fold0"]),): raise RuntimeError(f"{arm} handoff predictions invalid")
    m_ = mae(vec)
    if any(x != replayed[hand["row"]] for x in ms) or abs(m_ - replayed[hand["row"]]) > 1e-12: raise RuntimeError(f"{arm} handoff MAEs disagree")
    if av.get("selected_digest") != digest(vec): raise RuntimeError(f"{arm} handoff digest differs from the verdict")
    S.setdefault("sel_pred", {})[arm] = vec
    VERDICT["arms"][arm] = {"status": "COMPLETE", "selected_row": hand["row"], "selected_pass": hand["pass"], "selected_mae": hand["selected_mae"],
                            "selected_digest": digest(vec) + ":" + av["handoff_sha256"], "source": "imported", "handoff_sha256": av["handoff_sha256"]}
SHARD_OF = {"A5": "eeg"}
''')

wrapped("8 Feature trials (shard feat)", r'''def _c8():
    if SHARD != "feat": return
    try:
        import lightgbm as lgb
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "lightgbm"], check=True); import lightgbm as lgb
    import sklearn
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    VERDICT["env"].update({"sklearn": sklearn.__version__, "lightgbm": lgb.__version__})
    D = S["F"].copy()
    IQ = np.vstack([S["IQR"][f].ravel() for f in D.index])
    for j, (k, nm) in enumerate([(k, nm) for k in FEATS for nm in BIP_NAMES]): D[f"qc_iqr_{nm}_{k}"] = IQ[:, j]
    for c in [c for c in D.columns if c.startswith("qc_post_")]: D["qc_diff_" + c[8:]] = D[c] - D["qc_pre_" + c[8:]]
    cols = lambda pre: [c for c in D.columns if any(c.startswith(p) for p in pre)]
    QC = cols(["qc_pre_", "qc_post_", "qc_diff_", "qc_iqr_"]); H = cols(["h_pre_", "h_post_", "h_diff_"]); M = cols(["m_"])
    ids = list(D.index); tr = np.array([f in set(S["train"]) for f in ids]); te_ids = [f for f in ids if f not in set(S["train"])]
    if te_ids != S["fold0"]: raise RuntimeError("fold-0 order differs between feature table and cache")
    y = np.array([S["age"][f] for f in ids]); u = np.array([S["usable"][f] for f in ids]); ec = np.array([f not in S["noclean"] for f in ids])
    def prep(Xtr, Xte, scale):
        keep = np.isfinite(Xtr).any(0); Xtr, Xte = Xtr[:, keep], Xte[:, keep]          # training-only column decision (6.7)
        med = np.nanmedian(Xtr, 0); Xtr = np.where(np.isfinite(Xtr), Xtr, med); Xte = np.where(np.isfinite(Xte), Xte, med)
        if not scale: return Xtr, Xte
        mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd == 0] = 1
        return (Xtr - mu) / sd, (Xte - mu) / sd
    def gpr(row, Xtr, ytr, Xte):
        Ztr, Zte = prep(Xtr, Xte, True); d = Ztr.shape[1]
        ls = np.full(d, np.sqrt(d)) if row["ard"] else np.sqrt(d)
        k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=ls, length_scale_bounds=(1e-1, 1e4), nu=row["matern_nu"]) + WhiteKernel(0.1, (1e-5, 10))
        raw = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(Ztr, fwd_t(ytr, row["target"])).predict(Zte)
        if not isinstance(raw, np.ndarray) or raw.dtype.kind != "f" or raw.shape != (len(Zte),): raise ValueError(f"GPR output schema {getattr(raw, 'dtype', None)} {getattr(raw, 'shape', None)}")
        if not np.isfinite(raw).all(): raise RowFailure("non-finite GPR output")
        return inv_t(raw, row["target"])
    def lgbm(row, Xtr, ytr, Xte):
        Ztr, Zte = prep(Xtr, Xte, False)
        return lgb.LGBMRegressor(n_estimators=row["n_estimators"], learning_rate=row["learning_rate"], num_leaves=row["num_leaves"],
                                 min_child_samples=row["min_child_samples"], subsample=0.8, subsample_freq=1, colsample_bytree=row["colsample_bytree"],
                                 reg_lambda=1.0, random_state=0, n_jobs=os.cpu_count(), verbose=-1).fit(Ztr, ytr).predict(Zte)
    X = lambda c: D[c].to_numpy(float)
    te = ~tr; mean_fb = {f: S["mean_tr"] for f in S["fold0"]}
    def guard(fn):
        def g(row, Xtr, ytr, Xte):
            if len(Xte) == 0: return np.zeros(0)
            raw = fn(row, Xtr, ytr, Xte)
            if not isinstance(raw, np.ndarray) or raw.dtype.kind not in "f" or raw.shape != (len(Xte),):
                raise ValueError(f"estimator output schema: {type(raw).__name__} {getattr(raw, 'dtype', None)} {getattr(raw, 'shape', None)}, expected numeric ({len(Xte)},)")
            p = raw.astype(float)
            if not np.isfinite(p).all(): raise RowFailure("non-finite feature-model predictions")
            return p
        return g
    gpr_, lgbm_ = guard(gpr), guard(lgbm)
    n0 = int(te.sum()); ne, nu, nb = int((te & ~ec).sum()), int((te & ~u).sum()), int((te & ~ec & ~u).sum())
    VERDICT["fallback_counts_fold0"] = {"n_fold0": n0,
        "A1-G": {"training_mean": ne}, "A1-L": {"training_mean": ne}, "A2": {"training_mean": nu},
        "A3-G": {"training_mean": ne, "A1-G_twin": nu - nb}, "A3-L": {"training_mean": ne, "A1-L_twin": nu - nb}}
    def eeg_arm(fn, cset):                                       # no clean EEG -> training mean; fitted on training children with clean EEG
        def fit(row):
            m = te & ec; p = fn(row, X(cset)[tr & ec], y[tr & ec], X(cset)[m])
            return {"pred_by_id": dict(zip(S["fold0"], assemble([f for f, k in zip(ids, m) if k], p, mean_fb).tolist()))}
        return fit
    def a2(row):                                                 # unusable ECG -> training mean
        m = te & u; p = gpr_(row, X(H + M)[tr & u], y[tr & u], X(H + M)[m])
        return {"pred_by_id": dict(zip(S["fold0"], assemble([f for f, k in zip(ids, m) if k], p, mean_fb).tolist()))}
    def a3(fn, twin):                                            # unusable ECG -> selected A1 twin; no clean EEG -> training mean
        def fit(row):
            fb = dict(zip(S["fold0"], S["sel_pred"][twin].tolist()))
            for f in S["noclean"] & set(S["fold0"]): fb[f] = S["mean_tr"]
            m = te & u & ec; p = fn(row, X(QC + H + M)[tr & u & ec], y[tr & u & ec], X(QC + H + M)[m])
            return {"pred_by_id": dict(zip(S["fold0"], assemble([f for f, k in zip(ids, m) if k], p, fb).tolist()))}
        return fit
    run_arm("A1-G", eeg_arm(gpr_, QC), neural=False); run_arm("A1-L", eeg_arm(lgbm_, QC), neural=False); run_arm("A2", a2, neural=False)
    for arm, fn, twin in (("A3-G", gpr_, "A1-G"), ("A3-L", lgbm_, "A1-L")):
        ctx = upstream(twin)
        if ctx is None:
            VERDICT["arms"][arm] = {"status": "INCOMPLETE", "complete": False, "pending": "all rows: upstream " + twin + " not complete"}; continue
        run_arm(arm, a3(fn, twin), neural=False, ctx=ctx)
def fwd_t(y, target): return np.log1p(y) if target == "log1p_years" else y
def inv_t(z, target): return np.expm1(z) if target == "log1p_years" else z
run_cell("8 Feature trials", _c8)
''')

wrapped("9 Neural models and trainers", r'''def fwd_t(y, target): return np.log1p(y) if target == "log1p_years" else y
def inv_t(z, target): return np.expm1(z) if target == "log1p_years" else z
if NEEDS_GPU:
    import torch, torch.nn as nn
    from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
    DEV_T = "cuda" if torch.cuda.is_available() else "cpu"
    VERDICT["env"].update({"torch": torch.__version__, "device": DEV_T, "gpu": torch.cuda.get_device_name(0) if DEV_T == "cuda" else None})
    class RB(nn.Module):
        def __init__(s, ci, co, st):
            super().__init__()
            s.a = nn.Sequential(nn.Conv1d(ci, co, 7, st, 3, bias=False), nn.BatchNorm1d(co), nn.ReLU(), nn.Conv1d(co, co, 7, 1, 3, bias=False), nn.BatchNorm1d(co))
            s.sk = nn.Sequential(nn.Conv1d(ci, co, 1, st, bias=False), nn.BatchNorm1d(co)) if (ci != co or st != 1) else nn.Identity()
        def forward(s, x): return torch.relu(s.a(x) + s.sk(x))
    class ResNN(nn.Module):
        """residual 1-D CNN (step-1 shape): 6 stride-2 blocks for 1920-sample EEG, 7 for 3750-sample ECG, 4 for 120-sample tachogram."""
        def __init__(s, n_in=18, n_blocks=6):
            super().__init__(); ch = [32, 64, 64, 128, 128, 128, 128, 128]
            s.stem = nn.Sequential(nn.Conv1d(n_in, 32, 7, 1, 3, bias=False), nn.BatchNorm1d(32), nn.ReLU())
            s.blocks = nn.Sequential(*[RB(ch[i], ch[i + 1], 2) for i in range(n_blocks)]); s.head = nn.Linear(ch[n_blocks], 1)
            s.dim = ch[n_blocks]
        def feat(s, x): return s.blocks(s.stem(x)).mean(-1)
        def forward(s, x): return s.head(s.feat(x)).squeeze(-1)
    class ResNNSeq(nn.Module):
        """encoder on valid epochs only (no padding through BatchNorm), packed BiLSTM over the true lengths, mean of valid outputs."""
        def __init__(s, n_in=18, n_blocks=6):
            super().__init__(); s.enc = ResNN(n_in, n_blocks); s.lstm = nn.LSTM(s.enc.dim, 64, batch_first=True, bidirectional=True); s.head = nn.Linear(128, 1)
        def forward(s, x, mask):
            Bn, L = mask.shape; lengths = mask.sum(1)
            flat = s.enc.feat(x[mask]).float()
            h = torch.zeros(Bn, L, flat.shape[-1], device=flat.device, dtype=flat.dtype); h[mask] = flat
            o, _ = s.lstm(pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False))
            o, _ = pad_packed_sequence(o, batch_first=True, total_length=L)
            m = mask.unsqueeze(-1).float()
            return s.head((o * m).sum(1) / lengths.unsqueeze(-1).float()).squeeze(-1)
def ep_rows(files):
    r, s = [], []
    for i, f in enumerate(files):
        s0, k = S["idx"][f]; r += range(s0, s0 + k); s += [i] * k
    return np.array(r, int), np.array(s, int)
def out1d(o, n):
    """model output must be a floating tensor of shape (n,) before any loss, conversion or aggregation."""
    if not torch.is_tensor(o) or not o.is_floating_point() or tuple(o.shape) != (n,): raise ValueError(f"model output schema {getattr(o, 'dtype', None)} {tuple(getattr(o, 'shape', ()))}, expected float ({n},)")
    if not bool(torch.isfinite(o.detach()).all()): raise RowFailure("non-finite model output")
    return o
def finite_or_fail(a, what):
    a = np.asarray(a, float)
    if not np.isfinite(a).all(): raise RowFailure(f"non-finite {what}")
    return a
def lr_lambda(total, warm):
    """piecewise: linear warm-up to the group rate over round(warm x total) updates, then cosine to 0 over the rest (pure cosine if warm = 0)."""
    W = int(round(warm * total))
    def f(i):
        if W > 0 and i < W: return (i + 1) / W
        t = (i - W + 1) / max(1, total - W); return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return f
def augment(x, row, g, fs):
    """per example: amplitude x U(0.8, 1.2) and a circular shift of up to +-0.5 s inside the epoch, the same for all channels of that example."""
    if row.get("augment", "none") == "none": return x
    sc = torch.from_numpy(g.uniform(0.8, 1.2, (x.shape[0],) + (1,) * (x.dim() - 1)).astype(np.float32)).to(x.device)
    x = x * sc; m = int(0.5 * fs)
    return torch.stack([torch.roll(x[i], int(g.integers(-m, m + 1)), dims=-1) for i in range(x.shape[0])])
def fit_epochs(model, getx, rows_tr, sub_tr, ytr, rows_te, sub_te, files_te, fallback, row, cap, batch, fs, group_fn, warm=0.1, agg="median", eval_batch=128, watch=None):
    """epoch-level training on folds 1-4; after every pass the full fold-0 vector (fallbacks included) is scored; the earliest pass
    with the minimum MAE is kept; stop after 5 passes without strict improvement or at the cap; horizon = ceil(n/batch) x cap updates."""
    g = np.random.default_rng(0); model.to(DEV_T).train(); groups = group_fn(model)
    seen = [id(p) for gr in groups for p in gr["params"]]; trainable = [id(p) for p in model.parameters() if p.requires_grad]
    if sorted(seen) != sorted(trainable) or len(seen) != len(set(seen)): raise ValueError("optimizer groups do not cover every trainable parameter exactly once")
    opt = torch.optim.AdamW(groups, weight_decay=row.get("_wd", 0.0)); spp = math.ceil(len(rows_tr) / batch)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(spp * cap, warm)); scl = torch.cuda.amp.GradScaler(enabled=DEV_T == "cuda")
    yt = torch.tensor(fwd_t(ytr, row["target"])[sub_tr], dtype=torch.float32)
    curve, best, bad, ps = [], None, 0, 0
    snap = {k: p.detach().clone() for k, p in (watch or {}).items()}
    for ps in range(1, cap + 1):
        model.train(); perm = g.permutation(len(rows_tr))
        for j in range(spp):
            b = np.sort(perm[j * batch:(j + 1) * batch])
            if len(b) == 0: continue
            x = augment(getx(rows_tr[b]), row, g, fs)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV_T == "cuda"):
                loss = (out1d(model(x), len(b)).float() - yt[b].to(DEV_T)).abs().mean()
            opt.zero_grad(set_to_none=True); scl.scale(loss).backward(); s0_ = scl.get_scale(); scl.step(opt); scl.update()
            if not (scl.is_enabled() and scl.get_scale() < s0_): sch.step()                  # only after an applied update
        if ps == 1 and watch:
            unchanged = [k for k, p in watch.items() if torch.equal(p.detach(), snap[k])]
            if unchanged: raise ValueError(f"parameters not updated after the first pass: {unchanged}")
        model.eval(); pe = []
        with torch.no_grad():
            for j in range(0, len(rows_te), eval_batch):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV_T == "cuda"):
                    xb = getx(rows_te[j:j + eval_batch]); pe.append(out1d(model(xb), xb.shape[0]).float().cpu().numpy())
        pe = finite_or_fail(inv_t(finite_or_fail(np.concatenate(pe) if pe else np.zeros(0), "raw epoch outputs"), row["target"]), "epoch predictions after the inverse transform")
        agg_f = np.median if agg == "median" else np.mean
        has = [i for i in range(len(files_te)) if (sub_te == i).any()]
        pv = np.array([agg_f(pe[sub_te == i]) for i in has], float)
        if not np.isfinite(pv).all(): raise RowFailure("non-finite predictions (training diverged)")
        vec = assemble([files_te[i] for i in has], pv, fallback)
        m = mae(vec); curve.append(m)
        if best is None or m < best: best, best_vec, best_pass, bad = m, vec, ps, 0
        else: bad += 1
        if bad >= 5: break
    return {"pred_by_id": dict(zip(S["fold0"], best_vec.tolist())), "curve": curve, "best_pass": best_pass, "passes_run": ps, "cap": cap,
            "best_at_cap": best_pass == cap, "ran_to_cap": ps == cap}
def fit_seq(model, getseq, files_tr, ytr, files_te, fallback, row, cap, fs, lr, wd, L=20, Bt=8):
    """sequence arms (A5, A8-Seq): up to 20 consecutive clean epochs per child in training, all epochs at scoring; children without
    a clean epoch are not trained on and take the fallback; horizon = ceil(n/8) x cap updates incl. the partial batch."""
    g = np.random.default_rng(0); model.to(DEV_T).train()
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=wd)
    elig = np.array([i for i, f in enumerate(files_tr) if S["idx"][f][1] > 0]); spp = math.ceil(len(elig) / Bt)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(spp * cap, 0.1)); scl = torch.cuda.amp.GradScaler(enabled=DEV_T == "cuda")
    def batch(fs_, train):
        xs = [getseq(f, train, g, L) for f in fs_]; Lm = max(x.shape[0] for x in xs)
        X = np.zeros((len(fs_), Lm) + xs[0].shape[1:], np.float32); Mk = np.zeros((len(fs_), Lm), bool)
        for i, x in enumerate(xs): X[i, :x.shape[0]] = x; Mk[i, :x.shape[0]] = True
        return torch.from_numpy(X).to(DEV_T), torch.from_numpy(Mk).to(DEV_T)
    curve, best, bad, ps = [], None, 0, 0
    te_ok = [f for f in files_te if S["idx"][f][1] > 0]
    for ps in range(1, cap + 1):
        model.train(); perm = elig[g.permutation(len(elig))]
        for j in range(spp):
            b = perm[j * Bt:(j + 1) * Bt]
            if len(b) == 0: continue
            x, mk = batch([files_tr[i] for i in b], True)
            if row.get("augment", "none") != "none":
                x = augment(x.reshape(-1, *x.shape[2:]), row, g, fs).reshape(x.shape)
            yy = torch.tensor(fwd_t(ytr[b], row["target"]), dtype=torch.float32, device=DEV_T)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV_T == "cuda"):
                loss = (out1d(model(x, mk), len(b)).float() - yy).abs().mean()
            opt.zero_grad(set_to_none=True); scl.scale(loss).backward(); s0_ = scl.get_scale(); scl.step(opt); scl.update()
            if not (scl.is_enabled() and scl.get_scale() < s0_): sch.step()                  # only after an applied update
        model.eval(); pr = []
        with torch.no_grad():
            for f in te_ok:
                x, mk = batch([f], False)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV_T == "cuda"): raw = out1d(model(x, mk), 1).float().item()
                pr.append(float(finite_or_fail(inv_t(finite_or_fail(raw, "raw sequence output"), row["target"]), "sequence prediction after the inverse transform")))
        pv = np.array(pr, float)
        if not np.isfinite(pv).all(): raise RowFailure("non-finite predictions (training diverged)")
        vec = assemble(te_ok, pv, fallback); m = mae(vec); curve.append(m)
        if best is None or m < best: best, best_vec, best_pass, bad = m, vec, ps, 0
        else: bad += 1
        if bad >= 5: break
    return {"pred_by_id": dict(zip(S["fold0"], best_vec.tolist())), "curve": curve, "best_pass": best_pass, "passes_run": ps, "cap": cap,
            "best_at_cap": best_pass == cap, "ran_to_cap": ps == cap}
def seq_getter(arr_get):
    def get(f, train, g, L):
        s0, k = S["idx"][f]
        if train and k > L: o = int(g.integers(0, k - L + 1)); return arr_get(slice(s0 + o, s0 + o + L))
        return arr_get(slice(s0, s0 + k))
    return get
def seeded(f):
    def g(row):
        torch.manual_seed(0); np.random.seed(0); return f(row)
    return g
''')

wrapped("9b GPU self-tests (padding invariance, schedule, AMP skip)", r'''def _c9b():
    if not NEEDS_GPU: return
    st = {}
    f = lr_lambda(10, 0.2); st["lr_warm_end"] = f(1); st["lr_last"] = f(9)
    if abs(f(1) - 1.0) > 1e-12 or abs(f(9)) > 1e-12: raise RuntimeError(f"lr schedule endpoints wrong: {f(1)}, {f(9)}")
    g0 = lr_lambda(10, 0.0)
    if abs(g0(9)) > 1e-12 or not (0 < g0(0) < 1): raise RuntimeError("pure cosine endpoints wrong")
    torch.manual_seed(0); m = ResNNSeq(18, 6).to(DEV_T).eval()
    x = torch.randn(1, 5, 18, 1920, device=DEV_T); mk = torch.ones(1, 5, dtype=torch.bool, device=DEV_T)
    xp = torch.cat([x, torch.randn(1, 3, 18, 1920, device=DEV_T) * 1e3], 1); mkp = torch.cat([mk, torch.zeros(1, 3, dtype=torch.bool, device=DEV_T)], 1)
    with torch.no_grad():
        a, b = m(x, mk).item(), m(xp, mkp).item()
    st["padding_delta"] = abs(a - b)
    if abs(a - b) > 1e-4: raise RuntimeError(f"padding changes a sequence prediction by {abs(a - b)}")
    if DEV_T == "cuda":                                          # injected overflow: the optimizer step is skipped, so the schedule must not advance
        lin = nn.Linear(4, 1).to(DEV_T); opt = torch.optim.AdamW(lin.parameters(), 1e-3); sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(10, 0.2))
        scl = torch.cuda.amp.GradScaler(); loss = lin(torch.randn(2, 4, device=DEV_T)).sum() * float("inf")
        opt.zero_grad(); scl.scale(loss).backward(); s0_ = scl.get_scale(); scl.step(opt); scl.update()
        if not (scl.is_enabled() and scl.get_scale() < s0_): sch.step()
        st["sched_steps_after_overflow"] = sch.last_epoch
        if sch.last_epoch != 0: raise RuntimeError("scheduler advanced after a skipped AMP step")
    # 120 eligible + 4 fallback children through both trainers (synthetic tensors; global state restored afterwards)
    keep = {k: S.get(k) for k in ("fold0", "yte", "idx", "mean_tr")}
    try:
        ids = [f"s{i}" for i in range(124)]; S["fold0"] = ids; S["yte"] = np.linspace(0.3, 15.0, 124); S["mean_tr"] = 7.0
        S["idx"] = {f: ((i - 4) * 2, 2) if i >= 4 else (0, 0) for i, f in enumerate(ids)}
        data = torch.randn(240, 18, 1920)
        getx = lambda r: data[torch.as_tensor(r)].to(DEV_T)
        rte, ste = ep_rows(ids[4:]); fb = {f: 99.0 for f in ids}
        class K(nn.Module):                                      # deterministic: every eligible child predicted 5.0 (lr 0)
            def __init__(s): super().__init__(); s.c = nn.Parameter(torch.tensor(5.0))
            def forward(s, x, mask=None): return s.c.expand(x.shape[0]) + 0.0 * x.reshape(x.shape[0], -1)[:, :1].sum(1)
        expect = np.array([99.0] * 4 + [5.0] * 120); emae = float(np.mean(np.abs(expect - S["yte"])))
        r0 = {"target": "years", "_wd": 0.0}
        out = fit_epochs(K(), getx, rte, ste, S["yte"][4:], rte, ste, ids[4:], fb, r0, 1, 64, FS_EEG, lambda m: [{"params": list(m.parameters()), "lr": 0.0}])
        v = np.array([out["pred_by_id"][f] for f in ids])
        if not np.allclose(v, expect) or not math.isclose(out["curve"][0], emae, rel_tol=0.0, abs_tol=1e-9): raise RuntimeError("fit_epochs fallback/MAE check failed")
        seqx = lambda sl: data[sl].numpy()
        out2 = fit_seq(K(), seq_getter(seqx), ids[4:], S["yte"][4:], ids, fb, {"target": "years"}, 1, FS_EEG, 0.0, 0.0)
        v2 = np.array([out2["pred_by_id"][f] for f in ids])
        if not np.allclose(v2, expect) or not math.isclose(out2["curve"][0], emae, rel_tol=0.0, abs_tol=1e-9): raise RuntimeError("fit_seq fallback/MAE check failed")
        st["trainer_120_plus_4"] = "pass"
    finally:
        for k, v_ in keep.items():
            if v_ is None: S.pop(k, None)
            else: S[k] = v_
    VERDICT["self_tests"] = st
run_cell("9b GPU self-tests", _c9b)
''')

wrapped("10 Scratch neural trials (shards eeg, ecg, tcn)", r'''def _c10():
    if SHARD not in ("eeg", "ecg", "tcn"): return
    ftr, fte, ytr = S["train"], S["fold0"], S["ytr"]
    cap = lambda arm: 1 if SMOKE_TEST else S["rows"][arm]["cap"]
    mean_fb = {f: S["mean_tr"] for f in fte}
    one_group = lambda lr: (lambda model: [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}])
    x64 = lambda r: torch.from_numpy(np.asarray(S["E64"][r], np.float32)).to(DEV_T)
    rtr, str_ = ep_rows(ftr); rte, ste = ep_rows(fte)
    if SHARD in ("eeg", "tcn"):
        ncl = [f for f in fte if S["idx"][f][1] == 0]
        VERDICT["fallback_counts_fold0"] = {"n_fold0": len(fte), **{a_: {"training_mean": len(ncl)} for a_ in ARMS}}
    if SHARD == "eeg":
        run_arm("A4b", seeded(lambda row: fit_epochs(ResNN(18, 6), x64, rtr, str_, ytr, rte, ste, fte, mean_fb, dict(row, _wd=row["weight_decay"]),
                                                      cap("A4b"), 64, FS_EEG, one_group(row["lr"]))), neural=True)
        e64 = lambda sl: np.asarray(S["E64"][sl], np.float32)
        run_arm("A5", seeded(lambda row: fit_seq(ResNNSeq(18, 6), seq_getter(e64), ftr, ytr, fte, mean_fb, row, cap("A5"), FS_EEG, row["lr"], row["weight_decay"])), neural=True)
    if SHARD == "ecg":
        # A5's settled winner (from 06b) is the A9 fallback for unusable ECG (6.7)
        import_winner("A5", os.path.join(ROOT, "prior_outputs", "search_smoke" if SMOKE_TEST else "search"))
        utr = [f for f in ftr if S["usable"][f]]; yu = np.array([S["age"][f] for f in utr], float); ute = [f for f in fte if S["usable"][f]]
        nouse = [f for f in fte if not S["usable"][f]]; ncl = [f for f in fte if S["usable"][f] and S["idx"][f][1] == 0]
        nce = [f for f in fte if S["idx"][f][1] == 0]                       # no clean EEG (takes precedence for A9)
        VERDICT["fallback_counts_fold0"] = {"n_fold0": len(fte), "A8": {"training_mean": len(nouse) + len(ncl)}, "A8-Seq": {"training_mean": len(nouse) + len(ncl)},
                                            "A9": {"training_mean": len(nce), "A5_winner": len([f for f in nouse if f not in set(nce)])}}
        ru, su = ep_rows(utr); reu, seu = ep_rows(ute)
        x125 = lambda r: torch.from_numpy(np.asarray(S["ECG125"][r], np.float32)).unsqueeze(1).to(DEV_T)
        run_arm("A8", seeded(lambda row: fit_epochs(ResNN(1, 7), x125, ru, su, yu, reu, seu, ute, mean_fb, dict(row, _wd=row["weight_decay"]),
                                                     cap("A8"), 64, FS_ECG, one_group(row["lr"]))), neural=True)
        def tach(sl):
            t = np.asarray(S["TACH"][sl], np.float32)
            if not np.isfinite(t).all(): raise ValueError("non-finite tachogram for an ECG-usable child")
            return (t - 0.5)[:, None, :]                          # RR in s, centred at 0.5 s; one channel
        run_arm("A8-Seq", seeded(lambda row: fit_seq(ResNNSeq(1, 4), seq_getter(tach), utr, yu, ute, mean_fb, row, cap("A8-Seq"), 4, row["lr"], row["weight_decay"])), neural=True)
        # A9: frozen epoch recipe (batch 64, median); ECG at 64 Hz as a 19th channel, scaled so its training median epoch SD equals the EEG's
        sd_e, sd_c = [], []
        for j in range(0, len(ru), 1000):
            ch = ru[j:j + 1000]; sd_e.append(np.asarray(S["E64"][ch], np.float32).std(-1).ravel()); sd_c.append(np.asarray(S["ECG64"][ch], np.float32).std(-1).ravel())
        k_ecg = float(np.median(np.concatenate(sd_e))) / max(1e-6, float(np.median(np.concatenate(sd_c))))       # all eligible training epochs
        VERDICT["A9_ecg_scale"] = k_ecg
        x19 = lambda r: torch.from_numpy(np.concatenate([np.asarray(S["E64"][r], np.float32), k_ecg * np.asarray(S["ECG64"][r], np.float32)[:, None, :]], 1)).to(DEV_T)
        a9_fb = {f: (S["mean_tr"] if S["idx"][f][1] == 0 else float(p)) for f, p in zip(fte, S["sel_pred"]["A5"].tolist())}
        run_arm("A9", seeded(lambda row: fit_epochs(ResNN(19, 6), x19, ru, su, yu, reu, seu, ute, a9_fb, dict(row, _wd=row["weight_decay"]),
                                                     cap("A9"), 64, FS_EEG, one_group(row["lr"]))), neural=True, ctx=upstream("A5"))
    if SHARD == "tcn":
        subprocess.run([sys.executable, "-m", "pip", "-q", "install", "braindecode==2.1.0"], check=True)
        import braindecode, braindecode.models as bm
        if braindecode.__version__ != "2.1.0": raise RuntimeError(f"braindecode {braindecode.__version__} != pinned 2.1.0")
        cls = getattr(bm, "BDTCN", None) or getattr(bm, "TCN")
        class Wrap(nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x):
                o = s.m(x)
                if o.dim() not in (2, 3) or o.shape[0] != x.shape[0] or o.shape[1] != 1 or (o.dim() == 3 and o.shape[2] < 1): raise ValueError(f"TCN output shape {tuple(o.shape)}, expected (batch, 1[, time >= 1])")
                return o.reshape(o.shape[0], -1).mean(-1)              # single output channel, pooled over time
        def tcn(row):
            try: m = cls(n_chans=18, n_outputs=1, n_times=1920, n_blocks=row["n_blocks"], n_filters=53, kernel_size=9, drop_prob=row["dropout"])
            except TypeError: m = cls(n_in_chans=18, n_outputs=1, n_blocks=row["n_blocks"], n_filters=53, kernel_size=9, drop_prob=row["dropout"], add_log_softmax=False)
            return fit_epochs(Wrap(m), x64, rtr, str_, ytr, rte, ste, fte, mean_fb, dict(row, _wd=row["weight_decay"]), cap("A6"), 64, FS_EEG,
                              one_group(row["lr"]), warm=0.0, agg="mean")
        VERDICT["A6_source"] = f"braindecode {braindecode.__version__} (pinned) {cls.__name__}, 53 filters, kernel 9 (authors' code values); blocks, dropout, lr, wd, target per row"
        run_arm("A6", seeded(tcn), neural=True, ctx={"braindecode": braindecode.__version__, "licence": "bsd-3-clause (verified in step 1)"})
run_cell("10 Scratch neural trials", _c10)
''')

wrapped("11 Foundation-model fine-tune trials (shards cbramod, labram)", r'''FMR = f"{ROOT}/fm"; os.makedirs(FMR, exist_ok=True)
LIC_OK = {"mit", "bsd-3-clause", "bsd-2-clause", "apache-2.0"}
CBRAMOD_ORDER = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
CB_PIN = {"commit": "b9e961003214326972c567eff390e75b0287e32a", "hf_revision": "500543c7e30bda1b22bfd51a49301b238dee21fd",
          "weights_sha256": "0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178"}            # verified in step 1
LB_PIN = "c431221e6cfd23dbfa9950e0180682fb322b0548"
def gh_licence(repo, ref):
    try:
        j = json.load(urllib.request.urlopen(urllib.request.Request(f"https://api.github.com/repos/{repo}/license?ref={ref}", headers={"User-Agent": "colab-notebook"})))
        return (j.get("license") or {}).get("spdx_id", "").lower() or None
    except Exception: return None
def _git(url, d, pin):
    if not os.path.exists(d): subprocess.run(["git", "clone", "-q", url, d], check=True)
    subprocess.run(["git", "-C", d, "checkout", "-q", pin], check=True)
    h = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if h != pin: raise RuntimeError(f"{url} at {h}, pinned {pin}")
    return h
def load_cbramod():
    lic = gh_licence("wjq-learning/CBraMod", CB_PIN["commit"])
    if lic not in LIC_OK: raise RuntimeError(f"CBraMod licence {lic}")
    d = f"{FMR}/CBraMod"; commit = _git("https://github.com/wjq-learning/CBraMod", d, CB_PIN["commit"])
    from huggingface_hub import hf_hub_download
    wpath = hf_hub_download("weighting666/CBraMod", "pretrained_weights.pth", revision=CB_PIN["hf_revision"], cache_dir=f"{FMR}/hf")
    wsha = _sha_file(wpath)
    if wsha != CB_PIN["weights_sha256"]: raise RuntimeError("CBraMod weights differ from the verified file")
    sys.path.insert(0, d)
    try:
        from models.cbramod import CBraMod
        m = CBraMod(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8)
    finally:
        sys.path.remove(d)
        for k in [k for k in list(sys.modules) if k == "models" or k.startswith("models.")]: del sys.modules[k]
    sd = torch.load(wpath, map_location="cpu"); sd = sd.get("model", sd); sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    r = m.load_state_dict(sd, strict=False); check_missing(r.missing_keys, ()); m.proj_out = nn.Identity()
    S["cb_idx"] = [CH19.index(c) for c in CBRAMOD_ORDER]
    prov = {"code_licence": lic, "commit": commit, "hf_revision": CB_PIN["hf_revision"], "weights_sha256": wsha, "weights_licence": "apache-2.0 (Hub, verified in step 1)"}
    VERDICT.setdefault("foundation_models", {})["CBraMod"] = prov
    return m, prov
def load_labram():
    import ast as _ast
    lic = gh_licence("935963004/LaBraM", LB_PIN)
    if lic not in LIC_OK: raise RuntimeError(f"LaBraM licence {lic}")
    d = f"{FMR}/LaBraM"; commit = _git("https://github.com/935963004/LaBraM", d, LB_PIN)
    wpath = os.path.join(d, "checkpoints", "labram-base.pth")
    blob = subprocess.run(["git", "-C", d, "hash-object", "--no-filters", "--", "checkpoints/labram-base.pth"], capture_output=True, text=True, check=True).stdout.strip()
    want = subprocess.run(["git", "-C", d, "rev-parse", "HEAD:checkpoints/labram-base.pth"], capture_output=True, text=True, check=True).stdout.strip()
    if not blob or blob != want: raise RuntimeError("labram-base.pth differs from the pinned blob")
    txt = open(os.path.join(d, "utils.py"), encoding="utf-8").read(); i = txt.index("standard_1020"); j = txt.index("[", i); k = txt.index("]", j)
    std = [s.upper() for s in _ast.literal_eval(txt[j:k + 1])]; names = [fm_name(c) for c in CH19]
    if [n for n in names if n not in std]: raise RuntimeError("LaBraM standard_1020 lacks HK1K channels")
    S["labram_chans"] = [0] + [std.index(n) + 1 for n in names]
    sys.path.insert(0, d)
    try:
        import modeling_finetune
        m = modeling_finetune.labram_base_patch200_200(pretrained=False, num_classes=0, init_values=0.1, use_mean_pooling=True)
    finally: sys.path.remove(d)
    wsha = _sha_file(wpath)
    ck = torch.load(wpath, map_location="cpu", weights_only=False); sd = ck.get("model", ck)      # pinned upstream blob verified above
    sd = {(k[8:] if k.startswith("student.") else k): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not (k.startswith(("head.", "teacher", "lm_head")) or k == "mask_token")}
    r = m.load_state_dict(sd, strict=False); check_missing(r.missing_keys, ("fc_norm.", "head."))
    prov = {"code_licence": lic, "commit": commit, "weights_blob": blob, "weights_sha256": wsha}
    VERDICT.setdefault("foundation_models", {})["LaBraM"] = prov
    return m, prov
def fm_forward(name, m, x):
    if name == "CBraMod": return m(x[:, S["cb_idx"]].reshape(-1, 19, 30, 200)).mean(dim=(1, 2))
    xw = x.reshape(x.shape[0], 19, 3, 10, 200).permute(0, 2, 1, 3, 4).reshape(-1, 19, 10, 200)
    return m.forward_features(xw, input_chans=S["labram_chans"]).reshape(x.shape[0], 3, -1).mean(1)
def _c11():
    if SHARD not in ("cbramod", "labram"): return
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "timm", "huggingface_hub"], check=True)
    import copy
    arm = ARMS[0]; name = arm.split("-")[1]
    ftr, fte, ytr = S["train"], S["fold0"], S["ytr"]; rtr, str_ = ep_rows(ftr); rte, ste = ep_rows(fte)
    VERDICT["fallback_counts_fold0"] = {"n_fold0": len(fte), arm: {"training_mean": sum(1 for f in fte if S["idx"][f][1] == 0)}}
    x200 = lambda r: torch.from_numpy(np.asarray(S["E200"][r], np.float32)).to(DEV_T)
    base, prov = (load_cbramod if name == "CBraMod" else load_labram)()
    def fit(row):
        torch.manual_seed(0); np.random.seed(0)
        enc = copy.deepcopy(base)
        class FT(nn.Module):
            def __init__(s): super().__init__(); s.e = enc; s.head = nn.Linear(200, 1)
            def forward(s, x): return s.head(fm_forward(name, s.e, x)).squeeze(-1)
        model = FT().to(DEV_T)                                   # groups are built after the device move
        layers = list(model.e.encoder.layers) if name == "CBraMod" else list(model.e.blocks); nL = len(layers)
        if row["unfrozen"] == "last_6_layers":
            for p in model.e.parameters(): p.requires_grad = False
            for l in layers[-6:]:
                for p in l.parameters(): p.requires_grad = True
        def groups(mdl):
            lr = row["lr"]; out = []; seen = set()
            for i, l in enumerate(layers):                       # top layer at lr, each lower layer x layer_decay
                ps = [p for p in l.parameters() if p.requires_grad]; seen |= {id(p) for p in l.parameters()}
                if ps: out.append({"params": ps, "lr": lr * row["layer_decay"] ** (nL - 1 - i)})
            hid = {id(p) for p in mdl.head.parameters()}
            rest = [p for p in mdl.parameters() if id(p) not in seen and id(p) not in hid and p.requires_grad]   # embeddings, final norm
            if rest: out.append({"params": rest, "lr": lr * row["layer_decay"] ** nL})
            out.append({"params": list(mdl.head.parameters()), "lr": lr * row["head_lr_ratio"]})
            return out
        res = fit_epochs(model, x200, rtr, str_, ytr, rte, ste, fte, {f: S["mean_tr"] for f in fte}, dict(row, target="years", _wd=0.05),
                         1 if SMOKE_TEST else S["rows"][arm]["cap"], 16, 200, groups, warm=row["warmup_share"], eval_batch=32,
                         watch={"head": model.head.weight, "top_block": next(p for p in layers[-1].parameters() if p.requires_grad)})
        del model, enc; torch.cuda.empty_cache(); return res
    run_arm(arm, fit, neural=True, ctx=prov)
run_cell("11 Foundation-model fine-tune trials", _c11)
''')

code(r'''# 12. Final shard verdict: raises unless every arm is COMPLETE (production), so the runner quarantines partial outputs
NOTES += [
 "Recipe search per analysis_plan.md 6.3 on fold 0 (124 children), training on Dev folds 1-4, seed 0; trial rows from design/freeze/trial_rows.json (hash checked).",
 "Neural trials: the full fold-0 vector (fallbacks included) is scored after every pass; earliest minimum kept; stop after 5 passes without strict improvement or at the cap (30; 3 for A7); linear warm-up then cosine over ceil(n/batch) x cap updates incl. the partial batch (pure cosine for A6).",
 "ECG arms trained on ECG-usable training children; unusable ECG at scoring -> mean age of all 495 training children (A2, A8, A8-Seq), the settled A1 twin (A3-G/L), the settled A5 winner from 06b (A9). No clean EEG -> training mean for EEG-dependent arms.",
 "A8: residual CNN (7 blocks) on 30-s ECG epochs at 125 Hz in mV. A8-Seq: packed BiLSTM over a 4-block CNN on 4-Hz RR tachograms (s) of the same clean epochs (design v3: tachogram input). A9: residual CNN on 19 channels (18 bipolar uV + ECG at 64 Hz scaled to the EEG's training median epoch SD), batch 64, median over epochs (frozen recipe).",
 "Sequence models encode valid epochs only and use packed sequences, so padding never enters BatchNorm or the LSTM.",
 "Fail fast (decision 016): no retries. Any error, or a saved trial that is refused or corrupt, stops the shard; it is rerun from scratch (or resumed when its saved trials are valid). Documented row failures (6.3): non-finite model outputs, saved as failure records. A lost runtime refits the rows started after the last checkpoint copy (identical settings; the time counts against the compute budget).",
 "Pinned: CBraMod code b9e9610 + HF revision 500543c + weights SHA-256; LaBraM c431221 with blob check; braindecode 2.1.0.",
 "Fold-0 numbers are recipe-selection data only (6.3).",
]
if not S["failed"]:
    sts = {a: VERDICT["arms"].get(a, {}).get("status", "MISSING") for a in ARMS}
    VERDICT["arm_status"] = sts
    allok = all(v == "COMPLETE" for v in sts.values())
    VERDICT["status"] = ("SMOKE" if allok else "SMOKE_FAILED") if SMOKE_TEST else ("COMPLETE" if allok else "INCOMPLETE")
write_verdict()
print(json.dumps({a: (v.get("status"), v.get("selected_row"), v.get("selected_mae"), v.get("selected_pass")) for a, v in VERDICT["arms"].items()}, indent=1, default=str))
print("STATUS", VERDICT["status"])
if VERDICT["status"] not in ("COMPLETE", "SMOKE"):
    raise RuntimeError(f"search shard {SHARD} not COMPLETE: {VERDICT['status']} (checkpoints kept; rerun with --resume)")
''')

for tag, (shard, runtime, arms) in SHARDS.items():
    name = f"{tag}_hk1k_search_{shard}_{runtime}.ipynb"; cs = copy.deepcopy(cells)
    rl = "CPU (standard) - do NOT pick a GPU, do NOT pick High-RAM" if runtime == "CPU" else "GPU T4 (standard RAM) - do NOT pick L4/A100, do NOT pick High-RAM"
    extra = "--input outputs/search/search_eeg.json --input outputs/search/selected_A5.json " if shard == "ecg" else ""
    for c in cs:
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for k, v in {"__RUNTIME_LINE__": rl, "__SHARD__": shard, "__ARMS__": ", ".join(arms), "__ARMLIST__": repr(arms),
                     "__NEEDSGPU__": repr(runtime == "T4"), "__NBNAME__": name, "__GPUFLAG__": "--gpu T4 " if runtime == "T4" else "",
                     "__EXTRA_INPUT__": extra}.items():
            src = src.replace(k, v)
        c["source"] = src.splitlines(keepends=True)
    nb = {"cells": cs, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}
    if runtime == "T4": nb["metadata"]["accelerator"] = "GPU"
    json.dump(nb, open(f"notebooks/{name}", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", name, len(cs), "cells")
