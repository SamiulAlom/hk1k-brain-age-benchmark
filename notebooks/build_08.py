"""Builds notebook 08a: final neural fits on all 619 Dev children (analysis_plan.md 6.3, 6.6, D6; design/freeze/nb08_design.md).
Base: the reviewed notebook 07d (D6 recipes). Changes, each made by rep() so a mismatch stops the build:
- no held-out children: S["train"] = all Dev, S["fold0"] = [] ; seeds 0-4 for every stochastic fit;
- the trainers save the state dict at the selected (last) pass; the same trainer code reloads it in 08c (row["_load"]), so
  T predictions come from exactly the hashed weights;
- frozen A7 embeddings + ridge for the recorded and the average reference (6.6), alpha by inner folds 1-4 (fold 0 always trains);
- A5 window variants (6.6): children with ten whole clean epochs in each of the three windows, window epochs only, 5 seeds.
T signals are never read (assert_dev in every loader). Run:  python notebooks/build_08.py   (from the project folder)"""
import json, ast, hashlib

def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:90]); return s.replace(a, b)
def lf_sha(p): return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
P6 = json.load(open("design/freeze/PLAN_AFTER_D6.json"))
assert lf_sha("analysis_plan.md") == P6["plan_with_d6_sha256_lf"]
SELJ = lf_sha("outputs/crossfit/selection.json")

nb = json.load(open("notebooks/07d_hk1k_crossfit_full_T4.ipynb", encoding="utf-8")); NAME = "08a_hk1k_final_neural_T4.ipynb"
cells = nb["cells"]
def src(i): return "".join(cells[i]["source"])
def find(title): return next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and src(i).startswith("# " + title))
def lit(i): return ast.literal_eval(src(i).split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0])
def put(i, new):
    s = src(i); cells[i]["source"] = (s.split("\n_SRC = ", 1)[0] + "\n_SRC = " + repr(new) + "\nrun_src(" + s.split("\nrun_src(", 1)[1]).splitlines(keepends=True)
def edit(title, pairs):
    i = find(title); s = lit(i)
    for p in pairs: s = rep(s, *p)
    put(i, s)

DEVAGE_SHA = lf_sha("outputs/g0/oof_predictions_dev.csv")
def lock_outcomes():
    """08a/08b never parse a T age: the split is checked by file hash and read without its age column; Dev ages come from a Dev-only file."""
    c4 = lit(find("4 Plan, split, Dev extraction")); i = c4.index('    C = pd.read_csv(S["anon_codex_age_sex.csv"])\n'); j = c4.index('    S["split"] = sp;')
    c4 = c4[:i] + f'''    ph = hashlib.sha256(open(prior, "rb").read().replace(b"\\r\\n", b"\\n")).hexdigest(); VERDICT["split_check"] = {{"prior_sha256": ph, "match": ph == SPLIT_SHA}}
    if ph != SPLIT_SHA: raise RuntimeError(f"split.csv {{ph}} != frozen {{SPLIT_SHA}}")
    sp = pd.read_csv(prior, usecols=["file", "sex", "band", "set", "fold"])              # no age column: T outcomes stay unread
    ap = os.path.join(ROOT, "prior_outputs", "g0", "oof_predictions_dev.csv")
    if not os.path.isfile(ap): raise RuntimeError("--input outputs/g0/oof_predictions_dev.csv required (Dev ages)")
    if hashlib.sha256(open(ap, "rb").read().replace(b"\\r\\n", b"\\n")).hexdigest() != "{DEVAGE_SHA}": raise RuntimeError("Dev age file differs")
    da = pd.read_csv(ap, usecols=["file", "age"], float_precision="round_trip")
    if da.file.duplicated().any() or set(da.file) != set(sp.file[sp.set == "Dev"]): raise RuntimeError("Dev age file is not exactly the Dev set")
    S["dev_age"] = dict(zip(da.file, da.age.astype(float)))
''' + c4[j:]
    c4 = rep(c4, 'want = {"edf_files.zip": ZIP_MD5, "anon_codex_age_sex.csv": CSV_MD5}', 'want = {"edf_files.zip": ZIP_MD5}')
    put(find("4 Plan, split, Dev extraction"), c4)
    edit("6 Folds and labels", [('S["age"] = sp.age.to_dict();', 'S["age"] = dict(S["dev_age"]);')])

# 1. setup
lock_outcomes()
s = src(1)
for a, b in [('B = f"{OUT}/crossfit"; TRIALS = f"{CK}/crossfit"', 'B = f"{OUT}/final"; TRIALS = f"{CK}/final"'),
             ('SHARD = "neural_full"', 'SHARD = "final_neural"'), ('IMPL = "nb07d-v1"; SCHED = "cross-fit"', 'IMPL = "nb08a-v1"; SCHED = "final"'),
             ("07d_hk1k_crossfit_full_T4.ipynb", NAME), ('VERDICT_FILE = f"crossfit/crossfit_{SHARD}.json"', 'VERDICT_FILE = f"final/{SHARD}.json"'),
             (f'PLAN_SHA256 = "{P6["plan_with_d5_sha256_lf"]}"', f'PLAN_SHA256 = "{P6["plan_with_d6_sha256_lf"]}"'),
             ('f"Dev cross-fit, shard {SHARD}: status, recipes, timings, fallback counts"', 'f"final Dev fits, {SHARD}: status, recipes, seeds, weight hashes"'),
             ("crossfit_verdict_latest", "final_verdict_latest"), ("T0 = time.time(); BUDGET_S = 11.4 * 3600", "T0 = time.time(); M0 = time.monotonic(); BUDGET_S = 11.4 * 3600")]:
    s = rep(s, a, b)
cells[1]["source"] = s.splitlines(keepends=True)

# 5. cache: 200 Hz input for A7 again; epoch start times for the windows (6.6)
edit("5 Cache", [("NEED_E64 = NEED_ECG = NEEDS_GPU; NEED_E200 = False", "NEED_E64 = NEED_ECG = NEED_E200 = NEEDS_GPU"),
                 ('    out = {"clean": clean, "period": np.array([p for _, p, _ in w])}\n',
                  '    out = {"clean": clean, "period": np.array([p for _, p, _ in w]), "start": np.array([s for s, _, _ in w], float)}\n'),
                 ('            S["period"][f] = z["period"][c]\n', '            S["period"][f] = z["period"][c]; S["start"][f] = z["start"][c]\n'),
                 ('    S["period"] = {}\n', '    S["period"] = {}; S["start"] = {}\n')])

# 7. runner: final fits instead of held-out folds
r = lit(find("7 Cross-fit runner"))
r = rep(r, 'def mae(vec):\n', 'def mae(vec):\n    if not S["fold0"]: return 0.0                                # final fits: no held-out child\n')
i = r.index("def set_fold(k):"); j = r.index("PARENT = ")
r = r[:i] + r'''def set_final():
    """final fits: every Dev child trains (fold 0 included), no child is held out."""
    S["k"] = "final"; S["train"] = list(S["F"].index); S["fold0"] = []
    S["ytr"] = np.array([S["age"][f] for f in S["train"]], float); S["yte"] = np.zeros(0); S["mean_tr"] = float(S["ytr"].mean()); S["sel_pred"] = {}
    if len(S["train"]) != 619: raise RuntimeError(f"{len(S['train'])} Dev children, registered 619")
    VERDICT["n_train"] = 619; VERDICT["n_fold0"] = 0
    VERDICT["ecg_unusable"] = {"train": int(sum(not S["usable"][f] for f in S["train"])), "fold0": 0}
    VERDICT["no_clean_eeg"] = {"train": int(sum(f in S["noclean"] for f in S["train"])), "fold0": 0}
''' + r[j:]
i = r.index("def _id7(arm, k):"); j = r.index("def upstream(arm):")
r = r[:i] + r'''SEEDS = (0, 1, 2, 3, 4)
def _id8(arm, seed, extra=None):
    return {"impl": IMPL, "plan": PLAN_SHA256, "split": SPLIT_SHA, "inputs": S["inputs_digest"], "arm": arm, "seed": seed, "recipe": SEL.get(arm), "extra": extra}
def run_final(arm, seed, fit_row, neural, extra=None):
    """one final fit of `arm` with `seed` on all Dev children; the weights go to TRIALS and are hashed. A saved fit is verified and kept."""
    p = f"{TRIALS}/{arm}__s{seed}.json"; wp = f"{TRIALS}/{arm}__s{seed}" + (".pt" if neural else ".pkl"); ident = json.loads(json.dumps(_std_clean(_id8(arm, seed, extra))))
    if os.path.exists(p):
        rec = json.load(open(p, encoding="utf-8"))
        if rec.get("id") != ident or not os.path.exists(wp) or _sha_file(wp) != rec.get("weights_sha256"): raise CheckpointRefused(f"{p} refused: delete checkpoints/final and rerun")
        S["sel_pred"][arm] = np.zeros(0); VERDICT["fits"][f"{arm}__s{seed}"] = rec["seconds"]; return True
    if time.monotonic() - M0 + 1.3 * SEL[arm]["est_s"] * 619 / 495 > BUDGET_S:
        VERDICT["pending"].append(f"{arm}__s{seed}"); return False
    row = dict(SEL[arm]["row"])
    if neural: row["_stop"] = SEL[arm]["pass"]
    S["seed"] = seed; S["save_to"] = wp; t = time.monotonic()
    try: out = fit_row(row)
    finally: S["save_to"] = None; S["seed"] = 0
    sec = time.monotonic() - t
    if out.get("pred_by_id"): raise ValueError(f"{arm}: a final fit returned held-out predictions")
    if neural and out["passes_run"] != SEL[arm]["pass"]: raise ValueError(f"{arm} seed {seed}: ran {out['passes_run']} passes, selected {SEL[arm]['pass']}")
    if not os.path.exists(wp): raise RuntimeError(f"{arm} seed {seed}: no weights saved")
    meta = {k: VERDICT[k] for k in ("A9_ecg_scale",) if arm == "A9" and k in VERDICT}
    _atomic(p, json.dumps(_std_clean({"id": ident, "file": os.path.basename(wp), "weights_sha256": _sha_file(wp), "seconds": round(sec, 1), "meta": meta})))
    S["sel_pred"][arm] = np.zeros(0); VERDICT["fits"][f"{arm}__s{seed}"] = round(sec, 1); write_verdict()
    print(f"{arm} seed {seed}: {sec:.0f}s", flush=True); return True
def run_arm(arm, fit_row, neural, ctx=None): return run_final(arm, S["seed_now"], fit_row, neural, ctx)
''' + r[j:]
RUNNER_07 = lit(find("7 Cross-fit runner")); RUNNER_08 = r
put(find("7 Cross-fit runner"), r)

# 7b. recipes: also check selection.json (07c) is the one this notebook was built for
edit("7b Selected recipes", [('    VERDICT["d6_sha256"] =', f'''    if hashlib.sha256(open(os.path.join(ROOT, "prior_outputs", "crossfit", "selection.json"), "rb").read().replace(bytes([13, 10]), bytes([10]))).hexdigest() != "{SELJ}": raise RuntimeError("selection.json differs from 07c's")
    VERDICT["d6_sha256"] =''')])

# 9. trainers: seeds, save at the selected pass, reload mode for 08c (no update, load, evaluate)
TR = [("    g = np.random.default_rng(0); model.to(DEV_T).train(); groups = group_fn(model)\n", '    g = np.random.default_rng(S.get("seed", 0)); model.to(DEV_T).train(); groups = group_fn(model)\n'),
      ("    g = np.random.default_rng(0); model.to(DEV_T).train()\n    opt", '    g = np.random.default_rng(S.get("seed", 0)); model.to(DEV_T).train()\n    opt'),
      ("        model.train(); perm = g.permutation(len(rows_tr))\n        for j in range(spp):\n", '        model.train(); perm = g.permutation(len(rows_tr))\n        for j in (range(0) if row.get("_load") else range(spp)):\n'),
      ("        model.train(); perm = elig[g.permutation(len(elig))]\n        for j in range(spp):\n", '        model.train(); perm = elig[g.permutation(len(elig))]\n        for j in (range(0) if row.get("_load") else range(spp)):\n'),
      ("        if ps == 1 and watch:\n", '        if ps == 1 and watch and not row.get("_load"):\n'),
      ('        if ps < row["_stop"]: continue\n        model.eval(); pe = []\n', '        if ps < row["_stop"]: continue\n        _save_or_load(model, row)\n        model.eval(); pe = []\n'),
      ('        if ps < row["_stop"]: continue\n        model.eval(); pr = []\n', '        if ps < row["_stop"]: continue\n        _save_or_load(model, row)\n        model.eval(); pr = []\n'),
      ("        vec = assemble([files_te[i] for i in has], pv, fallback)\n", '        vec = assemble([files_te[i] for i in has], pv, fallback)\n        if row.get("_load"): return {"pred_by_id": dict(zip(S["fold0"], vec.tolist())), "passes_run": ps}\n'),
      ("        vec = assemble(te_ok, pv, fallback); m = mae(vec)", '        vec = assemble(te_ok, pv, fallback)\n        if row.get("_load"): return {"pred_by_id": dict(zip(S["fold0"], vec.tolist())), "passes_run": ps}\n        m = mae(vec)'),
      ("        torch.manual_seed(0); np.random.seed(0); return f(row)\n", '        torch.manual_seed(S.get("seed", 0)); np.random.seed(S.get("seed", 0)); return f(row)\n')]
edit("9 Trainers", TR + [("def fwd_t(y, target):", '''def _save_or_load(model, row):
    """final fits save the state dict at the selected (last) pass; 08c reloads it before the same evaluation code."""
    if row.get("_load"): model.load_state_dict(torch.load(row["_load"], map_location=DEV_T))
    elif S.get("save_to"): torch.save(model.state_dict(), S["save_to"])
def fwd_t(y, target):''')])
edit("9b Self-tests", [('        st["trainer_120_plus_4"] = "pass"\n', '''        st["trainer_120_plus_4"] = "pass"
        # 08: weights saved at the last pass and reloaded give the identical held-out predictions, both trainers, seed 3
        import tempfile as _tf
        wd_ = _tf.mkdtemp(); keep_seed = S.get("seed"); S["seed"] = 3; yk = S["yte"]; ytr_ = np.array(S["yte"][4:])
        try:
            rr = {"target": "years", "_wd": 0.0, "_stop": 2}
            S["save_to"] = f"{wd_}/e.pt"; torch.manual_seed(3); a1 = fit_epochs(ResNN(18, 6), getx, rte, ste, S["yte"][4:], rte, ste, ids[4:], fb, rr, 2, 64, FS_EEG, lambda m: [{"params": list(m.parameters()), "lr": 1e-3}])
            S.pop("yte"); S["save_to"] = None; torch.manual_seed(99); a2 = fit_epochs(ResNN(18, 6), getx, rte, ste, ytr_, rte, ste, ids[4:], fb, dict(rr, _load=f"{wd_}/e.pt"), 2, 64, FS_EEG, lambda m: [{"params": list(m.parameters()), "lr": 1e-3}])
            S["yte"] = yk; S["save_to"] = f"{wd_}/s.pt"; torch.manual_seed(3); b1 = fit_seq(ResNNSeq(18, 6), seq_getter(seqx), ids[4:], S["yte"][4:], ids, fb, dict(rr, target="years"), 2, FS_EEG, 1e-3, 0.0)
            S.pop("yte"); S["save_to"] = None; torch.manual_seed(99); b2 = fit_seq(ResNNSeq(18, 6), seq_getter(seqx), ids[4:], ytr_, ids, fb, dict(rr, target="years", _load=f"{wd_}/s.pt"), 2, FS_EEG, 1e-3, 0.0)
            S["yte"] = yk; d1 = max(abs(a1["pred_by_id"][f] - a2["pred_by_id"][f]) for f in ids); d2 = max(abs(b1["pred_by_id"][f] - b2["pred_by_id"][f]) for f in ids)
            st["save_reload_max_diff"] = [d1, d2]
            if d1 > 1e-4 or d2 > 1e-4 or a2["passes_run"] != 2 or b2["passes_run"] != 2: raise RuntimeError(f"reloaded weights give other predictions: {d1}, {d2}")
        finally:
            S["yte"] = yk; S["save_to"] = None; S["seed"] = keep_seed if keep_seed is not None else 0; shutil.rmtree(wd_, ignore_errors=True)
''')])
edit("11 Foundation models", [("        torch.manual_seed(0); np.random.seed(0)\n        enc = copy.deepcopy(base)", '        torch.manual_seed(S.get("seed", 0)); np.random.seed(S.get("seed", 0))\n        enc = copy.deepcopy(base)')])

# 12. driver: scratch arms, fine-tunes, frozen ridge (two references), A5 windows
drive = r'''FROZEN_REFS = ("recorded", "average")
WINDOWS = {"w0_300": (0, 300), "w300_600": (300, 600), "w150_450": (150, 450)}
def window_eligible():
    """6.6: ten whole clean 30-s epochs inside every window (epochs stay in place)."""
    ok = []
    for f in S["train"]:
        st = S["start"][f]
        if all(int(((st >= a) & (st + EPOCH_S <= b)).sum()) >= 10 for a, b in WINDOWS.values()): ok.append(f)
    return ok
def _frozen_final():
    """A7 frozen embeddings + ridge on all Dev; alpha by inner folds 1-4 with fold 0 always training (as in the cross-fit)."""
    import joblib
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "timm", "huggingface_hub"], check=True)
    ids = S["train"]; fold = S["split"].set_index("file").loc[ids, "fold"].to_numpy(int); y = S["ytr"]; ec = np.array([f not in S["noclean"] for f in ids])
    for name, load in (("CBraMod", load_cbramod), ("LaBraM", load_labram)):
        todo = [ref for ref in FROZEN_REFS if not os.path.exists(f"{TRIALS}/A7-{name}-frozen-{ref}__s0.json")]
        for ref in FROZEN_REFS:
            if ref not in todo: SEL.setdefault(f"A7-{name}-frozen-{ref}", SEL[f"A7-{name}-frozen"]); run_final(f"A7-{name}-frozen-{ref}", 0, None, False, {"reference": ref})
        if not todo: continue
        if time.monotonic() - M0 + 1800 > BUDGET_S: VERDICT["pending"] += [f"A7-{name}-frozen-{ref}__s0" for ref in todo]; continue
        m = load()[0].to(DEV_T).eval()
        for ref in todo:
            arm = f"A7-{name}-frozen-{ref}"; SEL[arm] = SEL[f"A7-{name}-frozen"]
            if time.monotonic() - M0 + 900 > BUDGET_S: VERDICT["pending"].append(f"{arm}__s0"); continue
            X = frozen_embed(name, m, ids, ref)
            def fit(row, X=X):
                t = ec
                g = GridSearchCV(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge()), {"ridge__alpha": np.logspace(-2, 5, 15)},
                                 cv=PredefinedSplit(np.where(fold[t] == 0, -1, fold[t])), scoring="neg_mean_squared_error").fit(X[t], y[t])
                joblib.dump(g.best_estimator_, S["save_to"]); VERDICT.setdefault("frozen_alpha", {})[arm] = float(g.best_params_["ridge__alpha"])
                return {"pred_by_id": {}}
            run_final(arm, 0, fit, False, {"reference": ref})
        del m; torch.cuda.empty_cache()
def frozen_embed(name, m, ids, ref):
    """pre mean ++ post mean ++ post - pre ++ epoch IQR per child (800 values); 'average' subtracts the 19-channel mean per sample."""
    E = []
    with torch.no_grad():
        for f in ids:
            s0, n = S["idx"][f]; z = []
            for j in range(s0, s0 + n, 16):
                x = torch.from_numpy(np.asarray(S["E200"][j:min(j + 16, s0 + n)], np.float32)).to(DEV_T)
                if ref == "average": x = x - x.mean(1, keepdim=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16): z.append(fm_forward(name, m, x).float().cpu().numpy())
            if not z: E.append(np.full(800, np.nan)); continue
            z = np.concatenate(z); per = S["period"][f]; q75, q25 = np.percentile(z, [75, 25], axis=0)
            a_ = z[per == "pre"].mean(0) if (per == "pre").any() else np.full(200, np.nan); b_ = z[per == "post"].mean(0) if (per == "post").any() else np.full(200, np.nan)
            E.append(np.concatenate([a_, b_, b_ - a_, q75 - q25]))
    return np.vstack(E)
def _windows():
    """A5 on each window's epochs only, trained on the common eligible children, 5 seeds (6.6)."""
    elig = window_eligible(); VERDICT["window_eligible_dev"] = len(elig); full_idx = dict(S["idx"])
    y = np.array([S["age"][f] for f in elig], float); e64 = lambda sl: np.asarray(S["E64"][sl], np.float32)
    for wn, (a, b) in WINDOWS.items():
        arm = f"A5-{wn}"; SEL[arm] = SEL["A5"]
        for f in elig:
            s0, k = full_idx[f]; st = S["start"][f]; sel = np.flatnonzero((st >= a) & (st + EPOCH_S <= b))
            if len(sel) < 10 or not np.array_equal(sel, np.arange(sel[0], sel[0] + len(sel))): raise RuntimeError(f"{f}: window epochs not contiguous")
            S["idx"][f] = (s0 + int(sel[0]), int(len(sel)))
        try:
            for seed in SEEDS:
                run_final(arm, seed, seeded(lambda row: fit_seq(ResNNSeq(18, 6), seq_getter(e64), elig, y, [], {}, row, S["rows"]["A5"]["cap"], FS_EEG, row["lr"], row["weight_decay"])),
                          True, {"window": [a, b], "children": len(elig), "ids_sha256": hashlib.sha256(json.dumps(sorted(elig)).encode()).hexdigest()})
        finally: S["idx"] = dict(full_idx)
def _drive():
    global SHARD, ARMS
    name = SHARD; set_final()
    try:
        _frozen_final()
        for seed in SEEDS:
            S["seed_now"] = seed; S["sel_pred"] = {}
            for s, arms in (("eeg", ["A4b", "A5"]), ("ecg", ["A8", "A8-Seq", "A9"]), ("tcn", ["A6"]), ("cbramod", ["A7-CBraMod-ft"]), ("labram", ["A7-LaBraM-ft"])):
                SHARD, ARMS = s, arms
                if s in ("cbramod", "labram") and not os.path.exists(f"{TRIALS}/{arms[0]}__s{seed}.json") and time.monotonic() - M0 + 1.3 * SEL[arms[0]]["est_s"] * 619 / 495 > BUDGET_S:
                    VERDICT["pending"].append(f"{arms[0]}__s{seed}"); continue       # no encoder load without time to fit
                (_c10 if s in ("eeg", "ecg", "tcn") else _c11)()
        SHARD = name; _windows()
    finally:
        SHARD = name
run_cell("12 Final fits", _drive)
'''
put(find("12 Cross-fit"), drive)
i = find("12 Cross-fit") if False else next(k for k, c in enumerate(cells) if c["cell_type"] == "code" and src(k).startswith("# 12 Cross-fit"))
cells[i]["source"] = src(i).replace("# 12 Cross-fit", "# 12 Final fits", 1).replace("run_src('12 Cross-fit'", "run_src('12 Final fits'").splitlines(keepends=True)

final = r'''# Final: every registered fit exists; weights published with a hash manifest
NEURAL = ["A4b", "A5", "A6", "A8", "A8-Seq", "A9", "A7-CBraMod-ft", "A7-LaBraM-ft"]
def _cfinal():
    want = [f"{a}__s{s}" for a in NEURAL for s in SEEDS] + [f"A7-{n}-frozen-{r}__s0" for n in ("CBraMod", "LaBraM") for r in FROZEN_REFS] + \
           [f"A5-{w}__s{s}" for w in WINDOWS for s in SEEDS]
    missing = [k for k in want if not os.path.exists(f"{TRIALS}/{k}.json")]; VERDICT["missing"] = missing
    if missing: VERDICT["status"] = "INCOMPLETE"; return
    os.makedirs(f"{B}/weights", exist_ok=True); man = {}
    for k in want:
        rec = json.load(open(f"{TRIALS}/{k}.json", encoding="utf-8")); wp = f"{TRIALS}/{rec['file']}"
        if _sha_file(wp) != rec["weights_sha256"]: raise CheckpointRefused(f"{wp} differs from its record")
        shutil.copyfile(wp, f"{B}/weights/{rec['file']}"); man[k] = {"file": rec["file"], "weights_sha256": rec["weights_sha256"], "id": rec["id"], "meta": rec.get("meta", {}), "seconds": rec["seconds"]}
        manifest(f"final/weights/{rec['file']}", "Final", f"final Dev fit {k} (weights; T predictions only in 08c)")
    _atomic(f"{B}/weights_manifest_neural.json", json.dumps(_std_clean(man), indent=1)); manifest("final/weights_manifest_neural.json", "Final", "sha256 and identity of every final neural fit")
    VERDICT["weights_manifest_sha256"] = _sha_file(f"{B}/weights_manifest_neural.json"); VERDICT["status"] = "COMPLETE"
run_cell("Final", _cfinal)
write_verdict(); print("STATUS", VERDICT["status"], VERDICT.get("missing"))
if VERDICT["status"] != "COMPLETE": raise RuntimeError(f"final fits: {VERDICT['status']} (saved fits kept; rerun with --resume)")
'''
cells[-1]["source"] = final.splitlines(keepends=True)
CMD = ("--gpu T4 --input analysis_plan.md --input design/freeze/D6_full_schedule.md --input design/freeze/trial_rows.json --input design/freeze/FREEZE_MANIFEST.json "
       "--input outputs/g0/split.csv --input outputs/g0/features_dev.csv --input outputs/g0/subject_qc_dev.csv --input outputs/g0/oof_predictions_dev.csv --input outputs/crossfit/selection.json "
       + " ".join(f"--input outputs/search/search_{s}.json" for s in ("feat", "eeg", "ecg", "tcn", "cbramod", "labram")))
cells[0]["source"] = ("# RUNTIME: GPU T4 (standard RAM) - do NOT pick L4/A100, do NOT pick High-RAM\n\np5 HK1K benchmark: **final neural fits** on all 619 Dev children "
                      "(analysis_plan.md 6.3, 6.6, D6), seeds 0-4, weights hashed. T signals are never read.\n\n"
                      f"Run: `node scripts/colab-run.mjs projects/project-2/p5-signal notebooks/{NAME} {CMD} --hours 12`").splitlines(keepends=True)
for c in cells:
    if c["cell_type"] == "code":
        t = "".join(c["source"]); ast.parse(t)
        if "\n_SRC = " in t: ast.parse(ast.literal_eval(t.split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0]))
json.dump(nb, open("notebooks/" + NAME, "w", encoding="utf-8"), indent=1, ensure_ascii=False); print("wrote", NAME, len(cells), "cells")

# ===================== 08b: final feature fits (CPU) =====================
FMSRC = open("notebooks/feat_models.py", encoding="utf-8").read(); FMSHA = hashlib.sha256(FMSRC.replace("\r\n", "\n").encode()).hexdigest()
nb = json.load(open("notebooks/07b_hk1k_crossfit_feat_CPU.ipynb", encoding="utf-8")); NAME = "08b_hk1k_final_feat_CPU.ipynb"; cells = nb["cells"]
lock_outcomes()
assert lit(find("7 Cross-fit runner")) == RUNNER_07, "07b and 07d runners differ"
s = src(1)
for a, b in [('B = f"{OUT}/crossfit"; TRIALS = f"{CK}/crossfit"', 'B = f"{OUT}/final"; TRIALS = f"{CK}/final"'),
             ('SHARD = "feat"', 'SHARD = "final_feat"'), ('IMPL = "nb07-v3"; SCHED = "cross-fit"', 'IMPL = "nb08b-v1"; SCHED = "final"'),
             ("07b_hk1k_crossfit_feat_CPU.ipynb", NAME), ('VERDICT_FILE = f"crossfit/crossfit_{SHARD}.json"', 'VERDICT_FILE = f"final/{SHARD}.json"'),
             (f'PLAN_SHA256 = "{P6["plan_with_d5_sha256_lf"]}"', f'PLAN_SHA256 = "{P6["plan_with_d6_sha256_lf"]}"'),
             ('f"Dev cross-fit, shard {SHARD}: status, recipes, timings, fallback counts"', 'f"final Dev fits, {SHARD}: status, recipes, seeds, fitted-object hashes"'),
             ("crossfit_verdict_latest", "final_verdict_latest"), ("T0 = time.time(); BUDGET_S = 11.4 * 3600", "T0 = time.time(); M0 = time.monotonic(); BUDGET_S = 11.4 * 3600")]:
    s = rep(s, a, b)
cells[1]["source"] = s.splitlines(keepends=True)
# cache: window features for A1-L (6.6) and a full-record recomputation of the qc_ columns (checked against features_dev.csv)
edit("5 Cache", [('        out["cov"] = np.stack(covs)\n', '''        out["cov"] = np.stack(covs)
        st_ = np.array([s for s, _, _ in w], float); per_ = np.array([p for _, p, _ in w]); out["start"] = st_
        bfa = _band_feats(ep) if len(w) else None
        def _blk(m_):                                            # pre mean, post mean, IQR over the clean epochs in m_
            v = [np.stack([bfa[k][m_ & (per_ == part)].mean(0) if (m_ & (per_ == part)).any() else np.full(18, np.nan) for k in FEATS]) for part in ("pre", "post")]
            v.append(np.stack([np.percentile(bfa[k][m_], 75, axis=0) - np.percentile(bfa[k][m_], 25, axis=0) for k in FEATS]) if m_.sum() >= 2 else np.full((len(FEATS), 18), np.nan))
            return np.stack(v)
        empty = np.full((3, len(FEATS), 18), np.nan)
        out["qc_full"] = _blk(clean) if len(w) else empty
        for wn, (a_, b_) in WINDOWS.items(): out[f"win_{wn}"] = _blk((st_ >= a_) & (st_ + EPOCH_S <= b_) & clean) if len(w) else empty
'''),
                 ("from joblib import Parallel, delayed\n", 'from joblib import Parallel, delayed\nWINDOWS = {"w0_300": (0, 300), "w300_600": (300, 600), "w150_450": (150, 450)}\n'),
                 ('    if NEED_IQR: S["IQR"] = {}; S["COV"] = {}\n', '    if NEED_IQR: S["IQR"] = {}; S["COV"] = {}; S["QCFULL"] = {}; S["start"] = {}; S["WIN"] = {wn: {} for wn in WINDOWS}\n'),
                 ('            if NEED_IQR: S["IQR"][f] = z["iqr"]; S["COV"][f] = z["cov"]\n', '''            if NEED_IQR:
                S["IQR"][f] = z["iqr"]; S["COV"][f] = z["cov"]; S["QCFULL"][f] = z["qc_full"]; S["start"][f] = z["start"][c]
                for wn in WINDOWS: S["WIN"][wn][f] = z[f"win_{wn}"]
''')])
put(find("7 Cross-fit runner"), RUNNER_08)
edit("7b Selected recipes", [('    VERDICT["recipes"] = SEL;', f'''    if hashlib.sha256(open(os.path.join(ROOT, "prior_outputs", "crossfit", "selection.json"), "rb").read().replace(bytes([13, 10]), bytes([10]))).hexdigest() != "{SELJ}": raise RuntimeError("selection.json differs from 07c's")
    SEL["A0"] = {{"row": {{"row": "fixed"}}, "pass": None, "est_s": 1.0}}
    VERDICT["recipes"] = SEL;''')])
i8a = find("8a Feature arms"); i8 = find("8 Cross-fit")
cells[i8a]["source"] = ("# 8a Feature models (notebooks/feat_models.py, embedded; sha256 checked)\nFEAT_MODELS_SRC = " + repr(FMSRC) +
                        f'\nassert hashlib.sha256(FEAT_MODELS_SRC.encode()).hexdigest() == "{FMSHA}", "feat_models source differs"\n'
                        "import types as _types\nFM = _types.ModuleType('feat_models'); exec(FEAT_MODELS_SRC, FM.__dict__)\n").splitlines(keepends=True)
drive_b = r'''LGBM = ("A1-L", "A3-L")
def _final_feat():
    """all Dev children train; recipes and fallbacks as in the cross-fit (6.7); LightGBM arms seeds 0-4, the rest deterministic (one fit)."""
    import pickle, lightgbm, sklearn
    VERDICT["env"].update({"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__})
    set_final(); D, CS = FM.feature_table(S["F"], S["IQR"], FEATS, BIP_NAMES); ids = list(D.index)
    if ids != S["train"]: raise RuntimeError("feature table order differs from the training list")
    # the cache's full-record qc_ means must reproduce features_dev.csv (same preprocessing as G0)
    dmax = 0.0
    for p, part in enumerate(("pre", "post")):
        A = np.stack([S["QCFULL"][f][p] for f in ids]); Bm = np.stack([[[D.loc[f, f"qc_{part}_{nm}_{k}"] for nm in BIP_NAMES] for k in FEATS] for f in ids])
        both = np.isfinite(A) & np.isfinite(Bm)
        if (np.isfinite(A) != np.isfinite(Bm)).any(): raise RuntimeError(f"qc_{part}: missing pattern differs from features_dev.csv")
        dmax = max(dmax, float(np.max(np.abs(A[both] - Bm[both]) / (1 + np.abs(Bm[both])))))
    VERDICT["qc_recompute_max_rel_diff"] = dmax
    if dmax > 1e-4: raise RuntimeError(f"recomputed qc_ features differ from features_dev.csv by {dmax}")
    y = S["ytr"]; u = np.array([S["usable"][f] for f in ids]); ec = np.array([f not in S["noclean"] for f in ids])
    fold = S["split"].set_index("file").loc[ids, "fold"].to_numpy(int); X = lambda c: D[c].to_numpy(float); nj = os.cpu_count()
    VERDICT["training_mean"] = S["mean_tr"]; VERDICT["training_median"] = float(np.median(y))
    VERDICT["final_counts"] = {"n": len(ids), "clean_eeg": int(ec.sum()), "ecg_usable": int(u.sum()), "both": int((u & ec).sum())}
    def saver(make):
        def fit(row):
            pickle.dump(make(row), open(S["save_to"], "wb")); return {"pred_by_id": {}}
        return fit
    run_final("A0", 0, saver(lambda row: {"kind": "const", "value": float(np.median(y))}), False)
    run_final("A1", 0, saver(lambda row: FM.fit_gpr({"ard": False, "matern_nu": 2.5, "target": "years"}, X(CS["QR"])[ec], y[ec], cols=CS["QR"])), False)
    run_final("A6r", 0, saver(lambda row: FM.fit_a6r([S["COV"][f] for f in ids], ec, y, fold)), False)
    sets = {"A1-G": (CS["QC"], ec), "A1-L": (CS["QC"], ec), "A2": (CS["H"] + CS["M"], u), "A3-G": (CS["QC"] + CS["H"] + CS["M"], u & ec), "A3-L": (CS["QC"] + CS["H"] + CS["M"], u & ec)}
    VERDICT["columns"] = {a_: len(c_) for a_, (c_, _) in sets.items()}
    for arm, (cs, m) in sets.items():
        for seed in (SEEDS if arm in LGBM else (0,)):
            fn = (lambda row, cs=cs, m=m, seed=seed: FM.fit_lgbm(row, X(cs)[m], y[m], seed, nj, cols=cs)) if arm in LGBM else (lambda row, cs=cs, m=m: FM.fit_gpr(row, X(cs)[m], y[m], cols=cs))
            run_final(arm, seed, saver(fn), False)
    elig = window_eligible(); VERDICT["window_eligible_dev"] = len(elig); ye = np.array([S["age"][f] for f in elig], float)
    for wn, (a_, b_) in WINDOWS.items():
        Dw, cw = FM.window_table(S["WIN"][wn], elig, FEATS, BIP_NAMES); SEL[f"A1-L-{wn}"] = SEL["A1-L"]
        for seed in SEEDS:
            run_final(f"A1-L-{wn}", seed, saver(lambda row, Dw=Dw, cw=cw, seed=seed: FM.fit_lgbm(row, Dw[cw].to_numpy(float), ye, seed, nj, cols=cw)), False, {"window": [a_, b_], "children": len(elig), "ids_sha256": hashlib.sha256(json.dumps(sorted(elig)).encode()).hexdigest()})
def window_eligible():
    """6.6: ten whole clean 30-s epochs inside every window (the same rule as 08a)."""
    return [f for f in S["train"] if all(int(((S["start"][f] >= a) & (S["start"][f] + EPOCH_S <= b)).sum()) >= 10 for a, b in WINDOWS.values())]
def _check_crossfit():
    """the split fit/predict code reproduces 07b's held-out fold-1 predictions of A1-L (LightGBM, seed 0) and A6r before any final fit."""
    op = os.path.join(ROOT, "prior_outputs", "crossfit", "oof_feat.csv")
    want = json.load(open(os.path.join(ROOT, "prior_outputs", "crossfit", "selection.json")))["inputs"]["feat"]
    if hashlib.sha256(open(op, "rb").read()).hexdigest() != want: raise RuntimeError("oof_feat.csv differs from the one 07c used")
    O = pd.read_csv(op, float_precision="round_trip").set_index("file")
    D, CS = FM.feature_table(S["F"], S["IQR"], FEATS, BIP_NAMES); ids = list(D.index); sp = S["split"].set_index("file")
    fold = sp.loc[ids, "fold"].to_numpy(int); y = np.array([S["age"][f] for f in ids]); ec = np.array([f not in S["noclean"] for f in ids]); u = np.array([S["usable"][f] for f in ids])
    held = sorted(f for f, k in zip(ids, fold) if k == 1)
    if sorted(O.index[O.fold == 1]) != held: raise RuntimeError("fold-1 children differ from oof_feat.csv")
    def cmp(name, m_tr, m_te, p):
        tid = [f for f, q in zip(ids, m_te) if q]; ref = O.loc[tid, name].to_numpy(float); p = np.asarray(p, float)
        if len(tid) == 0 or p.shape != ref.shape or not (np.isfinite(p).all() and np.isfinite(ref).all()): raise RuntimeError(f"{name}: replay vector invalid")
        return float(np.max(np.abs(p - ref)))
    XQ = D[CS["QC"]].to_numpy(float); XH = D[CS["H"] + CS["M"]].to_numpy(float); f1 = fold == 1
    d = {"A1-L": cmp("A1-L", ~f1 & ec, f1 & ec, FM.predict(FM.fit_lgbm(SEL["A1-L"]["row"], XQ[~f1 & ec], y[~f1 & ec], 0, os.cpu_count()), XQ[f1 & ec])),
         "A2": cmp("A2", ~f1 & u, f1 & u, FM.predict(FM.fit_gpr(SEL["A2"]["row"], XH[~f1 & u], y[~f1 & u]), XH[f1 & u]))}
    a6 = FM.fit_a6r([S["COV"][f] for f in ids], ~f1 & ec, y, fold, inner_folds=(2, 3, 4))
    d["A6r"] = cmp("A6r", ~f1 & ec, f1 & ec, FM.predict_a6r(a6, [S["COV"][f] for f, q in zip(ids, f1 & ec) if q]))
    VERDICT["reproduces_crossfit_fold1_max_abs_diff_y"] = d
    if not all(v <= 1e-6 for v in d.values()): raise RuntimeError(f"refactored feature code differs from the cross-fit: {d}")
def _drive():
    try: import lightgbm
    except ImportError: subprocess.run([sys.executable, "-m", "pip", "-q", "install", "lightgbm"], check=True)
    _check_crossfit(); _final_feat()
run_cell("8 Final feature fits", _drive)
'''
put(i8, drive_b)
cells[i8]["source"] = src(i8).replace("# 8 Cross-fit", "# 8 Final feature fits", 1).replace("run_src('8 Cross-fit'", "run_src('8 Final feature fits'").splitlines(keepends=True)
final_b = r'''# Final: every registered fit exists; fitted objects published with a hash manifest
def _cfinal():
    want = ["A0__s0", "A1__s0", "A6r__s0", "A1-G__s0", "A2__s0", "A3-G__s0"] + [f"{a}__s{s}" for a in LGBM for s in SEEDS] + [f"A1-L-{w}__s{s}" for w in WINDOWS for s in SEEDS]
    missing = [k for k in want if not os.path.exists(f"{TRIALS}/{k}.json")]; VERDICT["missing"] = missing
    if missing: VERDICT["status"] = "INCOMPLETE"; return
    os.makedirs(f"{B}/weights", exist_ok=True); man = {}
    for k in want:
        rec = json.load(open(f"{TRIALS}/{k}.json", encoding="utf-8")); wp = f"{TRIALS}/{rec['file']}"
        if _sha_file(wp) != rec["weights_sha256"]: raise CheckpointRefused(f"{wp} differs from its record")
        shutil.copyfile(wp, f"{B}/weights/{rec['file']}"); man[k] = {"file": rec["file"], "weights_sha256": rec["weights_sha256"], "id": rec["id"], "seconds": rec["seconds"]}
        manifest(f"final/weights/{rec['file']}", "Final", f"final Dev fit {k} (pickled fitted model; T predictions only in 08c)")
    man["_feat_models_sha256"] = FEAT_SHA; man["_training"] = {"mean": VERDICT.get("training_mean"), "median": VERDICT.get("training_median")}
    _atomic(f"{B}/weights_manifest_feat.json", json.dumps(_std_clean(man), indent=1)); manifest("final/weights_manifest_feat.json", "Final", "sha256 and identity of every final feature fit")
    VERDICT["weights_manifest_sha256"] = _sha_file(f"{B}/weights_manifest_feat.json"); VERDICT["status"] = "COMPLETE"
run_cell("Final", _cfinal)
write_verdict(); print("STATUS", VERDICT["status"], VERDICT.get("missing"))
if VERDICT["status"] != "COMPLETE": raise RuntimeError(f"final feature fits: {VERDICT['status']} (saved fits kept; rerun with --resume)")
'''.replace("FEAT_SHA", repr(FMSHA))
cells[-1]["source"] = final_b.splitlines(keepends=True)
CMDB = ("--input analysis_plan.md --input design/freeze/trial_rows.json --input design/freeze/FREEZE_MANIFEST.json "
        "--input outputs/g0/split.csv --input outputs/g0/features_dev.csv --input outputs/g0/subject_qc_dev.csv --input outputs/g0/oof_predictions_dev.csv --input outputs/crossfit/selection.json --input outputs/crossfit/oof_feat.csv "
        + " ".join(f"--input outputs/search/search_{s}.json" for s in ("feat", "eeg", "ecg", "tcn", "cbramod", "labram")))
cells[0]["source"] = ("# RUNTIME: CPU (standard) - do NOT pick a GPU, do NOT pick High-RAM\n\np5 HK1K benchmark: **final feature fits** on all 619 Dev children "
                      "(analysis_plan.md 6.3, 6.6), LightGBM seeds 0-4, fitted objects hashed. T signals are never read.\n\n"
                      f"Run: `node scripts/colab-run.mjs projects/project-2/p5-signal notebooks/{NAME} {CMDB} --hours 13`").splitlines(keepends=True)
for c in cells:
    if c["cell_type"] == "code":
        t = "".join(c["source"]); ast.parse(t)
        if "\n_SRC = " in t: ast.parse(ast.literal_eval(t.split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0]))
json.dump(nb, open("notebooks/" + NAME, "w", encoding="utf-8"), indent=1, ensure_ascii=False); print("wrote", NAME, len(cells), "cells")
