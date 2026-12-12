"""Builds notebooks 08c (freeze, then T extraction and one prediction per T child per arm; T4) and 08d (single scoring run; CPU).
analysis_plan.md 6.2-6.7, D5.1, D6; design/freeze/nb08_design.md. Run from the project folder:  python notebooks/build_08cd.py
08c base: the reviewed notebook 08a (same trainers, run in reload mode: no training step, weights from the 08a/08b manifests).
- FREEZE_T.json (hashes of plan, split, trial rows, selection, stack coefficients, residual quantiles, precision table, every weight
  file, feat_models.py and score_functions.py) is written before the first T file is opened; the T loader refuses to read without it.
- No age is read for any T child (split read without its age column); Dev ages only give the training mean and median (checked
  against the 08b manifest).
08d: reads FREEZE_T and pred_T (hashes checked), then the T ages, and runs score_functions.py once."""
import json, ast, hashlib, copy

def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:90]); return s.replace(a, b)
def lf_sha(p): return hashlib.sha256(open(p, "rb").read().replace(b"\r\n", b"\n")).hexdigest()
def raw_sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
P6 = json.load(open("design/freeze/PLAN_AFTER_D6.json"))
assert lf_sha("analysis_plan.md") == P6["plan_with_d6_sha256_lf"]
SELJ = lf_sha("outputs/crossfit/selection.json")
NMAN = raw_sha("outputs/final/weights_manifest_neural.json"); FMAN = raw_sha("outputs/final/weights_manifest_feat.json")
FMSRC = open("notebooks/feat_models.py", encoding="utf-8").read(); FMSHA = hashlib.sha256(FMSRC.replace("\r\n", "\n").encode()).hexdigest()
SCSHA = lf_sha("notebooks/score_functions.py")
man_n = json.load(open("outputs/final/weights_manifest_neural.json")); man_f = json.load(open("outputs/final/weights_manifest_feat.json"))
assert man_f["_feat_models_sha256"] == FMSHA, "feat_models.py changed since 08b"
for k, v in list(man_n.items()) + [(k, v) for k, v in man_f.items() if not k.startswith("_")]:
    assert raw_sha(f"outputs/final/weights/{v['file']}") == v["weights_sha256"], k
NWEIGHTS = len(man_n) + len([k for k in man_f if not k.startswith("_")])
import importlib.util as _iu
def d_template_sha(nb_path):
    """sha256 of the 08d code cells with the three pins set back to PENDING (the reviewed template)."""
    nb_ = json.load(open(nb_path, encoding="utf-8")); code = "\n".join("".join(c["source"]) for c in nb_["cells"] if c["cell_type"] == "code")
    code = re.sub(r'PIN_(FREEZE|PRED|REC) = "[^"]+"', lambda m: f'PIN_{m.group(1)} = "PENDING_08C"', code)
    return hashlib.sha256(code.replace("\r\n", "\n").encode()).hexdigest()
import re
import os as _os
D_TEMPLATE_SHA = open("notebooks/08d_template.sha256").read().strip() if _os.path.exists("notebooks/08d_template.sha256") else "MISSING"   # 08d template hash (two-pass build)

nb = json.load(open("notebooks/08a_hk1k_final_neural_T4.ipynb", encoding="utf-8")); NAME = "08c_hk1k_predict_T_T4.ipynb"
cells = nb["cells"]; nb_b = json.load(open("notebooks/08b_hk1k_final_feat_CPU.ipynb", encoding="utf-8"))
def src(i, cs=None): return "".join((cs or cells)[i]["source"])
def find(title, cs=None):
    cs = cs or cells; return next(i for i, c in enumerate(cs) if c["cell_type"] == "code" and "".join(c["source"]).startswith("# " + title))
def lit(i, cs=None): return ast.literal_eval(src(i, cs).split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0])
def put(i, new):
    s = src(i); cells[i]["source"] = (s.split("\n_SRC = ", 1)[0] + "\n_SRC = " + repr(new) + "\nrun_src(" + s.split("\nrun_src(", 1)[1]).splitlines(keepends=True)
def wrap(title, code): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": (f"# {title}\n_SRC = " + repr(code) + f"\nrun_src({title!r}, _SRC)\n").splitlines(keepends=True)}
def retitle(i, old, new):
    cells[i]["source"] = src(i).replace("# " + old, "# " + new, 1).replace(f"run_src({old!r}", f"run_src({new!r}").splitlines(keepends=True)

# 1. setup
s = src(1)
for a, b in [('EX = f"{ROOT}/data/edf_dev"', 'EX = f"{ROOT}/data/edf_T"'), ('TRIALS = f"{CK}/final"', 'TRIALS = f"{CK}/predT"'),
             ('SHARD = "final_neural"', 'SHARD = "pred_T"'), ('IMPL = "nb08a-v1"', 'IMPL = "nb08c-v1"'),
             ("08a_hk1k_final_neural_T4.ipynb", NAME), ('VERDICT_FILE = f"final/{SHARD}.json"', 'VERDICT_FILE = f"final/{SHARD}_run.json"'),
             ('f"final Dev fits, {SHARD}: status, recipes, seeds, weight hashes"', 'f"T predictions: freeze hash, counts, fallbacks, status (no ages)"'),
             ("final_verdict_latest", "predT_verdict_latest")]:
    s = rep(s, a, b)
cells[1]["source"] = s.splitlines(keepends=True)

# 2c. feature models (embedded, sha256 checked), right after the signal functions
cells.insert(find("2b Signal functions") + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": (
    "# 2c Feature models (notebooks/feat_models.py, embedded; sha256 checked)\nFEAT_MODELS_SRC = " + repr(FMSRC) +
    f'\nassert hashlib.sha256(FEAT_MODELS_SRC.encode()).hexdigest() == "{FMSHA}", "feat_models source differs"\n'
    "import types as _types\nFM = _types.ModuleType('feat_models'); exec(FEAT_MODELS_SRC, FM.__dict__)\n").splitlines(keepends=True)})

# 4. plan, split (no ages), download; no extraction here
c4 = lit(find("4 Plan, split, Dev extraction"))
i = c4.index('    with zipfile.ZipFile(S["edf_files.zip"]) as z:'); j = c4.index('    S["subjects"] = dev\n') + len('    S["subjects"] = dev\n')
c4 = c4[:i] + '''    with zipfile.ZipFile(S["edf_files.zip"]) as z:
        S["zip_base"] = {os.path.basename(i_.filename)[:-4]: i_.filename for i_ in z.infolist() if i_.filename.lower().endswith(".edf")}
    S["subjects"] = sorted(S["TEST"])
    if len(S["subjects"]) != 413 or not set(S["subjects"]) <= set(S["zip_base"]): raise RuntimeError("T set is not the registered 413 recordings")
''' + c4[j:]
c4 = rep(c4, "run_cell(\"4 Plan, split, Dev extraction\", _c4)", "run_cell(\"4 Plan, split, download\", _c4)")
put(find("4 Plan, split, Dev extraction"), c4); retitle(find("4 Plan, split, Dev extraction"), "4 Plan, split, Dev extraction", "4 Plan, split, download")

# 4c. FREEZE_T: written before any T file is opened
freeze = f'''D_TEMPLATE_SHA = "{D_TEMPLATE_SHA}"; NEURAL_MAN_SHA = "{NMAN}"; FEAT_MAN_SHA = "{FMAN}"; SEL_SHA = "{SELJ}"; SCORE_SHA = "{SCSHA}"; FEAT_SHA = "{FMSHA}"; N_WEIGHTS = {NWEIGHTS}
ROSTER = ["A0", "A1", "A1-G", "A1-L", "A2", "A3-G", "A3-L", "A6r", "A4b", "A5", "A6", "A7-CBraMod-frozen", "A7-CBraMod-ft",
          "A7-LaBraM-frozen", "A7-LaBraM-ft", "A8", "A8-Seq", "A9", "S_EEG", "S_all"]          # 6.6 rank roster; A4a not evaluated (decision 018)
def _cj(o): return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
def _cfreeze():
    pf = os.path.join(ROOT, "prior_outputs", "final")
    for fn, want in (("weights_manifest_neural.json", NEURAL_MAN_SHA), ("weights_manifest_feat.json", FEAT_MAN_SHA)):
        if _sha_file(os.path.join(pf, fn)) != want: raise RuntimeError(f"{{fn}} differs from the one this notebook was built for")
    mn = json.load(open(os.path.join(pf, "weights_manifest_neural.json"))); mf = json.load(open(os.path.join(pf, "weights_manifest_feat.json")))
    if mf["_feat_models_sha256"] != FEAT_SHA: raise RuntimeError("feat_models differs from 08b's")
    W = {{}}
    for k, v in list(mn.items()) + [(k, v) for k, v in mf.items() if not k.startswith("_")]:
        wp = os.path.join(pf, "weights", v["file"])
        if not os.path.isfile(wp) or _sha_file(wp) != v["weights_sha256"]: raise RuntimeError(f"weight file {{v['file']}} missing or changed")
        W[k] = {{"path": wp, "sha256": v["weights_sha256"], "meta": v.get("meta", {{}})}}
    if len(W) != N_WEIGHTS: raise RuntimeError(f"{{len(W)}} weight files, expected {{N_WEIGHTS}}")
    sp_ = os.path.join(ROOT, "prior_outputs", "crossfit", "selection.json")
    if hashlib.sha256(open(sp_, "rb").read().replace(bytes([13, 10]), bytes([10]))).hexdigest() != SEL_SHA: raise RuntimeError("selection.json differs")
    sel = json.load(open(sp_)); scp = os.path.join(ROOT, "notebooks", "score_functions.py")
    if not os.path.isfile(scp) or hashlib.sha256(open(scp, "rb").read().replace(bytes([13, 10]), bytes([10]))).hexdigest() != SCORE_SHA: raise RuntimeError("score_functions.py missing or changed (--input notebooks/score_functions.py)")
    S["wman"] = W; S["train_mean"] = mf["_training"]["mean"]; S["train_median"] = mf["_training"]["median"]; S["sel07"] = sel
    fz = {{"plan_sha256_lf": PLAN_SHA256, "split_sha256": SPLIT_SHA,
          "trial_rows_sha256_lf": TRIALS_SHA256, "selection_sha256_lf": SEL_SHA, "weights_manifest_neural_sha256": NEURAL_MAN_SHA,
          "weights_manifest_feat_sha256": FEAT_MAN_SHA, "feat_models_sha256": FEAT_SHA, "score_functions_sha256_lf": SCORE_SHA, "score_notebook_template_sha256": D_TEMPLATE_SHA,
          "weights": {{k: v["sha256"] for k, v in sorted(W.items())}}, "selected": sel["selected"], "contrasts": sel["contrasts"],
          "stack_coefficients": sel["stack_coefficients"], "stack_coefficients_sha256": _cj(sel["stack_coefficients"]),
          "residual_quantiles_10_90": sel["residual_quantiles_10_90"], "residual_quantiles_sha256": _cj(sel["residual_quantiles_10_90"]),
          "precision_table_sha256": _cj(sel["precision_table"]), "rank_roster": ROSTER, "not_evaluated": sel["not_evaluated"],
          "training_mean": S["train_mean"], "training_median": S["train_median"], "notebook": NOTEBOOK, "impl": IMPL}}
    fp = f"{{B}}/FREEZE_T.json"; ck = f"{{TRIALS}}/FREEZE_T.json"            # checkpoints/ survives a --resume; outputs/ does not
    txt = json.dumps(_std_clean(fz), indent=1, sort_keys=True)  # deterministic: the same frozen inputs always give the same bytes and hash
    if os.path.exists(ck) and open(ck, encoding="utf-8").read() != txt: raise RuntimeError("checkpointed FREEZE_T differs from the frozen inputs")
    if not os.path.exists(ck): _atomic(ck, txt)
    shutil.copyfile(ck, fp)
    fh = _sha_file(fp)
    import re as _re, pandas as _pd
    _sp = _pd.read_csv(os.path.join(ROOT, "prior_outputs", "g0", "split.csv"), usecols=["file", "set"]); T_ALL = sorted(_sp.file[_sp.set == "T"]); T_SET = set(T_ALL)
    for q in sorted(x for x in os.listdir(TRIALS) if x.endswith(".json") and x != "FREEZE_T.json"):     # saved predictions checked before any T read
        r_ = json.load(open(f"{{TRIALS}}/{{q}}", encoding="utf-8")); key_ = q[:-5]; ids_ = r_.get("ids")
        if r_.get("freeze") != fh: raise RuntimeError(f"saved prediction {{q}} was made under another freeze")
        if key_ not in W or r_.get("weights_sha256") != W[key_]["sha256"]: raise RuntimeError(f"saved prediction {{q}} names another fit or weight file")
        pv_ = r_.get("pred")
        if not isinstance(pv_, list) or not all(type(x) in (int, float) and math.isfinite(x) for x in pv_): raise RuntimeError(f"saved prediction {{q}}: values are not finite numbers")
        if (not isinstance(ids_, list) or len(set(ids_)) != len(ids_) or not set(ids_) <= T_SET or len(r_.get("pred", [])) != len(ids_)
                or hashlib.sha256(json.dumps(ids_).encode()).hexdigest() != r_.get("ids_sha256")): raise RuntimeError(f"saved prediction {{q}}: child IDs invalid")
        if _re.search(r"-w[0-9]+_[0-9]+__s", q) is None and ids_ != T_ALL: raise RuntimeError(f"saved prediction {{q}} is not on the full T cohort")
    S["freeze_sha"] = fh; VERDICT["freeze_T_sha256"] = fh; VERDICT["freeze_T_verified_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    manifest("final/FREEZE_T.json", "4c Freeze", "hashes of every frozen input, written before any T signal was opened")
def t_open_ok():
    """the T loader may run only after FREEZE_T.json exists with the hash recorded in this run."""
    fp = f"{{B}}/FREEZE_T.json"
    if not S.get("freeze_sha") or not os.path.exists(fp) or _sha_file(fp) != S["freeze_sha"]: raise RuntimeError("refusing to open a T file before FREEZE_T")
    return True
def _cext():
    t_open_ok()
    with zipfile.ZipFile(S["edf_files.zip"]) as z:
        need_x = sum(z.getinfo(S["zip_base"][f]).file_size for f in S["subjects"] if not os.path.exists(os.path.join(EX, S["zip_base"][f])))
        disk_check(need_x + 1e9, f"before T extraction ({{need_x / 1e9:.2f}} GB + 1 GB)"); S["path"] = {{}}
        for f in S["subjects"]:
            assert_dev(f, S["TEST"], S["DEV"])                 # the guard with the roles swapped: T members only
            p = os.path.join(EX, S["zip_base"][f])
            if not os.path.exists(p): z.extract(S["zip_base"][f], EX)
            S["path"][f] = p
'''
k4 = find("4 Plan, split, download")
cells.insert(k4 + 1, wrap("4c Freeze", freeze + 'run_cell("4c Freeze", _cfreeze)\n'))
cells.insert(k4 + 2, wrap("4d T extraction", 'run_cell("4d T extraction", _cext)\n'))
_c7b = cells.pop(find("7b Selected recipes")); cells.insert(find("4d T extraction"), _c7b)      # search verdicts, D6, selection checked before T opens
# the extraction function lives in the freeze cell's source; the 4d cell only calls it

# 5. cache: 08b's cache cell (IQR, covariances, window and full-record qc blocks) with every array on; G0 features per child; T only
i5a = find("5 Cache"); c5 = lit(find("5 Cache", nb_b["cells"]), nb_b["cells"])
for a, b in [("NEED_E64 = NEED_ECG = NEED_E200 = NEEDS_GPU; NEED_IQR = not NEEDS_GPU", "NEED_E64 = NEED_ECG = NEED_E200 = NEED_IQR = True"),
             ('    out = {"clean": clean, "period": np.array([p for _, p, _ in w])}\n',
              '    out = {"clean": clean, "period": np.array([p for _, p, _ in w])}\n'
              '    F_, info_, _ = extract_from_arrays(eeg, ecg)                # notebook 03 features (G0 columns), same code as for Dev\n'
              '    out["g0"] = np.array(json.dumps({"F": {k_: (None if not np.isfinite(v_) else float(v_)) for k_, v_ in F_.items()}, "info": _std_clean(info_)}))\n'),
             ('    eeg, ecg = load_edf(f, path, dev, test)\n', '    t_open_ok(); eeg, ecg = load_edf(f, path, dev, test)\n'),
             ('delayed(prep_subject)(f, S["path"][f], S["DEV"], S["TEST"], CACHE)', 'delayed(prep_subject)(f, S["path"][f], S["TEST"], S["DEV"], CACHE)'),
             ('    S["period"] = {}\n', '    S["period"] = {}; S["G0"] = {}\n'),
             ('            S["period"][f] = z["period"][c]\n', '            S["period"][f] = z["period"][c]; S["G0"][f] = json.loads(str(z["g0"]))\n')]:
    c5 = rep(c5, a, b)
c5 = rep(c5, '    t = time.time(); disk_check(14e9 if NEED_E200 else 3e9, "before cache")\n', '    t_open_ok(); t = time.time(); disk_check(14e9 if NEED_E200 else 3e9, "before cache")\n')
put(i5a, c5)

# 6. T table: G0 features + difference columns (as notebook 03), ECG usability, no ages
c6 = r'''def _c6():
    sp = S["split"].set_index("file"); ids = sorted(S["subjects"])
    rows = []
    for f in ids:
        g = S["G0"][f]; r = {k: (np.nan if v is None else v) for k, v in g["F"].items()}; r["file"] = f; r["ecg_usable"] = bool(g["info"]["ecg_usable"]); rows.append(r)
    F = FM.g0_diffs(pd.DataFrame(rows).set_index("file"), REGIONS, FEATS)
    S["fold0"] = ids; S["train"] = []; S["F"] = F.loc[ids]; S["usable"] = S["F"].ecg_usable.astype(bool).to_dict()
    dis = sorted(f for f in S["usable_d1"] if S["usable_d1"][f] != S["usable"][f]); VERDICT["ecg_usability_disagreements"] = dis
    if dis: raise RuntimeError(f"tachogram D1 usability disagrees with the G0 extraction for {len(dis)} T children")
    dev_ages = np.array(list(S["dev_age"].values()), float)
    if len(dev_ages) != 619 or abs(dev_ages.mean() - S["train_mean"]) > 1e-12 or abs(float(np.median(dev_ages)) - S["train_median"]) > 1e-12:
        raise RuntimeError("Dev training mean/median differ from the 08b manifest")
    S["age"] = dict(S["dev_age"]); S["ytr"] = np.zeros(0); S["mean_tr"] = S["train_mean"]
    S["noclean"] = {f for f, (s0, k) in S["idx"].items() if k == 0}
    VERDICT["n_T"] = len(ids); VERDICT["ecg_unusable_T"] = int(sum(not S["usable"][f] for f in ids)); VERDICT["no_clean_eeg_T"] = int(sum(f in S["noclean"] for f in ids))
    VERDICT["qc_T_by_sex_band"] = {f"{b}|{x}": {"n": int(((sp.loc[ids, "band"] == b) & (sp.loc[ids, "sex"] == x)).sum()),
                                                "ecg_usable": int(sum(S["usable"][f] for f in ids if sp.loc[f, "band"] == b and sp.loc[f, "sex"] == x)),
                                                "clean_eeg": int(sum(f not in S["noclean"] for f in ids if sp.loc[f, "band"] == b and sp.loc[f, "sex"] == x))}
                                   for b in sorted(sp.band.unique()) for x in sorted(sp.sex.unique())}
    Q = pd.DataFrame([dict(S["G0"][f]["info"], file=f) for f in ids]); Q.to_csv(f"{B}/subject_qc_T.csv", index=False)
    manifest("final/subject_qc_T.csv", "6 T table", "T per-recording QC (duration, epochs, masked epochs, R peaks, valid RR, ECG usable); no ages")
    if len(ids) != 413: raise RuntimeError(f"{len(ids)} T children, registered 413")
run_cell("6 T table", _c6)
'''
put(find("6 Folds and labels"), c6); retitle(find("6 Folds and labels"), "6 Folds and labels", "6 T table")

# 7. runner: reload and predict (no training step)
r = lit(find("7 Cross-fit runner"))
i = r.index("SEEDS = (0, 1, 2, 3, 4)"); j = r.index("def upstream(arm):")
r = r[:i] + r'''SEEDS = (0, 1, 2, 3, 4)
PRED = {}
def run_pred(arm, seed, fit_row, neural, extra=None):
    """one prediction per T child from the frozen fit `arm`/`seed` (weights verified in FREEZE_T); saved per fit for --resume."""
    key = f"{arm}__s{seed}"; w = S["wman"][key]; p = f"{TRIALS}/{key}.json"; ids_sha = hashlib.sha256(json.dumps(S["fold0"]).encode()).hexdigest()
    if os.path.exists(p):
        rec = json.load(open(p, encoding="utf-8"))
        if rec.get("weights_sha256") != w["sha256"] or rec.get("ids_sha256") != ids_sha or rec.get("ids") != list(S["fold0"]) or rec.get("freeze") != S["freeze_sha"]: raise CheckpointRefused(f"{p} refused")
        pv = rec.get("pred")
        if not isinstance(pv, list) or not all(type(x) in (int, float) and math.isfinite(x) for x in pv): raise CheckpointRefused(f"{p}: values are not finite numbers")
        vec = np.array(pv, float)
    else:
        if _sha_file(w["path"]) != w["sha256"]: raise RuntimeError(f"{key}: weights changed since FREEZE_T")
        row = dict(SEL[arm]["row"]); row["_load"] = w["path"]
        if neural: row["_stop"] = SEL[arm]["pass"]
        S["seed"] = seed; t = time.monotonic()
        try: out = fit_row(row)
        finally: S["seed"] = 0
        pr = out["pred_by_id"]
        if set(pr) != set(S["fold0"]): raise ValueError(f"{key}: prediction IDs differ from the T set")
        if neural and out.get("passes_run") != SEL[arm]["pass"]: raise ValueError(f"{key}: reload stopped at pass {out.get('passes_run')}, selected {SEL[arm]['pass']}")
        vec = np.array([pr[f] for f in S["fold0"]], float)
        if not np.isfinite(vec).all(): raise ValueError(f"{key}: non-finite T prediction (a scoring failure, 6.4)")
        _atomic(p, json.dumps({"weights_sha256": w["sha256"], "ids_sha256": ids_sha, "ids": list(S["fold0"]), "freeze": S["freeze_sha"], "pred": vec.tolist(), "seconds": round(time.monotonic() - t, 1)}))
    if vec.shape != (len(S["fold0"]),) or not np.isfinite(vec).all(): raise ValueError(f"{key}: invalid T vector")
    PRED[key] = vec; S["sel_pred"][arm] = vec; VERDICT["fits"][key] = "ok"; return True
def run_arm(arm, fit_row, neural, ctx=None): return run_pred(arm, S["seed_now"], fit_row, neural, ctx)
''' + r[j:]
put(find("7 Cross-fit runner"), r); retitle(find("7 Cross-fit runner"), "7 Cross-fit runner", "7 Prediction runner")

# 9b: the save/reload self-test ran in 08a (max difference 0.0); it needs held-out labels, which 08c never has
k9b = find("9b Self-tests"); put(k9b, 'NOTES.append("9b self-tests not repeated: they need held-out labels; 08a showed save/reload parity (max difference 0.0)")\n')

# 10. A9 ECG scale from the frozen fit's record (no training epochs here)
c10 = lit(find("10 Scratch arms"))
i = c10.index("        sd_e, sd_c = [], []\n"); j = c10.index('        VERDICT["A9_ecg_scale"] = k_ecg\n')
c10 = c10[:i] + '''        k_ecg = float(S["wman"][f"A9__s{S['seed_now']}"]["meta"]["A9_ecg_scale"])             # the scale fitted on Dev epochs (08a)
        if not (math.isfinite(k_ecg) and k_ecg > 0): raise RuntimeError("A9 ECG scale missing from the frozen record")
''' + c10[j:]
put(find("10 Scratch arms"), c10)

# 12. driver: frozen A7 (both references), seeds x neural arms, windows, feature arms, stacks
drive = r'''FROZEN_REFS = ("recorded", "average")
WINDOWS = {"w0_300": (0, 300), "w300_600": (300, 600), "w150_450": (150, 450)}
def window_eligible():
    """6.6, applied within T: ten whole clean 30-s epochs inside every window."""
    return [f for f in S["fold0"] if all(int(((S["start"][f] >= a) & (S["start"][f] + EPOCH_S <= b)).sum()) >= 10 for a, b in WINDOWS.values())]
def frozen_embed(name, m, ids, ref):
    """as 08a: pre mean ++ post mean ++ post - pre ++ epoch IQR per child (800 values); 'average' subtracts the 19-channel mean."""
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
def _frozen_T():
    import joblib
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "timm", "huggingface_hub"], check=True)
    ids = S["fold0"]; ec = np.array([f not in S["noclean"] for f in ids]); mean_fb = {f: S["mean_tr"] for f in ids}
    for name, load in (("CBraMod", load_cbramod), ("LaBraM", load_labram)):
        m = load()[0].to(DEV_T).eval()
        for ref in FROZEN_REFS:
            arm = f"A7-{name}-frozen-{ref}"; SEL[arm] = SEL[f"A7-{name}-frozen"]
            def fit(row, name=name, ref=ref):
                est = joblib.load(row["_load"]); X = frozen_embed(name, m, [f for f, q in zip(ids, ec) if q], ref)
                return {"pred_by_id": dict(zip(ids, assemble([f for f, q in zip(ids, ec) if q], est.predict(X), mean_fb).tolist()))}
            run_pred(arm, 0, fit, False)
        del m; torch.cuda.empty_cache()
def _windows_T():
    """A5 window variants on the T children eligible in all three windows (paired evaluation set)."""
    elig = window_eligible(); VERDICT["window_eligible_T"] = len(elig); S["window_elig_T"] = elig
    full_idx = dict(S["idx"]); full_f0 = list(S["fold0"]); e64 = lambda sl: np.asarray(S["E64"][sl], np.float32)
    try:
        S["fold0"] = elig
        for wn, (a, b) in WINDOWS.items():
            arm = f"A5-{wn}"; SEL[arm] = SEL["A5"]
            for f in elig:
                s0, k = full_idx[f]; st = S["start"][f]; sel = np.flatnonzero((st >= a) & (st + EPOCH_S <= b))
                if len(sel) < 10 or not np.array_equal(sel, np.arange(sel[0], sel[0] + len(sel))): raise RuntimeError(f"{f}: window epochs not contiguous")
                S["idx"][f] = (s0 + int(sel[0]), int(len(sel)))
            for seed in SEEDS:
                run_pred(arm, seed, seeded(lambda row: fit_seq(ResNNSeq(18, 6), seq_getter(e64), [], np.zeros(0), elig, {f: S["mean_tr"] for f in elig}, row,
                                                               S["rows"]["A5"]["cap"], FS_EEG, row["lr"], row["weight_decay"])), True)
            S["idx"] = dict(full_idx)
    finally:
        S["idx"] = dict(full_idx); S["fold0"] = full_f0
def _feat_T():
    """feature arms (08b objects) with the 6.7 fallbacks; LightGBM arms per seed."""
    import pickle
    D, CS = FM.feature_table(S["F"], S["IQR"], FEATS, BIP_NAMES); ids = list(D.index)
    if ids != S["fold0"]: raise RuntimeError("T feature table order differs")
    ec = np.array([f not in S["noclean"] for f in ids]); u = np.array([S["usable"][f] for f in ids]); mean = S["mean_tr"]
    def obj(key): return pickle.load(open(S["wman"][key]["path"], "rb"))
    def put_(arm, seed, vec):
        key = f"{arm}__s{seed}"; vec = np.asarray(vec, float)
        if _sha_file(S["wman"][key]["path"]) != S["wman"][key]["sha256"]: raise RuntimeError(f"{key} changed")
        if vec.shape != (len(ids),) or not np.isfinite(vec).all(): raise ValueError(f"{key}: invalid T vector")
        PRED[key] = vec; VERDICT["fits"][key] = "ok"
    def masked(pred_rows, m, fb):
        v = np.array(fb, float).copy(); v[m] = pred_rows; return v
    put_("A0", 0, FM.predict_df(obj("A0__s0"), D))
    put_("A1", 0, masked(FM.predict_df(obj("A1__s0"), D[ec]), ec, np.full(len(ids), mean)))
    put_("A6r", 0, masked(FM.predict_a6r(obj("A6r__s0"), [S["COV"][f] for f, q in zip(ids, ec) if q]), ec, np.full(len(ids), mean)))
    put_("A1-G", 0, masked(FM.predict_df(obj("A1-G__s0"), D[ec]), ec, np.full(len(ids), mean)))
    put_("A2", 0, masked(FM.predict_df(obj("A2__s0"), D[u]), u, np.full(len(ids), mean)))
    a1g = PRED["A1-G__s0"]; m3 = u & ec
    put_("A3-G", 0, masked(FM.predict_df(obj("A3-G__s0"), D[m3]), m3, np.where(ec, a1g, mean)))
    for seed in SEEDS:
        put_("A1-L", seed, masked(FM.predict_df(obj(f"A1-L__s{seed}"), D[ec]), ec, np.full(len(ids), mean)))
        put_("A3-L", seed, masked(FM.predict_df(obj(f"A3-L__s{seed}"), D[m3]), m3, np.where(ec, PRED[f"A1-L__s{seed}"], mean)))
    elig = S["window_elig_T"]
    for wn in WINDOWS:
        Dw, cw = FM.window_table(S["WIN"][wn], elig, FEATS, BIP_NAMES)
        for seed in SEEDS:
            key = f"A1-L-{wn}__s{seed}"; v = FM.predict_df(obj(key), Dw)
            if v.shape != (len(elig),) or not np.isfinite(v).all(): raise ValueError(f"{key}: invalid window vector")
            PRED[key] = v; VERDICT["fits"][key] = "ok"
    n_ = len(ids); nce = int((~ec).sum()); eu = int((ec & ~u).sum())
    VERDICT["fallbacks_T"] = {"n": n_, "no_clean_eeg": nce, "ecg_unusable": int((~u).sum()),
        "per_arm": {**{a: {"training_mean_no_clean_eeg": nce, "n": n_} for a in ("A1", "A1-G", "A1-L", "A6r", "A4b", "A5", "A6", "A7-CBraMod-frozen", "A7-CBraMod-ft", "A7-LaBraM-frozen", "A7-LaBraM-ft", "S_EEG")},
                    **{a: {"training_mean_ecg_unusable": int((~u).sum()), "n": n_} for a in ("A2", "A8", "A8-Seq")},
                    "A3-G": {"training_mean_no_clean_eeg": nce, "returns_A1-G_ecg_unusable": eu, "n": n_}, "A3-L": {"training_mean_no_clean_eeg": nce, "returns_A1-L_ecg_unusable": eu, "n": n_},
                    "A9": {"training_mean_no_clean_eeg": nce, "returns_A5_ecg_unusable": eu, "n": n_}, "S_all": {"training_mean_no_clean_eeg": nce, "returns_S_EEG_ecg_unusable": eu, "n": n_},
                    "A0": {"training_median_all": n_, "n": n_}}}
def _drive():
    global SHARD, ARMS
    name = SHARD; S["sel_pred"] = {}; VERDICT.setdefault("fits", {})
    try:
        _frozen_T()
        for seed in SEEDS:
            S["seed_now"] = seed; S["sel_pred"] = {}
            for s, arms in (("eeg", ["A4b", "A5"]), ("ecg", ["A8", "A8-Seq", "A9"]), ("tcn", ["A6"]), ("cbramod", ["A7-CBraMod-ft"]), ("labram", ["A7-LaBraM-ft"])):
                SHARD, ARMS = s, arms; (_c10 if s in ("eeg", "ecg", "tcn") else _c11)()
        SHARD = name; _windows_T(); _feat_T()
    finally:
        SHARD = name
run_cell("12 T predictions", _drive)
'''
put(find("12 Final fits"), drive); retitle(find("12 Final fits"), "12 Final fits", "12 T predictions")

final = r'''# Final: seed means, stacks, one prediction per T child per arm; pred_T.csv hashed before any outcome is joined
STOCH = ["A4b", "A5", "A6", "A8", "A8-Seq", "A9", "A7-CBraMod-ft", "A7-LaBraM-ft", "A1-L", "A3-L"]
DET = ["A0", "A1", "A1-G", "A2", "A3-G", "A6r", "A7-CBraMod-frozen-recorded", "A7-CBraMod-frozen-average", "A7-LaBraM-frozen-recorded", "A7-LaBraM-frozen-average"]
def _cfinal():
    if S["failed"]: return
    want = [f"{a}__s{s}" for a in STOCH for s in SEEDS] + [f"{a}__s0" for a in DET] + [f"{p}-{w}__s{s}" for p in ("A5", "A1-L") for w in WINDOWS for s in SEEDS]
    missing = [k for k in want if k not in PRED]; VERDICT["missing"] = missing
    if missing: VERDICT["status"] = "INCOMPLETE"; return
    ids = S["fold0"]; P = pd.DataFrame(index=pd.Index(ids, name="file"))
    for a in STOCH:
        for s in SEEDS: P[f"{a}__s{s}"] = PRED[f"{a}__s{s}"]
        P[a] = np.mean([PRED[f"{a}__s{s}"] for s in SEEDS], 0)              # 6.3: seed predictions averaged in years
    for a in DET: P[a] = PRED[f"{a}__s0"]
    P["A7-CBraMod-frozen"] = P["A7-CBraMod-frozen-recorded"]; P["A7-LaBraM-frozen"] = P["A7-LaBraM-frozen-recorded"]    # primary input = recorded reference
    ec = np.array([f not in S["noclean"] for f in ids]); u = np.array([S["usable"][f] for f in ids]); sc = S["sel07"]["stack_coefficients"]
    def stack(name):
        c = sc[name]; return np.column_stack([P[k].to_numpy() for k in c["columns"]]) @ np.asarray(c["weights"], float) + float(c["intercept"])
    se = np.where(ec, stack("S_EEG"), S["mean_tr"]); sa = np.where(ec & u, stack("S_all"), se)
    P["S_EEG"] = se; P["S_all"] = sa
    elig = S["window_elig_T"]
    for p in ("A5", "A1-L"):
        for w in WINDOWS:
            col = np.full(len(ids), np.nan); pos = [ids.index(f) for f in elig]
            col[pos] = np.mean([PRED[f"{p}-{w}__s{s}"] for s in SEEDS], 0); P[f"{p}-{w}"] = col
    P["window_eligible"] = [f in set(elig) for f in ids]
    bad = [a for a in ROSTER if a not in P or not np.isfinite(P[a].to_numpy()).all()]
    if bad: raise RuntimeError(f"incomplete T prediction vectors (scoring failure, 6.4): {bad}")
    P.to_csv(f"{B}/pred_T.csv", float_format="%.17g"); ph = _sha_file(f"{B}/pred_T.csv")
    rec = {"freeze_T_sha256": S["freeze_sha"], "pred_T_sha256": ph, "n": len(ids), "columns": list(P.columns), "roster": ROSTER,
           "window_eligible_T": len(elig), "fallbacks_T": VERDICT.get("fallbacks_T"), "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    _atomic(f"{B}/pred_T_record.json", json.dumps(_std_clean(rec), indent=1))
    manifest("final/pred_T.csv", "Final", "one prediction per T child per arm (seed means, stacks, window and reference variants, per-seed columns); no ages")
    manifest("final/pred_T_record.json", "Final", "pred_T.csv sha256 and the FREEZE_T hash it was made under")
    VERDICT["pred_T_sha256"] = ph; VERDICT["status"] = "COMPLETE"
run_cell("Final", _cfinal)
write_verdict(); print("STATUS", VERDICT["status"], VERDICT.get("missing"))
if VERDICT["status"] != "COMPLETE": raise RuntimeError(f"T predictions: {VERDICT['status']} (saved predictions kept; rerun with --resume)")
'''
cells[-1]["source"] = final.splitlines(keepends=True)
CMDC = ("--gpu T4 --input analysis_plan.md --input design/freeze/D6_full_schedule.md --input design/freeze/trial_rows.json --input design/freeze/FREEZE_MANIFEST.json "
        "--input notebooks/score_functions.py --input outputs/g0/split.csv --input outputs/g0/features_dev.csv --input outputs/g0/subject_qc_dev.csv "
        "--input outputs/g0/oof_predictions_dev.csv --input outputs/crossfit/selection.json --input outputs/final/weights_manifest_neural.json "
        "--input outputs/final/weights_manifest_feat.json --input outputs/final/weights "
        + " ".join(f"--input outputs/search/search_{s}.json" for s in ("feat", "eeg", "ecg", "tcn", "cbramod", "labram")))
cells[0]["source"] = ("# RUNTIME: GPU T4 (standard RAM) - do NOT pick L4/A100, do NOT pick High-RAM\n\np5 HK1K benchmark: **freeze, then one prediction per test child per arm** "
                      "(analysis_plan.md 6.2-6.7). FREEZE_T.json is written before any test signal is opened. No age is read for any test child.\n\n"
                      f"Run: `node scripts/colab-run.mjs projects/project-2/p5-signal notebooks/{NAME} {CMDC} --hours 6`").splitlines(keepends=True)
for c in cells:
    if c["cell_type"] == "code":
        t = "".join(c["source"]); ast.parse(t)
        if "\n_SRC = " in t: ast.parse(ast.literal_eval(t.split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0]))
json.dump(nb, open("notebooks/" + NAME, "w", encoding="utf-8"), indent=1, ensure_ascii=False); print("wrote", NAME, len(cells), "cells")

# ===================== 08d: single scoring run (CPU) =====================
import os
NAME_D = "08d_hk1k_score_T_CPU.ipynb"
REC = "outputs/final/pred_T_record.json"
if os.path.exists(REC):
    rj = json.load(open(REC)); PIN_FREEZE, PIN_PRED, PIN_REC = rj["freeze_T_sha256"], rj["pred_T_sha256"], raw_sha(REC)
    assert raw_sha("outputs/final/pred_T.csv") == PIN_PRED and raw_sha("outputs/final/FREEZE_T.json") == PIN_FREEZE
    assert json.load(open("outputs/final/FREEZE_T.json"))["score_notebook_template_sha256"] == open("notebooks/08d_template.sha256").read().strip()
else:
    PIN_FREEZE = PIN_PRED = PIN_REC = "PENDING_08C"            # rebuilt with the real hashes after 08c; the notebook refuses PENDING
WIN_DEV = json.load(open("outputs/final/final_neural.json"))["window_eligible_dev"]
_wn = json.load(open("outputs/final/weights_manifest_neural.json")); _wf = json.load(open("outputs/final/weights_manifest_feat.json"))
assert WIN_DEV == json.load(open("outputs/final/final_feat.json"))["window_eligible_dev"]
assert {(_wn[f"A5-{w}__s{k}"]["id"]["extra"]["children"]) for w in ("w0_300", "w300_600", "w150_450") for k in range(5)} | \
       {(_wf[f"A1-L-{w}__s{k}"]["id"]["extra"]["children"]) for w in ("w0_300", "w300_600", "w150_450") for k in range(5)} == {WIN_DEV}, "window cohort sizes differ"
assert len({_wn[f"A5-{w}__s{k}"]["id"]["extra"]["ids_sha256"] for w in ("w0_300", "w300_600", "w150_450") for k in range(5)} |
           {_wf[f"A1-L-{w}__s{k}"]["id"]["extra"]["ids_sha256"] for w in ("w0_300", "w300_600", "w150_450") for k in range(5)}) == 1, "A5 and A1-L window cohorts differ"
SPLIT_FULL_SHA = "9832002a73957e74da99500f4823d5dbf008a218db6cd652ff85cd392782e7a3"
setup_d = f'''# 1. Setup (standard library only)
import os, sys, json, time, math, hashlib, platform, datetime, traceback, shutil
ROOT = os.environ.get("PAPER_ROOT", "/content/p5"); OUT = f"{{ROOT}}/outputs"; B = f"{{OUT}}/final"; os.makedirs(B, exist_ok=True)
NOTEBOOK = "{NAME_D}"; MANIFEST = f"{{OUT}}/MANIFEST.md"; VERDICT_FILE = "final/score_T_run.json"
PLAN_SHA256 = "{P6['plan_with_d6_sha256_lf']}"; SPLIT_SHA = "{SPLIT_FULL_SHA}"; PIN_FREEZE = "{PIN_FREEZE}"; PIN_PRED = "{PIN_PRED}"; PIN_REC = "{PIN_REC}"; WIN_DEV = {WIN_DEV}
LEDGER = f"{{ROOT}}/design/freeze/score_attempts.json"       # 6: attempts registered locally before launch (launch_08d.py)
S = {{"failed": None, "errors": []}}; NOTES = []; T0 = time.time()
VERDICT = {{"notebook": NOTEBOOK, "status": "RUNNING", "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "errors": S["errors"], "notes": NOTES,
           "env": {{"python": platform.python_version()}}}}
def manifest(fname, cell, desc):
    rows = {{}}
    if os.path.exists(MANIFEST):
        for line in open(MANIFEST, encoding="utf-8").read().splitlines()[2:]:
            if line.startswith("| "): rows[line.split("|")[1].strip()] = line
    rows[fname] = f"| {{fname}} | {{NOTEBOOK}} | {{cell}} | {{desc}} |"
    with open(MANIFEST, "w", encoding="utf-8") as f: f.write("| file | notebook | cell | description |\\n|---|---|---|---|\\n" + "\\n".join(rows.values()) + "\\n")
def _std_clean(o):
    if isinstance(o, dict): return {{str(k): _std_clean(v) for k, v in o.items()}}
    if isinstance(o, (list, tuple, set, frozenset)): return [_std_clean(v) for v in o]
    if isinstance(o, bool) or o is None or isinstance(o, (str, int)): return o
    if isinstance(o, float): return o if math.isfinite(o) else (None if math.isnan(o) else ("+inf" if o > 0 else "-inf"))   # unbounded stays distinguishable from missing
    if hasattr(o, "tolist"): return _std_clean(o.tolist())
    if hasattr(o, "item"): return _std_clean(o.item())
    return str(o)
def _atomic(path, text):
    with open(path + ".tmp", "w", encoding="utf-8") as f: f.write(text)
    os.replace(path + ".tmp", path)
def write_verdict():
    VERDICT["elapsed_s"] = round(time.time() - T0, 1)
    if S["failed"]: VERDICT["status"] = "FAILED at " + S["failed"]
    _atomic(f"{{OUT}}/{{VERDICT_FILE}}", json.dumps(_std_clean(VERDICT), indent=2, allow_nan=False)); manifest(VERDICT_FILE, "every cell", "scoring run status")
def run_cell(name, fn):
    if S["failed"]: print("SKIPPED", name); write_verdict(); return
    try: fn(); print("done", name, f"{{time.time() - T0:.0f}}s")
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt): raise
        S["failed"] = name; S["errors"].append({{"cell": name, "error": repr(e), "traceback": traceback.format_exc()[-4000:]}}); print("FAILED", name, repr(e))
    write_verdict()
def sha_lf(p): return hashlib.sha256(open(p, "rb").read().replace(bytes([13, 10]), bytes([10]))).hexdigest()
def sha_raw(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
write_verdict()
'''
load_d = r'''# 2. Frozen inputs, then the T ages (first and only read of T outcomes)
import numpy as np, pandas as pd
NB_SELF = "08d_hk1k_score_T_CPU.ipynb"                       # run_job.py executes the uploaded copy at ROOT/<basename>
def _tsha(p_):
    """sha256 of this notebook's code cells with the three pins reset (same rule as build_08cd.d_template_sha)."""
    import re as _re, hashlib as _hl
    nb_ = json.load(open(p_, encoding="utf-8")); code = "\n".join("".join(c["source"]) for c in nb_["cells"] if c["cell_type"] == "code")
    code = _re.sub(r'PIN_(FREEZE|PRED|REC) = "[^"]+"', lambda m: f'PIN_{m.group(1)} = "PENDING_08C"', code)
    return _hl.sha256(code.replace("\r\n", "\n").encode()).hexdigest()
def _c2():
    if "PENDING" in PIN_FREEZE: raise RuntimeError("08d was built before 08c ran: rebuild it with the FREEZE_T and pred_T hashes")
    if not os.path.isfile(LEDGER): raise RuntimeError("no attempt ledger: launch 08d only with: python notebooks/launch_08d.py (it uploads the ledger)")
    led = json.load(open(LEDGER))["attempts"]; last = led[-1]
    if [a["n"] for a in led] != list(range(1, len(led) + 1)): raise RuntimeError("attempt ledger is not a consecutive sequence")
    if (last["freeze"], last["pred"], last["record"]) != (PIN_FREEZE, PIN_PRED, PIN_REC): raise RuntimeError("the registered attempt names other inputs")
    if any((a["freeze"], a["pred"], a["record"]) != (PIN_FREEZE, PIN_PRED, PIN_REC) for a in led): raise RuntimeError("a retry must use the first attempt's inputs")
    if any(a["n"] > 1 and not (a.get("reason") or "").strip() for a in led): raise RuntimeError("the scoring run was launched before: a retry needs a recorded reason")
    if any(not a.get("launch_nonce") or not a.get("launched_utc") for a in led): raise RuntimeError("a ledger entry was not consumed by notebooks/launch_08d.py")
    VERDICT["attempt"] = last["n"]; VERDICT["retry_reason"] = last.get("reason"); VERDICT["launch_nonce"] = last["launch_nonce"]
    po = os.path.join(ROOT, "prior_outputs", "final")
    if sha_lf(os.path.join(ROOT, "analysis_plan.md")) != PLAN_SHA256: raise RuntimeError("analysis_plan.md differs")
    if sha_raw(os.path.join(po, "FREEZE_T.json")) != PIN_FREEZE: raise RuntimeError("FREEZE_T.json differs from 08c's")
    if sha_raw(os.path.join(po, "pred_T.csv")) != PIN_PRED: raise RuntimeError("pred_T.csv differs from 08c's")
    if sha_raw(os.path.join(po, "pred_T_record.json")) != PIN_REC: raise RuntimeError("pred_T_record.json differs from 08c's")
    rec = json.load(open(os.path.join(po, "pred_T_record.json")))
    if rec["freeze_T_sha256"] != PIN_FREEZE or rec["pred_T_sha256"] != PIN_PRED: raise RuntimeError("pred_T_record does not tie pred_T to FREEZE_T")
    FZ = json.load(open(os.path.join(po, "FREEZE_T.json")))
    if _tsha(os.path.join(ROOT, NB_SELF)) != FZ["score_notebook_template_sha256"]: raise RuntimeError("the dispatched 08d differs from the template frozen in FREEZE_T")
    scp = os.path.join(ROOT, "notebooks", "score_functions.py")
    if sha_lf(scp) != FZ["score_functions_sha256_lf"]: raise RuntimeError("score_functions.py differs from the frozen code")
    import types; SF = types.ModuleType("score_functions"); exec(open(scp, encoding="utf-8").read(), SF.__dict__)
    sp_path = os.path.join(ROOT, "prior_outputs", "g0", "split.csv")
    if sha_lf(sp_path) != SPLIT_SHA: raise RuntimeError("split.csv differs")
    P = pd.read_csv(os.path.join(po, "pred_T.csv"), float_precision="round_trip").set_index("file")
    meta = pd.read_csv(sp_path, usecols=["file", "set"]); ids = sorted(meta.file[meta.set == "T"])        # schema first, ages not yet read
    if list(P.index) != ids or len(ids) != 413 or P.index.duplicated().any(): raise RuntimeError("pred_T children are not exactly the 413 T children in ID order")
    STOCH = ["A4b", "A5", "A6", "A8", "A8-Seq", "A9", "A7-CBraMod-ft", "A7-LaBraM-ft", "A1-L", "A3-L"]
    need = FZ["rank_roster"] + ["A7-CBraMod-frozen-average", "A7-LaBraM-frozen-average", "A7-CBraMod-frozen-recorded", "A7-LaBraM-frozen-recorded"] + [f"{a}__s{k}" for a in STOCH for k in range(5)]
    miss = [c for c in need if c not in P.columns or P[c].dtype.kind != "f" or not np.isfinite(P[c].to_numpy()).all()]
    if miss: raise RuntimeError(f"pred_T incomplete or non-finite: {miss[:6]}")
    extra_seeds = [c for c in P.columns if "__s" in c and c not in need]
    if extra_seeds: raise RuntimeError(f"unexpected seed columns: {extra_seeds[:6]}")
    for n_ in ("CBraMod", "LaBraM"):
        if not np.array_equal(P[f"A7-{n_}-frozen"].to_numpy(), P[f"A7-{n_}-frozen-recorded"].to_numpy()): raise RuntimeError(f"A7-{n_}-frozen is not the recorded-reference column")
    if P["window_eligible"].dtype != bool: raise RuntimeError("window_eligible must be a complete Boolean column")
    el = P["window_eligible"].to_numpy()
    for c in [f"{a}-{w}" for a in ("A5", "A1-L") for w in ("w0_300", "w300_600", "w150_450")]:
        if P[c].dtype.kind != "f": raise RuntimeError(f"{c}: window predictions must be a float column")
        v = P[c].to_numpy(float)
        if not (np.isfinite(v[el]).all() and np.isnan(v[~el]).all()): raise RuntimeError(f"{c}: window predictions not exactly on the eligible children")
    _atomic(f"{B}/score_attempt.json", json.dumps({"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "freeze": PIN_FREEZE, "pred": PIN_PRED,
                                                   "record": PIN_REC, "attempt": VERDICT["attempt"], "launch_nonce": VERDICT["launch_nonce"], "retry_reason": VERDICT["retry_reason"]}))
    manifest("final/score_attempt.json", "2 Inputs", "scoring attempt record, written before the T ages were read")
    sp = pd.read_csv(sp_path, float_precision="round_trip").set_index("file"); T = sp[sp.set == "T"]
    S.update({"FZ": FZ, "SF": SF, "P": P, "rec": rec, "ids": ids, "y": T.loc[ids, "age"].to_numpy(float), "band": T.loc[ids, "band"].to_numpy(int),
              "sex": T.loc[ids, "sex"].to_numpy(str)})
    S["strata"] = [(int(b), str(x)) for b, x in zip(S["band"], S["sex"])]
    S["idx"] = SF.boot_index(S["strata"])                       # 10,000 shared stratified draws, PCG64 20261202
    VERDICT["inputs"] = {"freeze_T_sha256": PIN_FREEZE, "pred_T_sha256": PIN_PRED, "n_T": len(ids), "strata": len(set(S["strata"]))}
    labs = np.unique(S["y"]); VERDICT["label_levels_T"] = len(labs)
run_cell("2 Inputs", _c2)
'''
score_d = r'''# 3. Primary family (6.4), secondaries (6.6), rank sets, coverage, windows, references, D5.1 figure data
def _c3():
    SF, P, y, idx, st, band, sex = S["SF"], S["P"], S["y"], S["idx"], S["strata"], S["band"], S["sex"]; FZ = S["FZ"]
    E = lambda a: SF.abs_err(P[a].to_numpy(float), y)
    R = {"primary": {}, "secondary": {}}
    con = FZ["contrasts"]; names = ["P1", "P2", "P3", "P4"]
    D = np.column_stack([E(con[k][0]) - E(con[k][1]) for k in names]); fam = SF.family(D, st, idx)
    R["primary"]["multiplier_c"] = fam["c"]
    for k, row in zip(names, fam["rows"]):
        R["primary"][k] = {"A": con[k][0], "B": con[k][1], **row, "decision": SF.decide(row["sim"]),
                           "supplementary": {str(m): SF.decide(row["sim"], m) for m in SF.SUPP_MARGINS}}
    roster = FZ["rank_roster"]; extra = ["A7-CBraMod-frozen-average", "A7-LaBraM-frozen-average"]
    def reps_stat(fn):
        return [fn(idx[r]) for r in range(idx.shape[0])]
    met = {}
    for a in roster + extra:
        p = P[a].to_numpy(float); m = SF.metrics(p, y, band)
        def mrep(ix, p=p):
            mm = SF.metrics(p[ix], y[ix], band[ix]); return [mm[k] for k in ("MAE", "RMSE", "R2", "pearson_r", "band_weighted_MAE", "age_bias_slope")]
        Rp = np.array(reps_stat(mrep))
        m["intervals"] = {k: SF.pct_interval(Rp[:, j]) for j, k in enumerate(("MAE", "RMSE", "R2", "pearson_r", "band_weighted_MAE", "age_bias_slope"))}
        seeds = [f"{a}__s{k}" for k in range(5)] if f"{a}__s0" in P.columns else []
        if seeds:
            sm = [float(np.mean(SF.abs_err(P[c].to_numpy(float), y))) for c in seeds]; m["seed_MAE"] = {"values": sm, "min": min(sm), "max": max(sm), "sd": float(np.std(sm, ddof=1))}
        ea = E(a)
        m["by_band"] = {int(b): {"n": int((band == b).sum()), "MAE": float(ea[band == b].mean()), "pointwise95": SF.pct_interval([ea[ix][band[ix] == b].mean() for ix in idx])} for b in sorted(set(band))}
        m["by_sex"] = {x: {"n": int((sex == x).sum()), "MAE": float(ea[sex == x].mean()), "pointwise95": SF.pct_interval([ea[ix][sex[ix] == x].mean() for ix in idx])} for x in sorted(set(sex))}
        met[a] = m
    R["secondary"]["per_arm"] = met
    def paired(a, b):
        d = E(a) - E(b); return {"A": a, "B": b, "estimate": float(d.mean()), "pointwise95": SF.pct_interval([d[ix].mean() for ix in idx])}
    sel = FZ["selected"]
    R["secondary"]["A4a_reproduction_diagnostic"] = "unevaluable: A4a not evaluated (decision 018)"
    R["secondary"]["paired"] = {"A4a-A4b": "unevaluable: A4a not evaluated (decision 018)", "A5-A4b": paired("A5", "A4b"), "A9-A5": paired("A9", "A5"),
        "CBraMod ft-frozen": paired("A7-CBraMod-ft", "A7-CBraMod-frozen"), "LaBraM ft-frozen": paired("A7-LaBraM-ft", "A7-LaBraM-frozen"),
        "best_frozen-F*": paired(sel["best_frozen"], sel["F*"]), "A5-F*": paired("A5", sel["F*"]) if sel["D*"] != "A5" else "not formed: D* is A5"}
    bb = {}
    for k in ("P1", "P4"):
        a, b = con[k]; d = E(a) - E(b); out = {}
        for bd in sorted(set(band)):
            m_ = band == bd; out[int(bd)] = {"n": int(m_.sum()), "estimate": float(d[m_].mean()), "pointwise95": SF.pct_interval([d[ix][band[ix] == bd].mean() for ix in idx])}
        ew = lambda ix: float(np.mean([d[ix][band[ix] == bd].mean() for bd in sorted(set(band))]))
        out["equal_band_weighted"] = {"estimate": ew(np.arange(len(y))), "pointwise95": SF.pct_interval([ew(ix) for ix in idx])}
        bb[k] = out
    R["secondary"]["by_band_primary"] = bb
    R["secondary"]["rank_sets"] = SF.rank_sets({a: P[a].to_numpy(float) for a in roster}, y, st, idx, roster)
    rq = FZ["residual_quantiles_10_90"]
    R["secondary"]["coverage_80"] = {a: SF.coverage(P[a].to_numpy(float), y, q[0], q[1], band) for a, q in rq.items()}
    el = P["window_eligible"].to_numpy(bool); W = {}
    for arm in ("A1-L", "A5"):
        ws = ["w0_300", "w300_600", "w150_450"]
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = f"{arm}-{ws[i]}", f"{arm}-{ws[j]}"; d = SF.abs_err(P.loc[el, a].to_numpy(float), y[el]) - SF.abs_err(P.loc[el, b].to_numpy(float), y[el])
                pos = np.flatnonzero(el); keep = lambda ix: ix[np.isin(ix, pos)]
                dd = pd.Series(d, index=pos)
                W[f"{a} - {b}"] = {"n_T": int(el.sum()), "n_Dev": WIN_DEV, "estimate": float(d.mean()),
                                   "pointwise95": SF.pct_interval([float(dd.loc[keep(ix)].mean()) for ix in idx])}
    R["secondary"]["windows"] = W
    R["secondary"]["reference_average_minus_recorded"] = {n: paired(f"A7-{n}-frozen-average", f"A7-{n}-frozen") for n in ("CBraMod", "LaBraM")}
    fig = {}
    for k in ("D*", "F*", "e*"):
        fig[k] = sel[k]
    fig["S_all"] = "S_all"
    R["d51"] = {k: {"arm": a, "bland_altman": SF.bland_altman(P[a].to_numpy(float), y)} for k, a in fig.items()}
    pd.DataFrame({"file": S["ids"], "age": y, "band": band, "sex": sex, **{a: P[a].to_numpy(float) for a in fig.values()}}).to_csv(f"{B}/figdata_T_common.csv", index=False)
    manifest("final/figdata_T_common.csv", "3 Scoring", "predicted vs true and Bland-Altman figure data for D*, F*, e*, S_all (D5.1)")
    R["fallbacks_T"] = S["rec"].get("fallbacks_T"); R["not_evaluated"] = FZ["not_evaluated"]; R["freeze_T_sha256"] = PIN_FREEZE; R["pred_T_sha256"] = PIN_PRED
    _atomic(f"{B}/score_T.json", json.dumps(_std_clean(R), indent=1)); VERDICT["score_T_sha256"] = sha_raw(f"{B}/score_T.json")
    manifest("final/score_T.json", "3 Scoring", "locked-test results: P1-P4 simultaneous intervals and decisions, per-arm metrics, subgroups, rank sets, coverage, sensitivities")
    VERDICT["status"] = "COMPLETE"
run_cell("3 Scoring", _c3)
write_verdict(); print("STATUS", VERDICT["status"])
if VERDICT["status"] != "COMPLETE": raise RuntimeError(f"scoring: {VERDICT['status']}")
'''
CMDD = ("--input analysis_plan.md --input notebooks/score_functions.py --input outputs/g0/split.csv --input outputs/final/FREEZE_T.json "
        "--input outputs/final/pred_T.csv --input outputs/final/pred_T_record.json --input design/freeze/score_attempts.json")
nbd = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": [
    {"cell_type": "markdown", "metadata": {}, "source": ("# RUNTIME: CPU (standard) - do NOT pick a GPU, do NOT pick High-RAM\n\np5 HK1K benchmark: **the single locked-test scoring run** "
     "(analysis_plan.md 6.4, 6.6, D5.1). Reads frozen predictions, then the test ages. Run once.\n\n"
     f"Launch only through `python notebooks/launch_08d.py [--reason <why>]` from the project folder; it registers and consumes one attempt, then runs "
     f"`node scripts/colab-run.mjs projects/project-2/p5-signal notebooks/{NAME_D} {CMDD} --hours 2`").splitlines(keepends=True)}] +
    [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(keepends=True)} for c in (setup_d, load_d, score_d)]}
for c in nbd["cells"]:
    if c["cell_type"] == "code": ast.parse("".join(c["source"]))
cand = "notebooks/" + NAME_D + ".candidate"; json.dump(nbd, open(cand, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
tsha = d_template_sha(cand)
if PIN_FREEZE == "PENDING_08C":
    if tsha != D_TEMPLATE_SHA:
        open("notebooks/08d_template.sha256", "w").write(tsha + chr(10)); raise SystemExit("08d template changed: run the build again so 08c pins it")
    print("08d template sha256", tsha, "(pinned in 08c)")
else:
    if tsha != D_TEMPLATE_SHA: os.remove(cand); raise SystemExit("08d differs from the reviewed template beyond its three pins (launchable notebook left unchanged)")
os.replace(cand, "notebooks/" + NAME_D); print("wrote", NAME_D, "pins:", PIN_FREEZE[:12], PIN_PRED[:12], PIN_REC[:12])
