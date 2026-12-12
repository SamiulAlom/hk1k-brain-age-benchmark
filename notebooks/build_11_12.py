"""Build notebook 11 (ROC and per-group metrics, CPU) and notebook 12 (added explanations, T4) for deviation D9.
Notebook 12 reuses the verified set-up cell of notebook 09: frozen inputs, test preprocessing, weight hashes and prediction replay."""
import json
from pathlib import Path

NB = Path(__file__).resolve().parent
KERNEL = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}


def cell(kind, ident, source):
    c = {"cell_type": kind, "id": ident, "metadata": {}, "source": source}
    if kind == "code":
        compile(source, ident, "exec"); c.update(execution_count=None, outputs=[])
    return c


def write(name, cells, meta):
    (NB / name).write_text(json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


CPU = '''import glob, os, shutil, sys, tempfile
from pathlib import Path
ROOT = Path(os.environ.get("PAPER_ROOT", "/content/p5")); WORK = Path(tempfile.mkdtemp())
for name, folder in (("pred_T.csv", "final"), ("score_T.json", "final"), ("common_metrics_T.json", "final"), ("split.csv", "g0")):
    hits = glob.glob(str(ROOT / "**" / name), recursive=True); assert len(hits) == 1, (name, hits)
    (WORK / "outputs" / folder).mkdir(parents=True, exist_ok=True); shutil.copy2(hits[0], WORK / "outputs" / folder / name)
helpers = {os.path.dirname(h) for h in glob.glob(str(ROOT / "**" / "extended_metrics.py"), recursive=True)}; assert helpers
sys.path.insert(0, sorted(helpers)[0])
import common_metrics as cm
cm.ROOT = WORK; cm.OUT = WORK / "outputs/final"          # before extended_metrics is imported: it copies OUT
import extended_metrics
extended_metrics.main()
dest = ROOT / "outputs/final"; dest.mkdir(parents=True, exist_ok=True)
shutil.copy2(WORK / "outputs/final/extended_metrics_T.json", dest / "extended_metrics_T.json"); shutil.rmtree(WORK)
man = ROOT / "outputs/MANIFEST.md"; old = man.read_text(encoding="utf-8") if man.exists() else "| File | Notebook | Cell | Description |\\n| --- | --- | --- | --- |\\n"
old = "".join(l for l in old.splitlines(True) if "final/extended_metrics_T.json" not in l)
man.write_text(old + "| final/extended_metrics_T.json | 11_extended_metrics_CPU.ipynb | 1 | ROC curves, AUROC and per-group metrics on the frozen test predictions (D9) |\\n", encoding="utf-8")
'''

ANALYSIS = r'''
assert gate_passed
sys.path.insert(0, str(Path(ROOT)/'notebooks'))
from score_functions import boot_index, pct_interval
split = pd.read_csv(Path(ROOT)/'prior_outputs/g0/split.csv').set_index('file').loc[ids]
assert (split['set'] == 'T').all() and len(ids) == 413
y = split['age'].to_numpy(float); band = split['band'].to_numpy(int)
index = boot_index(list(zip(split['band'], split['sex'])))          # ids are sorted by file code, as in the registered scoring
assert ids == sorted(ids)
done = []
PLAN = ['shap_A1-L', 'shap_A3-L', 'ig_examples'] + [f'occlusion_{a}_{k}' for a in ('A4b', 'A7-LaBraM-ft') for k in
        [f'band_{b}' for b in BANDS] + (['band_above30'] if a == 'A7-LaBraM-ft' else []) + [f'region_{r}' for r in REGIONS]]
def save(files, part):
    now = done + [part]          # committed in the same atomic step as its data
    publish(Path(OUT), NOTEBOOK, {**files, 'explain_scope.json': {'parts_done': now, 'parts_not_done': [q for q in PLAN if q not in now], 'budget_units': 6, 'stop_reason': None}}, budget_alarm)
    done.append(part)

def analyse():
    # 1. TreeSHAP of the two LightGBM models
    rows, values, base = [], {}, {}
    for arm, use in (('A1-L', ec), ('A3-L', both)):
        total, raw, cols = 0, 0, None
        for seed in SEEDS:
            w = S['wman'][f'{arm}__s{seed}']; assert _sha_file(w['path']) == w['sha256']
            with open(w['path'], 'rb') as fh: obj = pickle.load(fh)
            assert obj['kind'] == 'lgbm' and obj['target'] == 'years'
            X = D.loc[use, obj['cols']].to_numpy(float); Z = FM.prep_apply(obj['prep'], X)
            kept = [c for c, k in zip(obj['cols'], obj['prep']['keep']) if k]
            assert cols is None or cols == kept; cols = kept
            contrib = np.asarray(obj['model'].predict(Z, pred_contrib=True)); assert contrib.shape == (use.sum(), len(cols) + 1)
            check_vector(contrib.sum(1), reference[f'{arm}__s{seed}'].to_numpy()[use], False)      # SHAP values plus base give the saved prediction
            total = total + contrib / len(SEEDS); raw = X[:, obj['prep']['keep']]
        importance = np.abs(total[:, :-1]).mean(0)
        for c, v in zip(cols, importance): rows.append(dict(arm=arm, feature=c, mean_abs_shap=v))
        top = np.argsort(-importance, kind='stable')[:20]; files_used = [f for f, u in zip(ids, use) if u]
        values[arm] = pd.concat([pd.DataFrame(dict(file=files_used, feature=cols[j], value=raw[:, j], shap=total[:, j])) for j in top], ignore_index=True)
        base[arm] = dict(n=int(use.sum()), base_value=float(total[:, -1].mean()))
        save({'shap_importance.csv': pd.DataFrame(rows), **{f'shap_top20_{a}.csv': v for a, v in values.items()}, 'shap_meta.json': base}, f'shap_{arm}')

    # 2. Example maps of the EEG ResNet
    examples = []
    for g in (0, 5):
        members = [i for i in range(len(ids)) if band[i] == g]; centre = np.median(y[members])
        i = min(members, key=lambda k: (abs(y[k] - centre), ids[k])); start, n = S['idx'][ids[i]]
        if not n: raise ValueError(f'{ids[i]} has no accepted epoch')
        row = start + n // 2; total = 0
        for seed in SEEDS:
            v = models['A4b', seed]; model = v['model'].to(DEV_T); x = v['getx'](np.array([row])).float()
            total = total + integrated(model, x, v['row']['target']).detach().cpu().numpy()[0] / len(SEEDS); model.cpu()
        signal_in = x.detach().cpu().numpy()[0]; assert total.shape == (18, 1920)
        for c, name in enumerate(BIP_NAMES):
            examples.append(pd.DataFrame(dict(file=ids[i], age=y[i], group=g + 1, derivation=name, sample=np.arange(1920), signal=signal_in[c], ig=total[c])))
    table = pd.concat(examples, ignore_index=True)
    table[['signal', 'ig']] = table[['signal', 'ig']].astype(np.float32).round(7)
    save({'ig_examples.csv': table}, 'ig_examples')

    # 3. Band and region occlusion of the two networks
    def occluded(arm, change):
        preds = []
        for seed in SEEDS:
            v = models[arm, seed]; model = v['model'].to(DEV_T)
            def getx(rows, v=v): return change(v['getx'](rows).clone(), v['fs'])
            preds.append(epoch_prediction(model, getx, v['rows_te'], v['sub_te'], v['files_te'], v['fallback'], v['row'], v['agg'], v['eval_batch'])); model.cpu()
        return np.mean(preds, 0)
    def drop_band(lo, hi):
        def change(x, fs):
            assert x.shape[-1] == 30 * fs
            spectrum = torch.fft.rfft(x.float(), dim=-1); freq = torch.fft.rfftfreq(x.shape[-1], 1 / fs).to(x.device)
            spectrum[..., (freq >= lo) & (freq < hi)] = 0
            return torch.fft.irfft(spectrum, n=x.shape[-1], dim=-1).to(x.dtype)
        return change
    def drop_channels(which):
        def change(x, fs): x[:, which] = 0; return x
        return change
    ELECTRODES = {'LT': ['F7', 'T3', 'T5'], 'RT': ['F8', 'T4', 'T6'], 'LP': ['Fp1', 'F3', 'C3', 'P3', 'O1'], 'RP': ['Fp2', 'F4', 'C4', 'P4', 'O2'], 'MID': ['Fz', 'Cz', 'Pz']}
    assert sorted(sum(ELECTRODES.values(), [])) == sorted(CH19)
    effects = []
    for arm, names, regions in (('A4b', BIP_NAMES, REGIONS), ('A7-LaBraM-ft', CH19, ELECTRODES)):
        before = np.abs(reference[arm].to_numpy() - y)
        jobs = [('band', b, drop_band(lo, hi)) for b, (lo, hi) in BANDS.items()]
        if arm == 'A7-LaBraM-ft': jobs.append(('band', 'above30', drop_band(30, 75.01)))
        jobs += [('region', r, drop_channels([names.index(c) for c in members])) for r, members in regions.items()]
        for kind, part, change in jobs:
            rise = np.abs(occluded(arm, change) - y) - before; assert np.isfinite(rise).all()
            effects.append(dict(arm=arm, kind=kind, part=part, mae_rise=float(rise.mean()), ci95=pct_interval(rise[index].mean(1)),
                                by_group=[float(rise[band == g].mean()) for g in range(6)]))
            save({'occlusion.json': effects}, f'occlusion_{arm}_{kind}_{part}')

try:
    analyse(); signal.alarm(0); assert sorted(done) == sorted(PLAN)
except SystemExit as stop:          # the registered 6-unit limit: keep the finished parts and name the others
    if str(stop) != 'T4 budget exhausted': raise
    scope_file = Path(OUT)/'xai/explain_scope.json'          # the last committed state, whichever side of the exchange the alarm hit
    done = json.loads(scope_file.read_text())['parts_done'] if scope_file.exists() else []
    publish(Path(OUT), NOTEBOOK, {'explain_scope.json': {'parts_done': done, 'parts_not_done': [q for q in PLAN if q not in done], 'budget_units': 6, 'stop_reason': str(stop)}}, BudgetAlarm())
print('done:', len(done), 'of', len(PLAN))
'''


def build():
    md = "# RUNTIME: CPU (standard) - do NOT pick a GPU, do NOT pick High-RAM\n\nROC curves and per-group metrics on the frozen test predictions (deviation D9, part A)."
    write("11_extended_metrics_CPU.ipynb", [cell("markdown", "m", md), cell("code", "c", CPU)], KERNEL)

    old = json.loads((NB / "09_hk1k_xai_T4.ipynb").read_text(encoding="utf-8")); setup = "".join(old["cells"][1]["source"]); name = "12_explain_more_T4.ipynb"
    def swap(a, b, count=1):
        nonlocal setup
        assert setup.count(a) == count, (a, setup.count(a)); setup = setup.replace(a, b)
    swap("XAI_BUDGET_S = 10*3600/1.8  # D7: 10 Colab units at 1.8 units/h", "XAI_BUDGET_S = 6*3600/1.8  # D9: 6 Colab units at 1.8 units/h")
    swap('NOTEBOOK = "09_hk1k_xai_T4.ipynb"', f'NOTEBOOK = "{name}"')
    swap('| D5.2 | {name} |', '| D9 | {name} |')
    # Deviations were appended later; the models were frozen against the first 281 lines of the plan.
    swap('h = hashlib.sha256(open(pf, "rb").read().replace(b"\\r\\n", b"\\n")).hexdigest()',
         'h = hashlib.sha256(b"".join(open(pf, "rb").read().replace(b"\\r\\n", b"\\n").splitlines(True)[:281])).hexdigest()')
    launch = old["metadata"]["launch"].replace("09_hk1k_xai_T4.ipynb", name).replace("--hours 5.8", "--hours 3.6")
    md = "# RUNTIME: GPU T4 (standard RAM) - do NOT pick L4/A100, do NOT pick High-RAM\n\nAdded explanations on the test children with frozen weights (deviation D9, part B)."
    write(name, [cell("markdown", "m", md), cell("code", "setup", setup), cell("code", "analysis", ANALYSIS)], {**KERNEL, "accelerator": "GPU", "launch": launch})


if __name__ == "__main__":
    build()
