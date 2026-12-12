"""Build D5.2 using the scored notebook's loaders, fit callbacks and fallbacks."""
import ast
import hashlib
import inspect
import json
from pathlib import Path

NB = Path(__file__).resolve().parent
FINAL = NB.parent / "outputs/final"
NAME = "09_hk1k_xai_T4.ipynb"


class BudgetAlarm:
    def __init__(self):
        self.committing = False
        self.pending = False

    def __call__(self, *_):
        if self.committing:
            self.pending = True
        else:
            raise SystemExit("T4 budget exhausted")


def exchange_dirs(stage, output):
    # Colab Linux: renameat2(RENAME_EXCHANGE) swaps both directory entries at once.
    import ctypes
    import os
    exchange = ctypes.CDLL(None, use_errno=True).renameat2
    if exchange(-100, os.fsencode(stage), -100, os.fsencode(output), 2):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def publish(output, notebook, files, alarm):
    import json
    import shutil
    import tempfile
    from pathlib import Path
    import pandas as pd

    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "snapshot"
        shutil.copytree(output, stage)
        folder = stage / "xai"
        folder.mkdir(exist_ok=True)
        manifest = stage / "MANIFEST.md"
        rows = {}
        if manifest.exists():
            for line in manifest.read_text(encoding="utf8").splitlines()[2:]:
                if line.startswith("| "):
                    rows[line.split("|")[1].strip()] = line
        for name, data in files.items():
            path = folder / name
            if isinstance(data, pd.DataFrame):
                data.to_csv(path, index=False)
            else:
                path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
            key = "xai/" + name
            rows[key] = f"| {key} | {notebook} | D5.2 | {name} |"
        header = "| file | notebook | cell | description |\n|---|---|---|---|\n"
        manifest.write_text(header + "\n".join(rows.values()) + "\n", encoding="utf8")
        try:
            alarm.committing = True
            exchange_dirs(stage, output)
        finally:
            alarm.committing = False
            if alarm.pending:
                alarm()


def check_vector(got, expected, exact):
    import numpy as np
    a, b = np.asarray(got), np.asarray(expected)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid prediction vector")
    if not np.allclose(a, b, rtol=0, atol=0 if exact else 1e-5):
        raise ValueError(f"prediction replay differs by {np.max(np.abs(a-b))}")


def integrate_path(x, gradient):
    total = x * 0
    for step in range(1, 51):
        total += gradient(x * (step / 50))
    return x * total / 50


def integrated(model, x, target):
    import torch
    def gradient(point):
        point = point.detach().requires_grad_()
        pred = model(point).float()
        if target == "log1p_years":
            pred = pred.expm1()
        return torch.autograd.grad(pred.sum(), point)[0].detach()
    return integrate_path(x, gradient)


def electrode_display(values, pairs, electrodes):
    # Display convention only. Each derivation contributes half to each endpoint.
    totals = dict.fromkeys(electrodes, 0.)
    for (left,right), value in zip(pairs,values,strict=True):
        totals[left] += value/2
        totals[right] += value/2
    return totals


def feature_group(name, regions):
    if name.startswith("h_"):
        return "ECG", "HRV", "all"
    if name.startswith("m_"):
        return "ECG", "morphology", "all"
    prefix, period, spatial, metric = name.split("_", 3)
    region = next((k for k, pairs in regions.items() if spatial in pairs), spatial)
    return "EEG", metric, region


def paired(top, random, y, baseline):
    import numpy as np
    a = np.abs(top-y)
    b = np.abs(random-y).mean(axis=0)
    diff = a-b
    indices = np.random.default_rng(20261205).integers(len(y), size=(10000,len(y)))
    return dict(top_increase=float((a-baseline).mean()), random_increase=float((b-baseline).mean()),
                difference=float(diff.mean()), ci95=pct_interval(diff[indices].mean(axis=1)))


def choose_scope(costs, remaining):
    for scope in ("full", "restricted"):
        if costs[scope] <= remaining:
            return scope
    return "stop"


def permuted(table, col, arm, ec, both, objects, rng):
    result = table.copy()
    branches = [('A1-G', ec)] if arm == 'A1-G' else [('A1-G', ec & ~both), (arm, both)]
    for model, eligible in branches:
        if col in objects[model]['cols']:
            result.loc[eligible, col] = rng.permutation(table.loc[eligible, col].to_numpy())
    return result


GATE = """
import inspect, tempfile
from pathlib import Path
prior = Path(ROOT)/'prior_outputs/final'
for filename, digest in PINS.items():
    if _sha_file(str(prior/filename)) != digest:
        raise ValueError(f'changed frozen input: {filename}')
attempt = json.loads((prior/'score_attempt.json').read_text())
audit = json.loads((prior/'score_T_run.json').read_text())
assert audit['status']=='COMPLETE' and audit['score_T_sha256']==PINS['score_T.json']
assert attempt['pred']==PINS['pred_T.csv'] and attempt['freeze']==PINS['FREEZE_T.json']
assert audit['launch_nonce']==attempt['launch_nonce']
"""

REPLAY = """
assert 'T4' in torch.cuda.get_device_name()
ids = S['fold0']
reference = pd.read_csv(prior/'pred_T.csv', float_precision='round_trip').set_index('file')
assert list(reference.index)==ids and len(set(ids))==len(ids)
models = {}
def elapsed():
    torch.cuda.synchronize()
    return time.monotonic()

def deletion(arm, mask, pilot=False):
    seeds = []
    for seed in SEEDS:
        v = models[arm,seed]
        model = v['model'].to(DEV_T)
        def masked(rows):
            x = v['getx'](rows).clone()
            x[:,list(mask)] = 0
            return x
        limit = v['eval_batch'] if pilot else None
        seeds.append(epoch_prediction(model, masked, v['rows_te'][:limit], v['sub_te'][:limit],
                     v['files_te'], v['fallback'], v['row'], v['agg'], v['eval_batch']))
        model.cpu()
    return np.stack(seeds)
original_fit = fit_epochs
def capture(*args, **kwargs):
    bound = inspect.signature(original_fit).bind(*args, **kwargs)
    bound.apply_defaults()
    out = original_fit(*args, **kwargs)
    v = bound.arguments
    models[active, seed] = v
    v['model'].eval().cpu()
    return out
fit_epochs = capture
original_arm = run_arm
def run_arm(arm, *args, **kwargs):
    if arm == active:
        return original_arm(arm, *args, **kwargs)
for active, SHARD, driver in [('A4b','eeg',_c10), ('A7-LaBraM-ft','labram',_c11)]:
    for seed in SEEDS:
        ARMS = [active]
        S['sel_pred'] = {}
        S['seed_now'] = seed
        VERDICT.setdefault('fits', {})
        driver()
        check_vector(PRED[f'{active}__s{seed}'], reference[f'{active}__s{seed}'], False)
    check_vector(np.mean([PRED[f'{active}__s{i}'] for i in SEEDS],axis=0),reference[active],False)

    empty = deletion(active, ())
    for seed, vec in zip(SEEDS, empty):
        check_vector(vec, reference[f'{active}__s{seed}'], False)
    check_vector(empty.mean(axis=0), reference[active], False)

D, _ = FM.feature_table(S['F'], S['IQR'], FEATS, BIP_NAMES)
assert list(D.index)==ids
ec = np.array([f not in S['noclean'] for f in ids])
both = ec & np.array([S['usable'][f] for f in ids])
objects = {}
for arm in ['A1-G','A3-G']:
    w = S['wman'][arm+'__s0']
    assert _sha_file(w['path'])==w['sha256']
    with open(w['path'],'rb') as fh:
        objects[arm] = pickle.load(fh)
def scored_features(arm, table):
    v = np.full(len(ids),S['mean_tr'],float)
    v[ec] = FM.predict_df(objects['A1-G'],table[ec])
    if arm=='A3-G':
        v[both] = FM.predict_df(objects[arm],table[both])
    return v
for arm in objects:
    check_vector(scored_features(arm,D),reference[arm],True)
gate_passed = True
"""

ANALYSIS = """
assert gate_passed
sys.path.insert(0, str(Path(ROOT)/'notebooks'))
from score_functions import abs_err, pct_interval
labels = pd.read_csv(Path(ROOT)/'prior_outputs/g0/split.csv',usecols=['file','age']).set_index('file')
y = labels.loc[ids,'age'].to_numpy(float)
assert np.isfinite(y).all()
def neural(arm, subset, limit=None):
    names = BIP_NAMES if arm=='A4b' else CH19
    channels = np.zeros(len(names))
    seconds = np.zeros(30)
    count = 0
    for seed in SEEDS:
        v = models[arm,seed]
        model, getx, target, fs = v['model'], v['getx'], v['row']['target'], v['fs']
        model.to(DEV_T)
        for j, f in enumerate(subset):
            start, n = S['idx'][f]
            if limit is not None:
                n = min(n,limit)
            for lo in range(start,start+n,8):
                x = getx(np.arange(lo,min(lo+8,start+n)))
                mag = integrated(model,x,target).abs().detach()
                channels += mag.mean(-1).sum(0).cpu().numpy()
                seconds += mag.reshape(len(x),len(names),30,fs).mean((1,3)).sum(0).cpu().numpy()
                count += len(x)
        model.cpu()
    if not count:
        raise ValueError('no clean epochs')
    return channels/count,seconds/count

def save(files):
    publish(Path(OUT), NOTEBOOK, files, budget_alarm)
arms = ['A4b','A7-LaBraM-ft']
clean = sum(S['idx'][f][1] for f in ids)
pilot_child = max(ids,key=lambda f:S['idx'][f][1])
rates, costs = {}, {}
for arm in arms:
    start = elapsed()
    neural(arm,[pilot_child],limit=8)
    ig = (elapsed()-start)/min(8,S['idx'][pilot_child][1])
    start = elapsed()
    deletion(arm,[0,1],pilot=True)
    v = models[arm,SEEDS[0]]
    delete = (elapsed()-start)/min(len(v['rows_te']),v['eval_batch'])
    rates[arm] = dict(ig_seconds_per_epoch=ig,deletion_seconds_per_epoch=delete)
    costs[arm] = clean*(ig+303*delete)
columns = {arm:list(dict.fromkeys(obj['cols']+objects['A1-G']['cols'])) for arm,obj in objects.items()}
for arm,cols in columns.items():
    rng = np.random.default_rng(20261204)
    start = elapsed()
    trial = permuted(D,cols[0],arm,ec,both,objects,rng)
    abs_err(scored_features(arm,trial),y).mean()
    seconds = elapsed()-start
    rates[arm] = dict(seconds_per_permutation=seconds)
    costs[arm] = seconds*20*len(cols)
estimates = dict(full=sum(costs.values()),restricted=costs['A1-G']+costs['A4b'])
remaining = XAI_BUDGET_S-(elapsed()-XAI_START)-180
scope = choose_scope(estimates,remaining)
restricted = scope=='restricted'
meta = dict(scope=scope,restricted=restricted,remaining_seconds=remaining,estimated_seconds=estimates,
            pilot_rates=rates,clean_epochs=clean,assumed_units_per_hour=1.8,reserve_seconds=180)
save({'scope.json':meta})
if scope=='stop':
    raise RuntimeError('Neither scope fits the remaining T4 budget')
perms, maps, profiles, deletions = [], [], [], {}
for arm in (['A1-G'] if restricted else list(objects)):
    baseline = abs_err(reference[arm],y).mean()
    rng = np.random.default_rng(20261204)
    cols = columns[arm]
    for col in cols:
        changes = []
        for _ in range(20):
            table = permuted(D,col,arm,ec,both,objects,rng)
            changes.append(abs_err(scored_features(arm,table),y).mean()-baseline)
        modality,band,region = feature_group(col,REGIONS)
        perms.append(dict(arm=arm,feature=col,modality=modality,band=band,region=region,mae_increase=np.mean(changes)))
        p = pd.DataFrame(perms)
        if col != cols[-1]:
            save({'perm_importance.csv':p})
    groups = lambda keys: p.groupby(keys,as_index=False).mae_increase.sum().to_dict('records')
    save({'perm_importance.csv':p,'xai_feat.json':dict(**meta,estimand='Sum of signed feature-level changes in whole-cohort MAE, each averaged over 20 within-scoring-branch permutations.',band_region=groups(['arm','modality','band','region']),modalities=groups(['arm','modality']))})
for arm in (arms[:1] if restricted else arms):
    names = BIP_NAMES if arm=='A4b' else CH19
    ch, sec = neural(arm,ids)
    assert np.isfinite(ch).all() and np.isfinite(sec).all()
    maps.extend(dict(arm=arm,space='model_input',channel=c,mean_abs_ig=v) for c,v in zip(names,ch))
    if arm=='A4b':
        maps.extend(dict(arm=arm,space='electrode_display_half_per_endpoint',channel=c,mean_abs_ig=v)
                    for c,v in electrode_display(ch,BIPOLAR,CH19).items())
    profiles.extend(dict(arm=arm,second=j,mean_abs_ig=v) for j,v in enumerate(sec))
    save({'ig_channel_map.csv':pd.DataFrame(maps),
          'ig_time_profile.csv':pd.DataFrame(profiles),
          'xai_neural.json':dict(**meta,steps=50,seeds=list(SEEDS),channels=maps,time_profile=profiles)})
    rng = np.random.default_rng(20261204)
    for k in (2,4,6):
        top = np.argsort(-ch,kind='stable')[:k]
        masks = [top]+[rng.choice(len(ch),k,replace=False) for _ in range(100)]
        v = np.stack([deletion(arm,mask).mean(axis=0) for mask in masks])
        assert np.isfinite(v).all()
        deletions[f'{arm}_{k}'] = dict(channels=[names[i] for i in top],**paired(v[0],v[1:],y,abs_err(reference[arm],y)))
        save({'deletion.json':dict(**meta,comparisons=deletions)})
"""


def build():
    nb = json.loads(next(NB.glob("08c*.ipynb")).read_text(encoding="utf8"))
    old = ["".join(c["source"]) for c in nb["cells"]]
    pieces = []
    for i in range(1,18):
        s = old[i]
        if "\n_SRC = " in s:
            s = ast.literal_eval(s.split("\n_SRC = ",1)[1].split("\nrun_src(",1)[0])
        if i == 1:
            s = s.replace('B = f"{OUT}/final"', 'import tempfile\nB = tempfile.mkdtemp(dir=ROOT)').replace('f"{CK}/predT"', 'B')
            s = s[:s.index('def run_cell')] + 'def run_cell(name, fn): return fn()\n'
            s = s.replace("08c_hk1k_predict_T_T4.ipynb",NAME)
            s += "\nimport signal\nbudget_alarm = BudgetAlarm()\nsignal.signal(signal.SIGALRM, budget_alarm)\nsignal.alarm(max(1,int(XAI_BUDGET_S-100-(time.monotonic()-XAI_START))))\n"
        if i == 6:
            s = s[:s.index('    S["inputs_digest"]')]+'    S["inputs_digest"] = {}\n'+s[s.index('    if SHARD == "ecg"'):]
        if i == 7:
            s = s[:s.index('    for f in ("features_dev.csv"')]+s[s.index('    meta = '):]
            s = s[:s.index('    ap = ')] + s[s.index('    S["split"] = sp'):]
        if i == 8:
            pins = {f:hashlib.sha256((FINAL/f).read_bytes()).hexdigest() for f in
                    ["score_attempt.json","score_T.json","score_T_run.json","pred_T.csv","FREEZE_T.json"]}
            s = 'PINS = '+repr(pins)+'\n'+GATE+s
            a,b = s.index('    fp = '),s.index('def _cext')
            s = s[:a]+'''    if fz != json.loads((prior/'FREEZE_T.json').read_text()):
        raise ValueError('reconstructed freeze differs')
    S['freeze_sha'] = PINS['FREEZE_T.json']
def t_open_ok():
    assert _sha_file(str(prior/'FREEZE_T.json')) == S['freeze_sha']
'''+s[b:]
        if i == 12:
            s = s[:s.index('    dev_ages')]+'    S["ytr"] = np.empty(0); S["mean_tr"] = S["train_mean"]\n'+s[s.index('    S["noclean"]'):s.index('    Q = ')]+'\nrun_cell("6 T table",_c6)\n'
        if 'def fit_epochs(' in s:
            from textwrap import dedent, indent
            start = s.index('        model.eval(); pe = []', s.index('def fit_epochs('))
            end = s.index('        if row.get("_load"): return',start)
            body = dedent(s[start:end]) + 'return vec\n'
            s += '\ndef epoch_prediction(model,getx,rows_te,sub_te,files_te,fallback,row,agg,eval_batch):\n' + indent(body,'    ')
        pieces.append(s)
    # Reconstruct with the original notebook identity for the signed freeze only.
    pieces[7] = pieces[7].replace('"notebook": NOTEBOOK','"notebook": "08c_hk1k_predict_T_T4.ipynb"')
    helpers = '\n'.join(inspect.getsource(fn) for fn in [BudgetAlarm,exchange_dirs,publish,check_vector,integrate_path,integrated,electrode_display,feature_group,paired,choose_scope,permuted])
    pieces.insert(0,helpers)
    first = 'import time\nXAI_START = time.monotonic()\nXAI_BUDGET_S = 10*3600/1.8  # D7: 10 Colab units at 1.8 units/h\ngate_passed = False\n'+'\n'.join(pieces)+REPLAY
    command = old[0].split('Run: ')[-1].replace('08c_hk1k_predict_T_T4.ipynb',NAME).replace('--hours 6','--input outputs/final/score_attempt.json --input outputs/final/score_T_run.json --input outputs/final/score_T.json --input outputs/final/pred_T.csv --input outputs/final/FREEZE_T.json --hours 5.8')
    for dev_input in ['features_dev.csv','subject_qc_dev.csv','oof_predictions_dev.csv']:
        command = command.replace(' --input outputs/g0/'+dev_input,'')
    nb['cells'] = [dict(cell_type='markdown',metadata={},id='xai-runtime',source=['# RUNTIME: GPU T4 (standard RAM) - do NOT pick L4/A100, do NOT pick High-RAM\n','\n','p5 HK1K explainability on test children after scoring (analysis_plan.md D5.2; budget D7).'])]
    for i,source in enumerate([first,ANALYSIS]):
        compile(source,NAME,'exec')
        nb['cells'].append(dict(cell_type='code',metadata={},id=f'xai-{i}',outputs=[],execution_count=None,source=source.splitlines(True)))
    nb['metadata']['launch'] = command
    (NB/NAME).write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')

if __name__ == '__main__':
    build()
