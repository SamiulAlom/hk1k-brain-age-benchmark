"""Generates the committed 12-row trial tables per tunable arm family (analysis_plan.md 6.3). Row 1 = stated default;
rows 2-12 = draws without replacement from the full grid minus the default, numpy PCG64 seeded by SHA-256 of 'p5-menu-<family>'."""
import itertools, hashlib, json, numpy as np
FAM = {
 "cnn_seq": {"arms": ["A4b", "A5", "A8", "A8-Seq", "A9"], "cap_passes": 30,
   "grid": {"lr": [3e-4, 1e-3, 3e-3], "weight_decay": [1e-4, 1e-2, 5e-2], "augment": ["none", "amp_scale_0.8_1.2+shift_0.5s"], "target": ["years", "log1p_years"]},
   "default": {"lr": 1e-3, "weight_decay": 1e-2, "augment": "none", "target": "years"},
   "fixed": {"optimizer": "AdamW", "schedule": "linear warm-up 10% then cosine", "loss": "L1 on target scale, inverse-transformed for MAE", "batch": "64 (A5, A8-Seq: 8 sequences of up to 20 epochs)", "aggregation": "median over clean epochs (A4b, A8, A9); sequence head (A5, A8-Seq)", "amp": True}},
 "tcn": {"arms": ["A6"], "cap_passes": 30,
   "grid": {"lr": [2e-4, 4.73e-4, 1e-3], "weight_decay": [1e-7, 1e-4, 1e-2], "dropout": [0.0196, 0.1, 0.2], "n_blocks": [4, 5, 6], "target": ["years", "log1p_years"]},
   "default": {"lr": 4.73e-4, "weight_decay": 1e-7, "dropout": 0.0196, "n_blocks": 5, "target": "years"},
   "fixed": {"model": "braindecode TCN, 53 filters, kernel 9", "optimizer": "AdamW", "schedule": "cosine", "loss": "L1", "batch": 64, "input": "18 derivations, 64 Hz, 30-s clean epochs", "aggregation": "mean over clean epochs (as [5])"}},
 "fm_finetune": {"arms": ["A7-CBraMod-ft", "A7-LaBraM-ft"], "cap_passes": 3,
   "grid": {"lr": [3e-5, 1e-4, 3e-4], "layer_decay": [0.65, 0.8, 1.0], "warmup_share": [0.05, 0.1], "unfrozen": ["all", "last_6_layers"], "head_lr_ratio": [10, 30]},
   "default": {"lr": 1e-4, "layer_decay": 1.0, "warmup_share": 0.1, "unfrozen": "all", "head_lr_ratio": 10},
   "fixed": {"optimizer": "AdamW wd 0.05", "schedule": "warm-up then cosine", "loss": "L1 years", "batch": 16, "input": "recorded reference, encoder channel order, 200 Hz, /100 uV", "aggregation": "median over clean epochs"}},
 "gpr": {"arms": ["A1-G", "A2", "A3-G"], "cap_passes": None,
   "grid": {"matern_nu": [0.5, 1.5, 2.5], "ard": [False, True], "target": ["years", "log1p_years"]},
   "default": {"matern_nu": 2.5, "ard": False, "target": "years"},
   "fixed": {"kernel": "Constant x Matern + White, normalize_y, 2 restarts, random_state 0", "preprocessing": "train-fold median imputation, standardisation"}},
 "lgbm": {"arms": ["A1-L", "A3-L"], "cap_passes": None,
   "grid": {"learning_rate": [0.01, 0.03, 0.1], "num_leaves": [7, 15, 31], "min_child_samples": [5, 10, 20], "colsample_bytree": [0.5, 0.8], "n_estimators": [300, 500, 1000]},
   "default": {"learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 10, "colsample_bytree": 0.8, "n_estimators": 500},
   "fixed": {"subsample": 0.8, "subsample_freq": 1, "reg_lambda": 1.0, "random_state": "seed", "target": "years"}},
}
FIXED_ARMS = {"A0": "Dev median", "A1": "G0 region qEEG GPR (registered reference recipe)", "A4a": "Res-NN as published (untuned)",
              "A6r": "filterbank tangent-space ridge, alpha by inner PredefinedSplit grid 1e-2..1e5 (registered fitting procedure)",
              "A7-frozen": "embedding summary + ridge, alpha by inner grid (registered fitting procedure)",
              "S_EEG/S_all": "non-negative ridge, penalty 1.0 (6.3)"}
out = {"families": {}, "fixed_arms": FIXED_ARMS}
for name, f in FAM.items():
    keys = list(f["grid"]); combos = [dict(zip(keys, v)) for v in itertools.product(*[f["grid"][k] for k in keys])]
    rest = [c for c in combos if c != f["default"]]
    seed = int.from_bytes(hashlib.sha256(f"p5-menu-{name}".encode()).digest()[:8], "big")
    idx = np.random.Generator(np.random.PCG64(seed)).choice(len(rest), 11, replace=False)
    rows = [f["default"]] + [rest[i] for i in idx]
    out["families"][name] = {"arms": f["arms"], "cap_passes": f["cap_passes"], "fixed": f["fixed"],
                             "rows": [{"row": f"{name}-{j + 1:02d}", **r} for j, r in enumerate(rows)]}
json.dump(out, open("design/freeze/trial_rows.json", "w"), indent=1)
print({k: len(v["rows"]) for k, v in out["families"].items()})
