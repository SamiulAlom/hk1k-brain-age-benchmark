"""Result figures of the paper, drawn from saved outputs only (nothing is fitted or scored here)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_names import FAMILY, GROUPS, NAMES, STYLE

ROOT = Path(__file__).resolve().parents[1]
FINAL, XAI, FIG = ROOT / "outputs/final", ROOT / "outputs/xai", ROOT / "figures/results"
INK, GREY = "#222222", "#8A8A8A"
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .7, "pdf.fonttype": 42, "xtick.major.width": .7, "ytick.major.width": .7, "legend.frameon": False})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


def tag(ax, letter, title, x=0):
    ax.set_title(f"$\\bf{{{letter}}}$  {title}", loc="left", x=x)


def ranking(score):
    """MAE of every model with its interval and rank set."""
    per, ranks = score["secondary"]["per_arm"], score["secondary"]["rank_sets"]["rank_set"]
    arms = sorted(ranks, key=lambda a: per[a]["MAE"])
    fig, ax = plt.subplots(figsize=(6.7, 4.7), layout="constrained")
    for i, a in enumerate(arms):
        color, marker = STYLE[FAMILY[a]]; m = per[a]["MAE"]; lo, hi = per[a]["intervals"]["MAE"]
        if i % 2 == 0:
            ax.axhspan(i - .5, i + .5, color="#F5F6F8", zorder=0)
        ax.plot([lo, hi], [i, i], color=color, lw=1.6); ax.plot(m, i, marker, color=color, ms=5.5, mec=color if marker in "PX" else "white", mew=.5)
        ax.text(3.62, i, f"{m:.2f}", va="center", ha="right"); lo_r, hi_r = ranks[a]
        ax.text(4.05, i, f"{lo_r}–{hi_r}" if lo_r != hi_r else f"{lo_r}", va="center", ha="right")
    ax.text(3.62, -1, "MAE", ha="right", va="center", weight="bold"); ax.text(4.05, -1, "Rank set", ha="right", va="center", weight="bold")
    ax.set_yticks(range(len(arms)), [NAMES[a] for a in arms]); ax.set_ylim(len(arms) - .5, -1.6); ax.set_xlim(0, 4.08)
    ax.set_xticks([0, .5, 1, 1.5, 2, 2.5, 3]); ax.set_xlabel("Mean absolute error (years)", x=.37); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.6, ms=5.5, mec=c if m in "PX" else "white", label=f) for f, (c, m) in STYLE.items()]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(.40, .62))
    save(fig, "P1_ranking")


def agreement(data):
    """Predicted against released age, and the difference against the mean."""
    arms = ["A7-LaBraM-ft", "A4b", "A1-G", "S_all"]
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.9), layout="constrained", sharey="row", sharex="row")
    for j, a in enumerate(arms):
        color = STYLE[FAMILY[a]][0]; p, y = data[a], data["age"]; d = p - y; b, w = d.mean(), 1.96 * d.std(ddof=1)
        top, low = axes[0, j], axes[1, j]
        top.plot([0, 17], [0, 17], color=INK, lw=.8, ls="--"); top.scatter(y, p, s=7, color=color, alpha=.55, lw=0)
        top.set(xlim=(-.5, 17), ylim=(-.5, 17), xticks=[0, 5, 10, 15], yticks=[0, 5, 10, 15]); top.set_aspect("equal"); top.set_title(NAMES[a])
        top.set_xlabel("Released age (years)")
        low.axhspan(b - w, b + w, color=color, alpha=.12, lw=0); low.axhline(b, color=INK, lw=.9)
        low.scatter((p + y) / 2, d, s=7, color=color, alpha=.55, lw=0)
        for v, va, off in ((b + w, "bottom", .08), (b - w, "top", -.08)):
            low.axhline(v, color=INK, lw=.7, ls="--"); low.text(16.8, v + off, f"{v:+.2f}".replace("-", "−"), ha="right", va=va, fontsize=7.5)
        low.set(xlim=(-.5, 17), ylim=(-4.6, 4.6), xticks=[0, 5, 10, 15]); low.set_xlabel("Mean of the two (years)")
    axes[0, 0].set_ylabel("Predicted age (years)"); axes[1, 0].set_ylabel("Predicted − released (years)")
    axes[0, 0].text(-.42, 1.06, "a", transform=axes[0, 0].transAxes, weight="bold", fontsize=10); axes[1, 0].text(-.42, 1.02, "b", transform=axes[1, 0].transAxes, weight="bold", fontsize=10)
    save(fig, "P2_agreement")


def contrasts(score):
    """The four main comparisons, and MAE by age group."""
    per = score["secondary"]["per_arm"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.9), layout="constrained", width_ratios=[1.12, 1])
    labels = {"P1": "EEG ResNet\nvs EEG GPR", "P2": "EEG+ECG GPR\nvs EEG GPR", "P3": "EEG+ECG stack\nvs EEG stack", "P4": "Fine-tuned LaBraM\nvs EEG ResNet"}
    a1.axvspan(-.10, .10, color="#E9EDF3", lw=0); a1.axvline(0, color=INK, lw=.8, ls=":")
    for i, k in enumerate(labels):
        c = score["primary"][k]
        a1.plot(c["sim"], [i, i], color=INK, lw=1.1, label="Simultaneous 95%" if i == 0 else None)
        a1.plot(c["pointwise"], [i, i], color="#0072B2", lw=4.5, solid_capstyle="butt", label="Pointwise 95%" if i == 0 else None)
        a1.plot(c["estimate"], i, "o", color="white", mec=INK, ms=5, mew=1)
    a1.text(0, -.62, "equivalence zone", ha="center", va="center", fontsize=7.5, color="#555555")
    a1.set_yticks(range(4), [f"{k}: {v}" for k, v in labels.items()]); a1.set_ylim(3.5, -.85); a1.set_xlim(-.3, .15); a1.set_xlabel("Difference in MAE (years)")
    a1.legend(loc="upper center", bbox_to_anchor=(.35, -.2), ncols=2, handlelength=1.4, columnspacing=1.2); a1.text(-.50, 1.03, "a", transform=a1.transAxes, weight="bold", fontsize=10); a1.set_title("Main comparisons")
    for n, a in enumerate(["A7-LaBraM-ft", "A4b", "A1-G", "A8-Seq"]):
        color, marker = STYLE[FAMILY[a]]; b = [per[a]["by_band"][str(i)] for i in range(6)]; x = np.arange(6) + (n - 1.5) * .09
        m = np.array([v["MAE"] for v in b]); lo, hi = np.array([v["pointwise95"] for v in b]).T
        a2.errorbar(x, m, [m - lo, hi - m], color=color, marker=marker, ms=4.5, lw=1.2, elinewidth=.9, mec="white", mew=.4, label=NAMES[a])
    a2.set_xticks(range(6), GROUPS, rotation=30, ha="right"); a2.set_ylim(0); a2.set_xlabel("Age group (years)"); a2.set_ylabel("MAE (years)")
    a2.legend(loc="upper left"); a2.text(-.16, 1.03, "b", transform=a2.transAxes, weight="bold", fontsize=10); a2.set_title("Error by age group")
    save(fig, "P3_contrasts")


def confusion(extra, more):
    """Age groups: released (rows) against predicted (columns), in % of each row."""
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 5.1), layout="constrained", sharey=True, sharex=True)
    for j, (ax, a) in enumerate(zip(axes.flat, SHOW)):
        cm = np.array(more["arms"][a]["confusion"]); pct = 100 * cm / cm.sum(1, keepdims=True)
        im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for r in range(6):
            for c in range(6):
                if cm[r, c]:
                    ax.text(c, r, cm[r, c], ha="center", va="center", fontsize=8, color="white" if pct[r, c] > 55 else INK)
        ax.set_xticks(range(6), GROUPS, rotation=40, ha="right"); ax.set_yticks(range(6), GROUPS); ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{NAMES[a]}\naccuracy {100 * extra['arms'][a]['accuracy']:.0f}%"); letter(ax, "abcdef"[j], -.06)
    fig.supxlabel("Predicted age group (years)", fontsize=8.5); fig.supylabel("Released age group (years)", fontsize=8.5); fig.colorbar(im, ax=axes, shrink=.75, label="% of released group", pad=.01)
    save(fig, "P4_confusion")


XY = {"Fp1": (-.27, .83), "Fp2": (.27, .83), "F7": (-.71, .51), "F3": (-.36, .45), "Fz": (0, .43), "F4": (.36, .45), "F8": (.71, .51),
      "T3": (-.88, 0), "C3": (-.44, 0), "Cz": (0, 0), "C4": (.44, 0), "T4": (.88, 0), "T5": (-.71, -.51), "P3": (-.36, -.45), "Pz": (0, -.43),
      "P4": (.36, -.45), "T6": (.71, -.51), "O1": (-.27, -.83), "O2": (.27, -.83)}  # schematic 10-20 positions


def explain():
    """What the EEG GPR and the EEG ResNet rely on."""
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.6), layout="constrained", width_ratios=[1.15, 1])
    ax = axes[0, 0]
    bands = {"delta": "Delta", "theta": "Theta", "alpha": "Alpha", "sigma": "Sigma", "beta": "Beta", "logtot": "Total power"}
    regions = {"LT": "Left\ntemporal", "LP": "Left para-\nsagittal", "MID": "Midline", "RP": "Right para-\nsagittal", "RT": "Right\ntemporal"}
    grid = pd.DataFrame(read(XAI / "xai_feat.json")["band_region"]).pivot_table(index="band", columns="region", values="mae_increase", aggfunc="sum").loc[list(bands), list(regions)].to_numpy()
    im = ax.imshow(grid, cmap="Greens", vmin=0, vmax=grid.max(), aspect="auto"); ax.axhline(4.5, color="white", lw=2.5)
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, f"{v:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=7.5, color="white" if v > .55 * grid.max() else INK)
    ax.set_xticks(range(5), regions.values(), fontsize=7.5); ax.set_yticks(range(6), bands.values()); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=.8, label="Rise in MAE (years)"); tag(ax, "a", "EEG GPR: features", -.2)

    ax = axes[0, 1]
    ig = pd.read_csv(XAI / "ig_channel_map.csv"); ig = ig[ig["space"] == "model_input"].set_index("channel")["mean_abs_ig"] * 1000
    assert len(ig) == 18
    cmap = plt.get_cmap("Blues"); norm = plt.Normalize(0, ig.max())
    ax.add_patch(plt.Circle((0, 0), 1.02, fill=False, color=GREY, lw=1.2)); ax.plot([-.12, 0, .12], [1.01, 1.16, 1.01], color=GREY, lw=1.2)
    for name, v in ig.items():
        (x0, y0), (x1, y1) = (XY[e] for e in name.split("-")); ax.plot([x0, x1], [y0, y1], color=cmap(norm(v)), lw=9, solid_capstyle="butt", zorder=1)
    for e, (x, y) in XY.items():
        ax.plot(x, y, "o", color="white", mec=INK, ms=13, mew=.6, zorder=2); ax.text(x, y - .01, e, ha="center", va="center", fontsize=6.5, zorder=3)
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.2)); ax.set_aspect("equal"); ax.axis("off")
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, shrink=.8, label="Mean |IG| (10$^{-3}$ years)"); tag(ax, "b", "EEG ResNet: derivations")

    ax = axes[1, 0]; t = pd.read_csv(XAI / "ig_time_profile.csv").sort_values("second"); x, v = t["second"] + .5, t["mean_abs_ig"] * 1000
    ax.fill_between(x, 0, v, color="#0072B2", alpha=.15, lw=0); ax.plot(x, v, color="#0072B2", marker="o", ms=3, lw=1.3)
    ax.set(xlim=(0, 30), ylim=(0, v.max() * 1.15)); ax.set_xlabel("Time within the epoch (s)"); ax.set_ylabel("Mean |IG| (10$^{-3}$ years)"); tag(ax, "c", "EEG ResNet: time", -.2)

    ax = axes[1, 1]; comp = read(XAI / "deletion.json")["comparisons"]; c = [comp[f"A4b_{k}"] for k in (2, 4, 6)]; x = np.arange(3); w = .36
    ax.bar(x - w / 2, [d["top_increase"] for d in c], w, color="#0072B2", label="Highest attribution")
    ax.bar(x + w / 2, [d["random_increase"] for d in c], w, color="#C9CED6", hatch="//", edgecolor="white", label="Random")
    ax.set_xticks(x, ["2", "4", "6"]); ax.set_xlabel("Derivations set to zero"); ax.set_ylabel("Rise in MAE (years)"); ax.legend(loc="upper left"); tag(ax, "d", "EEG ResNet: deletion", -.2)
    save(fig, "P5_explain")


SHOW = ["A7-LaBraM-ft", "A4b", "A9", "S_all", "A1-G", "A8-Seq"]          # the same six models in the confusion, ROC and per-group figures
LINE = {"A7-LaBraM-ft": "#E69F00", "A4b": "#0072B2", "A9": "#CC79A7", "S_all": "#56B4E9", "A1-G": "#009E73", "A8-Seq": "#D55E00"}


def letter(ax, l, x=-.1, y=1.04):
    ax.text(x, y, l, transform=ax.transAxes, weight="bold", fontsize=10)


def bare(ax):
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def metric_map(score, extra, more):
    """Common classification metrics of all models, and the six models as bars."""
    per = score["secondary"]["per_arm"]; arms = sorted(more["arms"], key=lambda a: per[a]["MAE"])
    cols = [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "sensitivity"), ("Specificity", "specificity"), ("F1 score", "f1"), ("Weighted κ", "weighted_kappa"), ("AUROC", None)]
    value = lambda a, k: more["arms"][a]["mean_auroc"] if k is None else extra["arms"][a][k]
    grid = np.array([[value(a, k) for _, k in cols] for a in arms])
    fig, (ax, b) = plt.subplots(2, 1, figsize=(6.9, 7.6), layout="constrained", height_ratios=[2.1, 1])
    im = ax.imshow(grid, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, f"{v:.3f}" if cols[j][1] is None else f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > .6 else INK)
    ax.set_xticks(range(len(cols)), [c for c, _ in cols]); ax.xaxis.tick_top(); ax.set_yticks(range(len(arms)), [NAMES[a] for a in arms]); bare(ax)
    fig.colorbar(im, ax=ax, shrink=.6, label="Score"); letter(ax, "a", -.27, 1.03)
    x, w = np.arange(len(cols)), .13
    for n, a in enumerate(SHOW):
        b.bar(x + (n - 2.5) * w, [value(a, k) for _, k in cols], w * .92, color=LINE[a], label=NAMES[a])
    b.set_xticks(x, [c for c, _ in cols]); b.set_ylim(0, 1); b.set_ylabel("Score"); b.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3); letter(b, "b", -.09)
    save(fig, "P6_metrics")


def group_scores(more):
    """Precision, recall and F1 in every age group."""
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.8), layout="constrained", sharey=True)
    for j, (ax, (title, k)) in enumerate(zip(axes, (("Precision", "precision"), ("Recall", "recall"), ("F1 score", "f1")))):
        for n, a in enumerate(SHOW):
            ax.plot(range(6), more["arms"][a]["per_group"][k], color=LINE[a], marker="osD^vP"[n], ms=4.5, lw=1.3, mec="white", mew=.4, label=NAMES[a])
        ax.set_xticks(range(6), GROUPS, rotation=40, ha="right"); ax.set_ylim(0, 1.02); ax.set_title(title); ax.set_xlabel("Age group (years)"); ax.grid(axis="y", color="#E6E8EC", lw=.6); letter(ax, "abc"[j], -.06)
    axes[0].set_ylabel("Score"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncols=6, columnspacing=1, handlelength=1.6, fontsize=7.5)
    save(fig, "P7_groups")


def roc(more):
    """ROC curves for being at least as old as each cut point."""
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 5), layout="constrained")
    for j, ax in enumerate(axes.flat[:5]):
        ax.plot([0, 1], [0, 1], color=GREY, lw=.8, ls=":")
        for a in SHOW:
            r = more["arms"][a]["roc"][j]; ax.plot(r["fpr"], r["tpr"], color=LINE[a], lw=1.3)
            ax.text(.97, .05 + .085 * (5 - SHOW.index(a)), f"{r['auroc']:.3f}", color=LINE[a], ha="right", transform=ax.transAxes, fontsize=8, weight="bold")
        ax.text(.97, .05 + .085 * 6, "AUROC", ha="right", transform=ax.transAxes, fontsize=7.5)
        ax.set(xlim=(-.015, 1), ylim=(0, 1.015), xticks=[0, .5, 1], yticks=[0, .5, 1]); ax.set_aspect("equal"); ax.set_title(f"Age ≥ {r['cut']:.2f} years"); letter(ax, "abcde"[j], -.16)
        ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
    ax = axes.flat[5]; ax.axis("off"); ax.legend(handles=[plt.Line2D([], [], color=LINE[a], lw=2, label=NAMES[a]) for a in SHOW], loc="center", fontsize=9, labelspacing=.9)
    save(fig, "P8_roc")


BAND = {"delta": "delta", "theta": "theta", "alpha": "alpha", "sigma": "sigma", "beta": "beta", "logtot": "total power"}
PERIOD = {"pre": "before onset", "post": "after onset", "diff": "change", "iqr": "spread"}
HEART = {"meanrr": "Mean RR interval", "hr": "Heart rate", "sdnn": "SDNN", "rmssd": "RMSSD", "pnn50": "pNN50", "loglf": "LF power", "loghf": "HF power", "loghfw": "Wide HF power", "lfhf": "LF/HF ratio"}
SHAPE = {"m_ramp": "R-wave amplitude", "m_qrs50_ms": "QRS width", "m_rms": "Beat RMS amplitude"}


def feature_label(f):
    if f in SHAPE:
        return SHAPE[f]
    kind, period, *rest = f.split("_")
    return f"{rest[0]} {BAND[rest[1]]}, {PERIOD[period]}" if kind == "qc" else f"{HEART[rest[0]]}, {PERIOD[period]}"


def shap_summary():
    """SHAP values of the two tree models on the test children."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.9), layout="constrained"); cmap = plt.get_cmap("coolwarm"); rng = np.random.default_rng(0)
    for j, (ax, arm) in enumerate(zip(axes, ("A1-L", "A3-L"))):
        d = pd.read_csv(XAI / f"shap_top20_{arm}.csv"); order = list(dict.fromkeys(d["feature"]))[:15]
        for i, f in enumerate(order):
            g = d[d["feature"] == f]; rank = g["value"].rank(pct=True); bins = np.round(g["shap"] / (d["shap"].abs().max() / 45)); crowd = g.groupby(bins)["shap"].transform("size").to_numpy()
            ax.scatter(g["shap"], i + rng.uniform(-1, 1, len(g)) * np.minimum(.36, crowd * .012), c=np.where(rank.isna(), .5, rank), cmap=cmap, vmin=0, vmax=1, s=4, lw=0, rasterized=True)
        ax.axvline(0, color=GREY, lw=.8); ax.set_yticks(range(len(order)), [feature_label(f) for f in order], fontsize=7.2); ax.set_ylim(len(order) - .4, -.6); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        ax.set_xlabel("SHAP value (years)"); ax.set_title(NAMES[arm]); letter(ax, "ab"[j], -.62, 1.02)
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), cmap), ax=axes, shrink=.6, ticks=[0, 1], pad=.02); bar.ax.set_yticklabels(["Low", "High"]); bar.set_label("Feature value (rank)", labelpad=-8)
    save(fig, "P9_shap")


def occlusion():
    """Rise in MAE after a frequency band or a scalp region is removed from the input."""
    d = pd.DataFrame(read(XAI / "occlusion.json")); arms = ["A4b", "A7-LaBraM-ft"]; parts = {
        "band": {"delta": "Delta\n0.5–4", "theta": "Theta\n4–8", "alpha": "Alpha\n8–12", "sigma": "Sigma\n12–16", "beta": "Beta\n16–30", "above30": "Above\n30 Hz"},
        "region": {"LT": "Left\ntemporal", "LP": "Left para-\nsagittal", "MID": "Midline", "RP": "Right para-\nsagittal", "RT": "Right\ntemporal"}}
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 5.2), layout="constrained")
    for j, kind in enumerate(("band", "region")):
        ax = axes[0, j]; names = parts[kind]
        for n, a in enumerate(arms):
            g = d[(d.arm == a) & (d.kind == kind)].set_index("part"); keys = [k for k in names if k in g.index]; x = np.array([list(names).index(k) for k in keys]) + (n - .5) * .38
            v = g.loc[keys, "mae_rise"].to_numpy(); ci = np.array(g.loc[keys, "ci95"].tolist())
            ax.bar(x, v, .36, color=LINE[a], label=NAMES[a]); ax.errorbar(x, v, [v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor=INK, elinewidth=.9, capsize=2)
        ax.axhline(0, color=INK, lw=.7); ax.set_xticks(range(len(names)), names.values(), fontsize=7.2); ax.set_ylabel("Rise in MAE (years)"); ax.set_title("Frequency band removed" if j == 0 else "Scalp region removed"); letter(ax, "ab"[j], -.18)
        if j == 0:
            ax.set_ylim(top=ax.get_ylim()[1] * 1.3); ax.legend(loc="upper right", ncols=2, columnspacing=1)
    for j, a in enumerate(arms):
        ax = axes[1, j]; g = d[(d.arm == a) & (d.kind == "band")].set_index("part"); keys = [k for k in parts["band"] if k in g.index]
        m = np.array(g.loc[keys, "by_group"].tolist()); top = np.abs(m).max(); im = ax.imshow(m, cmap="RdBu_r", vmin=-top, vmax=top, aspect="auto")
        for (r, c), v in np.ndenumerate(m):
            ax.text(c, r, f"{v:.2f}".replace("-0.00", "0.00").replace("-", "−"), ha="center", va="center", fontsize=7.5, color="white" if abs(v) > .6 * top else INK)
        ax.set_yticks(range(len(keys)), [parts["band"][k].split("\n")[0] + (" 30 Hz" if k == "above30" else "") for k in keys]); ax.set_xticks(range(6), GROUPS, rotation=35, ha="right"); ax.set_xlabel("Age group (years)"); bare(ax)
        ax.set_title(f"{NAMES[a]}: bands by age"); fig.colorbar(im, ax=ax, shrink=.8, label="Rise in MAE (years)"); letter(ax, "cd"[j], -.18)
    save(fig, "P10_occlusion")


def examples():
    """Two test epochs with the attribution of the EEG ResNet as colour."""
    from matplotlib.collections import LineCollection
    d = pd.read_csv(XAI / "ig_examples.csv"); fig, axes = plt.subplots(1, 2, figsize=(7, 5.4), layout="constrained", sharey=True)
    for j, (ax, (g, e)) in enumerate(zip(axes, d.groupby("group"))):
        names = list(dict.fromkeys(e["derivation"])); sig = np.array([e.loc[e.derivation == n, "signal"] for n in names]); ig = np.array([e.loc[e.derivation == n, "ig"] for n in names])
        smooth = np.array([np.convolve(np.abs(v), np.ones(32) / 32, "same") for v in ig]); top = np.quantile(smooth, .99); gap = np.quantile(np.abs(sig), .99) * 1.6; t = np.arange(sig.shape[1]) / 64
        for i, n in enumerate(names):
            y = sig[i] / gap - i; seg = np.stack([np.column_stack([t[:-1], y[:-1]]), np.column_stack([t[1:], y[1:]])], 1)
            lc = LineCollection(seg, cmap="plasma_r", norm=plt.Normalize(0, 1), lw=.7, rasterized=True); lc.set_array(np.clip(smooth[i][:-1] / top, 0, 1)); ax.add_collection(lc)
        ax.set(xlim=(0, 30), ylim=(-len(names) + .2, 1)); ax.set_yticks(-np.arange(len(names)), names, fontsize=7.5); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
        ax.set_xlabel("Time (s)"); ax.set_title(f"Released age {e['age'].iloc[0]:.2f} years"); letter(ax, "ab"[j], -.04)
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), "plasma_r"), ax=axes, shrink=.6, ticks=[0, 1]); bar.ax.set_yticklabels(["Low", "High"]); bar.set_label("Attribution", labelpad=-8)
    save(fig, "P11_examples")



def main():
    score, extra = read(FINAL / "score_T.json"), read(FINAL / "common_metrics_T.json"); more = read(FINAL / "extended_metrics_T.json")
    data = pd.read_csv(FINAL / "figdata_T_common.csv"); assert len(data) == 413
    split = pd.read_csv(ROOT / "outputs/g0/split.csv"); lim = split.groupby("band")["age"].agg(["min", "max"]).round(1)
    assert [f"{lo:.1f}–{hi:.1f}" for lo, hi in lim.to_numpy()] == GROUPS, lim
    ranking(score); agreement(data); contrasts(score); confusion(extra, more); explain()
    metric_map(score, extra, more); group_scores(more); roc(more)
    for draw, source in ((shap_summary, "shap_top20_A1-L.csv"), (occlusion, "occlusion.json"), (examples, "ig_examples.csv")):
        if (XAI / source).exists(): draw()
        else: print("not drawn, no", source)


if __name__ == "__main__":
    main()
