"""Render the explainability summary (Fig. 6) from outputs/xai/ only; no model is refitted."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
XAI = ROOT / "outputs/xai"
FIGURES = ROOT / "figures/results"
BLUE, PURPLE, GREY = "#4477AA", "#882255", "#BBBBBB"

BANDS = [("delta", "Delta"), ("theta", "Theta"), ("alpha", "Alpha"),
         ("sigma", "Sigma"), ("beta", "Beta"), ("logtot", "Log total power")]
REGIONS = [("LT", "L temp."), ("LP", "L para."), ("MID", "Midline"),
           ("RP", "R para."), ("RT", "R temp.")]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def panel_heatmap(ax, fig):
    rows = pd.DataFrame(read(XAI / "xai_feat.json")["band_region"])
    grid = rows.pivot_table(index="band", columns="region", values="mae_increase", aggfunc="sum")
    grid = grid.loc[[b for b, _ in BANDS], [r for r, _ in REGIONS]]
    vals = grid.to_numpy()
    lim = np.abs(vals).max()
    im = ax.imshow(vals, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.axhline(4.5, color="black", lw=0.8)  # separates relative bands from total power
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            ax.text(j, i, f"{v:.2f}".replace("-0.00", "0.00"), ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 * lim else "black")
    ax.set_xticks(range(len(REGIONS)), [l for _, l in REGIONS], rotation=30, ha="right")
    ax.set_yticks(range(len(BANDS)), [l for _, l in BANDS])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.set_label("Summed MAE change (years)")
    ax.set_title("(a) Feature model (F*)\npermutation importance", loc="left", fontsize=9)


def panel_channels(ax):
    ig = pd.read_csv(XAI / "ig_channel_map.csv")
    ig = ig[ig["space"] == "model_input"].sort_values("mean_abs_ig")
    ax.barh(ig["channel"], ig["mean_abs_ig"], color=BLUE)
    ax.set_xlim(left=0)
    ax.set_xlabel("Mean |IG| (years)")
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title("(b) Scratch network (D*)\nattribution by derivation", loc="left", fontsize=9)


def panel_time(ax):
    tp = pd.read_csv(XAI / "ig_time_profile.csv").sort_values("second")
    ax.plot(tp["second"] + 0.5, tp["mean_abs_ig"], color=BLUE, marker="o", ms=3, lw=1.2)
    ax.set_xlim(0, 30)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time within 30-s epoch (s; 1-s segments)")
    ax.set_ylabel("Mean |IG| (years)")
    ax.set_title("(c) Scratch network (D*)\nattribution over time", loc="left", fontsize=9)


def panel_deletion(ax):
    comp = read(XAI / "deletion.json")["comparisons"]
    ks = [2, 4, 6]
    c = [comp[f"A4b_{k}"] for k in ks]
    x = np.arange(len(ks))
    w = 0.36
    ax.bar(x - w / 2, [d["top_increase"] for d in c], w, color=PURPLE, label="Top-k by attribution")
    ax.bar(x + w / 2, [d["random_increase"] for d in c], w, color=GREY, hatch="//",
           edgecolor="white", label="Random k (mean of 100)")
    for xi, d in zip(x, c):
        lo, hi = d["ci95"]
        top = max(d["top_increase"], d["random_increase"])
        ax.text(xi, top + 0.05, f"top − random\n{d['difference']:.2f} [{lo:.2f}, {hi:.2f}]",
                ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [f"k = {k}" for k in ks])
    ax.set_xlim(-0.75, len(ks) - 0.35)  # room for the k = 2 label
    ax.set_xlabel("Derivations zeroed")
    ax.set_ylabel("Test MAE increase (years)")
    ax.set_ylim(0, max(d["top_increase"] for d in c) * 1.35)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("(d) Scratch network (D*)\ndeletion check (bootstrap 95% CI)", loc="left", fontsize=9)


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6), layout="constrained")
    panel_heatmap(axes[0, 0], fig)
    panel_channels(axes[0, 1])
    panel_time(axes[1, 0])
    panel_deletion(axes[1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"R5_xai.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
