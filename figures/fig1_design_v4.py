"""Figure 1, study design: flow of the children and the four comparisons."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent; d = pd.read_csv(HERE.parent / "outputs/g0/split.csv"); n = d["set"].value_counts()
assert (len(d), n["Dev"], n["T"]) == (1032, 619, 413); folds = d[d["set"] == "Dev"]["fold"].value_counts().sort_index().tolist(); assert len(folds) == 5
INK, GREY = "#1A1A1A", "#6E6E6E"; plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "pdf.fonttype": 42})
PAIRS = [("EEG ResNet", "EEG GPR", "network or features"), ("EEG+ECG GPR", "EEG GPR", "ECG added to features"), ("EEG+ECG stack", "EEG stack", "ECG added to a stack"), ("LaBraM, fine-tuned", "EEG ResNet", "pretrained or from scratch")]


def canvas(h):
    fig = plt.figure(figsize=(6.9, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 69); ax.set_ylim(h * 10, 0); ax.axis("off"); return fig, ax


def save(fig, name):
    for e in ("pdf", "png"): fig.savefig(HERE / f"{name}.{e}", dpi=600, facecolor="white")
    plt.close(fig)


def draw():
    fig, ax = canvas(5.6)
    def box(x, y, w, h, title, sub="", lw=.8, fill="white"):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fill, ec=INK, lw=lw)); ax.text(x, y - (1.05 if sub else 0), title, ha="center", va="center", weight="bold")
        if sub: ax.text(x, y + 1.25, sub, ha="center", va="center")
    def arrow(*pts):
        ax.plot(*zip(*pts[:-1]), color=INK, lw=.8, solid_joinstyle="miter"); ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, color=INK, lw=.8, shrinkA=0, shrinkB=0))
    ax.text(1.5, 2.2, "a", weight="bold", fontsize=10.5, va="center"); D, T, M = 20, 53, 36.5
    box(M, 3.6, 24, 5, "Helsinki Kids 1K", "1,032 children")
    ax.plot([M, M], [6.1, 8.2], color=INK, lw=.8); ax.plot([D, T], [8.2, 8.2], color=INK, lw=.8); arrow((D, 8.2), (D, 10.4)); arrow((T, 8.2), (T, 10.4))
    box(D, 12.9, 24, 5, "Development set", "619 children", fill="#EFEFEF"); box(T, 12.9, 24, 5, "Test set", "413 children", fill="#EFEFEF")
    for y, t, s in ((20.4, "Tuning", "fold 0 held out"), (27.6, "Cross-fitting", "folds 1–4 held out in turn"), (34.8, "Final fit", "all five folds")):
        arrow((D, y - 4.9 - (.1 if y < 21 else -.2)), (D, y - 2.5)); box(D, y, 24, 5, t, s)
    ax.plot([T, T], [15.4, 32.2], color=INK, lw=.8, ls=(0, (4, 3))); ax.text(T + 1.2, 24, "kept closed", va="center", style="italic")
    arrow((D + 12, 34.8), (T - 12, 34.8)); ax.text(M, 33.6, "models frozen", ha="center", va="center", style="italic", fontsize=7.6); arrow((T, 32.1), (T, 32.3)); box(T, 34.8, 24, 5, "Scoring", "once", lw=1.8)
    ax.text(1.5, 40.6, "b", weight="bold", fontsize=10.5, va="center"); ax.plot([7, 66], [42.6, 42.6], color=INK, lw=1)
    for x, t in ((8, "Model A"), (27, "Model B"), (43, "Question")): ax.text(x, 41, t, weight="bold", va="center")
    for i, (a, b, q) in enumerate(PAIRS):
        y = 44.6 + 2.9 * i
        for x, t in ((8, a), (27, b), (43, q)): ax.text(x, y, t, va="center")
    ax.plot([7, 66], [55.1, 55.1], color=INK, lw=1); save(fig, "fig1_design_v4")


draw()
