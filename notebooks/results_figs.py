"""Render held-out results from the frozen scores without refitting models."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs/final"
TABLES = ROOT / "drafts/tables"
FIGURES = ROOT / "figures/results"
BLUE, PURPLE = "#4477AA", "#882255"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(name, title, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / f"{name}.csv", index=False)
    def cells(values):
        return "| " + " | ".join(values) + " |"
    lines = [f"# {name}. {title}", "", cells(frame.columns), cells(["---"] * len(frame.columns))]
    for row in frame.fillna("").itertuples(index=False, name=None):
        lines.append(cells([f"{x:.2f}" if isinstance(x, float) else str(x) for x in row]))
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


def decision(c, margin):
    d = c["decision"] if margin == "0.10" else c["supplementary"][margin]
    findings = []
    if d["direction"]:
        winner = c[d["direction"].split()[0]]
        findings.append(f"{winner} has lower MAE.")
    if d["equivalence"]:
        findings.append(f"Equivalent within {margin} years.")
    if d["unresolved"]:
        lo, hi = c["sim"]
        findings.append(f"The simultaneous interval was [{lo:.2f}, {hi:.2f}] years. "
                        f"Direction and equivalence within {margin} years were unresolved.")
    if d["uninformative"]:
        findings.append("Uninformative interval.")
    return " ".join(findings)


def make_tables(score, arms, selected, primary):
    sec = score["secondary"]
    per = sec["per_arm"]
    rows = []
    for arm in arms:
        role = ", ".join(k for k in ("D*", "F*", "e*", "A3-x") if selected[k] == arm)
        row = {"Arm": arm, "Role": "Stack" if arm.startswith("S_") else role}
        for metric, label in [("MAE","MAE (y)"), ("RMSE","RMSE (y)"), ("R2","R²"), ("pearson_r","Pearson r")]:
            value = per[arm][metric]
            bounds = per[arm]["intervals"][metric]
            row[label] = value if value is not None else "undefined"
            row[label+" lower"], row[label+" upper"] = bounds or ("undefined", "undefined")
        rows.append(row)
    rows.append({"Arm":"A4a", "Status":"not evaluated", "Reason":score["not_evaluated"]["A4a"]})
    table("T1", "Common metrics on T with pointwise 95% bootstrap intervals", rows)
    rows = []
    for key, c in primary.items():
        row = {"Contrast":key, "A":c["A"], "B":c["B"], "MAE difference (y)":c["estimate"]}
        for field in ["sim","pointwise"]:
            row[field+" lower"], row[field+" upper"] = c[field]
        for margin in ("0.10","0.05","0.15"):
            row[f"Decision at {margin} y"] = decision(c, margin)
        rows.append(row)
    table("T2", "Primary MAE contrasts (A minus B), 95% intervals and margin decisions", rows)

    rows = []
    def add(metric, arm, group, value, bounds, interval="Pointwise 95%", **details):
        rows.append({"Metric":metric, "Arm or contrast":arm, "Group":group,
                     "Estimate":value, "Lower":bounds[0], "Upper":bounds[1],
                     "Interval":interval, **details})
    for arm in arms:
        a = per[arm]
        for key, label in [("band_weighted_MAE","Band-weighted MAE (y)"),("age_bias_slope","Age-bias slope (y/y)")]:
            add(label, arm, "All", a[key], a["intervals"][key])
        for band, v in a["by_band"].items():
            add("MAE (y)", arm, f"Band {band}", v["MAE"], v["pointwise95"], n=str(v["n"]))
        add("MAE rank set", arm, "All", "", sec["rank_sets"]["rank_set"][arm], "Simultaneous 95% rank set")
    for arm, groups in sec["coverage_80"].items():
        for group, v in groups.items():
            add("80% interval coverage", arm, group, v["covered"]/v["assessed"], v["wilson90"],
                "Wilson 90%", covered=str(v["covered"]), n=str(v["assessed"]))
    for key, v in sec["windows"].items():
        add("Window MAE difference (y)", key, "Eligible", v["estimate"], v["pointwise95"],
            n=str(v["n_T"]), n_Dev=str(v["n_Dev"]))
    for arm, v in sec["reference_average_minus_recorded"].items():
        add("Average minus recorded MAE (y)", arm, "Frozen", v["estimate"], v["pointwise95"])
    table("T3", "Secondary outcomes on T", rows)


def panels(data, per, chosen, agreement):
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(7, 5.8), layout="constrained")
    age = data["age"]
    for ax, (role, arm) in zip(axes.flat, chosen.items()):
        pred = data[arm]
        if agreement:
            diff = pred - age
            bias, width = diff.mean(), 1.96 * diff.std(ddof=1)
            ax.scatter((age+pred)/2, diff, s=8, color=BLUE, alpha=.5, linewidths=0)
            for level, style in [(bias,"-"), (bias-width,"--"), (bias+width,"--")]:
                ax.axhline(level, color=PURPLE, linestyle=style, linewidth=1)
            detail = f"Bias {bias:.2f} y   Limits [{bias-width:.2f}, {bias+width:.2f}] y"
        else:
            ax.scatter(age, pred, s=8, color=BLUE, alpha=.5, linewidths=0)
            limits = data[["age", *chosen.values()]].agg(["min","max"])
            ends = [limits.loc["min"].min(), limits.loc["max"].max()]
            ax.plot(ends, ends, "--", color="#444444", linewidth=1)
            ax.set_aspect("equal", adjustable="box")
            detail = f"MAE {per[arm]['MAE']:.2f} y"
        ax.set_title((role if role == arm else f"{role}  {arm}") + "\n" + detail, fontsize=10)
    fig.supxlabel("Mean of predicted and released age (y)" if agreement else "Released age (y)")
    fig.supylabel("Predicted minus released age (y)" if agreement else "Predicted age (y)")
    fig.suptitle(f"{len(age)} test children" + (" · 95% limits of agreement" if agreement else ""))
    save(fig, "R2" if agreement else "R1")


def main():
    score = read(FINAL / "score_T.json")
    freeze = read(FINAL / "FREEZE_T.json")
    selected = read(ROOT / "outputs/crossfit/selection.json")["selected"]
    data = pd.read_csv(FINAL / "figdata_T_common.csv")
    sec = score["secondary"]
    per = sec["per_arm"]
    assert selected == freeze["selected"] and set(freeze["rank_roster"]) == set(sec["rank_sets"]["rank_set"])
    arms = sorted(freeze["rank_roster"], key=lambda a: per[a]["MAE"])
    ranks = sec["rank_sets"]["rank_set"]
    primary = {k:score["primary"][k] for k in ("P1","P2","P3","P4")}
    chosen = {k:selected[k] for k in ("D*","F*","e*")}
    chosen["S_all"] = "S_all"
    n = len(data)
    assert n == data["file"].nunique() == score["fallbacks_T"]["n"]
    for arm in chosen.values():
        error = data[arm] - data["age"]
        assert np.isfinite(error).all() and np.isclose(error.abs().mean(), per[arm]["MAE"])
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype":42, "font.size":9, "axes.spines.top":False, "axes.spines.right":False})
    make_tables(score, arms, selected, primary)
    for agreement in (False, True):
        panels(data, per, chosen, agreement)

    fig, ax = plt.subplots(figsize=(7,3.3), layout="constrained")
    ax.axvspan(-.10,.10, color="#EEEEEE", label="±0.10 y")
    ax.axvline(0, color="#777777", linestyle=":", linewidth=1)
    labels = []
    for i,(key,c) in enumerate(primary.items()):
        labels.append(f"{key}   {c['A']} − {c['B']}")
        ax.hlines(i, *c["sim"], color="#222222", linewidth=1.2, label="Simultaneous" if i==0 else None)
        ax.hlines(i, *c["pointwise"], color=BLUE, linewidth=4, label="Pointwise" if i==0 else None)
        ax.plot(c["estimate"], i, "D", color=PURPLE, markersize=5)
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.5,-.5)
    ax.set_xlabel("MAE difference (y)")
    ax.set_title(f"95% bootstrap intervals · {n} test children")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.28), ncols=3, frameon=False)
    save(fig,"R3")

    fig, ax = plt.subplots(figsize=(7,6.4), layout="constrained")
    for i,arm in enumerate(arms):
        ax.hlines(i, *per[arm]["intervals"]["MAE"], color=BLUE, linewidth=2)
        ax.plot(per[arm]["MAE"],i,"o", color=PURPLE, markersize=4)
    ax.set_yticks(range(len(arms)), arms)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("MAE (y)")
    ax.set_title(f"Pointwise 95% bootstrap intervals · {n} test children")
    right = ax.secondary_yaxis("right")
    right.set_yticks(range(len(arms)), [f"{ranks[a][0]}–{ranks[a][1]}" for a in arms])
    right.set_ylabel("Simultaneous rank set")
    save(fig,"R4")


if __name__ == "__main__":
    main()

