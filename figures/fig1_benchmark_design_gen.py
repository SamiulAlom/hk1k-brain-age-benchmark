"""Fig. 1 (p5-signal): benchmark design, sealed-gate metaphor. Content: Toni, design/005-figure-plan.md;
settled points: decisions/020. Layout merged from results/053 (Codex + Gemini). Drawn by Jack 2026-12-08.
Every number is a design fact from 005 (no outputs/ file read). Schematic glyphs carry no values.
Run: python fig1_benchmark_design_gen.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toni_draw import Fig

LAG, LAGT = "#0E6F8E", "#D2E9F0"      # lagoon: Dev
EMB, EMBT = "#B84A31", "#F8E1D8"      # ember: test set and all computed on it
INK = "#18233A"                        # night ink
SEC, RULE, BAND = "#56627A", "#AEB7C4", "#EDF0F3"
W = "#FFFFFF"
RB = "rounded=1;absoluteArcSize=1;arcSize=6;"
B = lambda s: f"<b>{s}</b>"
f = Fig(658, 604)

def rect(x, y, w, h, fill=W, stroke=INK, sw=1, dash=False, label="", fs=11, color=INK, extra=""):
    st = f"{RB}fillColor={fill};strokeColor={stroke};strokeWidth={sw};" + ("dashed=1;dashPattern=4 3;" if dash else "") + extra
    f.box(x, y, w, h, label, st, fs, color)

def txt(x, y, w, s, fs=11, align="center", color=INK, h=14):
    f.text(x, y, w, s, fs, align, color, h)

def dot(cx, cy, r=2.5, fill=INK, stroke=None):
    f.box(cx - r, cy - r, 2 * r, 2 * r, "", f"ellipse;fillColor={fill};strokeColor={stroke or fill};strokeWidth=1;")

def sheets(x, y, w, h, fill, stroke):
    for d in (6, 3):
        rect(x + d, y - d, w, h, fill, stroke, 1)
    rect(x, y, w, h, fill, stroke, 1)

def eeg_glyph(x, y):
    for k in range(3):
        yy = y + 4 * k
        f.line([(x, yy), (x + 4, yy - 2), (x + 8, yy + 2), (x + 12, yy - 2), (x + 16, yy)], SEC, 1, curved=True)

def ecg_glyph(x, y):
    f.line([(x, y), (x + 5, y), (x + 7, y - 6), (x + 9, y + 3), (x + 11, y), (x + 16, y)], SEC, 1)


FIL = r"E:/Claude/paper-system/playbook/figure-library/icons/tabler/icons/filled"
import base64
def ficon(name, x, y, size, color):
    svg = open(os.path.join(FIL, name + ".svg"), encoding="utf-8").read().replace("currentColor", color)
    b64 = base64.b64encode(svg.encode()).decode(); f.icons.add(name + " (filled)")
    f.cells.append(f'<mxCell id="{f._id()}" value="" style="shape=image;imageAspect=1;aspect=fixed;image=data:image/svg+xml,{b64};" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{size}" height="{size}" as="geometry"/></mxCell>')
def ic(name, x, y, size, color, outline=False):
    (f.icon(name, x, y, size, color, 2.2) if outline else ficon(name, x, y, size, color))
def tile(x, y, w, h, icon, l1, l2="", fill=LAGT, stroke=LAG, icol=LAG, dash=False, outline=False, sw=1):
    rect(x, y, w, h, fill, stroke, sw, dash=dash)
    ic(icon, x + w / 2 - 11, y + 5, 22, icol, outline)
    txt(x, y + 29, w, l1, 11); 
    if l2: txt(x, y + 41, w, l2, 11)

# ---------------- panel a ----------------
txt(0, 0, 14, B("a"), 14, "left", INK, 16)
ZT = 2
AX, AW = 16, 88                       # column A
MC = [118, 196, 274]; MW = 70         # model columns
DX, DW = 362, 92                      # development column
GX, GW = 466, 16                      # gate
OX = 494                              # locked test
R = [38, 131, 224]; RH = 56           # row tops
zones = [(AX - 8, AX + AW + 6, "Cohort and split"), (MC[0] - 4, MC[2] + MW + 4, "Models"), (DX - 4, DX + DW + 4, "Development"), (OX, 658, "Locked test")]
for x0, x1, t in zones:
    f.box(x0, ZT, x1 - x0, 18, "", f"fillColor={BAND};strokeColor=none;")
    txt(x0, ZT + 2, x1 - x0, B(t), 12, "center", INK, 14)

# gate
GB = 342
f.box(GX, ZT, GW, GB - ZT, "", f"fillColor={INK};strokeColor=none;")
f.icon("lock", GX + 2, 26, 12, W, 1.8)
f.box(GX - 2, 60, GW + 4, 160, "Freeze and hash", "text;horizontal=0;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;spacing=0;", 11, W)
f.icon("hash", GX + 2, 312, 12, W, 1.8)

# column A
ACX = AX + AW / 2
tile(AX, R[0], AW, RH, "database", "Development set", B("n = 619"))
tile(AX, R[1], AW, RH, "user", "HK1K cohort", fill=W, stroke=INK, icol=INK)
tile(AX, R[2], AW, RH, "lock", "Test set", B("n = 413"), EMBT, EMB, EMB, dash=True, sw=1.25)
f.line([(ACX, R[1]), (ACX, R[0] + RH)], INK, 1, arrow=True)
f.line([(ACX, R[1] + RH), (ACX, R[2])], INK, 1, arrow=True)
f.icon("arrows-split", ACX + 6, R[0] + RH + 9, 18, SEC, 2)

# sealed tunnel: test set to gate
TY = 330
f.box(AX + 4, TY - 7, GX - AX - 4, 14, "", f"rounded=1;arcSize=50;fillColor={W};strokeColor={EMB};strokeWidth=1.25;dashed=1;dashPattern=4 3;")
f.line([(ACX, R[2] + RH), (ACX, TY), (GX, TY)], EMB, 1.25, arrow=True, dash=True)

# rails from cohort: EEG and ECG
RE, RC = 148, 170
f.line([(AX + AW, RE), (MC[1] + 50, RE)], SEC, 1.5)
f.line([(MC[1] + 58, RE), (MC[2] + 35, RE)], SEC, 1.5)
f.line([(AX + AW, RC), (MC[1] + 35, RC)], SEC, 1.5)
dot(AX + AW, RE, 2.5, INK); dot(AX + AW, RC, 2.5, W, INK)
f.icon("wave-sine", MC[0] - 16, RE - 18, 16, SEC, 2); f.icon("heartbeat", MC[0] - 16, RC + 2, 16, SEC, 2)


# model tiles
def mtile(c, r, icon, l1, l2, outline=False):
    x = MC[c]; y = R[r]
    for d in (5, 2.5): rect(x + d, y - d, MW, RH, LAGT, LAG, 1)
    tile(x, y, MW, RH, icon, l1, l2, outline=outline)
mtile(0, 0, "stack-3", "Foundation", "models")
mtile(1, 0, "puzzle", "Scratch", "networks")
mtile(2, 0, "chart-dots", "EEG", "features")
mtile(0, 2, "filters", "Fused", "models")
mtile(1, 2, "device-heart-monitor", "ECG", "models")
# stacks (col 3, row 3)
tile(MC[2], R[2], MW, RH, "stack", "Stacks")
# median baseline
rect(MC[0], 290, MC[1] + MW - MC[0], 28, LAGT, LAG, 1)
ficon("gauge", MC[0] + 8, 294, 20, LAG)
txt(MC[0] + 34, 297, 110, "Median baseline", 11, "left")

# drops to rails
for c in (0, 1, 2):
    x = MC[c] + 35
    f.line([(x, R[0] + RH), (x, RE)], SEC, 1); dot(x, RE, 2.2, SEC)
f.line([(MC[0] + 35, R[2]), (MC[0] + 35, RE)], SEC, 1); dot(MC[0] + 35, RC, 2.2, SEC)
f.line([(MC[1] + 35, R[2]), (MC[1] + 35, RC)], SEC, 1)
# predictions into stacks
f.line([(MC[2] + 58, R[0] + RH), (MC[2] + 58, R[2])], INK, 1, arrow=True)
f.line([(MC[1] + 54, R[0] + RH), (MC[1] + 54, 204), (MC[2] + 58, 204)], INK, 1); dot(MC[2] + 58, 204, 2, INK)
f.line([(MC[1] + MW + 5, R[2] + RH / 2), (MC[2], R[2] + RH / 2)], INK, 1, arrow=True)

# Dev path
f.line([(AX + AW - 20, R[0]), (AX + AW - 20, 26), (DX + 20, 26), (DX + 20, R[0])], INK, 1, arrow=True)

# development chain
DH = 44; DY = [38, 104, 170, 236]
for y, icon, lab, ol in zip(DY, ["adjustments-horizontal", "arrows-split", "filter", "circle-check"], ["Tune", "Cross-fit", "Select arms", "Final refit"], [False, True, False, False]):
    rect(DX, y, DW, DH, LAGT, LAG, 1)
    ic(icon, DX + 8, y + DH / 2 - 10, 20, LAG, ol)
    txt(DX + 32, y + DH / 2 - 7, DW - 34, lab, 11, "left")
for y in DY[:-1]:
    f.line([(DX + DW / 2, y + DH), (DX + DW / 2, y + 66)], INK, 1, arrow=True)

# score once (aligned with final refit)
SY = DY[3]; SX, SW = 548, 104
f.line([(DX + DW, SY + DH / 2), (SX, SY + DH / 2)], EMB, 1.5, arrow=True)
rect(SX, SY, SW, DH, EMBT, EMB, 1.25)
f.icon("cake", SX + 8, SY + DH / 2 - 10, 20, EMB, 2.2)
txt(SX + 32, SY + 6, SW - 34, "Score once", 11, "left"); txt(SX + 32, SY + 22, SW - 34, B("n = 413"), 11, "left")

# outputs list on a spine
SPX = OX + 8
outs = [("scale", "Paired contrasts", False), ("chart-candle", "Simultaneous intervals", False), ("clipboard-data", "Common metrics", False),
        ("list-numbers", "Rank sets", True), ("eye", "Attribution maps", False), ("clipboard-x", "Deletion check", False)]
OY = [38 + 32 * k for k in range(6)]
f.line([(SX + SW / 2, SY), (SX + SW / 2, 230), (SPX, 230), (SPX, OY[0] + 10)], EMB, 1)
for k, (icon, lab, ol) in enumerate(outs):
    y = OY[k]; cy = y + 10
    f.line([(SPX, cy), (SPX + 12, cy)], EMB, 1, arrow=True, dash=k >= 4)
    ic(icon, SPX + 16, y, 20, EMB, ol)
    txt(SPX + 42, y + 3, 658 - SPX - 42, lab, 11, "left")

# ---------------- panel b: fold roles ----------------
Y0 = 354
f.line([(0, Y0 - 6), (658, Y0 - 6)], RULE, 0.75)
txt(0, Y0, 14, B("b"), 14, "left", INK, 16)
txt(18, Y0 + 1, 120, B("Fold roles"), 12, "left")
BX, CWd = 86, 40
def bar(y, h, outlined, alpha=100):
    for i in range(5):
        if i in outlined:
            f.box(BX + CWd * i + 1, y, CWd - 2, h, "", f"fillColor={W};strokeColor={LAG};strokeWidth=1.25;opacity={alpha};")
        else:
            f.box(BX + CWd * i + 1, y, CWd - 2, h, "", f"fillColor={LAG};strokeColor={LAG};strokeWidth=1;opacity={alpha};")
for i in range(5):
    txt(BX + CWd * i, Y0 + 20, CWd, str(i), 11, "center", SEC)
txt(8, Y0 + 20, 74, "fold", 11, "left", SEC)
# Tune
yT = Y0 + 36
ic("adjustments-horizontal", 8, yT + 1, 16, LAG); txt(28, yT + 2, 56, "Tune", 11, "left")
bar(yT, 18, {0})
f.line([(BX + 100, yT + 36), (BX + 100, yT + 56)], INK, 1, arrow=True)
txt(BX + 106, yT + 39, 120, "selected recipe", 11, "left", SEC)
# Cross-fit: 4 ghost copies, one of folds 1-4 held out in turn
yC = yT + 58
ic("arrows-split", 8, yC + 15, 16, LAG, True); txt(28, yC + 16, 56, "Cross-fit", 11, "left")
for k in range(4):
    bar(yC + 12 * k, 9, {k + 1})
f.line([(BX + 5 * CWd + 4, yC + 22), (296, yC + 22), (296, yC + 8), (306, yC + 8)], INK, 1, arrow=True)
f.line([(296, yC + 22), (296, yC + 36), (306, yC + 36)], INK, 1, arrow=True)
rect(308, yC + 1, 74, 14, LAGT, "none", 0); ic("filter", 310, yC + 2, 12, LAG); txt(323, yC + 1, 59, "Select arms", 11, "left")
rect(308, yC + 29, 74, 14, LAGT, "none", 0); ic("stack", 310, yC + 30, 12, LAG); txt(323, yC + 29, 59, "Fit stacks", 11, "left")
# Final refit
yF = yC + 76
ic("circle-check", 8, yF + 1, 16, LAG); txt(28, yF + 2, 56, "Final refit", 11, "left")
bar(yF, 18, set())
f.line([(BX + 5 * CWd + 4, yF + 9), (316, yF + 9)], INK, 1, arrow=True)
f.box(318, yF - 6, 10, 30, "", f"fillColor={INK};strokeColor=none;")
f.icon("lock", 332, yF + 2, 13, INK, 1.8)
# legend
yL = yF + 44
f.box(8, yL + 2, 14, 9, "", f"fillColor={LAG};strokeColor={LAG};"); txt(26, yL, 50, "train", 11, "left", SEC)
f.box(76, yL + 2, 14, 9, "", f"fillColor={W};strokeColor={LAG};strokeWidth=1.25;"); txt(94, yL, 70, "held out", 11, "left", SEC)

# ---------------- panel c: four contrasts ----------------
CX0 = 394
f.line([(CX0 - 8, Y0 - 2), (CX0 - 8, 598)], RULE, 0.75)
txt(CX0, Y0, 14, B("c"), 14, "left", INK, 16)
txt(CX0 + 18, Y0 + 1, 160, B("Paired contrasts"), 12, "left")
EEGm = {"D*": (1, 0), "F*": (1, 0), "A3-x": (1, 1), "A1-x": (1, 0), "S_all": (1, 1), "S_EEG": (1, 0), "e*": (1, 0)}
def chip(x, y, s):
    lab = s.replace("S_all", "S<sub>all</sub>").replace("S_EEG", "S<sub>EEG</sub>")
    f.box(x, y, 46, 30, "", f"{RB}fillColor={EMBT};strokeColor={EMB};strokeWidth=1;")
    txt(x, y + 3, 46, lab, 11)
    e, c = EEGm[s]
    dot(x + 17, y + 22, 2.6, INK if e else W, INK)
    dot(x + 29, y + 22, 2.6, INK if c else W, INK)
rowsc = [("P1", "D*", "F*", "Deep vs features", "puzzle", False), ("P2", "A3-x", "A1-x", "ECG features added", "heartbeat", True),
         ("P3", "S_all", "S_EEG", "ECG in stack", "stack", False), ("P4", "e*", "D*", "Foundation vs scratch", "stack-3", False)]
for i, (p, a, b, l, icn, ol) in enumerate(rowsc):
    y = Y0 + 26 + 46 * i
    txt(CX0, y + 8, 22, p, 11, "left", SEC)
    chip(CX0 + 24, y, a)
    txt(CX0 + 72, y + 6, 14, "&minus;", 12, "center")
    chip(CX0 + 88, y, b)
    ic(icn, CX0 + 140, y + 6, 18, EMB, ol)
    txt(CX0 + 162, y + 1, 100, l, 11, "left", INK, 28)
yk = Y0 + 26 + 46 * 4 + 2
dot(CX0 + 30, yk + 7, 2.6, INK, INK); txt(CX0 + 36, yk, 40, "EEG", 11, "left", SEC)
dot(CX0 + 84, yk + 7, 2.6, INK, INK); txt(CX0 + 90, yk, 40, "ECG", 11, "left", SEC)
txt(CX0 + 128, yk, 130, "hollow = not used", 11, "left", SEC)

f.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig1_benchmark_design.drawio"))
