"""Figures 1-3 (p5-signal): study design, preprocessing, model architectures. draw.io shapes only.
Waves, bars and spectra are schematic glyphs, not data. Run: python fig123_v2_gen.py, then
node scripts/figure/drawio-export.mjs on each .drawio file."""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from toni_draw import Fig

EEG, EEGM, EEGT = "#2B4C9B", "#9DB2E3", "#E6ECF9"      # cobalt: EEG
ECG, ECGM, ECGT = "#B8235A", "#E59AB7", "#FBE6EE"      # raspberry: ECG
FM, FMM, FMT = "#8A6500", "#E9B824", "#FCF1CF"         # honey: pretrained foundation models
INK, SEC, RULE, BAND, W = "#20242E", "#5B6272", "#B9BFCB", "#F3F4F7", "#FFFFFF"
RB = "rounded=1;absoluteArcSize=1;arcSize=8;"

class P:
    def __init__(s, w, h): s.f = Fig(w, h)
    def rect(s, x, y, w, h, fill=W, stroke="none", sw=1, dash=False, r=True):
        s.f.box(x, y, w, h, "", (RB if r else "") + f"fillColor={fill};strokeColor={stroke};strokeWidth={sw};" + ("dashed=1;dashPattern=4 3;" if dash else ""))
    def t(s, x, y, w, txt, fs=11, al="center", c=INK, h=14, b=False):
        s.f.text(x, y, w, f"<b>{txt}</b>" if b else txt, fs, al, c, h)
    def ar(s, *pts, c=INK, w=1.25, dash=False): s.f.line(list(pts), c, w, arrow=True, dash=dash)
    def ln(s, *pts, c=SEC, w=1, dash=False, curved=False): s.f.line(list(pts), c, w, dash=dash, curved=curved)
    def dot(s, x, y, r=2.5, c=INK): s.f.box(x - r, y - r, 2 * r, 2 * r, "", f"ellipse;fillColor={c};strokeColor=none;")
    def circ(s, x, y, r, txt="", stroke=INK, fill=W, fs=14): s.f.box(x - r, y - r, 2 * r, 2 * r, txt, f"ellipse;fillColor={fill};strokeColor={stroke};strokeWidth=1.25;spacing=0;", fs, INK)
    def ic(s, n, x, y, z, c=INK, sw=1.7): s.f.icon(n, x, y, z, c, sw)
    def panel(s, l, title, y, x=0): s.t(x, y, 14, l, 14, "left", h=16, b=True); s.t(x + 18, y + 1, 280, title, 12, "left", h=14, b=True)
    def poly(s, pts, fill, stroke="none"):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]; x0, y0 = min(xs), min(ys); w, h = max(xs) - x0, max(ys) - y0
        c = ",".join(f"[{(a - x0) / w:.4f},{(b - y0) / h:.4f}]" for a, b in pts)
        s.f.box(x0, y0, w, h, "", f"shape=mxgraph.basic.polygon;polyCoords=[{c}];polyline=0;fillColor={fill};strokeColor={stroke};strokeWidth=1;")
    # ---- schematic waves ----
    def eeg(s, x, y, w, a=4, n=4, c=EEG, sw=1.1, ph=0.0):
        n = max(2, round(min(n, w / 9))); q = w / (2 * n); pts = [(x, y)]        # control points at half-cycles, drawn curved
        for i in range(2 * n): pts.append((round(x + q * (i + .5), 2), round(y + (-1) ** (i + (ph > 0)) * 1.8 * a * (0.68 + 0.32 * math.sin(i * 0.9 + ph)), 2)))
        s.ln(*pts, (x + w, y), c=c, w=sw, curved=True)
    def ecg(s, x, y, w, a=12, n=2, c=ECG, sw=1.1):
        b = w / n; pts = [(x, y)]
        for k in range(n):
            o = x + k * b
            for fx, fy in [(.18, 0), (.25, -.14), (.32, 0), (.40, 0), (.44, .12), (.50, -1), (.56, .25), (.60, 0), (.70, 0), (.78, -.22), (.86, 0), (1, 0)]: pts.append((round(o + fx * b, 2), round(y + fy * a, 2)))
        s.ln(*pts, c=c, w=sw); return [(x + (k + .5) * b, y - a) for k in range(n)]
    def save(s, name): s.f.save(os.path.join(HERE, name + ".drawio"))

# ======================= Fig. 1: study design =======================
def fig1():
    p = P(658, 440); DEVC = "#4B5468"
    p.panel("a", "Study design", 0)
    # cohort, split bar
    p.ic("users-group", 12, 58, 52, INK, 1.3); p.t(0, 114, 76, "HK1K", 12, b=True); p.t(0, 129, 76, "1,032 children")
    p.ar((78, 88), (100, 88))
    p.rect(100, 36, 14, 92, DEVC, "none", r=False); p.rect(100, 128, 14, 61, W, INK, 1.25, dash=True, r=False)
    # development card
    p.rect(138, 24, 330, 132, BAND); p.t(148, 30, 200, "Development: 619 children", 12, "left", b=True)
    p.ar((114, 88), (138, 88))
    cw, gx = 14, 2
    def row(x, y, held, h): 
        for k in range(5): p.rect(x + k * (cw + gx), y, cw, h, W if k == held else DEVC, DEVC, 1, r=False)
    XS = [152, 264, 376]
    row(XS[0], 74, 0, 28)
    for i in range(4): row(XS[1], 62 + i * 13, i + 1, 10)
    row(XS[2], 74, None, 28)
    for x, l in zip(XS, ["Tune", "Cross-fit", "Final refit"]): p.t(x - 10, 124, 98, l)
    for x in XS[:2]: p.ar((x + 82, 88), (x + 108, 88))
    # lock
    p.ar((468, 88), (488, 88)); p.circ(502, 88, 14); p.ic("lock", 493, 79, 18); p.t(474, 106, 56, "Freeze")
    p.ar((516, 88), (540, 88))
    p.rect(540, 24, 118, 132, W, INK, 1.5); p.t(540, 30, 118, "Test: 413 children", 12, b=True)
    p.ic("clipboard-check", 577, 58, 44, INK, 1.3); p.t(540, 124, 118, "Score once")
    p.ar((114, 176), (599, 176), (599, 156), dash=True)
    p.rect(252, 167, 90, 18, W); p.ic("lock", 256, 168, 15); p.t(274, 169, 78, "Held-out test", al="left")
    p.rect(350, 32, 10, 10, DEVC, DEVC, r=False); p.t(364, 30, 34, "Train", al="left")
    p.rect(404, 32, 10, 10, W, DEVC, r=False); p.t(418, 30, 48, "Held out", al="left")
    # b families
    Y = 216; p.ln((0, Y - 10), (658, Y - 10), c=RULE)
    p.panel("b", "Model families", Y)
    T = [("chart-bar", "EEG features", EEG, EEGT), ("topology-star-3", "EEG networks", EEG, EEGT), ("brain", "Foundation models", FM, FMT),
         ("heartbeat", "ECG models", ECG, ECGT), (None, "EEG+ECG models", INK, None), ("stack-2", "Stacks", INK, BAND)]
    for i, (ic, l, c, fl) in enumerate(T):
        x, y = 8 + (i % 3) * 98, Y + 28 + (i // 3) * 98
        if ic: p.rect(x + 14, y, 66, 58, fl); p.ic(ic, x + 30, y + 12, 34, c, 1.5)
        else:
            p.rect(x + 14, y, 32, 58, EEGT); p.rect(x + 48, y, 32, 58, ECGT)
            p.ic("wave-sine", x + 18, y + 17, 24, EEG, 1.8); p.ic("heartbeat", x + 52, y + 17, 24, ECG, 1.8)
        p.t(x - 8, y + 62, 110, l)
    # c comparisons
    X = 318; p.ln((X - 12, Y), (X - 12, 432), c=RULE); p.panel("c", "Four comparisons", Y, X)
    R = [("EEG ResNet", EEG, EEGT, "EEG GPR", EEG, EEGT, "Deep vs features"), ("EEG+ECG GPR", None, None, "EEG GPR", EEG, EEGT, "ECG features"),
         ("EEG+ECG stack", None, None, "EEG stack", EEG, EEGT, "ECG in stack"), ("Fine-tuned LaBraM", FM, FMT, "EEG ResNet", EEG, EEGT, "Foundation vs scratch")]
    def chip(x, y, w, l, c, fl):
        if c: p.rect(x, y, w, 28, fl)
        else: p.rect(x, y, w / 2, 28, EEGT, r=False); p.rect(x + w / 2, y, w / 2, 28, ECGT, r=False)
        p.t(x, y + 7, w, l)
    for i, (a, ca, fa, b, cb, fb, l) in enumerate(R):
        y = Y + 28 + i * 47
        chip(X, y, 106, a, ca, fa); p.t(X + 106, y + 7, 22, "vs", c=SEC); chip(X + 128, y, 76, b, cb, fb)
        p.t(X + 214, y + 7, 124, l, al="left", c=SEC)
    p.save("fig1_design_v2")

# ======================= Fig. 2: preprocessing =======================
def fig2():
    p = P(658, 594); TW, TH = 64, 46; X = [100 + 82 * i for i in range(5)]; OX = 512
    Ya, Yb, Yc = 0, 198, 320
    L = [(Ya, 188, EEGT), (Yb, 112, FMT), (Yc, 268, ECGT)]
    for y, h, t in L: p.rect(86, y, 572, h, t)
    p.t(94, Ya + 5, 14, "a", 14, "left", h=16, b=True); p.t(112, Ya + 6, 300, "EEG: features, scratch networks", 12, "left", b=True)
    p.t(94, Yb + 5, 14, "b", 14, "left", h=16, b=True); p.t(112, Yb + 6, 150, "EEG: foundation models", 12, "left", b=True); p.t(262, Yb + 6, 110, "recorded reference", al="left", c=SEC)
    p.t(94, Yc + 5, 14, "c", 14, "left", h=16, b=True); p.t(112, Yc + 6, 300, "ECG", 12, "left", b=True)
    ca, cb, cc = Ya + 88, Yb + 50, Yc + 88      # tile centre lines
    # recording
    p.ic("mood-kid", 18, 0, 34, INK, 1.4); p.t(0, 36, 70, "One child", 11)
    for k in range(9): p.eeg(2, 62 + k * 23, 64, 4.5, 4 + (k % 3), EEG, 1.1, k * 1.3)
    p.t(0, 266, 70, "19 EEG"); p.t(0, 280, 70, "250 Hz", c=SEC)
    p.ecg(2, 412, 64, 20, 3); p.t(0, 424, 70, "1 ECG"); p.t(0, 438, 70, "250 Hz", c=SEC)
    def tile(x, cy, l, v="", c=EEG, dash=False):
        y = cy - TH / 2; p.rect(x, y, TW, TH, W, c, 1, dash=dash); p.t(x - 9, y + TH + 3, TW + 18, l)
        if v: p.t(x - 9, y + TH + 16, TW + 18, v, c=SEC)
        return x, y
    def arrows(cy, c, n=5):
        p.ar((70, cy), (X[0], cy), c=c)
        for i in range(n - 1): p.ar((X[i] + TW, cy), (X[i + 1], cy), c=c)
    def gband(x, y, c, m):
        p.poly([(x + 8, y + 36), (x + 18, y + 12), (x + 44, y + 12), (x + 54, y + 36)], m); p.ln((x + 6, y + 36), (x + 58, y + 36), c=SEC)
    def gsamp(x, y, c, ecg=False):
        if ecg: pts = [(x + 8 + i * 6, y + 30 - d) for i, d in enumerate([0, 0, 3, 0, 20, -4, 0, 5, 0])]
        else: pts = [(x + 8 + i * 6, round(y + 23 - 11 * math.sin(i * .8), 1)) for i in range(9)]
        p.ln(*pts, c=RULE, w=1)
        for a, b in pts: p.dot(a, b, 2, c)
    # --- a
    arrows(ca, EEG)
    x, y = tile(X[0], ca, "Band-pass", "0.5–30 Hz"); gband(x, y, EEG, EEGM)
    x, y = tile(X[1], ca, "Resample", "64 Hz"); gsamp(x, y, EEG)
    x, y = tile(X[2], ca, "Bipolar pairs", "18 derivations")
    cx, cy = x + 32, y + 24; p.circ(cx, cy, 18, stroke=SEC); p.poly([(cx - 4, cy - 17.5), (cx, cy - 22), (cx + 4, cy - 17.5)], SEC)
    for cxs in ([(-5, -13), (-12, -5), (-12, 5), (-5, 13)], [(5, -13), (12, -5), (12, 5), (5, 13)], [(0, -7), (0, 0), (0, 7)]):
        q = [(cx + a, cy + b) for a, b in cxs]; p.ln(*q, c=EEG, w=1.2); [p.dot(a, b, 1.9, EEG) for a, b in q]
    x, y = tile(X[3], ca, "Epochs", "30 s")
    def gep(x, y, c):
        p.eeg(x + 5, y + 23, 54, 8, 6, c); [p.ln((x + k, y + 6), (x + k, y + 40), c=SEC, dash=True) for k in (23, 41)]
    gep(x, y, EEG)
    def gmask(x, y, c, m=EEGM):
        p.rect(x + 23, y + 5, 18, 36, "#D9DCE3", r=False); p.eeg(x + 5, y + 23, 16, 6, 2, c); p.eeg(x + 43, y + 23, 16, 6, 2, c)
        p.ln((x + 23, y + 23), (x + 27, y + 8), (x + 31, y + 39), (x + 36, y + 7), (x + 41, y + 23), c=SEC, w=1.1)
    x, y = tile(X[4], ca, "Mask epochs", "|x| > 500 µV"); gmask(x, y, EEG)
    o1, o2 = Ya + 47, Ya + 127
    def fork(cy, c, a, b):
        xx = X[4] + TW; p.ln((xx, cy), (xx + 10, cy), c=c, w=1.25)
        p.ar((xx + 10, cy), (xx + 10, a), (OX, a), c=c); p.ar((xx + 10, cy), (xx + 10, b), (OX, b), c=c)
    fork(ca, EEG, o1, o2)
    x, y = tile(OX, o1, "Band power")
    for k, (h, g) in enumerate(zip((20, 17, 14, 11, 8, 23), "δθασβΣ")):
        p.rect(x + 5 + k * 9.2, y + 30 - h, 7, h, EEGM if k < 5 else EEG, r=False); p.t(x + 2.5 + k * 9.2, y + 31, 12, g, 11, h=13)
    x, y = tile(OX, o2, "Raw epochs", "18 × 1,920")
    for k in range(4): p.eeg(x + 6, y + 8 + k * 10, 52, 3, 5, EEG, 1, k)
    def cons(cy, ls):
        for i, l in enumerate(ls): p.t(OX + TW + 6, cy - 7 * len(ls) + i * 14, 76, l, al="left")
    cons(o1, ["GPR,", "LightGBM"]); cons(o2, ["Networks,", "Riemannian", "ridge"])
    # --- b
    arrows(cb, FM)
    x, y = tile(X[0], cb, "Band-pass", "0.3–75 Hz", FM); gband(x, y, FM, FMM)
    x, y = tile(X[1], cb, "Notch", "50 Hz", FM); p.ln((x + 7, y + 14), (x + 27, y + 14), (x + 32, y + 36), (x + 37, y + 14), (x + 57, y + 14), c=FM, w=1.4)
    x, y = tile(X[2], cb, "Resample", "200 Hz", FM); gsamp(x, y, FM)
    x, y = tile(X[3], cb, "Scale", "÷ 100 µV", FM); p.eeg(x + 5, y + 23, 22, 15, 2, FM); p.ar((x + 30, y + 23), (x + 40, y + 23), c=SEC, w=1); p.eeg(x + 43, y + 23, 16, 5, 2, FM)
    x, y = tile(X[4], cb, "Clean epochs", "30 s", FM); gep(x, y, FM)
    p.ar((X[4] + TW, cb), (OX, cb), c=FM)
    x, y = tile(OX, cb, "Patches", "1 s", FM)
    for r in range(3):
        for k in range(6): p.rect(x + 6 + k * 9, y + 7 + r * 11.5, 7, 9, FMM, r=False)
    cons(cb, ["CBraMod,", "LaBraM"])
    # shared mask: a -> b, a -> c
    mx = X[4] + 32; p.ar((mx, ca + 56), (mx, cb - 23), c=SEC, w=1, dash=True); p.ar((mx, cb + 54), (mx, cc - 23), c=SEC, w=1, dash=True)
    for q in (Yb + 6, Yc + 6): p.t(mx + 6, q, 64, "Same mask", al="left", c=SEC)
    # --- c
    arrows(cc, ECG)
    x, y = tile(X[0], cc, "Band-pass", "0.5–40 Hz", ECG); gband(x, y, ECG, ECGM)
    x, y = tile(X[1], cc, "Resample", "125 Hz", ECG); gsamp(x, y, ECG, True)
    x, y = tile(X[2], cc, "R peaks", "", ECG); [p.dot(a, b - 4, 3, INK) for a, b in p.ecg(x + 5, y + 34, 54, 18, 2)]
    x, y = tile(X[3], cc, "RR intervals", "", ECG); pk = p.ecg(x + 5, y + 36, 54, 15, 2)
    p.ln((pk[0][0], y + 8), (pk[0][0], y + 17), c=INK); p.ln((pk[1][0], y + 8), (pk[1][0], y + 17), c=INK); p.ln((pk[0][0], y + 12), (pk[1][0], y + 12), c=INK, w=1.25)
    x, y = tile(X[4], cc, "RR check", "0.25–2.0 s", ECG); p.ic("clipboard-check", x + 17, y + 8, 30, ECG, 1.6)
    o1, o2 = Yc + 47, Yc + 127; fork(cc, ECG, o1, o2)
    x, y = tile(OX, o1, "HRV,", "", ECG); p.t(OX - 9, y + TH + 16, TW + 18, "beat shape"); p.ecg(x + 8, y + 34, 48, 24, 1, ECG, 1.4); p.ln((x + 25, y + 22), (x + 39, y + 22), c=INK, w=1.25)
    x, y = tile(OX, o2, "Tachogram", "4 Hz", ECG)
    q = [(x + 7 + i * 5, round(y + 23 - 8 * math.sin(i * .75) - 4 * math.sin(i * 1.9), 1)) for i in range(11)]; p.ln(*q, c=ECGM, w=1); [p.dot(a, b, 1.9, ECG) for a, b in q]
    cons(o1, ["ECG GPR"]); cons(o2, ["RR-LSTM"])
    o3 = Yc + 207; p.ar((X[1] + 32, cc + TH / 2 + 32), (X[1] + 32, o3), (OX, o3), c=ECG)      # waveform input, accepted epochs only
    x, y = tile(OX, o3, "Clean epochs", "30 s", ECG); p.ecg(x + 5, y + 34, 54, 18, 3)
    cons(o3, ["ECG ResNet"])
    p.save("fig2_preprocessing")

# ======================= Fig. 3: architectures =======================
def fig3():
    p = P(658, 688); XP, XL, XM, XA = 430, 494, 558, 622; S = 36     # pool, linear, median, age columns
    def op(x, cy, kind, c, t, l, l2=""):
        p.rect(x, cy - S / 2, S, S, t, c)
        if kind == "pool": p.poly([(x + 9, cy - 12), (x + 27, cy - 5), (x + 27, cy + 5), (x + 9, cy + 12)], c)
        if kind == "lin":
            for a in (-10, 0, 10): p.ln((x + 10, cy + a), (x + 26, cy), c=c, w=1); p.dot(x + 10, cy + a, 2.4, c)
            p.dot(x + 26, cy, 3, c)
        if kind == "med":
            for a, b in ((8, 8), (13, 12), (18, 16), (23, 20), (28, 24)): p.ln((x + a, cy + 12), (x + a, cy + 12 - b), c=RULE if a != 18 else c, w=3)
        p.t(x - 22, cy + S / 2 + 3, S + 44, l)
        if l2: p.t(x - 22, cy + S / 2 + 16, S + 44, l2, c=SEC)
    def age(cy): p.ic("cake", XA, cy - 17, 32, INK, 1.5); p.t(XA - 4, cy + 21, 40, "Age", b=False)
    def tail(cy, c, t, med=True):
        p.ar((XP + S, cy), (XL, cy)); op(XL, cy, "lin", c, t, "Linear")
        if med: p.ar((XL + S, cy), (XM, cy)); op(XM, cy, "med", c, t, "Median", "over epochs"); p.ar((XM + S, cy), (XA - 2, cy))
        else: p.ar((XL + S, cy), (XA - 2, cy))
        age(cy)
    # ---- a
    p.panel("a", "EEG ResNet", 0); cy = 84
    for d in (8, 4, 0): p.rect(8 + d, cy - 32 - d, 60, 64, W, EEG, 1, r=False)
    for k in range(5): p.eeg(12, cy - 24 + k * 12, 52, 3.5, 4 + k % 3, EEG, 1, k)
    p.t(0, cy + 36, 76, "18 × 1,920"); p.t(0, cy + 49, 76, "30-s epoch", c=SEC)
    ch = [32, 64, 64, 128, 128, 128, 128]; ln = ["1,920", "960", "480", "240", "120", "60", "30"]; hh = [88, 76, 64, 52, 42, 32, 24]; ww = {32: 8, 64: 14, 128: 22}
    xc = [112 + i * 47 for i in range(7)]; prev = 76
    for i in range(7):
        w = ww[ch[i]]; x = xc[i] - w / 2
        p.ar((prev, cy), (x, cy)); p.rect(x, cy - hh[i] / 2, w, hh[i], W if i == 0 else EEGM, EEG, 1, r=False); prev = x + w
        p.t(xc[i] - 22, cy + 48, 44, str(ch[i])); p.t(xc[i] - 22, cy - hh[i] / 2 - 15, 44, ln[i], c=SEC)
    p.ar((prev, cy), (XP, cy))
    p.t(84, cy + 62, 56, "Conv stem"); p.ln((148, cy + 66), (148, cy + 70), (406, cy + 70), (406, cy + 66), c=EEG)
    p.rect(201, cy + 63, 152, 14, W, r=False); p.t(201, cy + 63, 152, "6 residual blocks, stride 2", c=EEG)
    op(XP, cy, "pool", EEG, EEGT, "Average", "pooling"); tail(cy, EEG, EEGT)
    # inset
    iy = 176; p.rect(84, iy, 574, 92, EEGT); p.ln((277, cy + 78), (277, iy), c=EEG, dash=True)
    p.t(92, iy + 6, 110, "One block", 12, "left", b=True)
    my = iy + 36; sy = iy + 72
    items = [("Conv 7, stride 2", 92), ("BN", 34), ("ReLU", 42), ("Conv 7", 54), ("BN", 34)]; x = 186
    p.ar((134, my), (x, my)); p.t(98, my - 7, 34, "Input", al="right"); p.dot(156, my, 2.5)
    for i, (l, w) in enumerate(items):
        conv = l.startswith("Conv"); p.rect(x, my - 13, w, 26, EEGM if conv else W, EEG); p.t(x, my - 7, w, l)
        x2 = x + w; nx = x2 + 18; p.ar((x2, my), (nx if i < 4 else 534, my)); x = nx
    p.circ(545, my, 11, "+"); p.ar((556, my), (574, my)); p.rect(574, my - 13, 42, 26, W, EEG); p.t(574, my - 7, 42, "ReLU"); p.ar((616, my), (640, my))
    p.ln((156, my), (156, sy), (276, sy), w=1.25, c=INK); p.ar((262, sy), (276, sy)); p.rect(276, sy - 13, 92, 26, EEGM, EEG); p.t(276, sy - 7, 92, "Conv 1, stride 2")
    p.ar((368, sy), (386, sy)); p.rect(386, sy - 13, 34, 26, W, EEG); p.t(386, sy - 7, 34, "BN"); p.ar((420, sy), (545, sy), (545, my + 11)); p.t(438, sy - 16, 90, "Skip path", c=SEC)
    # ---- b
    def div(y): p.ln((0, y), (658, y), c=RULE)
    div(282); B = 290; p.panel("b", "EEG ResNet-LSTM", B); rows = [B + 38, B + 70, B + 102]; cy = rows[1]
    for k, ry in enumerate(rows):
        p.rect(8, ry - 12, 60, 24, W, EEG, 1, r=False); p.eeg(12, ry, 52, 6, 5 + k, EEG, 1, k)
        p.ar((68, ry), (100, ry)); p.poly([(100, ry - 12), (160, ry - 7), (160, ry + 7), (100, ry + 12)], EEGM, EEG)
        p.ar((160, ry), (200, ry)); p.rect(200, ry - 12, 10, 24, EEG, r=False); p.ar((210, ry), (262, ry))
        p.rect(262, ry - 11, 72, 22, EEGT, EEG); p.t(262, ry - 7, 72, "BiLSTM"); p.ln((334, ry), (384, ry), c=INK, w=1.25)
        if k: 
            p.ar((290, rows[k - 1] + 11), (290, ry - 11), w=1); p.ar((306, ry - 11), (306, rows[k - 1] + 11), w=1)
    p.ln((384, rows[0]), (384, rows[2]), c=INK, w=1.25); p.ar((384, cy), (XP, cy))
    lb = rows[2] + 14
    p.t(0, lb, 76, "Clean epochs"); p.t(84, lb, 92, "Same encoder"); p.t(185, lb, 40, "128"); p.t(258, lb, 80, "2 × 64")
    op(XP, cy, "pool", EEG, EEGT, "Mean", "over epochs"); tail(cy, EEG, EEGT, False)
    # ---- c
    div(430); C = 438; p.panel("c", "Fine-tuned LaBraM", C); rows = [C + 38, C + 70, C + 102]; cy = rows[1]
    for k, ry in enumerate(rows):
        p.rect(8, ry - 12, 60, 24, W, FM, 1, r=False); p.eeg(12, ry, 52, 6, 5 + k, FM, 1, k)
        p.ar((68, ry), (88, ry))
        for j in range(10): p.rect(88 + j * 9, ry - 8, 7, 16, FMM, r=False)
        p.ar((178, ry), (204, ry)); p.ar((316, ry), (344, ry)); p.rect(344, ry - 12, 10, 24, FMM, FM, r=False); p.ln((354, ry), (384, ry), c=INK, w=1.25)
    p.rect(204, rows[0] - 14, 112, 92, FMT, FM, 1.5); p.ic("flame", 247, rows[0] - 8, 26, FM, 1.6); p.t(204, cy - 8, 112, "Pretrained"); p.t(204, cy + 6, 112, "transformer")
    for j in range(4): p.rect(224, cy + 24 + j * 5, 72, 3, FMM, r=False)
    p.ln((384, rows[0]), (384, rows[2]), c=INK, w=1.25); p.ar((384, cy), (XP, cy))
    lb = rows[2] + 14; p.t(0, lb, 76, "10-s windows"); p.t(0, lb + 13, 76, "19 channels", c=SEC); p.t(88, lb, 90, "1-s patches"); p.t(329, lb, 40, "200")
    op(XP, cy, "pool", FM, FMT, "Mean", "over windows"); tail(cy, FM, FMT)
    # ---- d
    div(590 - 4); D = 594; p.panel("d", "EEG+ECG stack", D)
    def chip(x, y, w, l, c, t): p.rect(x, y, w, 24, t, c); p.t(x, y + 5, w, l)
    cy = D + 56; y1, y2 = cy - 27, cy + 3; p.rect(8, cy - 35, 352, 70, BAND)
    chip(16, y1, 112, "EEG ResNet-LSTM", EEG, EEGT); chip(136, y1, 96, "EEG LightGBM", EEG, EEGT); chip(240, y1, 112, "Riemannian ridge", EEG, EEGT)
    chip(16, y2, 112, "RR-LSTM", ECG, ECGT); chip(136, y2, 96, "ECG GPR", ECG, ECGT)
    p.ar((360, cy), (XP, cy)); p.rect(XP, cy - 18, S, S, W, INK); p.ic("sum", XP + 6, cy - 12, 24, INK, 1.8)
    p.t(XP - 22, cy + 21, S + 44, "Non-negative"); p.t(XP - 22, cy + 34, S + 44, "ridge"); p.ar((XP + S, cy), (XA - 2, cy)); age(cy)
    p.save("fig3_architecture")

if __name__ == "__main__":
    for g in (fig1, fig2, fig3): g()
