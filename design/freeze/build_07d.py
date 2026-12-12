"""Builds notebooks/07d (D6: full-schedule cross-fit of the six scratch networks) from the reviewed notebook 07a.
Kept outside notebooks/ because the runner hashes notebooks/*.py and 07b may still need a resume. Run from the project folder."""
import json, ast, hashlib
nb = json.load(open("notebooks/07a_hk1k_crossfit_neural_T4.ipynb", encoding="utf-8")); NAME = "07d_hk1k_crossfit_full_T4.ipynb"
D6 = hashlib.sha256(open("design/freeze/D6_full_schedule.md", "rb").read().replace(b"\r\n", b"\n")).hexdigest()
cells = [c for c in nb["cells"]]
def src(i): return "".join(cells[i]["source"])
def find(title): return next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and src(i).startswith("# " + title))
def rep(s, a, b, n=1):
    assert s.count(a) == n, (s.count(a), a[:80]); return s.replace(a, b)
def edit(title, pairs):
    i = find(title); s = src(i); lit = ast.literal_eval(s.split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0])
    for a, b in pairs: lit = rep(lit, a, b)
    cells[i]["source"] = (s.split("\n_SRC = ", 1)[0] + "\n_SRC = " + repr(lit) + "\nrun_src(" + s.split("\nrun_src(", 1)[1]).splitlines(keepends=True)
s = src(1); s = rep(s, 'SHARD = "neural"', 'SHARD = "neural_full"'); s = rep(s, "07a_hk1k_crossfit_neural_T4.ipynb", NAME); s = rep(s, 'IMPL = "nb07-v3"', 'IMPL = "nb07d-v1"')
cells[1]["source"] = s.splitlines(keepends=True)
edit("5 Cache", [("NEED_E64 = NEED_ECG = NEED_E200 = NEEDS_GPU", "NEED_E64 = NEED_ECG = NEEDS_GPU; NEED_E200 = False")])
edit("7b Selected recipes", [('    VERDICT["recipes"] = SEL;', f'''    if hashlib.sha256(open(os.path.join(ROOT, "design", "freeze", "D6_full_schedule.md"), "rb").read().replace(bytes([13, 10]), bytes([10]))).hexdigest() != "{D6}": raise RuntimeError("D6 differs from the registered text")
    for a_ in ("A4b", "A5", "A6", "A8", "A8-Seq", "A9"):                 # D6: full registered schedule, selected row unchanged
        SEL[a_]["pass"] = S["rows"][a_]["cap"]; SEL[a_]["est_s"] *= 3
    VERDICT["d6_sha256"] = "{D6}"; VERDICT["recipes"] = SEL;''')])
edit("12 Cross-fit", [("        _frozen()\n", ""), ('("tcn", ["A6"]), ("cbramod", ["A7-CBraMod-ft"]), ("labram", ["A7-LaBraM-ft"])):', '("tcn", ["A6"])):')])
i = len(cells) - 1; cells[i]["source"] = rep(src(i), 'NEURAL = ["A4b", "A5", "A6", "A8", "A8-Seq", "A9", "A7-CBraMod-frozen", "A7-CBraMod-ft", "A7-LaBraM-frozen", "A7-LaBraM-ft"]', 'NEURAL = ["A4b", "A5", "A6", "A8", "A8-Seq", "A9"]').splitlines(keepends=True)
cells[0]["source"] = rep(rep(src(0), "07a_hk1k_crossfit_neural_T4.ipynb", NAME), "**Dev cross-fit** with the selected recipes (analysis_plan.md 6.3)", "**Dev cross-fit, full schedule (D6)** of the six scratch networks").replace("--gpu T4 ", "--gpu T4 --input design/freeze/D6_full_schedule.md ").splitlines(keepends=True)
for c in cells:
    if c["cell_type"] == "code":
        t = "".join(c["source"]); ast.parse(t)
        if "\n_SRC = " in t: ast.parse(ast.literal_eval(t.split("\n_SRC = ", 1)[1].split("\nrun_src(", 1)[0]))
json.dump(nb, open("notebooks/" + NAME, "w", encoding="utf-8"), indent=1, ensure_ascii=False); print("wrote", NAME)
