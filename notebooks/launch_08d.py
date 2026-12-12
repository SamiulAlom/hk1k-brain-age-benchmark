"""The only way to launch notebook 08d, the single locked-test scoring run (analysis_plan.md 6: run once; a retry uses the
same frozen inputs and records its reason). Colab keeps no state between launches, so attempts live in a committed ledger
(design/freeze/score_attempts.json) that is uploaded with the notebook. Under an exclusive lock this script:
  1. checks that 08d's three pins equal the hashes of FREEZE_T.json, pred_T.csv and pred_T_record.json;
  2. reconciles the runner log with the ledger: every 08d run in logs/colab-runs.jsonl must have uploaded a ledger version
     written here (attempts 1..k), and no ledger version may have been uploaded twice. A reused version means a launch
     outside this script: it refuses forever and the event is reported in the paper;
  3. refuses while an earlier attempt is unresolved (no runner record yet, e.g. a crash), unless --resolve gives a note;
  4. appends one attempt (pins, nonce, launch time; --reason required from attempt 2 on), commits the ledger, runs colab-run.mjs.
08d reads no age unless every ledger entry came from here, every retry has a reason and the last entry names its pins.
Runner records with no inputs (the runner stopped before building its bundle: nothing was dispatched) are skipped; such an
attempt is closed with --resolve. A run on a version resolved as never run is refused.
The shared runner cannot be changed from this project, so a direct colab-run.mjs call with an old ledger is detected
rather than prevented: `--audit` is required after every 08d run and before score_T.json is used (it reconciles the log,
requires every attempt to be accounted for, and ties the downloaded scores to the last attempt's nonce).
Run from the project folder:  python notebooks/launch_08d.py [--reason "<why>"] [--resolve "<note>"] [--dry-run | --audit]"""
import argparse, datetime, hashlib, json, os, re, secrets, subprocess, sys

NB = "08d_hk1k_score_T_CPU.ipynb"
L = "design/freeze/score_attempts.json"; LOCK = L + ".lock"
INPUTS = ["analysis_plan.md", "notebooks/score_functions.py", "outputs/g0/split.csv", "outputs/final/FREEZE_T.json",
          "outputs/final/pred_T.csv", "outputs/final/pred_T_record.json", L]

def raw_sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def ledger_bytes(attempts): return json.dumps({"attempts": attempts}, indent=1).encode()   # the exact bytes written below
def log_snapshot():
    """one read of the runner log: both the 08d records and the closed session IDs come from this same snapshot."""
    lg = "logs/colab-runs.jsonl"
    return [json.loads(l) for l in open(lg, encoding="utf-8").read().split(chr(10)) if l.strip()] if os.path.exists(lg) else []
def runs_08d(snap):
    """the 08d records of the runner log, matched by the parsed notebook path. Each item: (session, kind, ledger hash, record).
    kind "PRE": inputs explicitly [] and nothing executed or transferred (the runner stopped before building its bundle);
    kind "RUN": anything else (a ledger hash of None means inputs were uploaded without the ledger)."""
    out = []
    for r in snap:
        if os.path.normcase(os.path.normpath(str(r.get("notebook", "")))) != os.path.normcase(os.path.normpath(f"notebooks/{NB}")): continue   # Windows case rules
        inp = r.get("inputs")
        if inp == [] and r.get("exec_state") == "not started" and r.get("transfer_state") == "not started": out.append((r.get("session"), "PRE", None, r)); continue
        led = [i["sha256"] for i in (inp or []) if str(i.get("file", "")).endswith("score_attempts.json")]
        out.append((r.get("session"), "RUN", led[0] if led else None, r))
    return out

def open_sessions(snap):
    """08d runner sessions that started (logs/<session>/ exists) but have no terminal record: outcome unknown."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", NB[:-6])[:20].lower()
    done = {r.get("session") for r in snap}                    # every terminal record, any notebook, same snapshot
    return sorted(d for d in (os.listdir("logs") if os.path.isdir("logs") else []) if d.startswith("ps-") and f"-{slug}-" in d and os.path.isdir(f"logs/{d}") and d not in done)

def reconcile(attempts):
    """refuses on any runner record or session the ledger cannot account for; returns (unresolved attempts, run per version)."""
    if any(not e.get("launch_nonce") for e in attempts): sys.exit("the ledger holds an entry not written by this script")
    snap = log_snapshot(); recs = runs_08d(snap); op = open_sessions(snap)
    if op: sys.exit(f"08d session(s) {op} started but have no runner record (running, or interrupted): establish the outcome first; stop and report it")
    runs = [(s, h, r) for s, k, h, r in recs if k == "RUN"]; hs = [h for _, h, _ in runs]
    versions = {hashlib.sha256(ledger_bytes(attempts[:k])).hexdigest(): k for k in range(1, len(attempts) + 1)}
    retired = {e["resolves"] for e in attempts if e.get("resolves")}
    if None in hs: sys.exit("the runner log shows an 08d run without the attempt ledger: a launch outside this script; stop and report it")
    if any(h not in versions for h in hs): sys.exit("the runner log shows an 08d run with a ledger this script did not write: stop and report it")
    if len(set(hs)) != len(hs): sys.exit("one ledger version was uploaded by two 08d runs: a launch outside this script; stop and report it")
    if any(versions[h] in retired for h in hs): sys.exit("an 08d run used a ledger version that was resolved as never run: stop and report it")
    by_k = {versions[h]: (s, r) for s, h, r in runs}
    return [k for k in versions.values() if k not in by_k and k not in retired], by_k

def check(attempts, pins, nb_text, reason, resolve):
    """returns the new attempt entry or exits with the reason for refusing."""
    got = dict(re.findall(r'PIN_(FREEZE|PRED|REC) = "([^"]+)"', nb_text))
    if got != {"FREEZE": pins["freeze"], "PRED": pins["pred"], "REC": pins["record"]}: sys.exit(f"08d pins {got} do not equal the three input hashes: rebuild 08d after 08c")
    unresolved, _ = reconcile(attempts)
    if len(unresolved) > 1: sys.exit(f"attempts {unresolved} have no runner record: stop and report it")
    if unresolved and not resolve.strip(): sys.exit(f"attempt {unresolved[0]} has no runner record yet (running or crashed): check, then give --resolve")
    n = len(attempts) + 1
    if n > 1 and not reason.strip(): sys.exit(f"attempt {n}: the scoring run was launched before; give --reason")
    if n > 1 and any(attempts[0][k] != v for k, v in pins.items()): sys.exit("the frozen inputs differ from the first attempt's")
    e = {"n": n, **pins, "reason": reason.strip() or None, "launch_nonce": secrets.token_hex(16), "launched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    if unresolved: e["resolves"] = unresolved[0]; e["resolve_note"] = resolve.strip()
    return e

def audit():
    """run after every 08d run and before score_T.json is used: every runner record and session is accounted for, every
    attempt is resolved, the last attempt's session executed and published, the local score files are exactly the files
    that session published, and they carry the last attempt's nonce."""
    attempts = json.load(open(L))["attempts"] if os.path.exists(L) else []
    if not attempts: sys.exit("AUDIT FAIL: no ledger")
    unresolved, by_k = reconcile(attempts)
    if unresolved: sys.exit(f"AUDIT FAIL: attempts {unresolved} have no runner record")
    last = attempts[-1]
    if last["n"] not in by_k: sys.exit("AUDIT FAIL: the last attempt has no runner record")
    sess, rec = by_k[last["n"]]
    if rec.get("exec_state") != "done" or rec.get("transfer_state") != "done": sys.exit(f"AUDIT FAIL: session {sess} did not complete (exec {rec.get('exec_state')}, transfer {rec.get('transfer_state')})")
    pj = f"logs/{sess}/published.json"
    if not os.path.isfile(pj): sys.exit(f"AUDIT FAIL: {pj} missing")
    pub = json.load(open(pj, encoding="utf-8"))
    if pub.get("session") != sess: sys.exit("AUDIT FAIL: published.json names another session")
    want = {str(f["file"]).replace("\\", "/"): f["sha256"] for f in pub.get("published", [])}
    for f in ("final/score_T.json", "final/score_attempt.json"):
        if f not in want: sys.exit(f"AUDIT FAIL: {f} was not published by session {sess}")
        if not os.path.isfile(f"outputs/{f}") or raw_sha(f"outputs/{f}") != want[f]: sys.exit(f"AUDIT FAIL: outputs/{f} differs from what session {sess} published")
    r = json.load(open("outputs/final/score_attempt.json"))
    if r.get("launch_nonce") != last["launch_nonce"] or r.get("attempt") != last["n"]: sys.exit("AUDIT FAIL: the scores do not come from the last registered attempt")
    print(f"AUDIT PASS: {len(attempts)} attempt(s), scores from attempt {last['n']}, session {sess}")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reason", default=""); ap.add_argument("--resolve", default="")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--audit", action="store_true"); a = ap.parse_args()
    if not os.path.isfile(f"notebooks/{NB}"): sys.exit("run from the project folder")
    os.makedirs(os.path.dirname(L), exist_ok=True)
    try: fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: sys.exit(f"{LOCK} exists: another launch is in progress or crashed (inspect, then delete the lock by hand)")
    try:
        os.write(fd, str(os.getpid()).encode()); os.close(fd)
        if a.audit: audit(); return                            # under the same lock: no attempt can be registered mid-audit
        pins = {"freeze": raw_sha("outputs/final/FREEZE_T.json"), "pred": raw_sha("outputs/final/pred_T.csv"), "record": raw_sha("outputs/final/pred_T_record.json")}
        attempts = json.load(open(L))["attempts"] if os.path.exists(L) else []
        nb = json.load(open(f"notebooks/{NB}", encoding="utf-8")); code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        e = check(attempts, pins, code, a.reason, a.resolve)
        if a.dry_run: print("DRY RUN ok:", json.dumps(e)); return
        attempts.append(e)
        with open(L + ".tmp", "wb") as f: f.write(ledger_bytes(attempts))
        os.replace(L + ".tmp", L)
        subprocess.run(["git", "add", L], check=True)
        subprocess.run(["git", "commit", "-q", "-m", f"project-2 p5: 08d attempt {e['n']} registered", "--", L], check=True)
        root = os.path.abspath(os.path.join(os.getcwd(), "..", "..", ".."))
        cmd = ["node", os.path.join(root, "scripts", "colab-run.mjs"), os.path.relpath(os.getcwd(), root).replace(os.sep, "/"), f"notebooks/{NB}"]
        for i in INPUTS: cmd += ["--input", i]
        cmd += ["--hours", "2"]; print("attempt", e["n"], "launching:", " ".join(cmd), flush=True)
        sys.exit(subprocess.run(cmd, cwd=root).returncode)
    finally:
        if os.path.exists(LOCK): os.remove(LOCK)

if __name__ == "__main__": main()
