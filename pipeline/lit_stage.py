"""Optional wider prior-art search (spec key "literature": "search").

Judge routes: "hosted" (hosted judge API, needs TYPESAFE_API_KEY) with the local judge as fall-back when MKPR_JUDGE_URL is set,
or "local" (an OpenAI-compatible judge server at MKPR_JUDGE_URL). `literature: waive` skips the search.
Every stage appends {stage,judge,exit,n_in,n_out,started,ended} to literature/RUN.json."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from pipeline import job_state

STAGES = ["library", "ingest-supplied", "protocol", "search", "screen", "cite-rank", "cite-verdict", "workbook"]
JEV_STAGES = ["search", "screen", "cite-rank"]            # judge-bearing
CHAT_ONLY = {"cite-verdict"}                              # a chat model, not Jev: only the local route runs it


_SECRET = re.compile(r"(?i)((?:api[_-]?key|token|secret|authorization|bearer|password)\W{0,3})\S+|\b(?:sk|jev|jv|pk)[-_][A-Za-z0-9_\-]{12,}")


def redact(text: str) -> str:
    """Error text from a judge stage goes into literature/RUN.json and the gate output: never let a key-like string through."""
    return _SECRET.sub(lambda m: (m.group(1) + "[redacted]") if m.group(1) else "[redacted]", str(text))


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- supplied papers
def ingest_supplied(job: Path, papers: str) -> tuple[int, int]:
    """Register every PDF of the operator's `papers:` folder as a library row {source: supplied} (no copy), and let the identity-checked ingest
    attach the ones that match a reference of citations/bib to their library entry. Returns (n_pdfs, n_matched)."""
    d = Path(papers)
    pdfs = sorted(d.rglob("*.pdf")) if d.is_dir() else []
    lib = Path(job) / "literature" / "library"
    lib.mkdir(parents=True, exist_ok=True)
    rows = [{"file": str(p), "sha256": sha256(p), "source": "supplied", "bytes": p.stat().st_size} for p in pdfs]
    (lib / "supplied.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    matched = 0
    if (lib / "manifest.jsonl").exists() and pdfs:
        from pipeline.literature import ingest as I
        res = I.ingest(Path(job), downloads=[d], since_hours=None)
        matched = len(res.get("accepted", []))
    return len(pdfs), matched


def deterministic_protocol(job: Path, approved: bool) -> dict:
    """Search protocol without a chat model (hosted route): queries from the manuscript title and the most frequent words of the cited titles."""
    job = Path(job)
    title = ""
    for p in (job / "manuscript" / "intake.json", job / "BRIEF.md"):
        t = p.read_text(errors="replace") if p.exists() else ""
        m = re.search(r'"title"\s*:\s*"([^"]{10,})"', t) or re.search(r"(?im)^\s*title\s*:\s*(.{10,})$", t)
        if m:
            title = m.group(1).strip()
            break
    refs = []
    mp = job / "literature" / "library" / "manifest.jsonl"
    if mp.exists():
        for l in mp.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                refs.append(r.get("title") or r.get("reference", "")[:120])
    words: dict[str, int] = {}
    for r in refs:
        for w in re.findall(r"[A-Za-z]{5,}", r.lower()):
            words[w] = words.get(w, 0) + 1
    top = [w for w, _ in sorted(words.items(), key=lambda x: -x[1])[:6]]
    queries = [q for q in [title, " AND ".join(top[:3]), " AND ".join(top[2:5])] if q]
    proto = {"review_question": title or "prior work related to the manuscript", "inclusion": "studies on the manuscript's problem, method or data",
             "exclusion": "unrelated fields; non-research items", "queries": queries, "manuscript_title": title, "approved": approved,
             "note": "drafted by code (no chat model on the hosted route); approved only when the input says local_only: off"}
    (job / "literature").mkdir(parents=True, exist_ok=True)
    (job / "literature" / "search_protocol.json").write_text(json.dumps(proto, indent=1, ensure_ascii=False))
    return proto


def tag_judge(job: Path, judge: str):
    """Add a `judge` field to every row of screened.jsonl that has none (hosted results are merged into literature/)."""
    p = Path(job) / "literature" / "screened.jsonl"
    if not p.exists():
        return
    out = []
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            r.setdefault("judge", judge)
            out.append(json.dumps(r, ensure_ascii=False))
    p.write_text("\n".join(out) + "\n")


# ---------------------------------------------------------------- orchestration
def run_lit(job: Path, inp: dict, route: str, step, judges: dict, stop_after: str | None = None) -> int:
    """step(stage) -> (n_in, n_out) runs a non-judge stage; judges[name](stage) -> (n_in, n_out) runs a judge stage (raises on failure).
    Returns 0 when the stages ran or were waived, 1 otherwise. stop_after: smoke runs only (env MKPR_LIT_STOP_AFTER)."""
    job = Path(job)
    (job / "literature").mkdir(parents=True, exist_ok=True)
    log: list[dict] = []
    runp = job / "literature" / "RUN.json"

    def save():
        runp.write_text(json.dumps(log, indent=1))

    def rec(stage: str, judge: str, fn) -> bool:
        r = {"stage": stage, "judge": judge, "started": now()}
        try:
            r["n_in"], r["n_out"] = fn(stage)
            r["exit"] = 0
        except Exception as e:      # a judge failing is a recorded stage failure, never a crash
            r.update(exit=1, n_in=0, n_out=0, error=redact(str(e)[:200]))
        r["ended"] = now()
        log.append(r)
        save()
        return r["exit"] == 0

    if route == "waived":
        job_state.update(job, literature="waived")
        save()
        print("literature: waived by the operator")
        return 0
    if route not in ("hosted", "local"):
        job_state.update(job, literature="failed")
        print("literature failed: no judge route (set TYPESAFE_API_KEY or MKPR_JUDGE_URL)")
        return 1
    order = ["library"] + (["ingest-supplied"] if inp.get("papers") else []) + ["protocol"]
    for st in order:
        if not rec(st, "none", step):
            job_state.update(job, literature="failed")
            print(f"literature failed at {st}")
            return 1
    judge_order = [j for j in ("hosted", "local") if j in judges]
    ok_all = True
    todo = JEV_STAGES + (["cite-verdict"] if route == "local" else [])
    if stop_after:
        todo = todo[:todo.index(stop_after) + 1]
    for st in todo:
        done = False
        for j in ([j for j in judge_order if j == "local"] if st in CHAT_ONLY else judge_order):
            if rec(st, j, lambda s, j=j: judges[j](s)):
                done = True
                break
        if not done:
            ok_all = False
            break
    if not ok_all:
        job_state.update(job, literature="failed")
        save()
        print("literature failed: no judge completed (see literature/RUN.json); add 'literature: waive' to the input to skip on purpose")
        return 1
    if stop_after:
        tag_judge(job, "hosted" if any(r["judge"] == "hosted" and r["exit"] == 0 for r in log) else "local")
        job_state.update(job, literature="partial")
        save()
        print(f"literature smoke: stopped after {stop_after}, state partial ({len(log)} stage records in literature/RUN.json)")
        return 0
    tag_judge(job, "hosted" if any(r["judge"] == "hosted" for r in log) else "local")
    rec("workbook", "none", step)
    stages = {r["stage"] for r in log}
    st = "ran" if all(any(r["stage"] == x and r["exit"] == 0 for r in log) for x in stages) else "partial"      # a failed hosted attempt followed by a local success is a run
    job_state.update(job, literature=st)
    print(f"literature {st}: {len(log)} stage records in literature/RUN.json")
    return 0 if st == "ran" else 1


# ---------------------------------------------------------------- real executors
def _sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def count_rows(p: Path) -> int:
    return sum(1 for l in p.read_text().splitlines() if l.strip()) if p.exists() else 0


def real_hub(job: Path, inp: dict, root: Path, py: str):
    lit = Path(job) / "literature"

    def step(stage: str):
        if stage == "ingest-supplied":
            n, _ = ingest_supplied(job, inp["papers"])
            return n, n
        if stage == "protocol":
            brief = (Path(job) / "BRIEF.md").read_text(errors="replace") if (Path(job) / "BRIEF.md").exists() else ""
            if not (str(inp.get("local_only") or "").lower() == "off" or re.search(r"local_only\s*[:=]\s*off", brief, re.I)):
                raise RuntimeError("search protocol is approved only when local_only is off")
            p = deterministic_protocol(job, True)
            return 0, len(p["queries"])
        r = _sh([py, "-m", "pipeline.literature.run", str(Path(job).relative_to(root)), stage], cwd=root)
        if r.returncode:
            raise RuntimeError(redact((r.stdout + r.stderr)[-200:]))
        return 0, count_rows(lit / "library" / "manifest.jsonl")
    return step




def judge_route() -> str:
    if os.environ.get("TYPESAFE_API_KEY") or os.environ.get("JEV_API_KEY") or os.environ.get("JEVREV_ENV_FILE"):
        return "hosted"
    return "local" if os.environ.get("MKPR_JUDGE_URL") else "none"


def real_judges(job: Path, root: Path) -> dict:
    """The judge stages as subprocesses of this machine."""
    rel = str(Path(job).relative_to(root))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), str(root / "third_party" / "JevRev")])}

    def judge(args: list[str]):
        def f(stage):
            r = _sh([sys.executable, "-m", args[0], rel, stage, *args[1:]], cwd=root, env=env)
            if r.returncode:
                raise RuntimeError(redact((r.stdout + r.stderr)[-200:]))
            return 0, count_rows(Path(job) / "literature" / "screened.jsonl")
        return f

    out = {}
    if judge_route() == "hosted":
        out["hosted"] = judge(["pipeline.literature.run_judged", "--judge", "typesafe"])
    if url := os.environ.get("MKPR_JUDGE_URL"):
        out["local"] = judge(["pipeline.literature.run", "--url", url])
    return out
