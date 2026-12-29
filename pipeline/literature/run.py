"""S1 literature review — command line.

python -m pipeline.literature.run <job_dir> library            # resolve refs, retractions, full text (+ inbox/)
python -m pipeline.literature.run <job_dir> protocol --url U   # local model drafts search protocol (approved: false)
python -m pipeline.literature.run <job_dir> search             # needs protocol approved: true
python -m pipeline.literature.run <job_dir> screen --url U [--labels labels.csv]
python -m pipeline.literature.run <job_dir> cite --url U --authors "A B" "C D"
python -m pipeline.literature.run <job_dir> workbook           # literature.xlsx from whatever stages exist
python -m pipeline.literature.run <job_dir> browser-worklist   # literature/NEEDS_BROWSER.tsv (also written by library / refresh)
python -m pipeline.literature.ingest <job_dir> --downloads ~/Downloads   # verify and ingest browser downloads (docs/BROWSER_RETRIEVAL.md)
python -m pipeline.literature.run <job_dir> all --url U --authors ... [--approve]
<job_dir> is jobs/<slug> (with manuscript/citations.json from S0). Output: <job_dir>/literature/.
U = OpenAI-compatible base URL of the local judge, e.g. http://127.0.0.1:8141/v1.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from pipeline.literature import browser_worklist as BW, citations as C, ingest as I, library as L, related as R, resume as RS, workbook as W

MODEL = "jev"


def ingest_inbox(lit: Path, lib: dict) -> int:
    """PDFs a human dropped into literature/inbox/ replace 'needs_human' entries -- since exp41 only after an identity check
    (DOI or full title found in the file; see pipeline/literature/ingest.py). Refused files go to inbox/rejected/, never deleted."""
    res = I.ingest(lit.parent, downloads=[], since_hours=None)
    for it in res["refused"]:
        print(f"inbox: REFUSED {it['file']}: {it['reason']} (moved to inbox/rejected/)")
    return len(res["accepted"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job", type=Path)
    ap.add_argument("stage", choices=["library", "refresh", "protocol", "search", "screen", "cite", "cite-rank", "cite-verdict",
                                      "workbook", "browser-worklist", "all"])
    ap.add_argument("--url", default="http://127.0.0.1:8141/v1")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--authors", nargs="*", default=[])
    ap.add_argument("--runs", type=int, default=1, help="cite-verdict: independent runs; disagreement → UNSTABLE")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="cite-verdict: > 0 samples each run with seed = run index (needed for --runs > 1, exp24)")
    ap.add_argument("--evidence", type=Path, default=None, help="cite-verdict: evidence file (default literature/citation_evidence.json)")
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--cited-titles", action="store_true", help="protocol: also show the drafter the cited titles")
    ap.add_argument("--approve", action="store_true", help="approve the drafted search protocol (public papers only)")
    ap.add_argument("--reuse-library", type=Path, default=None, help="copy entries with identical reference strings")
    ap.add_argument("--no-resume", action="store_true", help="cite-rank / cite-verdict: recompute every pair (default: reuse unchanged pairs)")
    ap.add_argument("--stop-for-browser", action="store_true",
                    help="library / refresh: after writing NEEDS_BROWSER.tsv and printing the NEXT line, exit with status 3 if papers are missing")
    a = ap.parse_args()
    mdir, lit = a.job / "manuscript", a.job / "literature"
    (lit / "inbox").mkdir(parents=True, exist_ok=True)
    stages = ["library", "protocol", "search", "screen", "cite", "workbook"] if a.stage == "all" else [a.stage]

    if "library" in stages:
        refs = json.loads((mdir / "citations.json").read_text())["references"]
        es = L.Library(lit / "library").build(refs, reuse=a.reuse_library)
        print("library:", json.dumps(L.summary(es)))
    if "refresh" in stages:   # rerun: retry references still without full text (new sources, e.g. ETSI for 3GPP specs)
        print("library refresh:", json.dumps(L.Library(lit / "library").refresh()))
    lib = L.load(lit / "library") if (lit / "library" / "manifest.jsonl").exists() else {}
    if lib:
        n = ingest_inbox(lit, lib)
        if n:
            print(f"inbox: ingested {n} PDFs")
            lib = L.load(lit / "library")
    if lib and ({"library", "refresh", "browser-worklist"} & set(stages) or a.stage == "all"):
        _, todo = BW.write(lit, lib)
        if todo:
            print(BW.next_line(a.job, todo))
            if a.stop_for_browser:
                raise SystemExit(3)
    if "protocol" in stages:
        # exp27 P: drafting with the cited titles did not help (found 24 vs 25/45, include 3 vs 4/45) — the model used
        # them to exclude the paper's own background references. Off by default; --cited-titles to opt in.
        cited = [e.title for e in lib.values() if e.resolved and e.title] if (lib and a.cited_titles) else []
        proto = R.draft_protocol(mdir, a.url, a.model, lit / "search_protocol.json", cited_titles=cited)
        print("protocol drafted:", json.dumps({k: proto[k] for k in ("review_question", "queries")}, ensure_ascii=False))
        if a.approve:
            proto["approved"] = True
            (lit / "search_protocol.json").write_text(json.dumps(proto, indent=1, ensure_ascii=False))
    if "search" in stages:
        proto = json.loads((lit / "search_protocol.json").read_text())
        rows = R.search(proto, lib, lit)
        print(f"search: {len(rows)} records after deduplication")
    if "screen" in stages:
        proto = json.loads((lit / "search_protocol.json").read_text())
        rows = [json.loads(l) for l in (lit / "hits.jsonl").read_text().splitlines() if l.strip()]
        threshold = None
        if a.labels:
            # calibrate (JevRev): hand labels on a sample + P(include) from the previous screening run
            from jevrev.validate import choose_threshold, load_labels
            if a.labels.suffix == ".xlsx":
                from openpyxl import load_workbook
                ws = load_workbook(a.labels, read_only=True)["Label sample"]
                head = [c.value for c in next(ws.iter_rows(max_row=1))]
                tmp = lit / "labels_from_workbook.csv"
                with open(tmp, "w", newline="") as f:
                    w = csv.writer(f); w.writerow(["id", "human_include"])
                    for row in ws.iter_rows(min_row=2, values_only=True):
                        rec = dict(zip(head, row))
                        if rec.get("human_include") not in (None, ""):
                            w.writerow([rec["id"], rec["human_include"]])
                a.labels = tmp
            prev = lit / "screened.jsonl"
            if not prev.exists():
                raise SystemExit("calibration needs a previous screen run (screened.jsonl) for P(include)")
            probs = {r["id"]: r["p_include"] for r in map(json.loads, prev.read_text().splitlines()) if r.get("p_include") is not None}
            perf = choose_threshold(probs, load_labels(a.labels), recall_floor=0.95)
            threshold = perf.threshold
            print(f"calibrated threshold {threshold:.2f}: recall {perf.recall:.3f} on n={perf.n} hand labels")
        rows = R.run_screen(proto, rows, a.url, a.model, threshold)
        (lit / "screened.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print("screen:", {k: sum(r.get("screen_choice") == k for r in rows) for k in ("include", "exclude", "unsure", "not screened")})
    if "cite" in stages:
        markers = json.loads((mdir / "citations.json").read_text())["markers"]
        res = asyncio.run(C.check_all(markers, lib, lit / "library", a.url, a.model, a.authors))
        C.save(res, lit / "citation_checks.json")
        print("cite:", {v: sum(r.verdict == v for r in res) for v in sorted({r.verdict for r in res})},
              "flags:", sum(C.is_problem(r) for r in res))
    if "cite-rank" in stages:   # pass 1 on the fast judge; pass 2 later on the reasoning judge (server swap)
        markers = json.loads((mdir / "citations.json").read_text())["markers"]
        from pipeline.literature.related import manuscript_head
        context = manuscript_head(mdir)[0] or ""
        for k, m in enumerate(markers):
            m["_i"] = k
        meta_p = lit / "citation_cache.json"
        meta = RS.read_json(meta_p, {})
        key = RS.rank_key(a.model, context)
        reuse, todo = RS.plan_rank(markers, lib, RS.read_json(lit / "citation_evidence.json", []), meta, key, not a.no_resume)
        new = asyncio.run(C.rank_all(markers, lib, lit / "library", a.url, a.model, context=context, only=todo)) if todo else []
        items = RS.merge_items(markers, reuse, new)
        (lit / "citation_evidence.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
        meta.update(rank_key=key)
        meta_p.write_text(json.dumps(meta, indent=1))
        print(f"cite-rank: {len(items)} pairs ({len(reuse)} reused from the previous run, {len(todo)} recomputed)")
    if "cite-verdict" in stages:
        markers = json.loads((mdir / "citations.json").read_text())["markers"]
        for k, m in enumerate(markers):
            m["_i"] = k
        items = json.loads((a.evidence or lit / "citation_evidence.json").read_text())
        meta_p = lit / "citation_cache.json"
        meta = RS.read_json(meta_p, {})
        key = RS.verdict_key(a.model, a.runs, a.temperature, a.authors)
        enabled = not a.no_resume and a.evidence is None
        reuse, todo_idx = RS.plan_verdict(items, RS.read_json(lit / "citation_checks.json", []), meta, key, enabled)
        sub = [items[n] for n in todo_idx]
        samp = (lambda k: {"temperature": a.temperature, "top_p": 0.95, "seed": k}) if a.temperature > 0 else (lambda k: None)
        if sub:
            runs = [asyncio.run(C.verdict_all(sub, markers, lib, a.url, a.model, a.authors, libdir=lit / "library",
                                              sampling=samp(k))) for k in range(a.runs)]
            fresh = runs[0] if a.runs == 1 else C.combine_runs(runs)
        else:
            fresh = []
        got = {(c.marker_index, str(c.rid)): c for c in fresh}
        res = [got[(it["marker_index"], str(it["rid"]))] if (it["marker_index"], str(it["rid"])) in got
               else C.CitationCheck(**reuse[(it["marker_index"], str(it["rid"]))]) for it in items]
        C.save(res, lit / "citation_checks.json")
        if enabled:
            meta.update(verdict_key=key, verdict_states=RS.verdict_states(items))
            meta_p.write_text(json.dumps(meta, indent=1))
        print(f"cite-verdict: {len(res)} pairs ({len(reuse)} reused, {len(sub)} judged)")
        print("cite:", {v: sum(r.verdict == v for r in res) for v in sorted({r.verdict for r in res})},
              "flags:", sum(C.is_problem(r) for r in res))
    if "workbook" in stages:
        chk = json.loads((lit / "citation_checks.json").read_text()) if (lit / "citation_checks.json").exists() else []
        src = lit / "screened.jsonl" if (lit / "screened.jsonl").exists() else lit / "hits.jsonl"
        recs = [json.loads(l) for l in src.read_text().splitlines() if l.strip()] if src.exists() else []
        log = json.loads((lit / "search_log.json").read_text()) if (lit / "search_log.json").exists() else None
        proto = json.loads((lit / "search_protocol.json").read_text()) if (lit / "search_protocol.json").exists() else None
        p = W.build(lit / "literature.xlsx", library=list(lib.values()), checks=chk, search_log=log, records=recs, protocol=proto)
        print("workbook:", p)


if __name__ == "__main__":
    main()
