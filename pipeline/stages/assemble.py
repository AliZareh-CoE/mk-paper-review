"""Stage script (no model call). Usage: assemble.py <job> <step>
 seats     raw/<model>_<seat>.json -> council/claude-<model>_<seat>.json  (council record schema; parse_report from council.py)
 checks    pipeline.council.run_checks: the seats' check scripts in the bubblewrap sandbox
 adjbatch  write adjudication batches (<=27 issues each) to council/adj/batch_NN.txt (head = council ADJUDICATE text)
 adjread   adj/out_NN.json -> council/adjudication_claude-opus.json
 mergeprep write council/merge_prompt.txt (council MERGE text) ;  mergeread  council/merge_out.json -> groups.json
 build     pipeline.council.build_issues -> council/issues.json
"""
import sys, json, hashlib, re
from pathlib import Path
from pipeline import council as C

job = Path(sys.argv[1]); step = sys.argv[2]; d = C.council_dir(job)
FAM = {"sonnet": "claude-sonnet", "sonnetr2": "claude-sonnet-r2", "sonnetr3": "claude-sonnet-r3", "sonnetfig": "claude-sonnet-fig", "sonnetsupp": "claude-sonnet-supp", "sonnetlaneb": "claude-sonnet-laneb"}

def seats():
    for f in sorted((d / "raw").glob("*.json")):
        m, seat = f.stem.split("_", 1); text = f.read_text()
        p = (d / "prompts" / f"{seat}.txt") if (d / "prompts" / f"{seat}.txt").exists() else (d / "fig" / "text_fig1.txt")
        rec = {"seat": seat, "backend": FAM[m], "model": m, "prompt_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
               "wall_s": None, "report": None, "raw": text}
        rep = C.parse_report(text); rec["report"] = rep
        (d / f"{FAM[m]}_{seat}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        print(f"{FAM[m]}/{seat}: issues={None if rep is None else len(rep.get('issues') or [])} truncated={bool(rep and rep.get('truncated'))}")

def adjbatch():
    ch = C.checks(job); issues = [i for i in C.all_issues(job) if i["backend"] != "code"]
    (d / "adj").mkdir(exist_ok=True)
    head = C.PACKET.format(role="ADJUDICATOR — you rule on one issue another reviewer raised.", brief=C.brief(job), pages=C.pages(job), n_eq="?",
                           n_ref=C.reference_list(job)[1], refs=C.reference_list(job)[0], source=C.source_text(job) or C.pdf_text(job))
    (d / "adj" / "head.txt").write_text(head)
    for n, k in enumerate(range(0, len(issues), 25), 1):
        blocks = []
        for it in issues[k:k + 25]:
            blocks.append(f"=== ISSUE id={it['id']} ===\n" + C.ADJUDICATE.format(seat=it["seat"], title=it.get("title", ""), location=it.get("location", ""),
                current=str(it.get("current", ""))[:1500], problem=str(it.get("problem", ""))[:3000], evidence=str(it.get("evidence", ""))[:3000],
                check=C.check_summary(ch.get(it["id"]))))
        (d / "adj" / f"batch_{n:02d}.txt").write_text("\n\n".join(blocks)); print("batch", n, len(blocks), "issues")

def adjread():
    out = {}
    for f in sorted((d / "adj").glob("out_*.json")):
        for iid, r in json.loads(f.read_text()).items():
            out[iid] = {"verdict": r.get("verdict", "UNCLEAR"), "reason": r.get("reason", ""), "quote": r.get("quote", ""), "by": "claude-opus",
                        "same_family": False, "raw": json.dumps(r)[-3000:]}
    (d / "adjudication_claude-opus.json").write_text(json.dumps(out, indent=1, ensure_ascii=False)); print(len(out), "rulings")

def mergeprep():
    issues = C.all_issues(job); short = {it["id"]: f"c{k}" for k, it in enumerate(issues)}
    items = "\n".join(f"{short[it['id']]}: [{it.get('location', '')}] {it.get('title', '')} — {str(it.get('problem', ''))[:400]}" for it in issues)
    (d / "merge" / "merge_prompt.txt").write_text(C.MERGE.format(items=items)); (d / "merge" / "merge_ids.json").write_text(json.dumps(short)); print(len(issues), "issues")

def mergeread():
    short = json.loads((d / "merge" / "merge_ids.json").read_text()); back = {v: k for k, v in short.items()}
    g = C.json_obj((d / "merge" / "merge_out.json").read_text()); flat = [x for grp in g if isinstance(grp, list) for x in grp]
    ok = sorted(flat) == sorted(short.values()); print("partition ok:", ok)
    groups = [[back[x] for x in grp] for grp in g if grp] if ok else [[i] for i in short]
    (d / "groups.json").write_text(json.dumps(groups, indent=1)); print(len(short), "issues ->", len(groups), "groups")

{"seats": seats, "checks": lambda: C.run_checks(job), "adjbatch": adjbatch, "adjread": adjread, "mergeprep": mergeprep, "mergeread": mergeread,
 "build": lambda: print(len(C.build_issues(job)), "groups in issues.json")}[step]()
