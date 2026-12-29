"""One reader of a job's state (D1) and one severity rule (D2). Everything that prints a statement about a stage asks this module.

STATE.json (jobs/<slug>/STATE.json) is written only by gate commands (`update`); `load` reads it and derives the rest from the job's files.
Literature states: ran | partial | waived | failed | not_run."""
from __future__ import annotations

import json
import re
from pathlib import Path

LIT_SENTENCE = {
    "ran": "The literature stage ran: the cited works were looked up, read where full text was available, and judged; see the literature workbook.",
    "partial": "The literature stage ran only in part: some stages did not finish (see literature/RUN.json); results are incomplete.",
    "waived": "The literature stage was waived by the operator ('literature: waive'): the cited works were not downloaded, read or verified, and no literature search was made.",
    "failed": "The literature stage failed and was not waived: no literature result exists for this job.",
    "not_run": "Literature stage not run: the cited works were not downloaded, read or verified by the pipeline, and no literature search was made.",
}
WRITER_SENTENCE = {
    "ok": "",
    "missing": "The writer step did not run: the narrative summaries were not written for this package.",
}
SECTIONS = {   # L7: headings each document must have, non-empty (matched case-insensitively as a substring of a heading line)
    "expert_review": ["literature", "action list", "verdict"],
    "major_issues": [],
    "journal_recommendation": [],
}


def _j(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def state_path(job: Path) -> Path:
    return Path(job) / "STATE.json"


def update(job: Path, **kv) -> dict:
    st = _j(state_path(job)) or {}
    st.update(kv)
    state_path(job).write_text(json.dumps(st, indent=1, sort_keys=True))
    return st


def parse_input_flags(job: Path) -> dict:
    inp = _j(Path(job) / "PIPELINE_INPUT.json") or {}
    return {"waive": str(inp.get("literature", "")).strip().lower() == "waive", "venue": inp.get("venue", ""), "input": inp}


def literature(job: Path) -> str:
    """STATE.json wins; else literature/RUN.json (all stages ok -> ran); else a waiver in the input; else the old file test (a library alone is not a run)."""
    job = Path(job)
    st = (_j(state_path(job)) or {}).get("literature")
    if st in LIT_SENTENCE:
        return st
    run = _j(job / "literature" / "RUN.json")
    if isinstance(run, list) and run:
        stages = {r.get("stage") for r in run}
        return "ran" if all(any(r.get("stage") == x and r.get("exit") == 0 for r in run) for x in stages) else "partial"
    if parse_input_flags(job)["waive"]:
        return "waived"
    # jobs built before RUN.json existed: a judged result file (not a library alone) counts as a run
    for rel in ("literature/citation_checks.json", "literature/screened.jsonl", "literature_hosted/literature/screened.jsonl", "literature_hosted/literature/citation_evidence.json"):
        f = job / rel
        if f.exists() and f.stat().st_size > 2:
            return "ran"
    return "not_run"


def sentence(stage: str, job: Path | None = None) -> str:
    """The only place where a 'did not run' / 'not generated' wording is produced."""
    if stage == "literature":
        return LIT_SENTENCE[literature(job)] if job else LIT_SENTENCE["not_run"]
    if stage == "writer":
        return WRITER_SENTENCE["missing"]
    raise KeyError(stage)


def writer_state(job: Path) -> str:
    """'missing' when the package logged writer prompts that the answer cache does not hold; 'ok' otherwise."""
    d = Path(job) / "deliverables" / "internal"      # package.build keeps the writer cache in deliverables/internal/
    ms = Path(job) / "council" / "model_summary.txt"      # section 1 of the expert review (Claude branch) is this file
    if (Path(job) / "council" / "issues.json").exists() and not (ms.exists() and ms.read_text().strip()):
        return "missing"
    pr = d / ".writer_cache.prompts.jsonl"
    if not pr.exists() or pr.stat().st_size == 0:
        return "ok"
    keys = {json.loads(l)["key"] for l in pr.read_text().splitlines() if l.strip()}
    cache = _j(d / ".writer_cache.json") or {}
    return "missing" if keys - set(cache) else "ok"


def council(job: Path) -> dict:
    cd = Path(job) / "council"
    seats = sorted(p.stem for p in cd.glob("*_*.json") if p.stem.split("_")[0].startswith(("claude", "qwen", "glm")))
    issues = _j(cd / "issues.json") or []
    return {"n_groups": len(issues), "n_live": sum(g.get("status") != "REJECTED" for g in issues),
            "n_major": sum(severity(g) == "major" for g in issues), "seats": seats}


def severity(f) -> str:
    """'major' when the seat rated the group major and it is live (NEEDS_AUTHOR) -- the audit's rule. The ruling (VALID / PARTLY) is a tag, not a demotion.
    f is a council group dict or a ledger Finding (location['severity'], status)."""
    if isinstance(f, dict):
        sev, status = f.get("severity"), f.get("status")
    else:
        sev, status = (getattr(f, "location", None) or {}).get("severity"), getattr(f, "status", None)
    return "major" if sev == "major" and status == "NEEDS_AUTHOR" else "minor"


def ruling_tag(g: dict) -> str:
    return ((g.get("members") or [{}])[0].get("adjudication") or {}).get("verdict") or "UNRULED"


def source_kind(job: Path) -> str:
    return "latex" if (Path(job) / "manuscript" / "source.tex").exists() else "pdf-only"


def load(job: Path) -> dict:
    job = Path(job)
    fl = parse_input_flags(job)
    return {"literature": literature(job), "waived": fl["waive"], "writer": writer_state(job), "source": source_kind(job),
            "venue_targets": [v.strip() for v in re.split(r"[;,]", str(fl["venue"])) if v.strip()], "council": council(job)}


def package_number(p: Path) -> int:
    m = re.search(r"_\d{4}-\d{2}-\d{2}(?:-(\d+))?$", p.name)      # the date also ends in -DD: only a suffix after the full date is a build number
    return int(m.group(1)) if m and m.group(1) else 1


def newest_package(job: Path) -> Path | None:
    found = sorted(Path(job).glob("PACKAGE_*"), key=package_number)
    return found[-1] if found else None


def next_package(job: Path, slug: str, date: str) -> Path:
    base = Path(job) / f"PACKAGE_{slug}_{date}"
    n = 1
    while (base if n == 1 else Path(f"{base}-{n}")).exists():
        n += 1
    return base if n == 1 else Path(f"{base}-{n}")
