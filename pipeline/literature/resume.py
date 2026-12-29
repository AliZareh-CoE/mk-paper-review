"""Resume for the citation checks (EXPLORATORY, exp41): a rerun redoes only the (sentence, reference) pairs whose evidence changed,
typically because a full text arrived through the browser ingest. Everything else is copied from the previous run.

A previous result is reused only when ALL of these hold, otherwise the pair is recomputed (a stale reuse is worse than a recompute):
  - the code that produced it is the same: sha256 of pipeline/literature/citations.py, plus the judge model name, plus (verdicts) the
    number of runs, the temperature and the author list;
  - the pair is the same: marker index, reference id and citing sentence;
  - its evidence is the same: for ranking, the cited paper's text sha256 (or, without full text, the abstract); for verdicts, a hash
    of the whole evidence item (kind, text sha, abstract, passages, scores).
State is kept in literature/citation_cache.json next to citation_evidence.json and citation_checks.json. `--no-resume` ignores it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pipeline.literature import library as L

CODE_FILES = ("citations.py",)


def code_hash() -> str:
    d = Path(__file__).resolve().parent
    return hashlib.sha256(b"".join((d / f).read_bytes() for f in CODE_FILES)).hexdigest()[:16]


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


def rank_key(model: str, context: str) -> str:
    return _h({"code": code_hash(), "model": model, "context": context})


def verdict_key(model: str, runs: int, temperature: float, authors: list[str]) -> str:
    return _h({"code": code_hash(), "model": model, "runs": runs, "temperature": temperature, "authors": sorted(authors)})


def entry_state(e: L.LibraryEntry | None) -> str:
    if e is None:
        return "none"
    if e.text:
        return f"fulltext:{e.sha256}"
    return f"abstract:{_h(e.abstract)}" if e.abstract else "reference_string"


def item_rank_state(it: dict) -> str | None:
    """The rank state a previous evidence item was computed under; None when it cannot be told (old file without text_sha)."""
    ev = it.get("evidence")
    if ev == "fulltext":
        return f"fulltext:{it['text_sha']}" if it.get("text_sha") else None
    if ev == "abstract":
        return f"abstract:{_h(it.get('abstract'))}"
    if ev == "reference_string":
        return "reference_string"
    return "none" if ev == "none" else None


def item_hash(it: dict) -> str:
    keep = {k: it.get(k) for k in ("evidence", "text_sha", "abstract", "card", "passages", "scores", "n_ids", "context")}
    return _h(keep)


def read_json(p: Path, default):
    try:
        return json.loads(p.read_text()) if p.is_file() else default
    except ValueError:
        return default


def plan_rank(markers: list[dict], lib: dict[str, L.LibraryEntry], prior: list[dict], meta: dict, key: str,
              enabled: bool = True) -> tuple[dict, set]:
    """-> (reuse {(marker_index, rid): item}, todo {(marker_index, rid)}). Markers must carry "_i"."""
    old = {(it["marker_index"], str(it["rid"])): it for it in prior} if (enabled and meta.get("rank_key") == key) else {}
    reuse, todo = {}, set()
    for m in markers:
        for rid in m["ids"]:
            rid, pair = str(rid), (m["_i"], str(rid))
            it = old.get(pair)
            if it is not None and it.get("sentence") == m["sentence"] and item_rank_state(it) == entry_state(lib.get(rid)):
                reuse[pair] = it
            else:
                todo.add(pair)
    return reuse, todo


def merge_items(markers: list[dict], reuse: dict, new: list[dict]) -> list[dict]:
    fresh = {(it["marker_index"], str(it["rid"])): it for it in new}
    return [reuse.get((m["_i"], str(rid))) or fresh[(m["_i"], str(rid))] for m in markers for rid in m["ids"]]


def plan_verdict(items: list[dict], prior_checks: list[dict], meta: dict, key: str, enabled: bool = True) -> tuple[dict, list[int]]:
    """-> (reuse {(marker_index, rid): check dict}, indices into `items` to recompute)."""
    old = {(c["marker_index"], str(c["rid"])): c for c in prior_checks} if (enabled and meta.get("verdict_key") == key) else {}
    states = meta.get("verdict_states", {})
    reuse, todo = {}, []
    for n, it in enumerate(items):
        pair = (it["marker_index"], str(it["rid"]))
        c = old.get(pair)
        if c is not None and c.get("sentence") == it["sentence"] and states.get(f"{pair[0]}:{pair[1]}") == item_hash(it):
            reuse[pair] = c
        else:
            todo.append(n)
    return reuse, todo


def verdict_states(items: list[dict]) -> dict:
    return {f"{it['marker_index']}:{it['rid']}": item_hash(it) for it in items}
