"""Citation appropriateness check (prior-art seat, exp17): (citing sentence, cited reference) → judge.

Two calls per pair to an OpenAI-compatible local server: fast one-letter answer with logprobs (P(B)) and a
thinking verdict ending in "ANSWER: A|B".
usage: python -m pipeline.cite_check <base_url> <model> <manuscript_dir> <out.json>
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import sys
from pathlib import Path

import httpx

Q_SUPPORT = """You check citations in a scientific manuscript.
STATEMENT (sentence from the manuscript, may contain extraction noise):
{sentence}

CITED WORK [{rid}]:
{ref}

Question: Is the cited work a plausible, fitting source for what the statement attributes to it?
A) yes — the cited work plausibly supports or is a fitting source for this statement
B) no — the cited work is about something else or cannot be the source of this statement
"""

# exp17 A1: abstract-level evidence cannot prove support; ask only for clear mis-citations
Q_OFFTOPIC = """You check citations in a scientific manuscript for clear mis-citations.
STATEMENT (sentence from the manuscript, may contain extraction noise):
{sentence}

CITED WORK [{rid}]:
{ref}

The abstract cannot show every detail of the cited work, so do not require it to prove the statement.
Question: Is this citation clearly wrong — the cited work is on a different topic, or is the wrong kind of source
for what the statement attributes to it?
A) no — the cited work is on the right topic and could plausibly be the source
B) yes — the citation is clearly wrong
"""
Q = Q_SUPPORT


SELF_CITE = re.compile(r"\b(our (previous|prior|earlier|recent|preliminary) (work|paper|study|results?)|"
                       r"(partially|partly|preliminarily) (presented|published|reported)|"
                       r"conference version|we (have )?(previously )?(shown|proposed|presented) in|in our)\b", re.I)


def self_cite_flags(markers: list[dict], refs: dict, authors: list[str]) -> list[dict]:
    """Code check: a sentence that claims a citation is the authors' own earlier work must cite a
    reference sharing at least one author surname with the manuscript. Topical judges miss this (the swapped
    reference is often on the same topic)."""
    surnames = {a.split()[-1].lower() for a in authors if a.strip()}
    out = []
    for m in markers:
        if not SELF_CITE.search(m["sentence"]):
            continue
        for rid in m["ids"]:
            ref = (refs.get(str(rid)) or {}).get("reference", "")
            head = re.split(r"[“\"]", ref)[0].lower()  # author part before the quoted title
            if surnames and not any(re.search(rf"\b{re.escape(s)}\b", head) for s in surnames):
                out.append({"check": "self_citation_without_shared_author", "rid": str(rid), "marker": m["marker"],
                            "sentence": m["sentence"][:300], "reference": ref[:200]})
    return out


def ref_card(r: dict) -> str:
    if not r.get("resolved"):
        return f"Reference entry: {r['reference']}\n(No abstract available.)"
    ab = (r.get("abstract") or "(no abstract available)")[:2500]
    return (f"Title: {r.get('title')}\nVenue: {r.get('venue')} ({r.get('year')}), type: {r.get('type')}\n"
            f"Reference entry: {r['reference']}\nAbstract: {ab}")


def pairs(mdir: Path, template: str | None = None) -> list[dict]:
    cit = json.loads((mdir / "citations.json").read_text())
    refs = json.loads((mdir / "refs_resolved.json").read_text())
    out = []
    for i, m in enumerate(cit["markers"]):
        for rid in m["ids"]:
            r = refs.get(str(rid))
            if r:
                out.append({"marker_index": i, "marker": m["marker"], "rid": str(rid), "page": m["page"],
                            "sentence": m["sentence"], "prompt": (template or Q).format(sentence=m["sentence"][:1200], rid=rid, ref=ref_card(r))})
    return out


async def judge(c: httpx.AsyncClient, url: str, model: str, p: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        fast = (await c.post(f"{url}/v1/chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": 1, "logprobs": True, "top_logprobs": 10,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": p["prompt"] + "Reply with one letter (A, B)."}]})).json()
        lp = {t["token"].strip(): t["logprob"] for t in fast["choices"][0]["logprobs"]["content"][0]["top_logprobs"]}
        pa, pb = math.exp(lp.get("A", -50)), math.exp(lp.get("B", -50))
        think = (await c.post(f"{url}/v1/chat/completions", json={
            "model": model, "temperature": 0, "max_tokens": 4000, "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "user", "content": p["prompt"] + "Think it through, then end with 'ANSWER: <letter>' and one sentence of justification."}]})).json()
    text = think["choices"][0]["message"].get("content") or ""
    m = re.findall(r"ANSWER:\s*\**\s*([AB])", text)
    return {**{k: v for k, v in p.items() if k != "prompt"}, "p_B": round(pb / (pa + pb), 4) if pa + pb > 0 else None,
            "verdict": m[-1] if m else None, "justification": text[text.rfind("ANSWER"):][:400] if m else text[-400:]}


async def run(url: str, model: str, mdir: Path, out: Path, template: str | None = None):
    ps = pairs(mdir, template)
    sem = asyncio.Semaphore(32)
    async with httpx.AsyncClient(timeout=1800) as c:
        res = await asyncio.gather(*(judge(c, url, model, p, sem) for p in ps))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"{mdir.parent.name}: {len(res)} pairs, B verdicts {sum(r['verdict'] == 'B' for r in res)}, unparsed {sum(r['verdict'] is None for r in res)}")


if __name__ == "__main__":
    tpl = {"support": Q_SUPPORT, "offtopic": Q_OFFTOPIC}[sys.argv[5]] if len(sys.argv) > 5 else None
    asyncio.run(run(sys.argv[1].rstrip("/"), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), tpl))
