"""S1 lane A, steps 3–4: is each citation right?

Per (citing sentence, cited reference):
  full text available → split paragraphs (JevRev) → rank them for the sentence (JevRev claim mode, fast local
    judge) → thinking verdict on the top-k paragraphs: SUPPORTED / CONTRADICTED / NOT_FOUND / UNCLEAR with 1–3 sentences
    quoted from the cited paper; each is located in the paper's full text by code (`evidence.locate`: exact or
    normalized match, page number); one copy-exactly retry if none is found; with no located quote the verdict
    becomes UNCLEAR;
  no full text → abstract-level check that only asks whether the citation is *clearly wrong* (exp17 A1: asking
    for support from an abstract produced 21 % false alarms), quoting the abstract sentence(s) it rests on;
  plus the self-citation author check.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from jevrev.paragraphs import rank_paragraphs_async, split_paragraphs

from pipeline.cite_check import Q_OFFTOPIC, ref_card, self_cite_flags
from pipeline.literature.evidence import locate
from pipeline.literature.library import LibraryEntry

TOP_K = 3
MAX_RANK = 600        # paragraphs per source sent to the fast judge; longer sources (3GPP specs: ~3,000) are prefiltered
STOP = set("the a an of in to and is as for by with on that this be are it its which from at or not but so than when "
           "we our can has have was were these those their there also both such may each into using used".split())
VERDICT_PROMPT = """You check one citation in a scientific manuscript against the cited paper's own text.

CITING SENTENCE (from the manuscript{context}; may contain extraction noise):
{sentence}

The sentence cites [{rid}]: {title}
Below are the {k} passages of [{rid}] most related to the sentence.

{passages}

{group_note}Does the cited paper support what the sentence attributes to it (the specific claim, method or result the sentence
credits to [{rid}], at that scope and strength)? A paper can support a sentence that only uses it as a pointer
("as in [x]", "we use the method of [x]") if the passages show that method/topic.
Choose one verdict:
- SUPPORTED: a passage establishes what the sentence credits to [{rid}].
- CONTRADICTED: a passage states something incompatible with what the sentence credits to [{rid}] (a different
  value, formula, condition, scope or strength) — quote that passage.
- NOT_FOUND: the passages shown do not address the specific claim. These are only the passages a search picked out of
  a longer document, so this is NOT evidence that the paper fails to say it.
- UNCLEAR: the passages address the claim but do not decide it.
Formulas in the passages may have lost symbols in PDF text extraction; judge from the words around them.
End your answer with these lines:
VERDICT: SUPPORTED | CONTRADICTED | NOT_FOUND | UNCLEAR
QUOTE: "<a sentence copied character for character from the passages that decides it>"
(one to three QUOTE lines, one whole sentence each, most decisive first; the author will read them next to the
citing sentence, and code checks that each one occurs in the cited paper)
"""
ABSTRACT_QUOTE_PROMPT = """STATEMENT (sentence from a manuscript):
{sentence}

ABSTRACT of the cited work [{rid}]:
{abstract}

Copy the one or two sentences of the abstract that a reader should compare with the statement to see what [{rid}]
is about. Copy them character for character (no paraphrase, no ellipsis). Answer only with lines of the form
QUOTE: "<sentence>"
"""
RETRY_PROMPT = """These quotes cannot be used (not in the passages, or not a readable sentence):
{bad}

Copy one to three sentences character for character from the passages (no paraphrase, no ellipsis, no added words)
that decide whether the cited paper supports the citing sentence:
"{sentence}"

{passages}

Answer only with lines of the form
QUOTE: "<sentence>"
"""


@dataclass
class CitationCheck:
    marker_index: int
    marker: str
    rid: str
    page: int
    sentence: str
    evidence: str                 # fulltext | abstract | none
    verdict: str                  # SUPPORTED | CONTRADICTED | NOT_FOUND | UNCLEAR | CLEARLY_WRONG | OK_TOPICAL | NO_EVIDENCE
    quote: str | None = None              # first located quote, as printed in the cited paper
    quote_verified: bool | None = None
    top_paragraph_scores: list | None = None
    justification: str = ""
    self_citation_flag: bool = False
    quotes: list | None = None            # every proposed quote: evidence.locate() result
    quote_retry: bool = False
    run_verdicts: list | None = None      # verdict of each independent run (combine_runs)


REF_HEAD = re.compile(r"\n\s*(References|REFERENCES|Bibliography|BIBLIOGRAPHY)\s*\n")


# Word-made PDFs (3GPP/ETSI specs) set math in Cambria Math without a usable ToUnicode map: the letters come out shifted
# into the Oriya/Tamil blocks by a constant offset per style.
GLYPH_BLOCKS = ((0x0B34, 0x0B5E, 0x0B04),    # digits, :;<=>?@ and A–Z
                (0x0B5F, 0x0B78, 0x0AFE),    # a–z
                (0x0BA3, 0x0BED, 0x0B73))    # subscript 0–9, A–Z, a–z
PUNCT_LINE = re.compile(r"^[ \t,;.\-–]*\n", re.M)


def decode_glyphs(text: str) -> str:
    """Shift mis-mapped math glyphs back to ASCII (the Cambria Math offsets measured on TS 38.213), mark the rest ⟨sym⟩;
    only for Latin-script documents (a real Hebrew/Arabic/Indic text is left as is)."""
    odd = sum(0x0590 <= ord(ch) <= 0x0FFF for ch in text)
    if not odd or odd > 0.05 * sum(ch.isalpha() for ch in text):
        return text
    def dec(ch):
        o = ord(ch)
        for a, b, off in GLYPH_BLOCKS:
            if a <= o <= b:
                return chr(o - off)
        return ch
    text = "".join(map(dec, text))
    # other math fonts of the same PDF use other offsets (TS 38.211: Syriac/NKo/Telugu blocks, several per page); a
    # single symbol cannot be decoded reliably, so it is marked instead of shown as foreign script
    text = re.sub(r"[\u0590-\u0FFF\u200e\u200f\u202a-\u202e]+(?:\s+[\u0590-\u0FFF\u200e\u200f\u202a-\u202e]+)*", "⟨sym⟩", text)
    return PUNCT_LINE.sub("", text)   # also the lines of lone commas the formulas leave behind


def body_text(text: str) -> str:
    """Cut the cited paper's own reference list; decode mis-mapped
    math glyphs. Passages and the text quotes are located in both go through here, so located quotes stay consistent."""
    text = decode_glyphs(text)
    heads = list(REF_HEAD.finditer(text))
    return text[: heads[-1].start()] if heads and heads[-1].start() > 0.5 * len(text) else text


def _words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9_-]{2,}", t.lower())} - STOP


def prefilter(sentence: str, paras: list[str], keep: int = MAX_RANK) -> list[str]:
    """Deterministic lexical cut for very long sources: keep the `keep` paragraphs sharing the most idf-weighted
    content words with the citing sentence (document order preserved). Sources with ≤ keep paragraphs pass as is."""
    if len(paras) <= keep:
        return paras
    import math
    sets = [_words(p) for p in paras]
    df: dict[str, int] = {}
    for ws in sets:
        for w in ws:
            df[w] = df.get(w, 0) + 1
    q = _words(sentence)
    score = [sum(math.log(len(paras) / df[w]) for w in q & ws) for ws in sets]
    top = sorted(range(len(paras)), key=lambda i: (-score[i], i))[:keep]
    return [paras[i] for i in sorted(top)]


def bibliographic(p: str) -> bool:
    """A paragraph that reads like reference-list entries."""
    hits = len(re.findall(r"\bet al\.|\bvol\.|\bpp\.|\bno\. \d|\b(19|20)\d\d\b|\[\d+\]|IEEE Trans|Proc\.", p))
    return hits >= 4 and hits * 40 > len(p) * 0.3


def parse_quotes(text: str, limit: int = 3) -> list[str]:
    """QUOTE lines after the last VERDICT/ANSWER line (earlier ones are drafts), deduplicated, at most `limit`."""
    tail = re.split(r"(?:VERDICT|ANSWER):", text)[-1] if re.search(r"(?:VERDICT|ANSWER):", text) else text
    qs = [q.strip() for q in re.findall(r'QUOTE:\s*\**\s*["“]?(.+?)["”]?\s*\**\s*$', tail, re.M)]
    return list(dict.fromkeys(q for q in qs if q))[:limit]


def _parse(text: str) -> tuple[str, list[str]]:
    v = re.findall(r"VERDICT:\s*\**\s*(SUPPORTED|CONTRADICTED|NOT_FOUND|NOT_SUPPORTED|UNCLEAR)", text)
    v = (v[-1] if v else "UNCLEAR").replace("NOT_SUPPORTED", "NOT_FOUND")   # the weaker reading of the old label
    return v, parse_quotes(text)


def sentence_like(span: str | None) -> bool:
    """A quote an author can read: ≥ 6 words, mostly letters."""
    words = re.findall(r"[^\W\d_]{2,}", span or "")
    letters = sum(ch.isalpha() for ch in span or "")
    return len(words) >= 6 and letters >= 0.6 * len((span or "").replace(" ", ""))


BIB_MARK = re.compile(r"\b[A-Z]\.(?:\s?[A-Z]\.)*\s?[A-Z][\w'-]+,|\bet al\.|\bvol\.\s?\d|\bpp\.\s?\d|\bno\.\s?\d|"
                      r"\bIEEE Trans|\bProc\.|[“\"][^”\"]{10,},[”\"]")


def bibliography_entry(span: str | None) -> bool:
    """A reference-list entry of the cited paper."""
    return len(BIB_MARK.findall(span or "")) >= 2


def _usable(e: dict) -> bool:
    return e["found"] and sentence_like(e["source_span"]) and not bibliography_entry(e["source_span"])


def _first_found(found: list[dict]) -> tuple[str | None, bool]:
    ok = [e for e in found if _usable(e)]
    return (ok[0]["source_span"], True) if ok else ((found[0]["quote"] if found else None), False)


# Decoding for verdict calls. Greedy by default; independent runs need seeded sampling (k greedy repeats of
# one request are near-identical, so their agreement measures nothing). Set per run by verdict_all(sampling=...).
SAMPLING: contextvars.ContextVar[dict] = contextvars.ContextVar("SAMPLING", default={"temperature": 0})


async def _chat(c: httpx.AsyncClient, url: str, model: str, prompt: str, thinking: bool, max_tokens: int) -> str:
    for attempt in range(5):
        r = await c.post(f"{url}/chat/completions", json={
            "model": model, **SAMPLING.get(), "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "messages": [{"role": "user", "content": prompt}]})
        if r.status_code not in (429, 500, 502, 503, 504):
            break
        await asyncio.sleep(2 ** attempt)
    msg = r.json()["choices"][0]["message"]
    text = msg.get("content") or ""
    if not text.strip() and thinking:  # budget ran out inside reasoning: answer from the notes
        notes = (msg.get("reasoning_content") or msg.get("reasoning") or "")[-12000:]
        r = await c.post(f"{url}/chat/completions", json={
            "model": model, **SAMPLING.get(), "max_tokens": 600, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt + "\n\nYour notes so far:\n" + notes + "\n\nGive the two final lines now."}]})
        text = r.json()["choices"][0]["message"].get("content") or ""
    return text


GROUP_NOTE = ("NOTE: [{rid}] is cited together with other works ({marker}) as examples of a topic. It is SUPPORTED if it "
              "is a genuine example of that topic; it does not have to establish the whole sentence on its own.\n")


def group_note(it: dict) -> str:
    """exp21 A1: 3/5 clean false alarms were group citations judged as if each work had to prove the sentence."""
    return GROUP_NOTE.format(rid=it["rid"], marker=it["marker"]) if it.get("n_ids", 1) > 1 else ""


async def rank_one(judge, m, rid, entry: LibraryEntry | None, libdir: Path, sem, context: str = "") -> dict:
    """Pass 1 (fast judge): pick the evidence for one (sentence, reference) pair. `context`: the manuscript's title — a
    sentence often leaves the topic implicit ("The device applies the usual control [14]" never names the channel,
    so the search of the 3,070-paragraph TS 38.213 never reached cl. 7.4 "Physical random access channel")."""
    item = dict(marker_index=m["_i"], marker=m["marker"], rid=rid, page=m["page"], sentence=m["sentence"],
                n_ids=max(len(m["ids"]), m.get("n_group", 0)),   # n_group: separate \cite commands in one sentence
                context=context,
                text_sha=(entry.sha256 if entry is not None and entry.text else None))   # lets a rerun see that a full text arrived
    if entry is None:
        return {**item, "evidence": "none"}
    if entry.text:
        standard = entry.fulltext_source == "etsi"   # a spec's "References" is clause 2, not its tail
        paras = [p for p in split_paragraphs(body_text((libdir / entry.text).read_text(errors="replace")),
                                             drop_tail=not standard) if not bibliographic(p)]
        paras = prefilter(m["sentence"] + " " + context, paras)
        claim = m["sentence"][:1500] + (f"\n(The citing manuscript: {context})" if context else "")
        async with sem:
            ranked = await rank_paragraphs_async(judge, claim, paras, mode="claim", concurrency=16)
        top = ranked[:TOP_K]
        return {**item, "evidence": "fulltext", "title": entry.title, "passages": [p.text for p in top],
                "scores": [round(p.noul, 3) for p in top]}
    card = ref_card({"resolved": entry.resolved, "title": entry.title, "venue": entry.venue, "year": entry.year,
                     "type": entry.type, "reference": entry.reference, "abstract": entry.abstract})
    return {**item, "evidence": "abstract" if entry.abstract else "reference_string", "card": card,
            "abstract": entry.abstract}


async def verdict_one(c, url, model, it: dict, sem, source: str | None = None) -> CitationCheck:
    """Pass 2 (reasoning judge): verdict on the evidence picked in pass 1."""
    base = {k: it[k] for k in ("marker_index", "marker", "rid", "page", "sentence")}
    if it["evidence"] == "none":
        return CitationCheck(**base, evidence="none", verdict="NO_EVIDENCE", justification="reference id not in the list")
    if it["evidence"] == "fulltext":
        passages = "\n\n".join(f"[passage {i + 1}] {p[:2500]}" for i, p in enumerate(it["passages"]))
        ctx = f' "{it["context"]}"' if it.get("context") else ""
        prompt = VERDICT_PROMPT.format(sentence=it["sentence"][:1500], context=ctx, rid=it["rid"], title=it["title"],
                                       k=len(it["passages"]), passages=passages, group_note=group_note(it))
        async with sem:
            text = await _chat(c, url, model, prompt, True, 4000)
        verdict, qs = _parse(text)
        src = source or "\f".join(it["passages"])
        found, retry = [locate(src, q) for q in qs], False
        if not any(_usable(e) for e in found):   # one copy-exactly retry before giving up on the evidence
            retry = True
            bad = "\n".join(f'- "{e["quote"]}"' + ("" if not e["found"] else " (found, but not usable: quote the paper's own prose, not table cells, formulas or its reference list)")
                            for e in found) or "- (no quote given)"
            async with sem:
                text2 = await _chat(c, url, model, RETRY_PROMPT.format(bad=bad, sentence=it["sentence"][:1500],
                                                                      passages=passages), False, 800)
            found += [locate(src, q) for q in parse_quotes(text2) if q not in qs]
        quote, ok = _first_found(found)
        if verdict in ("SUPPORTED", "CONTRADICTED") and not ok:
            verdict = "UNCLEAR"   # a quote that cannot be located is fabricated: no verdict without evidence
        return CitationCheck(**base, evidence="fulltext", verdict=verdict, quote=quote, quote_verified=ok, quotes=found,
                             quote_retry=retry, top_paragraph_scores=it["scores"], justification=text[-400:])
    abstract = it.get("abstract") if it["evidence"] == "abstract" else None
    prompt = Q_OFFTOPIC.format(sentence=it["sentence"][:1200], rid=it["rid"], ref=it["card"]) + \
        "Think it through, then end with 'ANSWER: <letter>' and one sentence of justification."
    async with sem:
        text = await _chat(c, url, model, prompt, True, 4000)
    a = re.findall(r"ANSWER:\s*\**\s*([AB])", text)
    verdict = {"A": "OK_TOPICAL", "B": "CLEARLY_WRONG"}.get(a[-1] if a else "", "UNCLEAR")
    found = []
    if abstract:   # separate neutral call
        async with sem:
            qt = await _chat(c, url, model, ABSTRACT_QUOTE_PROMPT.format(sentence=it["sentence"][:1200], rid=it["rid"],
                                                                         abstract=abstract[:2500]), False, 600)
        found = [locate(abstract, q, location="abstract") for q in parse_quotes(qt, 2)]
    quote, ok = _first_found(found)
    return CitationCheck(**base, evidence=it["evidence"], verdict=verdict, quote=quote, quote_verified=ok if found else None,
                         quotes=found or None, justification=text[-400:])


async def rank_all(markers: list[dict], library: dict[str, LibraryEntry], libdir: Path, url: str, model: str,
                   concurrency: int = 16, context: str = "", only: set | None = None) -> list[dict]:
    """`only`: a set of (marker_index, rid) pairs; the others are skipped (resume: pipeline/literature/resume.py)."""
    from localjev import AsyncLocalJev
    for i, m in enumerate(markers):
        m["_i"] = i
    sem = asyncio.Semaphore(concurrency)
    async with AsyncLocalJev(model, url, max_in_flight=64) as judge:
        return list(await asyncio.gather(*(rank_one(judge, m, str(rid), library.get(str(rid)), libdir, sem, context)
                                           for m in markers for rid in m["ids"]
                                           if only is None or (m["_i"], str(rid)) in only)))


async def verdict_all(items: list[dict], markers: list[dict], library: dict[str, LibraryEntry], url: str, model: str,
                      authors: list[str], concurrency: int = 16, libdir: Path | None = None,
                      sampling: dict | None = None) -> list[CitationCheck]:
    """`sampling`: e.g. {"temperature": 0.6, "top_p": 0.95, "seed": k} for run k of an independent-runs check."""
    if sampling:
        SAMPLING.set({"temperature": 0, **sampling})
    refs_for_selfcite = {rid: {"reference": e.reference} for rid, e in library.items()}
    flagged = {(f["rid"], f["sentence"][:300]) for f in self_cite_flags(markers, refs_for_selfcite, authors)}
    sem = asyncio.Semaphore(concurrency)
    libdir = Path(libdir) if libdir else None

    from pipeline.literature.library import load as load_library
    other: dict[str, dict] = {}

    def source(it: dict) -> str | None:   # quotes are located in the whole cited paper, not only the passages shown
        lib, ld = library, libdir
        if it.get("libdir"):          # an item from another job's library
            ld = Path(it["libdir"])
            lib = other.setdefault(str(ld), load_library(ld))
        e = lib.get(it["rid"])
        if it["evidence"] == "abstract" and e is not None:
            it.setdefault("abstract", e.abstract)
        if it["evidence"] == "fulltext" and e is not None and e.text and ld is not None:
            return body_text((ld / e.text).read_text(errors="replace"))
        return None

    async with httpx.AsyncClient(timeout=1800) as c:
        res = list(await asyncio.gather(*(verdict_one(c, url, model, it, sem, source(it)) for it in items)))
    for r in res:
        r.self_citation_flag = (r.rid, r.sentence[:300]) in flagged
    return res


async def check_all(markers, library, libdir, url, model, authors, concurrency=16, verdict_url=None, verdict_model=None):
    """Both passes against one server (or two, if `verdict_url` is given and both are up)."""
    items = await rank_all(markers, library, libdir, url, model, concurrency)
    return await verdict_all(items, markers, library, verdict_url or url, verdict_model or model, authors, concurrency, libdir)


# NOT_SUPPORTED: verdicts written before exp34 (it conflated CONTRADICTED with NOT_FOUND — the TS 38.213 false positive)
FLAGS = ("CONTRADICTED", "NOT_FOUND", "NOT_SUPPORTED", "CLEARLY_WRONG")


def combine_runs(runs: list[list[CitationCheck]]) -> list[CitationCheck]:
    """k independent verdict runs → one row per pair. A verdict stands only if every run gave it; otherwise the pair is
    UNSTABLE and goes to the author with every run's quotes (no majority vote: project rule 5 — disagreement is
    settled by evidence, here the quotes the author reads). Run-to-run flips: exp22 §2c, exp23 §4."""
    out = []
    for rows in zip(*runs):
        first = rows[0]
        vs = [r.verdict for r in rows]
        seen, quotes = set(), []
        for r in rows:
            for e in r.quotes or []:
                key = e["source_span"] if e["found"] else e["quote"]
                if key not in seen:
                    seen.add(key); quotes.append(e)
        quote, ok = _first_found(quotes)
        out.append(CitationCheck(**{**asdict(first), "verdict": vs[0] if len(set(vs)) == 1 else "UNSTABLE",
                                    "run_verdicts": vs, "quotes": quotes or None, "quote": quote,
                                    "quote_verified": ok if quotes else first.quote_verified,
                                    "quote_retry": any(r.quote_retry for r in rows)}))
    return out


def is_problem(r: CitationCheck) -> bool:
    return r.verdict in FLAGS or r.self_citation_flag


def save(res: list[CitationCheck], path: Path):
    path.write_text(json.dumps([asdict(r) for r in res], indent=1, ensure_ascii=False))
