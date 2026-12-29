"""Deterministic check that a quote attributed to a cited paper really is in that paper (no model involved).

The judge proposes 1–3 sentences from the cited paper; this module finds each one in the paper's own text and returns
the span *as printed in the source* (so the author reads the paper's words, not the model's copy), the page it is on
(pdftotext separates pages with form feeds) and how it matched:

  exact       the quote occurs character for character;
  normalized  it occurs after ignoring case, whitespace, punctuation, line-break hyphens and ligatures
              (PDF extraction turns "wave-\\nform" into "wave- form" and "ﬁ" into one glyph).

Anything else is `found: False`: the quote is not in the paper and must not be shown as evidence.
"""
from __future__ import annotations

import re
import unicodedata

MIN_CHARS = 30      # letters+digits; shorter "quotes" (a phrase, a term) match by chance
MAX_CHARS = 1200    # a quote is one to three sentences, not a page
SECTION = re.compile(r"^§ (.+)$", re.M)   # heading lines written by library.ieee_text


def _flat_map(s: str) -> tuple[str, list[int]]:
    """Lower-cased letters and digits of `s` (after NFKC), with each one's index in `s`."""
    out, idx = [], []
    for i, ch in enumerate(s):
        for c in unicodedata.normalize("NFKC", ch):
            if c.isalnum():
                out.append(c.lower())
                idx.append(i)
    return "".join(out), idx


def locate(source: str, quote: str, *, location: str = "fulltext") -> dict:
    """Where `quote` is in `source`. `location` is "fulltext" (page numbers from form feeds) or "abstract"."""
    q = " ".join((quote or "").split()).strip(" \"“”'")
    res = {"quote": q, "found": False, "match": None, "location": location, "page": None, "section": None,
           "offset": None, "source_span": None}
    flat_q, _ = _flat_map(q)
    if not (MIN_CHARS <= len(flat_q) <= MAX_CHARS) or not source:
        return res
    start = source.find(q)
    if start >= 0:
        end, match = start + len(q), "exact"
    else:
        flat_s, idx = _flat_map(source)
        k = flat_s.find(flat_q)
        if k < 0:
            return res
        start, end, match = idx[k], idx[k + len(flat_q) - 1] + 1, "normalized"
        if q[-1] in ".!?;:)" and source[end:end + 1] == q[-1]:   # keep the sentence's closing punctuation
            end += 1
    paged = location == "fulltext" and "\f" in source      # pdftotext; API full texts (Elsevier, IEEE) have no pages
    heads = list(SECTION.finditer(source, 0, start)) if location == "fulltext" else []
    res.update(found=True, match=match, offset=start, source_span=" ".join(source[start:end].split()),
               page=source.count("\f", 0, start) + 1 if paged else None,
               section=heads[-1].group(1).strip() if heads else None)
    return res


def where(e: dict) -> str:
    """Human-readable location for the workbook."""
    if not e["found"]:
        return "not found in the cited paper"
    if e["location"] == "abstract":
        return "abstract"
    parts = ([f"p. {e['page']}"] if e.get("page") else []) + ([f"§ {e['section']}"] if e.get("section") else [])
    return ", ".join(parts) or "full text"
