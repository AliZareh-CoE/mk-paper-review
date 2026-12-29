"""Stage 2 — paragraph-level relevance filtering inside a retrieved full text.

Two uses, one interface:

  * Extraction. query = the review question. Ranks every paragraph of a paper
    so the expensive reader only sees the top of the list instead of 200
    paragraphs of boilerplate.
  * Claim checking. query = a drafted claim. Ranks paragraphs by whether they
    establish that specific claim, which is step two of TypeSafe's
    citation-check cookbook.

Per the re-ranking cookbook this uses Noul with explicit true/false criteria
rather than Score: the criteria define the standard independently for every
paragraph, so values stay comparable across thousands of pairs without
inventing an arbitrary scale.

Jev ranks. It never produces the quote — `locate_quote` does that by
substring match against the source text, so anything cited is verbatim by
construction.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Sequence

from .decisions import DEFAULT_BAND, Verdict, cut

QUESTION_ID = "relevant"

# Headings after which body prose stops being worth ranking.
_TAIL_HEADINGS = re.compile(
    r"^\s*(references|bibliography|works cited|acknowledg(e)?ments|"
    r"supplementary material|appendix|conflict of interest|funding)\b",
    re.IGNORECASE,
)
_CURLY = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def normalize(text: str) -> str:
    """Collapse whitespace and fold curly quotes, so a quote matches across
    line wraps and PDF extraction artefacts."""
    return re.sub(r"\s+", " ", text.translate(_CURLY)).strip()


# PDF text extractors rarely emit blank lines between paragraphs -- pypdf
# typically yields one block per *page*. Left alone, "paragraph ranking"
# silently becomes page ranking, which is far too coarse to narrow a read.
# Blocks above this size are sub-split on sentence boundaries.
MAX_PARAGRAPH_CHARS = 1500
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def _resplit_long_block(block: str, *, target: int, hard_max: int) -> list[str]:
    """Break an over-long block on sentence boundaries, then on whitespace.

    Sentence splitting is deliberately conservative: it requires terminal
    punctuation followed by a capital, so "d = 0.42, p = .009" and "et al."
    do not shatter a sentence mid-statistic.
    """
    pieces: list[str] = []
    buffer = ""
    for sentence in _SENTENCE_END.split(block):
        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) >= target:
            pieces.append(candidate)
            buffer = ""
        else:
            buffer = candidate
    if buffer:
        if pieces and len(pieces[-1]) + len(buffer) < hard_max:
            pieces[-1] = f"{pieces[-1]} {buffer}"
        else:
            pieces.append(buffer)

    # A block with no sentence punctuation at all (tables, reference lists)
    # still has to be cut, or one blob dominates the ranking.
    final: list[str] = []
    for piece in pieces:
        while len(piece) > hard_max:
            cut_at = piece.rfind(" ", 0, hard_max) or hard_max
            final.append(piece[:cut_at].strip())
            piece = piece[cut_at:].strip()
        if piece:
            final.append(piece)
    return final


def split_paragraphs(
    text: str,
    *,
    min_chars: int = 200,
    max_chars: int = MAX_PARAGRAPH_CHARS,
    drop_tail: bool = True,
) -> list[str]:
    """Split a full text into rankable units.

    Short fragments (headers, captions, page furniture) merge forward so a
    caption stays attached to the prose explaining it. Over-long blocks --
    which is what a PDF extractor actually produces -- are broken back down,
    so what gets ranked is a paragraph rather than a page.
    """
    if max_chars < min_chars:
        raise ValueError("max_chars must be >= min_chars")

    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if drop_tail:
        kept = []
        for block in blocks:
            if _TAIL_HEADINGS.match(block):
                break
            kept.append(block)
        blocks = kept

    paragraphs: list[str] = []
    buffer = ""
    for block in blocks:
        buffer = f"{buffer}\n{block}".strip() if buffer else block
        normalised = normalize(buffer)
        if len(normalised) >= max_chars:
            paragraphs.extend(_resplit_long_block(
                normalised, target=min_chars, hard_max=max_chars))
            buffer = ""
        elif len(normalised) >= min_chars:
            paragraphs.append(normalised)
            buffer = ""
    if buffer:
        remainder = normalize(buffer)
        if paragraphs and len(paragraphs[-1]) + len(remainder) < max_chars:
            paragraphs[-1] = normalize(f"{paragraphs[-1]} {remainder}")
        else:
            paragraphs.append(remainder)
    return [p for p in paragraphs if p]


def build_question(query: str, *, mode: str = "topic"):
    """`mode='topic'` ranks for the review question; `mode='claim'` ranks for
    whether the paragraph establishes one specific assertion."""
    from typesafe_sdk import Noul, NoulCriteria

    if mode == "claim":
        instructions = (
            "The query is a single claim drafted for a scientific manuscript. Does "
            "this paragraph from a cited source establish that specific claim, at "
            "the scope and strength the claim states?"
        )
        criteria = NoulCriteria(
            true=(
                "The paragraph states or directly implies the claim, in the same "
                "population, condition and regime the claim asserts, and at no "
                "weaker a strength than the claim asserts."
            ),
            false=(
                "The paragraph is merely on the same topic; or it supports a weaker, "
                "narrower, hedged, or differently-scoped version of the claim; or it "
                "attributes the finding to another work rather than reporting it."
            ),
        )
    elif mode == "topic":
        instructions = (
            "The query is the question driving a systematic literature review. Does "
            "this paragraph from a retrieved paper contain evidence, methods, or "
            "results that bear on that question?"
        )
        criteria = NoulCriteria(
            true=(
                "The paragraph reports findings, methods, measurements, or an "
                "argument that a reviewer would need to read to answer the question."
            ),
            false=(
                "The paragraph is background, motivation, related-work summary, "
                "boilerplate, or concerns a different question."
            ),
        )
    else:
        raise ValueError(f"mode must be 'topic' or 'claim', got {mode!r}")

    return Noul(instructions=f"{instructions}\n\nQuery: {query}", criteria=criteria)


@dataclass
class RankedParagraph:
    index: int
    text: str
    noul: float

    @property
    def snippet(self) -> str:
        return self.text[:160] + ("..." if len(self.text) > 160 else "")


async def rank_paragraphs_async(
    client,
    query: str,
    paragraphs: Sequence[str],
    *,
    mode: str = "topic",
    concurrency: int = 8,
) -> list[RankedParagraph]:
    """One request per paragraph, bounded concurrency.

    Fan-out (many questions, one request) applies to questions over *shared*
    state; each paragraph here is different state, so it does not. Per-request
    question and state limits are not documented, so concurrency is kept
    explicit and tunable rather than assumed.
    """
    question = build_question(query, mode=mode)
    semaphore = asyncio.Semaphore(concurrency)

    async def one(index: int, text: str) -> RankedParagraph:
        async with semaphore:
            response = await client.system_one(
                state={"query": query, "paragraph": text},
                questions={QUESTION_ID: question},
            )
        return RankedParagraph(index, text, float(response.answers[QUESTION_ID].noul))

    ranked = await asyncio.gather(
        *(one(i, p) for i, p in enumerate(paragraphs))
    )
    return sorted(ranked, key=lambda r: -r.noul)


def top_k(ranked: Sequence[RankedParagraph], k: int) -> list[RankedParagraph]:
    return list(ranked[:k])


def above(ranked: Sequence[RankedParagraph], threshold: float) -> list[RankedParagraph]:
    return [r for r in ranked if r.noul >= threshold]


def locate_quote(paragraphs: Sequence[str], quote: str) -> int | None:
    """Index of the paragraph containing `quote` verbatim, else None.

    A quote that cannot be located is fabricated; that verdict needs no model
    call. This is what makes a citation quotable under the project rules --
    the string comes from the source, never from a model.
    """
    needle = normalize(quote)
    if not needle:
        return None
    for index, paragraph in enumerate(paragraphs):
        if needle in normalize(paragraph):
            return index
    return None


def partition(
    ranked: Sequence[RankedParagraph], threshold: float, *, band: float = DEFAULT_BAND
) -> tuple[list[RankedParagraph], list[RankedParagraph], list[RankedParagraph]]:
    """Split into (keep, review, drop) with an explicit borderline band.

    Unlike screening, this stage ships with a usable default threshold. The
    asymmetry is deliberate: a dropped *paper* is never retrieved and nobody
    ever sees what was lost, whereas a dropped *paragraph* is still sitting in
    a PDF on disk and comes back by rerunning with a lower threshold. Dropping
    here hides text from a reader; dropping at screening removes it from the
    review.

    Anything within +/- `band` of the threshold is neither kept nor dropped on
    the model's word: it goes to a human. This is what makes a run
    reproducible despite a non-deterministic model -- reruns can reshuffle the
    band's contents, but they cannot move a paragraph between keep and drop
    without crossing the whole band.
    """
    if band < 0:
        raise ValueError("band must be non-negative")
    buckets = {Verdict.KEEP: [], Verdict.REVIEW: [], Verdict.DROP: []}
    for item in ranked:
        buckets[cut(item.noul, threshold, band=band)].append(item)
    return buckets[Verdict.KEEP], buckets[Verdict.REVIEW], buckets[Verdict.DROP]
