"""Shared decision geometry: thresholds, bands, and what escalates.

Jev is not deterministic. Eight identical requests returned 0.61-0.63
(stdev 0.005; `docs/evidence/determinism.log`). The jitter is small, but a
hard cut-off turns it into a silent difference in *which papers are in the
review* -- and on the exclude side nobody ever sees what was lost.

So no stage here compares a probability to a bare threshold. Every cut has a
band around it, and anything inside the band is a question for a human rather
than an answer from a model.
"""

from __future__ import annotations

from enum import Enum

# ~6x the observed stdev, so a value would have to move six sigma to cross the
# whole band rather than merely flip sides of a point.
OBSERVED_JITTER_STDEV = 0.005
DEFAULT_BAND = 0.03


class Verdict(str, Enum):
    KEEP = "keep"
    REVIEW = "review"
    DROP = "drop"


def cut(value: float, threshold: float, *, band: float = DEFAULT_BAND) -> Verdict:
    """Three-way decision with an explicit uncertainty band."""
    if band < 0:
        raise ValueError("band must be non-negative")
    if value >= threshold + band:
        return Verdict.KEEP
    if value <= threshold - band:
        return Verdict.DROP
    return Verdict.REVIEW
