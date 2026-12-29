"""Threshold calibration against human-labelled screening decisions.

The vendor is explicit that calibrated output is not correct output:
"Typed output guarantees the interface, not truth. System One models are
trained for calibrated decisions; validate their performance in the target
domain."

So a threshold is not chosen, it is earned. Screen a human-labelled sample,
run this, and take the lowest threshold that still clears the recall floor.
The recall number this reports is what Methods must state.

**Sampling design matters.** A label sample drawn across the probability range
-- which is the right way to draw one, since a uniform sample of a 2,700-record
pool is nearly all obvious excludes -- over-represents the high-probability
records where the includes sit. Scored as if it were a simple random sample,
recall comes out too high: on one real review, 0.970 by plain counting against
0.911 once the design was accounted for, on either side of a 0.95 floor. So
every record carries a weight, the counts are weighted sums, and the weights
default to the inverse sampling fraction of its probability band.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


# Bands for the inverse-probability weights. They are the bands a sample is
# naturally drawn in, not a model of the score distribution.
DEFAULT_BANDS: tuple[tuple[float, float], ...] = (
    (0.9, 1.01), (0.5, 0.9), (0.2, 0.5), (0.05, 0.2), (0.0, 0.05),
)


@dataclass(frozen=True)
class Performance:
    threshold: float
    n: int
    true_positive: float
    false_negative: float
    false_positive: float
    true_negative: float
    weighted: bool = False

    @property
    def recall(self) -> float:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else float("nan")

    @property
    def precision(self) -> float:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else float("nan")

    @property
    def screening_burden(self) -> float:
        """Fraction of the sample a human would still have to read."""
        return (self.true_positive + self.false_positive) / self.n if self.n else float("nan")


class RecallFloorViolation(RuntimeError):
    pass


def load_labels(path: str | Path) -> dict[str, bool]:
    """CSV with columns: id, human_include (1/0, true/false, yes/no)."""
    truthy = {"1", "true", "yes", "y", "include", "t"}
    labels: dict[str, bool] = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            record_id = (row.get("id") or "").strip()
            if not record_id:
                continue
            labels[record_id] = (row.get("human_include") or "").strip().lower() in truthy
    if not labels:
        raise ValueError(f"no labelled rows found in {path}")
    return labels


def band_weights(
    include_probability: Mapping[str, float],
    human_labels: Mapping[str, bool],
    bands: Sequence[tuple[float, float]] = DEFAULT_BANDS,
) -> dict[str, float]:
    """Inverse sampling fraction per probability band: how many screened records
    each labelled record stands for.

    A band with no labelled record contributes nothing and is not invented; that
    is a gap in the sample, and `sweep` says so rather than papering over it.
    """
    weights: dict[str, float] = {}
    for low, high in bands:
        pool = [r for r, p in include_probability.items() if low <= p < high]
        sampled = [r for r in human_labels if r in include_probability
                   and low <= include_probability[r] < high]
        if not sampled:
            continue
        share = len(pool) / len(sampled)
        for record_id in sampled:
            weights[record_id] = share
    return weights


def unsampled_bands(
    include_probability: Mapping[str, float],
    human_labels: Mapping[str, bool],
    bands: Sequence[tuple[float, float]] = DEFAULT_BANDS,
) -> list[tuple[tuple[float, float], int]]:
    """Bands holding screened records but no labelled one, with their sizes."""
    out = []
    for low, high in bands:
        pool = [r for r, p in include_probability.items() if low <= p < high]
        sampled = [r for r in human_labels if r in include_probability
                   and low <= include_probability[r] < high]
        if pool and not sampled:
            out.append(((low, high), len(pool)))
    return out


def evaluate(
    include_probability: Mapping[str, float],
    human_labels: Mapping[str, bool],
    threshold: float,
    weights: Mapping[str, float] | None = None,
) -> Performance:
    """Treat 'retrieve' as include-probability >= threshold.

    Only ids present in both are scored; an unscreened label would silently
    inflate recall, so the mismatch raises instead.
    """
    missing = set(human_labels) - set(include_probability)
    if missing:
        raise ValueError(
            f"{len(missing)} labelled record(s) were never screened, e.g. "
            f"{sorted(missing)[:3]}"
        )
    tp = fn = fp = tn = 0.0
    for record_id, is_relevant in human_labels.items():
        weight = 1.0 if weights is None else float(weights.get(record_id, 1.0))
        predicted = include_probability[record_id] >= threshold
        if is_relevant and predicted:
            tp += weight
        elif is_relevant and not predicted:
            fn += weight
        elif not is_relevant and predicted:
            fp += weight
        else:
            tn += weight
    return Performance(threshold, len(human_labels), tp, fn, fp, tn,
                       weighted=weights is not None)


def sweep(
    include_probability: Mapping[str, float],
    human_labels: Mapping[str, bool],
    thresholds: Sequence[float] = tuple(i / 20 for i in range(1, 20)),
    *,
    weights: Mapping[str, float] | None = None,
) -> list[Performance]:
    return [evaluate(include_probability, human_labels, t, weights) for t in thresholds]


def choose_threshold(
    include_probability: Mapping[str, float],
    human_labels: Mapping[str, bool],
    *,
    recall_floor: float = 0.95,
    thresholds: Sequence[float] = tuple(i / 20 for i in range(1, 20)),
    weights: Mapping[str, float] | None = None,
) -> Performance:
    """Highest threshold (least human effort) that still clears the floor.

    Refuses rather than returning a best-effort threshold: a screen that
    silently drops relevant papers is the one failure a review cannot recover
    from, because nobody ever sees what was lost.
    """
    swept = sweep(include_probability, human_labels, thresholds, weights=weights)
    passing = [p for p in swept if p.recall >= recall_floor]
    if not passing:
        best = max(swept, key=lambda p: p.recall)
        raise RecallFloorViolation(
            f"No threshold reaches recall {recall_floor:.2f}. Best is "
            f"{best.recall:.3f} at threshold {best.threshold:.2f} "
            f"(n={best.n}, missed {best.false_negative}). Do not screen with this "
            "question - revise the criteria and re-validate."
        )
    return max(passing, key=lambda p: p.threshold)


def report(performance: Performance) -> str:
    return (
        f"threshold={performance.threshold:.2f}  n={performance.n}  "
        f"recall={performance.recall:.3f}  precision={performance.precision:.3f}  "
        f"burden={performance.screening_burden:.3f}  "
        f"missed={performance.false_negative:.0f}"
        + ("  [weighted for the sampling design]" if performance.weighted else "")
    )
