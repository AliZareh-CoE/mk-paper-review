"""Stage 1 — title/abstract screening.

Decides which records are worth retrieving in full text. This is a retrieval
decision, not a characterisation of the source: nothing here may be quoted,
cited, or described in the paper. Characterisation happens only after the PDF
is downloaded to sources/ per the project rules.

Screening is tuned for RECALL. A missed relevant paper is invisible and
unrecoverable; a wrongly included one costs one full-text read.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Iterable, Mapping, Sequence

from .decisions import DEFAULT_BAND, Verdict, cut

QUESTION_ID = "relevance"

INCLUDE = "include"
EXCLUDE = "exclude"
UNSURE = "unsure"


def build_question(inclusion_criteria: str, exclusion_criteria: str):
    """One narrow judgment, with an explicit no-match outcome.

    `unsure` exists so the model is not forced to resolve genuine ambiguity
    into a confident wrong answer; those records escalate rather than drop.
    """
    from typesafe_sdk import Choice

    return Choice(
        instructions=(
            "You are screening a bibliographic record for a systematic literature "
            "review. Based only on the title and abstract, decide whether the full "
            "text should be retrieved and read. Judge relevance to the stated review "
            "question, not the study's quality, novelty, or the strength of its "
            "findings."
        ),
        criteria={
            INCLUDE: (
                "The record plausibly meets the inclusion criteria. Retrieve it. "
                f"Inclusion criteria: {inclusion_criteria}"
            ),
            EXCLUDE: (
                "The record clearly fails the criteria and full text would waste "
                f"effort. Exclusion criteria: {exclusion_criteria}"
            ),
            UNSURE: (
                "The abstract is too thin, too vague, or too ambiguous to decide — "
                "for example it reports a study design or population the abstract "
                "never names. Do not guess."
            ),
        },
    )


def build_state(review_question: str, record: Mapping[str, Any]) -> dict:
    return {
        "review_question": review_question,
        "record": {
            "title": record.get("title") or "",
            "abstract": record.get("abstract") or "",
            "year": record.get("year"),
            "venue": record.get("venue"),
        },
    }


@dataclass
class ScreenResult:
    record_id: str
    choice: str
    confidence: float
    probabilities: dict
    retrieve: bool
    needs_human: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def decide(
    choice: str,
    confidence: float,
    probabilities: Mapping[str, float],
    *,
    threshold: float | None = None,
    band: float = DEFAULT_BAND,
    min_confidence: float = 0.80,
) -> tuple[bool, bool, str]:
    """Map a raw judgment onto (retrieve, needs_human, reason).

    The quantity that decides is `probabilities["include"]`, because that is
    what `validate.choose_threshold` measures recall against. Confidence is a
    secondary escalation signal, not the gate -- it summarises how
    concentrated the distribution is, which is not the same as being right.

    `threshold=None` means no human-labelled sample has earned a cut-off yet.
    In that state nothing is auto-excluded: every non-include escalates. This
    is the enforcement of "unearned", not a convention.
    """
    include_mass = float(probabilities.get(INCLUDE, 0.0))

    if choice == UNSURE:
        return True, True, "unsure - abstract insufficient"
    if choice not in (INCLUDE, EXCLUDE):
        raise ValueError(f"unrecognised choice: {choice!r}")

    if threshold is None:
        if choice == INCLUDE and confidence >= min_confidence:
            return True, False, "include (no validated threshold; excludes all escalate)"
        return True, True, "no validated threshold - nothing may be auto-excluded"

    verdict = cut(include_mass, threshold, band=band)
    if verdict is Verdict.DROP:
        return False, False, f"exclude (include p={include_mass:.2f} < {threshold - band:.2f})"
    if verdict is Verdict.REVIEW:
        return True, True, (
            f"within +/-{band} of threshold {threshold:.2f} "
            f"(include p={include_mass:.2f}) - model jitter could flip this"
        )
    return True, confidence < min_confidence, "include"


def screen_record(
    client,
    review_question: str,
    record: Mapping[str, Any],
    question,
    *,
    threshold: float | None = None,
    band: float = DEFAULT_BAND,
    min_confidence: float = 0.80,
) -> ScreenResult:
    response = client.system_one(
        state=build_state(review_question, record),
        questions={QUESTION_ID: question},
    )
    answer = response.answers[QUESTION_ID]
    probabilities = dict(answer.probabilities or {})
    retrieve, needs_human, reason = decide(
        answer.choice,
        answer.confidence,
        probabilities,
        threshold=threshold,
        band=band,
        min_confidence=min_confidence,
    )
    return ScreenResult(
        record_id=str(record.get("id", "")),
        choice=answer.choice,
        confidence=float(answer.confidence),
        probabilities=probabilities,
        retrieve=retrieve,
        needs_human=needs_human,
        reason=reason,
    )


def screen_all(
    client,
    review_question: str,
    records: Iterable[Mapping[str, Any]],
    *,
    inclusion_criteria: str,
    exclusion_criteria: str,
    threshold: float | None = None,
    band: float = DEFAULT_BAND,
    min_confidence: float = 0.80,
) -> list[ScreenResult]:
    question = build_question(inclusion_criteria, exclusion_criteria)
    return [
        screen_record(
            client, review_question, record, question,
            threshold=threshold, band=band, min_confidence=min_confidence,
        )
        for record in records
    ]


def prisma_counts(results: Sequence[ScreenResult]) -> dict:
    """Flow counts the paper has to report."""
    return {
        "screened": len(results),
        "retrieved": sum(r.retrieve for r in results),
        "excluded": sum(not r.retrieve for r in results),
        "flagged_for_human": sum(r.needs_human for r in results),
    }


# ------------------------------------------------------------ async path

async def screen_all_async(
    client,
    review_question: str,
    records: Sequence[Mapping[str, Any]],
    *,
    inclusion_criteria: str,
    exclusion_criteria: str,
    threshold: float | None = None,
    band: float = DEFAULT_BAND,
    min_confidence: float = 0.80,
    concurrency: int = 8,
    on_progress=None,
) -> list[ScreenResult]:
    """Screen a corpus concurrently, capturing per-record failures.

    A single failed record must not lose the other 1999. Anything that raises
    is recorded as an escalation with the error in `reason`, so a reviewer
    sees it in the flagged pile rather than discovering the gap later.
    """
    import asyncio

    question = build_question(inclusion_criteria, exclusion_criteria)
    semaphore = asyncio.Semaphore(concurrency)
    done = 0

    async def one(record: Mapping[str, Any]) -> ScreenResult:
        nonlocal done
        record_id = str(record.get("id", ""))
        try:
            async with semaphore:
                response = await client.system_one(
                    state=build_state(review_question, record),
                    questions={QUESTION_ID: question},
                )
            answer = response.answers[QUESTION_ID]
            probabilities = dict(answer.probabilities or {})
            retrieve, needs_human, reason = decide(
                answer.choice, answer.confidence, probabilities,
                threshold=threshold, band=band, min_confidence=min_confidence,
            )
            result = ScreenResult(record_id, answer.choice, float(answer.confidence),
                                  probabilities, retrieve, needs_human, reason)
        except Exception as exc:  # noqa: BLE001 - one bad record must not end the run
            result = ScreenResult(record_id, UNSURE, 0.0, {}, True, True,
                                  f"screening failed: {type(exc).__name__}: {exc}")
        done += 1
        if on_progress:
            on_progress(done, len(records))
        return result

    return list(await asyncio.gather(*(one(r) for r in records)))


def write_jsonl(results: Iterable[ScreenResult], path) -> "Path":
    """Append-ready record of every decision, for audit and for validate.py."""
    import json
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for r in results:
            handle.write(json.dumps(r.to_dict(), sort_keys=True) + "\n")
    return path


def include_probabilities(results: Iterable[ScreenResult]) -> dict[str, float]:
    """What validate.choose_threshold consumes."""
    return {r.record_id: float(r.probabilities.get(INCLUDE, 0.0)) for r in results}
