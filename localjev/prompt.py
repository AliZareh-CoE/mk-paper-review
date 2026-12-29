"""Render a Jev question (Choice / Noul) as a single-letter multiple-choice prompt.

Jev emits no text, only a typed judgment. A generative model is made to behave the
same way by (1) offering each outcome as a lettered option, (2) generating exactly one
token with thinking disabled, and (3) reading the probability mass the model puts on
each option letter. `prompt.py` owns (1); `client.py` owns (2) and (3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

LETTERS = "ABCDEFGHIJ"

SYSTEM = (
    "You are a judgment function inside an automated literature-review pipeline. "
    "You never write explanations. You read the instructions, the options and the "
    "input, then reply with exactly one capital letter: the option that applies."
)


@dataclass(frozen=True)
class RenderedQuestion:
    kind: str                    # "choice" | "noul"
    outcomes: tuple[str, ...]    # outcome names in the order they were lettered
    messages: list[dict]


def _field(obj: Any, name: str) -> Any:
    """SDK objects are pydantic models; tests may pass plain mappings."""
    if isinstance(obj, Mapping):
        return obj[name]
    return getattr(obj, name)


def question_kind(question: Any) -> str:
    kind = _field(question, "type")
    if kind not in ("choice", "noul"):
        raise NotImplementedError(f"LocalJev supports choice and noul questions, not {kind!r}")
    return kind


def criteria_of(question: Any) -> dict[str, str]:
    criteria = _field(question, "criteria")
    if not isinstance(criteria, Mapping):  # NoulCriteria object
        criteria = {"true": criteria.true, "false": criteria.false}
    out = {str(k): ("" if v is None else str(v)) for k, v in criteria.items()}
    if question_kind(question) == "noul" and set(out) != {"true", "false"}:
        raise ValueError(f"noul criteria must be exactly true/false, got {sorted(out)}")
    if not 2 <= len(out) <= len(LETTERS):
        raise ValueError(f"need 2..{len(LETTERS)} outcomes, got {len(out)}")
    return out


def render(question: Any, state: Any, order: Sequence[str] | None = None) -> RenderedQuestion:
    """Build chat messages. `order` permutes the outcomes (position-bias control)."""
    kind = question_kind(question)
    criteria = criteria_of(question)
    outcomes = tuple(order) if order is not None else tuple(criteria)
    if sorted(outcomes) != sorted(criteria):
        raise ValueError("order must be a permutation of the question's outcomes")

    options = "\n".join(
        f"{LETTERS[i]}) {name.upper()}: {criteria[name]}" for i, name in enumerate(outcomes)
    )
    state_text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, indent=1)
    user = (
        f"INSTRUCTIONS\n{_field(question, 'instructions')}\n\n"
        f"OPTIONS\n{options}\n\n"
        f"INPUT\n{state_text}\n\n"
        f"Reply with one letter ({', '.join(LETTERS[:len(outcomes)])})."
    )
    return RenderedQuestion(kind, outcomes, [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": user}])
