"""Drop-in local replacement for the TypeSafe Jev client used by JevRev.

Implements `system_one(state, questions)` with the same response shape as
typesafe_sdk 0.7.0: `response.answers[id].choice / .confidence / .probabilities`
for Choice questions and `.noul` for Noul questions.

Probabilities come from the model's first-token logprobs over the option letters,
renormalised over the letters only. They are NOT calibrated: JevRev's calibrate stage
(validate.choose_threshold against hand labels) is mandatory before any threshold is used.
"""

from __future__ import annotations

import asyncio
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import httpx

from .prompt import LETTERS, criteria_of, render

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
TOP_LOGPROBS = 20
# A label absent from the top-20 gets this logprob instead of zero mass.
FLOOR_LOGPROB = -20.0
# Mass on option letters below this means the model was not answering the question
# (e.g. it started a <think> block or prose). That is an error, not a low-confidence answer.
MIN_LETTER_MASS = 0.5
# Same retry budget as JevRev's TypeSafe client (client.DEFAULT_MAX_RETRIES). A screening run is
# thousands of calls; a router 429 or a model reload must slow the run down, not end it.
MAX_RETRIES = 5
RETRY_STATUS = {429, 500, 502, 503, 504}

try:  # use the SDK's own answer types when available so JevRev sees identical objects
    from typesafe_sdk import ChoiceAnswer, NoulAnswer
except ImportError:  # pragma: no cover
    @dataclass
    class ChoiceAnswer:  # type: ignore[no-redef]
        choice: str
        confidence: float
        probabilities: dict
        type: str = "choice"

    @dataclass
    class NoulAnswer:  # type: ignore[no-redef]
        noul: float
        type: str = "noul"


class LocalJevError(RuntimeError):
    pass


@dataclass
class LocalResponse:
    answers: dict
    model: str = ""
    usage: dict = field(default_factory=dict)


def letter_distribution(top_logprobs: list[dict], n_options: int) -> tuple[list[float], float]:
    """Map first-token top-logprobs onto option letters.

    Returns (probabilities over the n letters, total raw mass that landed on letters).
    Token variants such as " A" and "A" are summed. Letters outside the top-k get FLOOR.
    """
    letters = LETTERS[:n_options]
    mass = {c: 0.0 for c in letters}
    for entry in top_logprobs:
        token = entry["token"].strip()
        if token in mass:
            mass[token] += math.exp(entry["logprob"])
    letter_mass = sum(mass.values())
    raw = [mass[c] if mass[c] > 0 else math.exp(FLOOR_LOGPROB) for c in letters]
    total = sum(raw)
    return [r / total for r in raw], letter_mass


def _backoff(attempt: int) -> float:
    return min(30.0, 0.5 * 2 ** attempt)


class _Base:
    def __init__(self, model: str, base_url: str = DEFAULT_BASE_URL, *,
                 permutations: int = 1, temperature: float = 1.0, timeout: float = 120.0, api_key: str = "local",
                 transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
                 empty_record_unsure: bool = True):
        if permutations < 1:
            raise ValueError("permutations must be >= 1")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        # Post-hoc temperature scaling of the letter distribution, p_k ∝ p_k^(1/T). Raw logprob
        # probabilities are overconfident; T must be
        # FITTED on hand labels (JevRev calibrate stage), never assumed. 1.0 = raw.
        self.temperature = temperature
        self.model, self.base_url, self.permutations = model, base_url.rstrip("/"), permutations
        self.timeout, self.headers = timeout, {"Authorization": f"Bearer {api_key}"}
        self.transport = transport  # injected in tests
        # 35/70 records with no abstract were excluded at >0.9 confidence. A record with no
        # abstract carries no evidence either way, so route it to `unsure` (JevRev escalates it to a
        # human) without asking the model.
        self.empty_record_unsure = empty_record_unsure

    def _short_circuit(self, question: Any, state: Any):
        """Return an answer without a model call, or None."""
        if not self.empty_record_unsure or not isinstance(state, Mapping):
            return None
        record = state.get("record")
        if not isinstance(record, Mapping) or str(record.get("abstract") or "").strip():
            return None
        crit = criteria_of(question)
        if "unsure" not in crit:
            return None
        probs = {k: (1.0 if k == "unsure" else 0.0) for k in crit}
        return ChoiceAnswer(type="choice", choice="unsure", confidence=1.0, probabilities=probs)

    def _orders(self, outcomes: tuple[str, ...]) -> list[tuple[str, ...]]:
        """Cyclic rotations: each outcome appears in each position once when
        permutations == len(outcomes). Averaging over them cancels letter bias."""
        n = len(outcomes)
        return [outcomes[k % n:] + outcomes[:k % n] for k in range(self.permutations)]

    def _payload(self, messages: list[dict]) -> dict:
        return {
            "model": self.model, "messages": messages, "max_tokens": 1, "temperature": 0.0,
            "logprobs": True, "top_logprobs": TOP_LOGPROBS,
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def _parse(self, body: dict, n_options: int) -> list[float]:
        try:
            top = body["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LocalJevError(f"backend returned no first-token logprobs: {body!r:.300}") from exc
        probs, letter_mass = letter_distribution(top, n_options)
        if letter_mass < MIN_LETTER_MASS:
            first = top[0]["token"] if top else "<none>"
            raise LocalJevError(
                f"only {letter_mass:.2f} probability mass on option letters (top token {first!r}); "
                "is thinking disabled and the chat template correct?")
        if self.temperature != 1.0:
            w = [p ** (1.0 / self.temperature) for p in probs]
            probs = [x / sum(w) for x in w]
        return probs

    @staticmethod
    def _answer(kind: str, outcomes: tuple[str, ...], per_order: list[tuple[tuple[str, ...], list[float]]]):
        avg = {o: 0.0 for o in outcomes}
        for order, probs in per_order:
            for name, p in zip(order, probs):
                avg[name] += p / len(per_order)
        if kind == "noul":
            return NoulAnswer(type="noul", noul=avg["true"])
        choice = max(avg, key=avg.get)
        return ChoiceAnswer(type="choice", choice=choice, confidence=avg[choice], probabilities=avg)


class LocalJev(_Base):
    """Synchronous client (JevRev `screen.screen_record`)."""

    def _post_sync(self, http, messages):
        import time
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = http.post(f"{self.base_url}/chat/completions", json=self._payload(messages))
                if resp.status_code not in RETRY_STATUS or attempt == MAX_RETRIES:
                    resp.raise_for_status()
                    return resp
            except httpx.TransportError:
                if attempt == MAX_RETRIES:
                    raise
            time.sleep(_backoff(attempt))

    def system_one(self, state: Any, questions: Mapping[str, Any], **_: Any) -> LocalResponse:
        answers = {}
        with httpx.Client(timeout=self.timeout, headers=self.headers, transport=self.transport) as http:
            for qid, question in questions.items():
                if (sc := self._short_circuit(question, state)) is not None:
                    answers[qid] = sc
                    continue
                base = render(question, state)
                per_order = []
                for order in self._orders(base.outcomes):
                    r = render(question, state, order)
                    resp = self._post_sync(http, r.messages)
                    per_order.append((r.outcomes, self._parse(resp.json(), len(r.outcomes))))
                answers[qid] = self._answer(base.kind, base.outcomes, per_order)
        return LocalResponse(answers=answers, model=self.model)


class AsyncLocalJev(_Base):
    """Async client (JevRev `paragraphs.rank_paragraphs_async`, `screen.screen_all_async`).

    `max_in_flight` caps concurrent HTTP requests regardless of how callers fan out (one
    item with permutations=3 is three requests). Keep it at or below the router's
    per-model concurrencyLimit, or the router answers 429.
    """

    def __init__(self, *args, max_in_flight: int = 64, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_in_flight = max_in_flight

    async def __aenter__(self):
        self._gate = asyncio.Semaphore(self.max_in_flight)
        self._http = httpx.AsyncClient(timeout=self.timeout, headers=self.headers,
                                       limits=httpx.Limits(max_connections=256),
                                       transport=self.transport)
        return self

    async def __aexit__(self, *exc):
        await self._http.aclose()

    async def _one(self, question: Any, state: Any, order) -> tuple[tuple[str, ...], list[float]]:
        r = render(question, state, order)
        for attempt in range(MAX_RETRIES + 1):
            try:
                async with self._gate:
                    resp = await self._http.post(f"{self.base_url}/chat/completions", json=self._payload(r.messages))
                if resp.status_code not in RETRY_STATUS or attempt == MAX_RETRIES:
                    resp.raise_for_status()
                    break
            except httpx.TransportError:
                if attempt == MAX_RETRIES:
                    raise
            await asyncio.sleep(_backoff(attempt))
        return r.outcomes, self._parse(resp.json(), len(r.outcomes))

    async def system_one(self, state: Any, questions: Mapping[str, Any], **_: Any) -> LocalResponse:
        if not hasattr(self, "_http"):
            raise LocalJevError("use `async with AsyncLocalJev(...) as client:`")
        answers = {}
        for qid, question in questions.items():
            if (sc := self._short_circuit(question, state)) is not None:
                answers[qid] = sc
                continue
            base = render(question, state)
            per_order = await asyncio.gather(*(self._one(question, state, o) for o in self._orders(base.outcomes)))
            answers[qid] = self._answer(base.kind, base.outcomes, list(per_order))
        return LocalResponse(answers=answers, model=self.model)
