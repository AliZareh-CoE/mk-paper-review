"""Offline tests for LocalJev. A fake OpenAI-compatible backend returns scripted
first-token logprobs, so every path is exercised without a GPU."""

import asyncio
import json
import math
import re
import sys
from pathlib import Path

import httpx
import pytest
from typesafe_sdk import Choice, ChoiceAnswer, Noul, NoulAnswer, NoulCriteria, Score

from localjev import AsyncLocalJev, LocalJev, LocalJevError, letter_distribution

JEVREV = Path.home() / ".claude/plugins/marketplaces/jevrev"
sys.path.insert(0, str(JEVREV))
from jevrev import paragraphs as P  # noqa: E402
from jevrev import screen  # noqa: E402


def lp(pairs):
    return [{"token": t, "logprob": math.log(p)} for t, p in pairs]


def fake_backend(policy):
    """policy(user_text, letter_of: dict outcome->letter) -> list of (token, prob)."""
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["max_tokens"] == 1 and body["logprobs"] is True
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        user = body["messages"][-1]["content"]
        letter_of = {m.group(2).lower(): m.group(1) for m in re.finditer(r"^([A-J])\) ([A-Z_]+):", user, re.M)}
        top = lp(policy(user, letter_of))
        return httpx.Response(200, json={"choices": [{"logprobs": {"content": [{"token": top[0]["token"], "top_logprobs": top}]}}]})
    return handler


CHOICE = Choice(instructions="Screen it.", criteria={"include": "fits", "exclude": "does not", "unsure": "cannot tell"})
NOUL = Noul(instructions="Does it support?", criteria=NoulCriteria(true="yes", false="no"))


# --- letter_distribution ---------------------------------------------------------

def test_distribution_renormalises_over_letters_only():
    probs, mass = letter_distribution(lp([("A", 0.6), ("B", 0.2), ("The", 0.2)]), 2)
    assert mass == pytest.approx(0.8)
    assert probs == pytest.approx([0.75, 0.25])


def test_distribution_sums_whitespace_variants():
    probs, _ = letter_distribution(lp([("A", 0.4), (" A", 0.2), ("B", 0.4)]), 2)
    assert probs == pytest.approx([0.6, 0.4])


def test_missing_letter_gets_floor_not_zero():
    probs, _ = letter_distribution(lp([("A", 0.99)]), 3)
    assert probs[1] > 0 and probs[2] > 0 and probs[0] == pytest.approx(1.0, abs=1e-6)


# --- answers ----------------------------------------------------------------------

def test_choice_answer_is_sdk_type_and_sums_to_one():
    c = LocalJev("m", transport=httpx.MockTransport(fake_backend(
        lambda u, L: [(L["include"], 0.7), (L["exclude"], 0.2), (L["unsure"], 0.1)])))
    a = c.system_one(state={"x": 1}, questions={"q": CHOICE}).answers["q"]
    assert isinstance(a, ChoiceAnswer)
    assert a.choice == "include" and a.confidence == pytest.approx(0.7)
    assert sum(a.probabilities.values()) == pytest.approx(1.0)


def test_noul_is_probability_of_true():
    c = LocalJev("m", transport=httpx.MockTransport(fake_backend(lambda u, L: [(L["true"], 0.3), (L["false"], 0.7)])))
    a = c.system_one(state="p", questions={"q": NOUL}).answers["q"]
    assert isinstance(a, NoulAnswer) and a.noul == pytest.approx(0.3)


def test_thinking_or_prose_first_token_raises():
    c = LocalJev("m", transport=httpx.MockTransport(fake_backend(lambda u, L: [("<think>", 0.95), ("A", 0.05)])))
    with pytest.raises(LocalJevError, match="thinking"):
        c.system_one(state="p", questions={"q": NOUL})


def test_score_questions_are_rejected():
    c = LocalJev("m", transport=httpx.MockTransport(fake_backend(lambda u, L: [("A", 1.0)])))
    with pytest.raises(NotImplementedError):
        c.system_one(state="p", questions={"q": Score(instructions="i", criteria=["low", "high"])})


def test_permutation_averaging_cancels_pure_letter_bias():
    """A model that always says 'A' carries no information; rotating options must
    spread its vote evenly instead of crowning whichever outcome was lettered A."""
    biased = fake_backend(lambda u, L: [("A", 0.9), ("B", 0.05), ("C", 0.05)])
    one = LocalJev("m", transport=httpx.MockTransport(biased)).system_one("s", {"q": CHOICE}).answers["q"]
    rot = LocalJev("m", permutations=3, transport=httpx.MockTransport(biased)).system_one("s", {"q": CHOICE}).answers["q"]
    assert one.probabilities["include"] == pytest.approx(0.9)
    assert all(v == pytest.approx(1 / 3) for v in rot.probabilities.values())


def test_permutation_averaging_preserves_real_signal():
    real = fake_backend(lambda u, L: [(L["exclude"], 0.8), (L["include"], 0.1), (L["unsure"], 0.1)])
    a = LocalJev("m", permutations=3, transport=httpx.MockTransport(real)).system_one("s", {"q": CHOICE}).answers["q"]
    assert a.choice == "exclude" and a.probabilities["exclude"] == pytest.approx(0.8)


# --- drop-in proof: JevRev's own code paths ---------------------------------------

def test_jevrev_screen_record_runs_on_localjev():
    c = LocalJev("m", transport=httpx.MockTransport(fake_backend(
        lambda u, L: [(L["exclude"], 0.9), (L["include"], 0.05), (L["unsure"], 0.05)])))
    q = screen.build_question("adults over 60 receiving tDCS", "children; TMS")
    r = screen.screen_record(c, "Does tDCS help WM?", {"id": "r1", "title": "T", "abstract": "A"}, q)
    assert r.choice == "exclude" and r.retrieve and r.needs_human  # no threshold earned yet → escalate


def test_jevrev_rank_paragraphs_runs_on_async_localjev():
    def policy(user, L):
        good = "3-back" in user
        return [(L["true"], 0.9 if good else 0.1), (L["false"], 0.1 if good else 0.9)]

    async def run():
        async with AsyncLocalJev("m", transport=httpx.MockTransport(fake_backend(policy))) as c:
            return await P.rank_paragraphs_async(c, "Does tDCS help?", ["funding statement", "3-back accuracy rose"])
    ranked = asyncio.run(run())
    assert ranked[0].text == "3-back accuracy rose" and ranked[0].noul == pytest.approx(0.9)


# --- resilience: router 429s and transient failures --------------------------------

def _flaky(n_fail, status=429):
    calls = {"n": 0}
    ok = fake_backend(lambda u, L: [(L["true"], 0.8), (L["false"], 0.2)])

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= n_fail:
            return httpx.Response(status, json={"error": "busy"})
        return ok(request)
    return handler, calls


def test_transient_429_is_retried_sync(monkeypatch):
    import localjev.client as C
    monkeypatch.setattr(C, "_backoff", lambda a: 0)
    h, calls = _flaky(3)
    a = LocalJev("m", transport=httpx.MockTransport(h)).system_one("s", {"q": NOUL}).answers["q"]
    assert a.noul == pytest.approx(0.8) and calls["n"] == 4


def test_transient_503_is_retried_async(monkeypatch):
    import localjev.client as C
    monkeypatch.setattr(C, "_backoff", lambda a: 0)
    h, calls = _flaky(2, status=503)

    async def run():
        async with AsyncLocalJev("m", transport=httpx.MockTransport(h)) as c:
            return await c.system_one("s", {"q": NOUL})
    assert asyncio.run(run()).answers["q"].noul == pytest.approx(0.8) and calls["n"] == 3


def test_persistent_429_fails_loudly(monkeypatch):
    import localjev.client as C
    monkeypatch.setattr(C, "_backoff", lambda a: 0)
    h, calls = _flaky(100)
    with pytest.raises(httpx.HTTPStatusError):
        LocalJev("m", transport=httpx.MockTransport(h)).system_one("s", {"q": NOUL})
    assert calls["n"] == C.MAX_RETRIES + 1


def test_client_error_400_is_not_retried(monkeypatch):
    import localjev.client as C
    monkeypatch.setattr(C, "_backoff", lambda a: 0)
    h, calls = _flaky(100, status=400)
    with pytest.raises(httpx.HTTPStatusError):
        LocalJev("m", transport=httpx.MockTransport(h)).system_one("s", {"q": NOUL})
    assert calls["n"] == 1


def test_async_in_flight_cap_is_respected():
    state = {"now": 0, "peak": 0}
    ok = fake_backend(lambda u, L: [(L["true"], 0.6), (L["false"], 0.4)])

    async def handler(request):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        await asyncio.sleep(0.005)
        state["now"] -= 1
        return ok(request)

    async def run():
        async with AsyncLocalJev("m", max_in_flight=4, permutations=2,
                                 transport=httpx.MockTransport(handler)) as c:
            await asyncio.gather(*(c.system_one(f"s{i}", {"q": NOUL}) for i in range(25)))
    asyncio.run(run())
    assert 1 < state["peak"] <= 4


def test_temperature_softens_but_preserves_order():
    be = fake_backend(lambda u, L: [(L["include"], 0.97), (L["exclude"], 0.02), (L["unsure"], 0.01)])
    raw = LocalJev("m", transport=httpx.MockTransport(be)).system_one("s", {"q": CHOICE}).answers["q"]
    soft = LocalJev("m", temperature=2.75, transport=httpx.MockTransport(be)).system_one("s", {"q": CHOICE}).answers["q"]
    assert soft.choice == raw.choice == "include"
    assert soft.probabilities["include"] < raw.probabilities["include"]
    assert sum(soft.probabilities.values()) == pytest.approx(1.0)
    order = lambda a: sorted(a.probabilities, key=a.probabilities.get)
    assert order(soft) == order(raw)


def test_temperature_must_be_positive():
    with pytest.raises(ValueError):
        LocalJev("m", temperature=0)


def test_empty_abstract_routes_to_unsure_without_model_call():
    calls = {"n": 0}
    def h(request):
        calls["n"] += 1
        return fake_backend(lambda u, L: [(L["exclude"], 0.99), (L["include"], 0.005), (L["unsure"], 0.005)])(request)
    state = {"review_question": "Q", "record": {"title": "Some title", "abstract": "   "}}
    a = LocalJev("m", transport=httpx.MockTransport(h)).system_one(state, {"q": CHOICE}).answers["q"]
    assert a.choice == "unsure" and calls["n"] == 0
    r = screen.screen_record(LocalJev("m", transport=httpx.MockTransport(h)), "Q", {"id": "x", "title": "T", "abstract": ""},
                             screen.build_question("inc criteria text long enough", "exc criteria text long enough"))
    assert r.retrieve and r.needs_human  # JevRev escalates unsure


def test_empty_record_routing_can_be_disabled_and_ignores_noul():
    be = fake_backend(lambda u, L: [(L["exclude"], 0.9), (L["include"], 0.05), (L["unsure"], 0.05)])
    state = {"record": {"title": "t", "abstract": ""}}
    a = LocalJev("m", empty_record_unsure=False, transport=httpx.MockTransport(be)).system_one(state, {"q": CHOICE}).answers["q"]
    assert a.choice == "exclude"
    n = LocalJev("m", transport=httpx.MockTransport(fake_backend(lambda u, L: [(L["true"], .7), (L["false"], .3)]))
                 ).system_one(state, {"q": NOUL}).answers["q"]
    assert n.noul == pytest.approx(0.7)  # noul questions have no `unsure` → not short-circuited
