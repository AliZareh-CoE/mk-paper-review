"""Adapter that lets the MK literature stages use the REAL Jev (TypeSafe API) instead of LocalJev.

Swap point: MK's `screen` (related.py) and `rank_all` (citations.py) do `from localjev import AsyncLocalJev` inside the function and
use `async with AsyncLocalJev(model, url, max_in_flight=N) as judge: ... await judge.system_one(state=..., questions=...)`. `AsyncJev`
below has the same constructor shape and the same `system_one`, and returns the SDK response object UNCHANGED (its `answers[qid]` is the
SDK's ChoiceAnswer / NoulAnswer, the types LocalJev imitates), so jevrev's `screen_all_async` / `rank_paragraphs_async` work as before.

What it adds: a bound on requests in flight, retry with backoff (honouring Retry-After) on rate-limit / server / transport errors on top of
the SDK's own retries, and a hard rule that the API key never reaches a log line, an exception message, a repr or a traceback.
The key is read from the environment (TYPESAFE_API_KEY / JEV_API_KEY) or from a mode-600 env file (~/.config/jevrev/.env, or the path in
JEVREV_ENV_FILE); it is never accepted from a command line and never printed.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import stat
from pathlib import Path

log = logging.getLogger("jev_remote")
KEY_ENV = ("TYPESAFE_API_KEY", "JEV_API_KEY")
DEFAULT_ENV_FILE = Path.home() / ".config" / "jevrev" / ".env"
_BEARER = re.compile(r"(?i)(bearer\s+|api[-_ ]?key[=:\s]+|x-api-key[=:\s]+)[A-Za-z0-9._\-]{8,}")


class JevRemoteError(RuntimeError):
    """Raised with an already-redacted message (and `from None`, so no original traceback carries the key)."""


_KNOWN: set[str] = set()


def _remember(key: str | None) -> None:
    if key and len(key) >= 6:
        _KNOWN.add(key)


def redact(text: str, key: str | None = None) -> str:
    text = str(text)
    for k in {*_KNOWN, *(x for x in (key,) if x)}:
        text = text.replace(k, "<redacted>")
    return _BEARER.sub(lambda m: m.group(1) + "<redacted>", text)


class _RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage()); record.args = (); return True


def install_log_redaction() -> None:
    """Attach the redacting filter to the root logger's handlers and to this module's logger (idempotent)."""
    f = _RedactFilter()
    for lg in (logging.getLogger(), log):
        if not any(isinstance(x, _RedactFilter) for x in lg.filters):
            lg.addFilter(f)
        for h in lg.handlers:
            if not any(isinstance(x, _RedactFilter) for x in h.filters):
                h.addFilter(f)


def load_key(env: dict | None = None, env_file: Path | None = None) -> str:
    env = os.environ if env is None else env
    for n in KEY_ENV:
        if env.get(n):
            _remember(env[n]); return env[n]
    path = Path(env_file or env.get("JEVREV_ENV_FILE") or DEFAULT_ENV_FILE)
    if path.is_file():
        if path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise JevRemoteError(f"{path} is readable by group/others; chmod 600 it")
        for line in path.read_text(encoding="utf-8").splitlines():
            k, _, v = line.strip().partition("=")
            if k.strip() in KEY_ENV and v.strip():
                v = v.strip().strip("'\""); _remember(v); return v
    raise JevRemoteError(f"no Jev API key: set TYPESAFE_API_KEY or put it in {path} (mode 600)")


def _status(e: BaseException) -> int | None:
    for obj in (e, getattr(e, "response", None)):
        s = getattr(obj, "status_code", None) or getattr(obj, "status", None)
        if isinstance(s, int):
            return s
    return None


def _retry_after(e: BaseException) -> float | None:
    v = getattr(e, "retry_after", None)
    if v is None:
        h = getattr(getattr(e, "response", None), "headers", None)
        v = h.get("retry-after") if h else None
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def retryable(e: BaseException) -> bool:
    s = _status(e)
    if s is not None:
        return s in (408, 409, 425, 429) or s >= 500
    name = type(e).__name__.lower()
    return isinstance(e, (TimeoutError, ConnectionError, asyncio.TimeoutError)) or any(t in name for t in ("ratelimit", "timeout", "connect", "transport", "servererror", "unavailable", "overloaded"))


class AsyncJev:
    """Drop-in for localjev.AsyncLocalJev(model, url, max_in_flight=N): `async with` + `await system_one(state=..., questions=...)`."""

    def __init__(self, model: str = "jev", url: str | None = None, *, max_in_flight: int = 16, max_retries: int = 6, base_delay: float = 2.0,
                 max_delay: float = 60.0, client_factory=None, sleep=asyncio.sleep, key: str | None = None, **_ignored):
        self._key = key or load_key(); _remember(self._key)                    # model / url are LocalJev arguments and are ignored: the API picks the model
        self._factory = client_factory; self._client = None; self._sem = asyncio.Semaphore(max(1, int(max_in_flight)))
        self._max_retries, self._base, self._max_delay, self._sleep = max_retries, base_delay, max_delay, sleep
        self.calls = self.retries = self.failures = 0
        install_log_redaction()

    def __repr__(self) -> str:
        return f"AsyncJev(calls={self.calls}, retries={self.retries}, failures={self.failures})"

    @property
    def stats(self) -> dict:
        return {"calls": self.calls, "retries": self.retries, "failures": self.failures}

    async def __aenter__(self):
        if self._factory is not None:
            self._client = self._factory()
        else:
            from jevrev.client import build_async_client
            self._client = build_async_client(self._key, max_retries=3)
        enter = getattr(self._client, "__aenter__", None)
        if enter:
            self._client = await enter() or self._client
        return self

    async def __aexit__(self, *exc):
        close = getattr(self._client, "__aexit__", None) or getattr(self._client, "aclose", None)
        try:
            if getattr(self._client, "__aexit__", None):
                await self._client.__aexit__(*exc)
            elif close:
                await close()
        finally:
            self._client = None
        return False

    async def system_one(self, state, questions, **kw):
        async with self._sem:
            for attempt in range(self._max_retries + 1):
                self.calls += 1
                try:
                    return await self._client.system_one(state=state, questions=questions, **kw)
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001
                    if retryable(e) and attempt < self._max_retries:
                        self.retries += 1
                        delay = _retry_after(e) or min(self._max_delay, self._base * 2 ** attempt) * (0.5 + random.random() / 2)
                        log.warning("Jev call failed (%s, status %s); retry %d/%d in %.1fs", type(e).__name__, _status(e), attempt + 1, self._max_retries, delay)
                        await self._sleep(delay); continue
                    self.failures += 1
                    raise JevRemoteError(f"{type(e).__name__} (status {_status(e)}): {redact(e, self._key)[:300]}") from None


def async_local_jev_compat(model="jev", url=None, max_in_flight=64, **kw) -> AsyncJev:
    """Stand-in for `localjev.AsyncLocalJev` (same positional/keyword shape). The in-flight bound is capped: the remote API is rate limited."""
    return AsyncJev(model, url, max_in_flight=min(int(max_in_flight), 16), **kw)


def key_accepted(client_factory=None, probe_state=None) -> str:
    """One tiny call; returns only 'accepted' or 'rejected' (+ status), never the key. Used once at setup."""
    import asyncio as _a

    async def go():
        from jevrev.screen import build_question, build_state, QUESTION_ID
        q = build_question("Original study on brain regions.", "Reviews and case reports.")
        rec = {"id": "probe", "title": "Region decoding from field potentials in mice", "abstract": "We classify the brain region of electrodes from LFP in held-out mice."}
        async with AsyncJev(client_factory=client_factory) as j:
            r = await j.system_one(state=build_state("Is this about decoding brain region from LFP?", rec), questions={QUESTION_ID: q})
            return r.answers[QUESTION_ID].choice
    try:
        c = _a.run(go()); return f"accepted (answer type ok: {c in ('include', 'exclude', 'unsure')})"
    except JevRemoteError as e:
        return "rejected: " + redact(e)[:120]
