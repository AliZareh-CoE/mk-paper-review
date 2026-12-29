"""Credential hygiene for everything the review writes (A1 of docs/FABLE_PLAN_2026-10-30.md).

Rule 7 of CLAUDE.md: keys live in the project's `.env` and are never printed, pasted, logged or committed. The TAP1 run showed the
failure mode: a fetched URL carrying `api_key=<key>` was recorded in a deliverable. Three defences, all in code:

  clean_url(u)      a URL with credential-like query parameters replaced by REDACTED (use before storing or printing any URL);
  redact_text(t)    the same for every URL in a text, plus `x-api-key: v` / `api_key=v` outside URLs (use before writing a document);
  leaks(t)          what check_package fails on: the literal strings api_key / x-api-key in a deliverable (line numbers only).

This module never reads `.env` and never sees a key value: it only removes values that follow a credential-looking name.
"""
from __future__ import annotations

import re

# parameter names whose value is a credential or personal identifier (compared case-insensitively)
CRED_PARAMS = ("api_key", "apikey", "api-key", "x-api-key", "x-els-apikey", "access_token", "accesstoken", "token", "cltoken", "auth",
               "authorization", "signature", "sig", "secret", "client_secret", "password", "passwd", "pwd", "session", "sessionid",
               "mailto")
_NAMES = "|".join(re.escape(n) for n in sorted(CRED_PARAMS, key=len, reverse=True))
_VALUE = r"[^&#\s)\]>\"'”;]*"
MID_PARAM_RE = re.compile(rf"(?i)([&;])(?:{_NAMES})={_VALUE}")           # ...&api_key=V  -> removed with its separator
FIRST_PARAM_RE = re.compile(rf"(?i)\?(?:{_NAMES})={_VALUE}(&?)")          # ...?api_key=V&b=1 -> ?b=1 ; ?api_key=V -> (nothing)
TEXT_CRED_RE = re.compile(r"(?i)\b(?:x-api-key|x-els-apikey|api[_-]?key)\s*[:=]\s*[^\s&,;)\]>\"'”]+")
LEAK_RE = re.compile(r"(?i)x-api-key|api_key")
REMOVED = "[credential removed]"


def clean_url(u: str) -> str:
    """A URL as it may be stored or printed: every credential-like query parameter removed, name and value (the parameter name alone
    would trip the package check, and a removed value cannot be recovered from the document). Idempotent."""
    u = u or ""
    prev = None
    while prev != u:                                   # several credential parameters in a row
        prev = u
        u = MID_PARAM_RE.sub("", u)
        u = FIRST_PARAM_RE.sub(lambda m: "?" if m.group(1) else "", u)
    return u


def redact_text(t: str) -> str:
    """Every URL in a text through clean_url, and header-style or bare `api_key=value` pairs replaced by a marker. Idempotent."""
    return TEXT_CRED_RE.sub(REMOVED, clean_url(t or ""))


def leaks(t: str) -> list[str]:
    """Where api_key / x-api-key occurs, as "line N: <the matched name>" only. Never a value, never surrounding text: the message of a
    failed check must not itself leak what it found. Empty means clean."""
    out = []
    for n, line in enumerate((t or "").splitlines(), 1):
        out += [f"line {n}: {m.group(0).lower()}" for m in LEAK_RE.finditer(line)]
    return out
