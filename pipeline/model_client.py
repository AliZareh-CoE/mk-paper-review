"""One model call: text in, text out, no tools; the stop reason is checked before anyone parses the answer."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


class ModelError(Exception): pass
class Transient(ModelError): pass
class Quota(ModelError): pass
class BadOutput(ModelError): pass
class Truncated(BadOutput): pass
class Refusal(ModelError): pass


def check_reply(reply: dict) -> str:
    """reply = {text, stop_reason, model, usage}. Anything but a finished turn is an error."""
    stop = reply.get("stop_reason")
    if stop == "refusal":
        raise Refusal("the model refused the request")
    if stop not in ("end_turn", "stop_sequence"):
        raise Truncated(f"answer not finished (stop_reason={stop!r})")
    if not (reply.get("text") or "").strip():
        raise BadOutput("empty answer")
    return reply["text"]


class ClaudeCLI:
    """`claude -p` with every tool, MCP server and setting switched off, run in an empty directory."""
    vendor = "Anthropic"

    def __init__(self, models: dict[str, str] | None = None, timeout: int = 1800):
        self.models = {"seat": "claude-sonnet-5-6", "adjudicate": "claude-opus-5-6", "merge": "claude-sonnet-5-6",
                       "writer": "claude-sonnet-5-6", "citation": "claude-sonnet-5-6", **(models or {})}
        self.timeout = timeout

    def __call__(self, role: str, system: str, prompt: str, cwd: Path) -> dict:
        cmd = ["claude", "-p", "--output-format", "json", "--model", self.models[role], "--tools", "", "--strict-mcp-config",
               "--setting-sources", "", "--no-session-persistence", "--system-prompt", system]
        try:
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout, cwd=cwd)
        except subprocess.TimeoutExpired:
            raise Transient("model call timed out") from None
        try:
            j = json.loads(r.stdout)
        except json.JSONDecodeError:
            j = {"is_error": True, "result": r.stderr[-500:] or r.stdout[-500:]}
        if j.get("is_error") or r.returncode:
            msg = f"{j.get('api_error_status') or ''} {j.get('result') or j.get('subtype') or ''}".strip()
            if re.search(r"(?i)usage limit|spend|credit|quota|billing|rate.?limit|\b429\b|\b402\b", msg):
                raise Quota(msg[:300])
            if re.search(r"(?i)overloaded|timeout|connection|\b5\d\d\b", msg):
                raise Transient(msg[:300])
            raise ModelError(msg[:300] or f"claude exited {r.returncode}")
        return {"text": j.get("result", ""), "stop_reason": j.get("stop_reason"),
                "model": ",".join(j.get("modelUsage") or {}) or self.models[role], "usage": j.get("usage")}
