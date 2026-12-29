"""Client construction and credential resolution.

The SDK reads TYPESAFE_API_KEY from the environment (typesafe_sdk.constants
.API_KEY_ENV, verified against SDK 0.7.0). We additionally accept JEV_API_KEY
and a project-local .env so an interactive `export` in another shell is not
required.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_NAMES = ("TYPESAFE_API_KEY", "JEV_API_KEY")


class MissingCredential(RuntimeError):
    pass


def find_dotenv(start: Path | None = None) -> Path | None:
    """Nearest .env at or above `start` (default: the working directory).

    Deliberately not relative to this file. Once JevRev is pip-installed the
    package lives in site-packages, so a path derived from __file__ would look
    for the key next to the library instead of next to the user's review --
    which is where the docs tell them to put it.
    """
    current = (start or Path.cwd()).resolve()
    for directory in (current, *current.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def _load_dotenv(path: Path | None = None) -> None:
    """Populate os.environ from .env without adding a dependency.

    Existing environment variables win, so a real export is never overridden.
    """
    path = path or find_dotenv()
    if path is None or not Path(path).is_file():
        return
    path = Path(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_api_key(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    _load_dotenv()
    for name in ENV_NAMES:
        value = os.environ.get(name)
        if value:
            return value
    raise MissingCredential(
        "No API key found. Either export TYPESAFE_API_KEY, or create a .env file "
        f"in {Path.cwd()} (or any parent directory) containing:\n"
        "    TYPESAFE_API_KEY=<your key>\n"
        "Note an interactive `export` in another terminal does not reach a "
        "subprocess -- the file is the reliable route."
    )


# A screening run is thousands of calls over many minutes. Without retry a
# single rate-limit response ends the run; with it, the run is merely slower.
DEFAULT_MAX_RETRIES = 5


def _retry_policy(max_retries: int):
    from typesafe_sdk import RetryPolicy

    try:
        return RetryPolicy(max_retries=max_retries)
    except TypeError:  # pragma: no cover - SDK signature drift
        return RetryPolicy()


def build_client(api_key: str | None = None, *, max_retries: int = DEFAULT_MAX_RETRIES, **kwargs):
    """Synchronous client. Import is local so the mock tests need no SDK."""
    from typesafe_sdk import TypeSafeClient

    kwargs.setdefault("retry", _retry_policy(max_retries))
    return TypeSafeClient(api_key=resolve_api_key(api_key), **kwargs)


def build_async_client(api_key: str | None = None, *, max_retries: int = DEFAULT_MAX_RETRIES, **kwargs):
    from typesafe_sdk import AsyncTypeSafeClient

    kwargs.setdefault("retry", _retry_policy(max_retries))
    return AsyncTypeSafeClient(api_key=resolve_api_key(api_key), **kwargs)
