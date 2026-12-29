"""Stage 0 — the review protocol.

Everything downstream reads this file: the criteria strings become Jev's
screening criteria verbatim, the queries drive the search, the recall floor
governs what threshold is allowed. So it is written once, checked, and frozen
before any search runs.

Freezing is not ceremony. A criterion edited after you have seen which papers
it excludes is no longer a criterion, it is a result — and nothing downstream
can tell the difference afterwards. The content hash makes that edit visible.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Mapping

from .search import BACKENDS

# Derived from the backend registry, never written out by hand: a name that
# validates here has to be a name `search` can actually run.
SUPPORTED_DATABASES = tuple(sorted(BACKENDS))

# Short criteria produce vague judgments; this is a floor on effort, not quality.
MIN_CRITERION_CHARS = 40


class ProtocolError(ValueError):
    pass


def _query_problems(database: str, query: str) -> list[str]:
    """Syntax a database rejects, caught before freezing rather than at search time.

    OpenAlex takes the query as a boolean `title_and_abstract.search` filter.
    Two characters break that silently or loudly: a comma is the separator
    between filters, with no escape, and `*` wildcards make the API answer 400.
    Finding this out after freezing costs an amendment.
    """
    if database != "openalex":
        return []
    problems = []
    if "," in query:
        problems.append(
            "the openalex query contains a comma, which OpenAlex reads as the separator "
            "between filters and cannot escape; rewrite the query without it"
        )
    if "*" in query:
        problems.append(
            "the openalex query contains a `*` wildcard, which the "
            "title_and_abstract.search filter rejects with HTTP 400; write the variants out"
        )
    return problems


@dataclass
class ReviewProtocol:
    review_question: str
    inclusion_criteria: str
    exclusion_criteria: str
    search_queries: dict[str, str]
    year_from: int | None = None
    year_to: int | None = None
    contact_email: str | None = None
    recall_floor: float = 0.95
    # Set only by validate.py against a human-labelled sample. None means
    # "not yet earned", and screening must not auto-exclude anything.
    screen_threshold: float | None = None
    paragraph_threshold: float = 0.5
    # One band governs both screening and paragraph ranking: both read the same
    # non-deterministic model, so both need the same protection.
    jitter_band: float = 0.03
    notes: str = ""
    frozen_at: str | None = None
    amendments: list[str] = field(default_factory=list)

    # ---- validation -------------------------------------------------

    def validate(self) -> None:
        problems: list[str] = []

        if len(self.review_question.strip()) < MIN_CRITERION_CHARS:
            problems.append(
                f"review_question is too short to screen against "
                f"(<{MIN_CRITERION_CHARS} chars). State population, exposure or "
                "intervention, comparator, and outcome."
            )
        for name in ("inclusion_criteria", "exclusion_criteria"):
            value = getattr(self, name).strip()
            if len(value) < MIN_CRITERION_CHARS:
                problems.append(
                    f"{name} is too short (<{MIN_CRITERION_CHARS} chars). Jev "
                    "judges against this text verbatim, so vagueness here becomes "
                    "vagueness in every screening decision."
                )
        if not self.search_queries:
            problems.append("search_queries is empty; nothing would be searched.")
        for db, query in self.search_queries.items():
            if db not in SUPPORTED_DATABASES:
                problems.append(
                    f"unsupported database {db!r}; supported: {', '.join(SUPPORTED_DATABASES)}"
                )
            if not str(query).strip():
                problems.append(f"empty search query for {db!r}")
            problems.extend(_query_problems(db, str(query)))
        if not 0.0 < self.recall_floor <= 1.0:
            problems.append("recall_floor must be in (0, 1]")
        if not 0.0 <= self.paragraph_threshold <= 1.0:
            problems.append("paragraph_threshold must be in [0, 1]")
        if self.jitter_band < 0:
            problems.append("jitter_band must be non-negative")
        if self.screen_threshold is not None and not 0.0 <= self.screen_threshold <= 1.0:
            problems.append("screen_threshold must be in [0, 1]")
        if self.year_from and self.year_to and self.year_from > self.year_to:
            problems.append(f"year_from ({self.year_from}) is after year_to ({self.year_to})")

        if problems:
            raise ProtocolError(
                "Protocol is not usable:\n  - " + "\n  - ".join(problems)
            )

    # ---- freezing ---------------------------------------------------

    def content_hash(self) -> str:
        """Hash of the decisions only; bookkeeping fields are excluded so that
        recording an amendment does not look like changing the protocol."""
        payload = {
            k: v for k, v in asdict(self).items()
            if k not in {"frozen_at", "amendments", "notes"}
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

    @property
    def is_frozen(self) -> bool:
        return self.frozen_at is not None

    def freeze(self, on: str | None = None) -> str:
        self.validate()
        if self.is_frozen:
            raise ProtocolError(f"already frozen on {self.frozen_at}")
        self.frozen_at = on or date.today().isoformat()
        return self.content_hash()

    def amend(self, description: str, *, before_seeing_results: bool) -> None:
        """Record a post-freeze change. Never silently edit a frozen protocol.

        `before_seeing_results` is the field a reader cares about most, so it
        is required rather than inferred.
        """
        if not self.is_frozen:
            raise ProtocolError("protocol is not frozen; edit it directly instead")
        if not description.strip():
            raise ProtocolError("an amendment needs a description")
        timing = "before" if before_seeing_results else "AFTER"
        self.amendments.append(
            f"{date.today().isoformat()} | decided {timing} seeing results | {description.strip()}"
        )

    # ---- io ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReviewProtocol":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ProtocolError(f"unrecognised protocol field(s): {sorted(unknown)}")
        missing = {"review_question", "inclusion_criteria", "exclusion_criteria", "search_queries"} - set(data)
        if missing:
            raise ProtocolError(f"missing required field(s): {sorted(missing)}")
        return cls(**dict(data))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(_dump_yaml(self.to_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ReviewProtocol":
        text = Path(path).read_text(encoding="utf-8")
        protocol = cls.from_dict(_load_yaml(text))
        protocol.validate()
        return protocol


def _load_yaml(text: str) -> dict:
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
        raise ProtocolError("PyYAML is required to read a protocol file") from exc
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ProtocolError("protocol file must contain a YAML mapping")
    return data


def _dump_yaml(data: Mapping[str, Any]) -> str:
    import yaml

    return yaml.safe_dump(dict(data), sort_keys=False, allow_unicode=True, width=88)
