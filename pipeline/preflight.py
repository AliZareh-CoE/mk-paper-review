"""Capability check before any model time is spent: every package in IMPORTS must be importable."""
from __future__ import annotations

import importlib

IMPORTS = "jevrev, httpx, fitz, openpyxl, PIL"


def missing_imports() -> list[str]:
    """The packages of IMPORTS that this interpreter cannot import."""
    out = []
    for name in IMPORTS.split(", "):
        try:
            importlib.import_module(name)
        except ImportError as e:
            out.append(f"{name} ({e})")
    return out
