"""Objective presentation checks for the review PDFs: LaTeX-log defects and text that leaves the page margins.

CPU only. The same functions back `tests/test_presentation.py` and the review file's before/after counts.
  log_defects(log_text)   -> {"overfull_hbox": [...], "overfull_vbox": [...], "missing_chars": [...], "errors": [...]}
  clipped_spans(pdf, ...) -> [(page, x0, x1, text)] text spans whose box crosses the right/left text margin
usage: python -m pipeline.pdf_qc file.pdf [file.log ...]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

MARGIN_PT = 2.0 / 2.54 * 72      # the narrowest margin any template of this repo uses (2 cm)


def log_defects(log: str) -> dict:
    return {
        "overfull_hbox": re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)[^\n]*", log),
        "overfull_vbox": re.findall(r"Overfull \\vbox \(([\d.]+)pt too high\)[^\n]*", log),
        "missing_chars": re.findall(r"Missing character: There is no (.+?) in font", log),
        "errors": re.findall(r"^! (.+)$", log, flags=re.M),
    }


def clipped_spans(pdf: Path, margin_pt: float = MARGIN_PT, tol: float = 1.5) -> list[tuple]:
    import pymupdf
    bad = []
    with pymupdf.open(str(pdf)) as doc:
        for pno, page in enumerate(doc, 1):
            w = page.rect.width
            for b in page.get_text("dict")["blocks"]:
                for line in b.get("lines", []):
                    for s in line["spans"]:
                        if not s["text"].strip():
                            continue
                        x0, _, x1, _ = s["bbox"]
                        if x1 > w - margin_pt + tol or x0 < margin_pt - tol:
                            bad.append((pno, round(x0, 1), round(x1, 1), s["text"][:60]))
    return bad


def tofu_chars(pdf: Path) -> list[tuple]:
    """Replacement characters that survived into the PDF text layer (a missing glyph often shows as U+FFFD or a private-use box)."""
    import pymupdf
    out = []
    with pymupdf.open(str(pdf)) as doc:
        for pno, page in enumerate(doc, 1):
            for ch in page.get_text():
                if ch == "�" or "" <= ch <= "":
                    out.append((pno, hex(ord(ch))))
    return out


def summarize(pdf: Path, log: Path | None = None) -> dict:
    d = log_defects(log.read_text(errors="replace")) if log and log.exists() else {}
    c = clipped_spans(pdf)
    return {"pdf": pdf.name, "pages": _pages(pdf), "overfull_hbox": len(d.get("overfull_hbox", [])),
            "overfull_vbox": len(d.get("overfull_vbox", [])), "missing_chars": len(d.get("missing_chars", [])),
            "clipped_spans": len(c), "clipped_pages": sorted({x[0] for x in c}), "tofu": len(tofu_chars(pdf))}


def _pages(pdf: Path) -> int:
    import pymupdf
    with pymupdf.open(str(pdf)) as doc:
        return len(doc)


if __name__ == "__main__":
    import json
    for a in sys.argv[1:]:
        p = Path(a)
        if p.suffix == ".pdf":
            print(json.dumps(summarize(p, p.with_suffix(".log"))))
