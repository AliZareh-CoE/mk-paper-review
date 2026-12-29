"""S0 intake — deterministic part (RULEBOOK K-01, K-04, K-05, K-48).

usage: python -m pipeline.intake <manuscript.pdf> <jobs_dir> [--slug NAME]

Produces jobs/<slug>/manuscript/ with: paper.pdf, sha256.txt, text_order.txt, text_layout.txt
(pages separated by form feeds), pages/page-NN.png (200 dpi), numbers.json, citations.json,
equations.json, figures.json, prepass.json, and intake.json (every postcondition as
pass / fail / owed). OCR and VLM transcription are 'owed' here; they need a model server.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = ("pdftotext", "pdftoppm", "pdfinfo", "pdffonts")
DPI = 200


# ---------- helpers (pure, unit-tested) ------------------------------------------

def split_pages(text: str) -> list[str]:
    pages = text.split("\f")
    return pages[:-1] if pages and not pages[-1].strip() else pages


def sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[(])", flat) if s.strip()]


CITE_RE = re.compile(r"\[(\d+(?:\s*[–\-,]\s*\d+)*)\](?:\s*[–\-]\s*\[(\d+)\])?")


def expand_cite(body: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*,\s*", body):
        m = re.match(r"(\d+)\s*[–\-]\s*(\d+)$", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out.extend(range(a, b + 1) if 0 < b - a < 50 else [a, b])
        elif part.strip().isdigit():
            out.append(int(part))
    return out


NUM_RE = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)?(?:\s?(?:%|dB|dBm|Hz|kHz|MHz|GHz|ms|µs|us|ns|m/s|km/h|km|m|s|W|mW))?(?![\w])")
EQ_RE = re.compile(r"\((\d{1,3}[a-z]?)\)\s*$")
FIG_RE = re.compile(r"\b(Fig(?:ure)?\.?|Table|TABLE)\s+([0-9IVX]+)", re.I)


def parse_marker(m: re.Match) -> list[int] | None:
    """Ids of one citation marker, or None if it is not a citation (e.g. the interval [0, 1])."""
    ids = expand_cite(m.group(1))
    if m.group(2):  # IEEE cross-bracket range "[1]–[4]"
        a, b = ids[-1], int(m.group(2))
        ids = ids[:-1] + (list(range(a, b + 1)) if 0 < b - a < 50 else [a, b])
    return None if not ids or min(ids) < 1 else ids


EQNUM_RE = re.compile(r"^\(((?:[A-Z]\.?)?[1-9]\d{0,2}[a-z]?)\)$")  # 12, 2a, A.1, B12; never 0
WORD_RE = re.compile(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>')


def _lines(words, col_left, col_right):
    """Group a column's words into visual lines: [(y0, y1, x_min, x_max, n_words)]."""
    ws = sorted((w for w in words if w[0] >= col_left - 2 and w[2] <= col_right + 5), key=lambda w: (w[1], w[0]))
    lines = []
    for w in ws:
        wordy = 1 if re.fullmatch(r"[A-Za-z]{3,}[.,;:]?", w[4]) else 0
        if lines and abs(w[1] - lines[-1][0]) < 3:
            y0, y1, a, b, n, k = lines[-1]
            lines[-1] = (y0, max(y1, w[3]), min(a, w[0]), max(b, w[2]), n + 1, k + wordy)
        else:
            lines.append((w[1], w[3], w[0], w[2], 1, wordy))
    return lines


def _prose_test(all_lines, upward: bool = False):
    """Return is_prose(line): starts at the column's text margin AND (reads as words OR spans most of
    the column). The width test catches 'where x ∈ C^N is …' lines, whose inline maths defeats the
    word test."""
    from collections import Counter
    long_starts = [round(l[2]) for l in all_lines if l[4] >= 6 and l[5] / l[4] >= 0.5]
    if not long_starts:
        return None
    margin = Counter(long_starts).most_common(1)[0][0]
    right = max(l[3] for l in all_lines if abs(l[2] - margin) < 5)
    width = max(1.0, right - margin)

    def is_prose(l):
        ly0, ly1, a, b, n, k = l
        if upward:  # lead-in lines ("… samples each as") are short; display rows above a tag can be
            return abs(a - margin) < 5 and k >= 2  # wide and margin-aligned (eq 52), so: ≥2 real words
        return abs(a - margin) < 5 and ((k / n >= 0.5 and k >= 2) or (b - a) > 0.75 * width)
    return is_prose


def display_top(words, col_left, col_right, y0, y1, max_up_pt=120, pad=9.0):
    """Top of the display-math block ending at the tag line. Prose lines start at the column's
    text margin (the most common start-x of long lines); display maths is centred/indented.
    Walk upward and stop at the first line that starts at the margin. Bounded by max_up_pt."""
    all_lines = _lines(words, col_left, col_right)
    is_prose = _prose_test(all_lines, upward=True)
    if is_prose is None:
        return y0 - pad
    top, floor = y0, 0.0
    for l in sorted((l for l in all_lines if l[0] < y0 - 1), key=lambda l: -l[0]):
        if is_prose(l):
            floor = l[1] + 0.5  # sub/superscript fragments of this prose line must not pull the top above it
            break
        if (y0 - l[0]) > max_up_pt:
            break
        top = l[0]
    return max(top - pad, floor)


def display_bottom(words, col_left, col_right, y0, y1, max_down_pt=45, pad=6.0):
    """Bottom of a display whose tag is vertically centred (multi-row cases, aligned rows): walk down
    from the tag line through non-prose lines; stop at prose or max_down_pt."""
    all_lines = _lines(words, col_left, col_right)
    is_prose = _prose_test(all_lines)
    bottom, ceil = y1, float("inf")
    for l in sorted((l for l in all_lines if l[0] > y1 - 1), key=lambda l: l[0]):
        if is_prose and is_prose(l):
            ceil = l[0] - 0.5
            break
        if (l[0] - y1) > max_down_pt:
            break
        bottom = l[1]
    return min(bottom + pad, ceil)


def page_rules(pdf: Path, min_frac: float = 0.6) -> list[list[float]]:
    """y of horizontal rules spanning > min_frac of the page width, per page (figure*/table* separators)."""
    import pymupdf
    out = []
    with pymupdf.open(pdf) as doc:
        for pg in doc:
            W = pg.rect.width
            out.append(sorted({round(d["rect"].y0, 1) for d in pg.get_drawings()
                               if d["rect"].width > min_frac * W and d["rect"].height < 2}))
    return out


def _in_full_width_strip(words, page_rules_y, half, y0, y1, reach=150.0) -> bool:
    """A right-column-looking tag inside a full-width float (IEEE figure* strip): a page-wide rule
    within `reach` above or below, and no prose in the left half between rule and tag (eqs 13,
    14, 52 have gaps at the gutter, so the centreline test misses them; table rules are excluded by
    the left-half prose check)."""
    left = _lines(words, 0, half)
    is_prose = _prose_test(left)
    for r in page_rules_y:
        if 0 < y0 - r < reach:
            a, b = r, y1
        elif 0 < r - y1 < reach:
            a, b = y0, r
        else:
            continue
        band = [l for l in left if a < l[0] < b]
        if band and not (is_prose and any(is_prose(l) for l in band)):
            return True
    return False


def single_column_page(words, width) -> bool:
    """One text column: many text lines have a word lying across the page centreline; in two-column
    layouts the gutter keeps that near zero except inside full-width floats (on single-column
    pages every tag sat right of centre and displays were cropped to the right half)."""
    half = width / 2
    rows = {}
    for w in words:
        if re.fullmatch(r"[A-Za-z]{3,}[.,;:]?", w[4]):
            rows.setdefault(round(w[1] / 3), []).append(w)
    rows = [r for r in rows.values() if len(r) >= 4]
    if len(rows) < 5:
        return False
    crossing = sum(1 for r in rows if any(w[0] < half - 1 and w[2] > half + 1 for w in r))
    return crossing / len(rows) > 0.3


def equation_numbers(pages_words: list[tuple[float, list[tuple]]], rules: list[list[float]] | None = None) -> list[dict]:
    """Equation numbers from word boxes: '(n)' tokens that are the right-most word on their
    line within their column (equation tags are right-aligned). pages_words: [(page_width,
    [(x0,y0,x1,y1,text), ...]), ...]."""
    found, seen = [], set()
    for pi, (width, words) in enumerate(pages_words, 1):
        half = width / 2
        one_col = single_column_page(words, width)
        for (x0, y0, x1, y1, t) in words:
            m = EQNUM_RE.match(t.strip())
            if not m or m.group(1) in seen:
                continue
            col_right = half if x1 <= half + 5 else width
            same_line_right = [w for w in words if abs(w[1] - y0) < 3 and w[0] > x1 + 1 and w[2] <= col_right + 5]
            if same_line_right:
                continue  # e.g. "(1)" cited inside a sentence
            seen.add(m.group(1))
            col_left = 0 if col_right == half else half
            if one_col:
                col_left, col_right = 0, width
            # full-width display (figure* strip, double-column equation): its tag sits where a right-column
            # tag would, but its maths crosses the page centreline, which column text never does (# crops of eqs 24, 25, 33 cut off the left half and the verifier could not see the term)
            # (the tag's own line may hold only the tag; the maths sits on lines just above/below it)
            if any(y0 - 45 < w[1] < y1 + 18 and w[0] < half - 2 and w[2] > half + 2 for w in words):
                col_left, col_right = 0, width
            elif col_left == half and _in_full_width_strip(words, rules[pi - 1] if rules else [], half, y0, y1):
                col_left, col_right = 0, width
            top = display_top(words, col_left, col_right, y0, y1)
            # a tag centred on a tall display has as many rows below it as above
            bottom = display_bottom(words, col_left, col_right, y0, y1, max_down_pt=max(45.0, y0 - top))
            found.append({"page": pi, "number": m.group(1), "bbox_pt": [x0, y0, x1, y1],
                          "crop_pt": [col_left, max(0, top), col_right, bottom]})
    # neighbouring displays with no prose between them: split at the midpoint between their tags
    # (the crop of (33) also showed (25) and lost its own last row)
    for e in found:
        for o in found:
            if o is e or o["page"] != e["page"] or o["crop_pt"][0] >= e["crop_pt"][2] or o["crop_pt"][2] <= e["crop_pt"][0]:
                continue
            mid = (o["bbox_pt"][3] + e["bbox_pt"][1]) / 2 if o["bbox_pt"][1] < e["bbox_pt"][1] else (e["bbox_pt"][3] + o["bbox_pt"][1]) / 2
            if o["bbox_pt"][1] < e["bbox_pt"][1]:
                e["crop_pt"][1] = max(e["crop_pt"][1], mid)
            else:
                e["crop_pt"][3] = min(e["crop_pt"][3], mid)
    for e in found:   # 20261223: tags out of reading order can make the split cross itself (bottom above top, PIL ValueError)
        if e["crop_pt"][3] - e["crop_pt"][1] < 8:
            e["crop_pt"][1], e["crop_pt"][3] = max(0, e["bbox_pt"][1] - 45), e["bbox_pt"][3] + 18
    return found


def sanitize(bbox_xml: str, findings: list[dict], severities=("HIGH", "MEDIUM"), pad: float = 1.0) -> tuple[list[str], list[dict]]:
    """Rebuild page texts from pdftotext -bbox-layout, dropping every word whose centre lies inside
    a flagged hidden-text region (injection_scan finding bbox, padded). Geometry, not string
    matching: the scanner truncates finding text at 500 chars and its spacing differs from
    pdftotext's, so matching strings would leave the rest of a long hidden prompt in place."""
    regions: dict[int, list[tuple]] = {}
    for f in findings:
        if f.get("kind") == "hidden_text" and f.get("severity") in severities and f.get("bbox") and f.get("page"):
            for x0, y0, x1, y1 in f.get("boxes") or [f["bbox"]]:
                regions.setdefault(f["page"], []).append((x0 - pad, y0 - pad, x1 + pad, y1 + pad, f))
    pages, log = [], []
    for pi, pg in enumerate(re.split(r"<page ", bbox_xml)[1:], 1):
        lines, removed = [], {}
        for line in re.findall(r"<line[^>]*>(.*?)</line>", pg, re.S):
            kept = []
            for x0, y0, x1, y1, t in WORD_RE.findall(line):
                cx, cy = (float(x0) + float(x1)) / 2, (float(y0) + float(y1)) / 2
                hit = next((r for r in regions.get(pi, []) if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]), None)
                if hit:
                    removed.setdefault(id(hit[4]), [hit[4], 0])[1] += 1
                else:
                    kept.append(html.unescape(t))   # pdftotext -bbox XML escapes & < >
            if kept:
                lines.append(" ".join(kept))
        pages.append("\n".join(lines))
        for f, n in removed.values():
            log.append({"page": pi, "severity": f["severity"], "words_removed": n, "scanner_text": f["text"][:200]})
        for r in regions.get(pi, []):
            if id(r[4]) not in removed and not any(x.get("page") == pi and x["scanner_text"] == r[4]["text"][:200] for x in log):
                log.append({"page": pi, "severity": r[4]["severity"], "words_removed": 0, "scanner_text": r[4]["text"][:200]})
    return pages, log


def find_references(pages: list[str]) -> tuple[int | None, dict[int, str]]:
    """Locate the reference list and parse '[n] text' entries."""
    for pi in range(len(pages) - 1, -1, -1):
        m = re.search(r"^\s*(R\s*EFERENCES|References|REFERENCES)\s*$", pages[pi], re.M)
        if m:
            tail = pages[pi][m.end():] + "\n" + "\n".join(pages[pi + 1:])
            entries: dict[int, str] = {}
            for em in re.finditer(r"^\s*\[(\d+)\]\s*(.+?)(?=^\s*\[\d+\]|\Z)", tail, re.M | re.S):
                entries[int(em.group(1))] = re.sub(r"\s+", " ", em.group(2)).strip()
            return pi + 1, entries, pages[pi][: m.start()]
    return None, {}, ""


# ---------- stages ----------------------------------------------------------------

def injection_crops(out: Path, findings: list[dict], severities=("HIGH", "MEDIUM"), pad_pt: float = 18.0) -> list[dict]:
    """Crop each HIGH/MEDIUM hidden-text finding from the 200 dpi render, so the BRIEF gate shows the
    extracted string beside what a reader actually sees (the one held-out false alarm was visible
    figure text, resolvable at a glance). Returns [{finding index, page, crop path}]."""
    from PIL import Image
    pages = sorted((out / "pages").glob("page-*.png"))
    (out / "injection_crops").mkdir(exist_ok=True)
    made, s = [], DPI / 72.0
    for i, f in enumerate(findings):
        if f.get("severity") not in severities or not f.get("bbox") or not f.get("page"):
            continue
        if not 1 <= f["page"] <= len(pages):
            continue
        img = Image.open(pages[f["page"] - 1])
        x0, y0, x1, y1 = f["bbox"]
        box = (max(0, int((x0 - pad_pt) * s)), max(0, int((y0 - pad_pt) * s)),
               min(img.width, int((x1 + pad_pt) * s)), min(img.height, int((y1 + pad_pt) * s)))
        if box[2] <= box[0] or box[3] <= box[1]:  # off-page span: nothing visible to show — say so
            made.append({"finding": i, "page": f["page"], "crop": None, "note": "bbox outside the page"}); continue
        path = out / "injection_crops" / f"f{i:03d}-p{f['page']:02d}-{f['severity']}.png"
        img.crop(box).save(path)
        made.append({"finding": i, "page": f["page"], "crop": str(path.relative_to(out))})
    return made


def recrop_job(mdir: Path) -> list[str]:
    """Recompute equation crops of an existing job with the current finder (exp10 crop fixes:
    full-width displays, multi-row bottoms, neighbour split, prose clamps). Old crops are kept in
    crops_v1/; equations whose crop changed get needs_reocr=True (their transcriptions came from the
    old crop). Returns the numbers that changed."""
    import shutil
    from PIL import Image
    pdf = mdir / "paper.pdf"
    bbox = run(["pdftotext", "-bbox-layout", str(pdf), "-"])
    pages_words = []
    for pg in re.split(r"<page ", bbox)[1:]:
        width = float(re.search(r'width="([\d.]+)"', pg).group(1))
        pages_words.append((width, [(float(a), float(b), float(c), float(d), t) for a, b, c, d, t in WORD_RE.findall(pg)]))
    new = {e["number"]: e for e in equation_numbers(pages_words, page_rules(pdf))}
    eqs = json.loads((mdir / "equations.json").read_text())
    if not (mdir / "crops_v1").exists():
        shutil.copytree(mdir / "crops", mdir / "crops_v1")
    pages = sorted((mdir / "pages").glob("page-*.png"))
    scale, changed = DPI / 72, []
    for e in eqs:
        n = new.get(str(e["number"]))
        if not n or [round(v, 1) for v in n["crop_pt"]] == [round(v, 1) for v in e["crop_pt"]]:
            continue
        e["crop_pt_v1"], e["crop_pt"] = e["crop_pt"], n["crop_pt"]
        Image.open(pages[e["page"] - 1]).crop(tuple(int(v * scale) for v in e["crop_pt"])).save(mdir / e["crop"])
        e["needs_reocr"] = True
        changed.append(str(e["number"]))
    (mdir / "equations.json").write_text(json.dumps(eqs, indent=1, ensure_ascii=False))
    return changed


def sanitize_job(mdir: Path) -> int:
    """Write text_order_sanitized.txt + sanitization_log.json for an existing job's manuscript dir
    (for jobs intaken before sanitize() existed). Returns the number of words removed."""
    from tools.injection_scan import scan as injection_scan
    pdf = mdir / "paper.pdf"
    inj = injection_scan(pdf)
    clean_pages, removed = sanitize(run(["pdftotext", "-bbox-layout", str(pdf), "-"]), inj["findings"])
    (mdir / "text_order_sanitized.txt").write_text("\f".join(clean_pages) + "\f")
    (mdir / "sanitization_log.json").write_text(json.dumps(removed, indent=1, ensure_ascii=False))
    return sum(r["words_removed"] for r in removed)


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def preflight() -> dict:
    missing = [t for t in TOOLS if shutil.which(t) is None]
    return {"status": "fail" if missing else "pass", "missing": missing}


def intake(pdf: Path, jobs: Path, slug: str | None = None) -> dict:
    pf = preflight()
    if pf["status"] != "pass":
        raise SystemExit(f"preflight failed, missing tools: {pf['missing']}")
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    slug = slug or f"{pdf.stem}-{digest[:8]}"
    out = jobs / slug / "manuscript"
    (out / "pages").mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf, out / "paper.pdf")
    (out / "sha256.txt").write_text(f"{digest}  paper.pdf\n")

    run(["pdftotext", str(pdf), str(out / "text_order.txt")])
    run(["pdftotext", "-layout", str(pdf), str(out / "text_layout.txt")])
    run(["pdftoppm", "-r", str(DPI), "-png", str(pdf), str(out / "pages" / "page")])
    info = run(["pdfinfo", str(pdf)])
    n_pages = int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))
    fonts = run(["pdffonts", str(pdf)]).splitlines()[2:]

    order = split_pages((out / "text_order.txt").read_text(errors="replace"))
    layout = split_pages((out / "text_layout.txt").read_text(errors="replace"))
    ref_page, refs, ref_page_head = find_references(order)
    # body = every page before the reference list + the part of its page above the heading
    body_pages = (order[: ref_page - 1] + [ref_page_head]) if ref_page else order

    # citations: marker, expanded ids, sentence, page
    cites = []
    for pi, page in enumerate(body_pages, 1):
        for s in sentences(page):
            for m in CITE_RE.finditer(s):
                ids = parse_marker(m)
                if ids is not None:
                    cites.append({"page": pi, "marker": m.group(0), "ids": ids, "sentence": s[:400]})
    cited = sorted({i for c in cites for i in c["ids"]})

    # numbers with context (body only)
    numbers = []
    for pi, page in enumerate(body_pages, 1):
        flat = re.sub(r"\s+", " ", page)
        for m in NUM_RE.finditer(flat):
            numbers.append({"page": pi, "value": m.group(0), "context": flat[max(0, m.start() - 60): m.end() + 60]})

    # numbered equations from word boxes; crop each from its 200 dpi render (K-14)
    bbox = run(["pdftotext", "-bbox-layout", str(pdf), "-"])
    pages_words = []
    for pg in re.split(r"<page ", bbox)[1:]:
        width = float(re.search(r'width="([\d.]+)"', pg).group(1))
        pages_words.append((width, [(float(a), float(b), float(c), float(d), t) for a, b, c, d, t in WORD_RE.findall(pg)]))
    equations = equation_numbers(pages_words, page_rules(pdf))
    from PIL import Image
    (out / "crops").mkdir(exist_ok=True)
    scale = DPI / 72
    for eq in equations:
        img = Image.open(sorted((out / "pages").glob("page-*.png"))[eq["page"] - 1])
        box = tuple(int(v * scale) for v in eq["crop_pt"])
        crop = f"crops/eq-{eq['number']}.png"
        img.crop(box).save(out / crop)
        eq.update({"crop": crop, "transcription": None})  # VLM transcription owed (K-14)
    nums = [int(e["number"].rstrip("abcdefghij")) for e in equations if e["number"].rstrip("abcdefghij").isdigit()]  # body numbering only
    gaps = sorted(set(range(1, max(nums) + 1)) - set(nums)) if nums else []

    # figures/tables: captions vs references in text
    figs: dict[str, dict] = {}
    for pi, page in enumerate(body_pages, 1):
        for s in sentences(page):
            for m in FIG_RE.finditer(s):
                kind = "table" if m.group(1).lower().startswith("tab") else "figure"
                key = f"{kind} {m.group(2)}"
                f = figs.setdefault(key, {"caption": None, "caption_page": None, "referenced_on": []})
                is_caption = s.startswith(m.group(0)) and (":" in s[: len(m.group(0)) + 3] or "." in s[len(m.group(0)): len(m.group(0)) + 2])
                if is_caption and f["caption"] is None:
                    f["caption"], f["caption_page"] = s[:300], pi
                elif not is_caption:
                    f["referenced_on"].append(pi)

    # pre-pass candidate findings (K-05): candidates for seats to confirm, never verdicts
    prepass = []
    if refs:
        uncited = sorted(set(refs) - set(cited))
        missing = sorted(set(cited) - set(refs))
        if uncited:
            prepass.append({"check": "reference_never_cited", "ids": uncited})
        if missing:
            prepass.append({"check": "citation_without_reference_entry", "ids": missing})
    for key, f in figs.items():
        if f["caption"] and not f["referenced_on"]:
            prepass.append({"check": "float_never_referenced", "float": key, "page": f["caption_page"]})
    if gaps:
        prepass.append({"check": "equation_numbers_not_found", "numbers": gaps,
                        "note": "missing from extraction or skipped in numbering — confirm on the renders"})
    # number/unit lints
    from pipeline.number_lints import lint_text
    for f in lint_text("\f".join(body_pages)):
        prepass.append({"check": f["lint"], "detail": f["detail"], "sentence": f["sentence"]})
    bad_fonts = [l for l in fonts if " Type 3 " in l or re.search(r"\bno\s+(no|yes)\s+(no|yes)\s+\d+", l)]
    if bad_fonts:
        prepass.append({"check": "type3_or_unembedded_fonts", "fonts": bad_fonts[:20]})

    for name, obj in (("citations.json", {"reference_page": ref_page, "references": refs, "markers": cites}),
                      ("numbers.json", numbers), ("equations.json", equations),
                      ("figures.json", figs), ("prepass.json", prepass)):
        (out / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False))

    # hidden prompt injection (K-17; docs/research/prompt_injection.md). HIGH blocks the council
    # until a human decides — it may be the authors, or a venue's own reviewer-detection watermark.
    try:
        from tools.injection_scan import scan as injection_scan
        inj = injection_scan(pdf)
        (out / "injection.json").write_text(json.dumps(inj, indent=1, ensure_ascii=False, default=str))
        sev = inj["summary"]
        inj_status = "fail" if sev.get("HIGH") else ("owed" if sev.get("MEDIUM") else "pass")
        clean_pages, removed = sanitize(bbox, inj["findings"])
        (out / "text_order_sanitized.txt").write_text("\f".join(clean_pages) + "\f")
        (out / "sanitization_log.json").write_text(json.dumps(removed, indent=1, ensure_ascii=False))
        crops = injection_crops(out, inj["findings"])
        (out / "injection_crops.json").write_text(json.dumps(crops, indent=1))
    except ImportError:
        inj_status, sev = "owed", {"error": "tools.injection_scan unavailable"}

    renders = sorted((out / "pages").glob("page-*.png"))
    post = {
        "preflight": pf["status"],
        "renders_one_per_page": "pass" if len(renders) == n_pages else "fail",
        "text_pages_match": "pass" if len(order) == n_pages and len(layout) == n_pages else "fail",
        "reference_list_found": "pass" if refs else "fail",
        "every_citation_resolves": "pass" if refs and not any(p["check"] == "citation_without_reference_entry" for p in prepass) else ("fail" if refs else "owed"),
        "equations_found": "pass" if equations else "owed",
        "equation_transcriptions": "owed",   # VLM (K-14) — needs a model server
        "ocr_markdown": "owed",              # PaddleOCR-VL / GLM-OCR
        "no_hidden_instructions": inj_status,  # HIGH → fail (human gate), MEDIUM → owed
    }
    summary = {"slug": slug, "sha256": digest, "pages": n_pages, "references": len(refs),
               "citation_markers": len(cites), "numbers": len(numbers), "equations": len(equations),
               "floats": len(figs), "prepass_candidates": len(prepass), "injection_summary": sev,
               "postconditions": post}
    (out / "intake.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--slug")
    a = ap.parse_args()
    s = intake(a.pdf, a.jobs, a.slug)
    print(json.dumps(s, indent=1))
    sys.exit(1 if "fail" in s["postconditions"].values() else 0)


if __name__ == "__main__":
    main()
