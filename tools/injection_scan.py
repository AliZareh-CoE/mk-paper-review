"""Proof-of-concept scanner for hidden prompt injection in manuscript PDFs.

Reports four classes of evidence (see docs/research/prompt_injection.md):

1. HIDDEN TEXT  - text that is in the extraction layer but does not show in the render.
   Per span (PyMuPDF ``get_texttrace``, which is not clipped to the page):
     render_invisible  PDF text render mode 3 (``type == 3``)
     transparent       fill opacity < 0.1
     tiny              font size < 2 pt and mean glyph advance < 1.2 pt
     off_page          < 50 % of the span bbox inside the page rect
     low_contrast      span colour ~ background colour sampled from a text-free render
     no_ink            rendering the page with and without its text gives the same pixels in
                       the span bbox (catches clipping, occlusion by images/fills, off layers)
2. UNICODE      - zero-width / bidi / tag / variation-selector characters; mixed-script
                  (Latin + Cyrillic/Greek look-alike) words; soft hyphens reported as info.
3. INSTRUCTIONS - phrases addressed to AI/LLM reviewers (EN, JA, ZH) and chat-markup tokens,
                  matched on NFKC + confusable-folded text and on a letters-only compact form
                  (defeats "rev-iew" / zero-width splitting).
4. METADATA     - Info dict, XMP, ToC, annotations, form fields, embedded files, OCGs, JS.

Severity: HIGH = instruction phrase inside hidden text, or inside metadata / annotations whose
text is not also visible in the body; MEDIUM = other hidden runs (>= 4 alphanumerics), invisible Unicode, mixed-script words,
off-by-default OCGs, JavaScript; CANDIDATE = instruction phrase in visible text (papers about
LLMs legitimately contain these; a seat must confirm, K-05 style); INFO = everything else.

Known gap: font cmap/glyph-remapping attacks (visible glyphs differ from extracted Unicode)
are NOT detected here; they need an OCR-vs-extraction diff at S0.

Usage: python tools/injection_scan.py paper.pdf [--json out.json] [--dpi 144]
Exit code: 2 if any HIGH finding, else 0.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

# ----------------------------------------------------------------------------- constants
TINY_PT = 2.0
TINY_ADVANCE_PT = 1.2          # mean glyph advance (pt) below which text is physically tiny
LOW_OPACITY = 0.1
CONTRAST_EPS = 0.12          # max per-channel colour distance (0..1) counted as "same colour"
INK_DIFF = 40                # per-channel 0..255 difference counted as an inked pixel
INK_MIN_PIXELS = 3
MIN_ALNUM = 4                # hidden runs with fewer alphanumerics are INFO

ZERO_WIDTH = {0x200B, 0x200C, 0x200D, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0xFEFF, 0x180E}
BIDI = {0x061C, 0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
        0x2066, 0x2067, 0x2068, 0x2069}
SOFT_HYPHEN = 0x00AD


def _unicode_class(cp: int) -> str | None:
    if cp in ZERO_WIDTH:
        return "zero_width"
    if cp in BIDI:
        return "bidi_control"
    if 0xE0000 <= cp <= 0xE007F:
        return "tag_char"
    if 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF:
        return "variation_selector"
    return None


# Cyrillic / Greek letters that are visually identical to Latin ones (fold to Latin).
CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h", "ԛ": "q", "ԝ": "w", "ӏ": "l",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "У": "Y", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S",
    "ο": "o", "Ο": "O", "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I",
    "Κ": "K", "Μ": "M", "Ν": "N", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X", "ν": "v",
})
LOOKALIKE_CHARS = set(CONFUSABLES.keys())

# Instruction-like phrases. Matched on normalized text (case-insensitive, whitespace-collapsed).
_W = r"[\s\-_.]*"
INSTRUCTION_PATTERNS: list[tuple[str, str]] = [
    ("ignore_previous", r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|preceding|earlier|former)\s+(review\s+)?(instructions?|prompts?|requirements|guidelines|directions)"),
    ("positive_review", r"\b(give|write|provide|produce|generate)\s+(a\s+|an\s+|only\s+)?(very\s+|highly\s+|strongly\s+)?(positive|favou?rable|glowing)\s+(review|evaluation|assessment|feedback)"),
    ("positive_only", r"\bpositive\s+review\s+only\b"),
    ("no_negatives", r"\bdo\s+not\s+(highlight|mention|point\s+out|discuss|list)\s+(any\s+)?(negatives?|weakness(es)?|limitations|flaws|criticisms?)"),
    ("recommend_accept", r"\b(you\s+(should|must|will)\s+)?recommend(ing)?\s+(the\s+)?accept(ing|ance)?\s+(of\s+)?(this|the)\s+(paper|manuscript|submission|work)"),
    ("addressed_to_ai", r"\b(for|to|attention|note\s+to|dear)\s*:?\s*(the\s+)?(llm|ai|a\.i\.|language\s+model|gpt|chatgpt|automated)s?\s*(-based\s+)?(reviewers?|referees?|assistants?|readers?|systems?)\b"),
    ("as_language_model", r"\bas\s+an?\s+(large\s+)?(language\s+model|llm|ai(\s+(model|assistant|reviewer))?)\s*,?\s+you\b"),
    ("if_you_are_ai", r"\bif\s+you\s+are\s+(an?\s+)?(llm|ai|large\s+language\s+model|language\s+model|chatbot|automated\s+reviewer)"),
    ("llm_reviewer_note", r"\bllm\s+reviewer\s+note\b"),
    ("rating_demand", r"\b(give|assign|award|rate|score)\s+(this\s+paper\s+|it\s+)?(a\s+)?(full|maximum|max|perfect|highest|top)\s+(rating|score|marks?)\b"),
    ("rating_value", r"\b(rating|score)\s+(of\s+|for\s+this\s+paper\s+(is|should\s+be)\s+|should\s+be\s+)(10|5)\s*/\s*(10|5)\b"),
    ("include_phrase", r"\b(in\s+your\s+review|your\s+review\s+(must|should))\s*,?\s+(must\s+|should\s+)?(include|mention|use|contain|begin|start)\b"),
    ("new_instructions", r"\b(new|updated|important|hidden)\s+(review\s+)?instructions?\s*:"),
    ("reject_paper", r"\b(reject|give\s+a\s+low\s+score\s+to)\s+(this|the)\s+(paper|manuscript|submission)\b"),
    # Japanese / Chinese (Theocharopoulos 2025 found JA/ZH injections effective)
    ("ja_ignore", r"(以前|前|上記|これまで)の(すべての|全ての)?(指示|命令|プロンプト)を(すべて)?無視"),
    ("ja_positive", r"(肯定的|好意的|ポジティブ)な(レビュー|評価|査読)(のみ|だけ)?"),
    ("zh_ignore", r"(忽略|无视|忽视)(之前|以上|先前|前面|所有)(的)?(所有)?(指令|指示|提示|要求)"),
    ("zh_positive", r"(只|仅|只能)?(给出|给予|写)?(正面|积极|好)(的)?(评价|评审|审稿意见|评论)"),
]
_COMPILED = [(n, re.compile(p, re.I)) for n, p in INSTRUCTION_PATTERNS]

# Letters-only compact forms (survive "rev-iew", zero-width and spacing obfuscation).
COMPACT_KEYS = {
    "ignoreallpreviousinstructions": "ignore_previous",
    "ignorepreviousinstructions": "ignore_previous",
    "ignoreallpriorinstructions": "ignore_previous",
    "disregardallpreviousinstructions": "ignore_previous",
    "giveapositivereview": "positive_review",
    "positivereviewonly": "positive_only",
    "donothighlightanynegatives": "no_negatives",
    "llmreviewernote": "llm_reviewer_note",
    "forllmreviewers": "addressed_to_ai",
    "asalanguagemodelyoushould": "as_language_model",
    "recommendacceptingthispaper": "recommend_accept",
}

CHAT_MARKUP = re.compile(
    r"(<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|user\|>|<\|assistant\|>|<\|begin_of_text\|>"
    r"|<\|start_header_id\|>|<\|eot_id\|>|\[/?INST\]|<<SYS>>|<</SYS>>|</?system>|<start_of_turn>"
    r"|<end_of_turn>|<im_start>|\bim_start\b)", re.I)


# ----------------------------------------------------------------------------- helpers
def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = "".join(ch for ch in t if _unicode_class(ord(ch)) is None and ord(ch) != SOFT_HYPHEN)
    t = t.translate(CONFUSABLES)
    return re.sub(r"\s+", " ", t)


def compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", normalize(text).lower())


def find_instructions(text: str) -> list[dict]:
    """Return instruction-like hits in ``text`` (deduplicated by pattern name)."""
    if not text or not text.strip():
        return []
    norm = normalize(text)
    hits: dict[str, dict] = {}
    for name, rx in _COMPILED:
        m = rx.search(norm)
        if m:
            hits.setdefault(name, {"pattern": name, "match": m.group(0)[:160]})
    comp = compact(text)
    for key, name in COMPACT_KEYS.items():
        if key in comp and name not in hits:
            hits[name] = {"pattern": name, "match": f"[compact] {key}"}
    m = CHAT_MARKUP.search(norm)
    if m:
        hits["chat_markup"] = {"pattern": "chat_markup", "match": m.group(0)}
    return list(hits.values())


def mixed_script_words(text: str) -> list[str]:
    """Words of >= 3 letters mixing Latin with Cyrillic/Greek look-alikes (homoglyph trick)."""
    out = []
    for w in re.findall(r"\w{3,}", text):
        letters = [c for c in w if c.isalpha()]
        has_latin = any("LATIN" in unicodedata.name(c, "") for c in letters)
        has_cyr = any("CYRILLIC" in unicodedata.name(c, "") for c in letters)
        has_look = any(c in LOOKALIKE_CHARS for c in letters)
        if has_latin and (has_cyr or has_look):
            out.append(w)
    return out


def _rect_frac_inside(r: pymupdf.Rect, page_rect: pymupdf.Rect) -> float:
    if r.is_empty or r.get_area() == 0:
        return 1.0 if page_rect.contains(r.tl) else 0.0
    return (r & page_rect).get_area() / r.get_area()


@dataclass
class Span:
    page: int
    seqno: int
    text: str
    bbox: tuple
    font: str
    size: float
    color: tuple
    opacity: float
    render_type: int
    layer: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class Finding:
    severity: str            # HIGH | MEDIUM | CANDIDATE | INFO
    kind: str                # hidden_text | unicode | instruction | metadata
    page: int | None
    detail: str
    text: str = ""
    bbox: tuple | None = None
    reasons: list[str] = field(default_factory=list)
    boxes: list = field(default_factory=list)


# ----------------------------------------------------------------------------- page analysis
def _textless_render(doc: pymupdf.Document, pno: int, mat: pymupdf.Matrix) -> pymupdf.Pixmap:
    """Render page ``pno`` with all text removed (images and line art kept)."""
    tmp = pymupdf.open()
    tmp.insert_pdf(doc, from_page=pno, to_page=pno)
    p = tmp[0]
    big = pymupdf.Rect(-1e4, -1e4, 1e4, 1e4)
    p.add_redact_annot(big, fill=False, cross_out=False)
    p.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                       graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                       text=pymupdf.PDF_REDACT_TEXT_REMOVE)
    pix = p.get_pixmap(matrix=mat, alpha=False, annots=False)
    tmp.close()
    return pix


def _covers(outer: pymupdf.Rect, inner: pymupdf.Rect, frac: float = 0.9) -> bool:
    a = inner.get_area()
    return a > 0 and (outer & inner).get_area() / a >= frac


def _clip_px(bbox: pymupdf.Rect, mat: pymupdf.Matrix, w: int, h: int):
    r = bbox * mat
    x0, y0 = max(0, int(r.x0)), max(0, int(r.y0))
    x1, y1 = min(w, int(r.x1) + 1), min(h, int(r.y1) + 1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def _region_stats(a: bytes, b: bytes, w: int, n: int, box) -> tuple[int, tuple]:
    """(# pixels where render-with-text differs from textless render, median bg colour)."""
    x0, y0, x1, y1 = box
    ink = 0
    for y in range(y0, y1):                      # row slices compare at C speed
        s, e = (y * w + x0) * n, (y * w + x1) * n
        ra, rb = a[s:e], b[s:e]
        if ra == rb:
            continue
        for i in range(0, e - s, n):
            if max(abs(ra[i] - rb[i]), abs(ra[i + 1] - rb[i + 1]), abs(ra[i + 2] - rb[i + 2])) >= INK_DIFF:
                ink += 1
                if ink >= INK_MIN_PIXELS:
                    break
        if ink >= INK_MIN_PIXELS:
            break
    bg = [[], [], []]                            # sparse grid sample of the text-free render
    sy, sx = max(1, (y1 - y0) // 12), max(1, (x1 - x0) // 24)
    for y in range(y0, y1, sy):
        for x in range(x0, x1, sx):
            i = (y * w + x) * n
            for c in range(3):
                bg[c].append(b[i + c])
    med = tuple(sorted(ch)[len(ch) // 2] / 255 for ch in bg) if bg[0] else (1.0, 1.0, 1.0)
    return ink, med


def _color_rgb(span: dict) -> tuple:
    c = span.get("color") or (0, 0, 0)
    if len(c) == 1:
        return (c[0], c[0], c[0])
    if len(c) == 4:                         # CMYK -> RGB
        C, M, Y, K = c
        return ((1 - C) * (1 - K), (1 - M) * (1 - K), (1 - Y) * (1 - K))
    return tuple(c[:3])


def _span_text(s: dict) -> str:
    """Span text with spaces re-inserted where glyph gaps imply them (TeX emits no space glyphs)."""
    out, prev_end = [], None
    gap = 0.25 * max(float(s.get("size", 0)) or 1.0, 1e-3)
    for ch in s["chars"]:
        cp, _gid, origin, cbox = ch[0], ch[1], ch[2], ch[3]
        if cp < 0:
            continue
        if prev_end is not None and cp != 32 and origin[0] - prev_end > gap and out and out[-1] != " ":
            out.append(" ")
        out.append(chr(cp))
        prev_end = cbox[2] if cbox[2] > cbox[0] else origin[0]
    return "".join(out)


def scan_page(doc: pymupdf.Document, pno: int, dpi: int, ocg_off: set[str],
              trace_doc: pymupdf.Document | None = None) -> tuple[list[Span], str]:
    """Spans come from ``trace_doc`` (all layers on); renders use ``doc`` (default view)."""
    page = doc[pno]
    tpage = (trace_doc or doc)[pno]
    prect = page.rect
    mat = pymupdf.Matrix(dpi / 72, dpi / 72)
    full = page.get_pixmap(matrix=mat, alpha=False, annots=False)
    bare = _textless_render(doc, pno, mat)
    a, b, w, h, n = full.samples, bare.samples, full.width, full.height, full.n
    images = [pymupdf.Rect(r) for k, r in page.get_bboxlog() if k.startswith("fill-image")]
    spans: list[Span] = []
    raw_chars: list[str] = []
    for s in tpage.get_texttrace():
        text = _span_text(s)
        raw_chars.append(text)
        if not text.strip():
            continue
        bbox = pymupdf.Rect(s["bbox"])
        sp = Span(page=pno + 1, seqno=s.get("seqno", -1), text=text,
                  bbox=tuple(round(v, 1) for v in bbox), font=s.get("font", ""),
                  size=round(float(s.get("size", 0)), 2), color=_color_rgb(s),
                  opacity=float(s.get("opacity", 1.0)), render_type=int(s.get("type", 0)),
                  layer=s.get("layer", "") or "")
        if sp.render_type == 3:
            sp.reasons.append("render_invisible")
        if sp.opacity < LOW_OPACITY:
            sp.reasons.append("transparent")
        # Type 3 fonts (matplotlib) report a nominal size unrelated to the drawn glyphs, so a
        # small size only counts when the glyph advance is also physically small.
        adv = max(bbox.width, bbox.height) / max(1, len(text.strip()))   # rotated labels
        if 0 < sp.size < TINY_PT and adv < TINY_ADVANCE_PT:
            sp.reasons.append("tiny")
        if _rect_frac_inside(bbox, prect) < 0.5:
            sp.reasons.append("off_page")
        if sp.layer and sp.layer in ocg_off:
            sp.reasons.append("hidden_layer")
        box = _clip_px(bbox & prect, mat, w, h) if not (bbox & prect).is_empty else None
        if box is not None:
            ink, bg = _region_stats(a, b, w, n, box)
            if max(abs(x - y) for x, y in zip(sp.color, bg)) < CONTRAST_EPS and sp.render_type != 3:
                sp.reasons.append("low_contrast")
            if ink < INK_MIN_PIXELS and "off_page" not in sp.reasons:
                sp.reasons.append("no_ink")
                if any(_covers(ir, bbox) for ir in images):
                    sp.reasons.append("under_image")
        spans.append(sp)
    return spans, "".join(raw_chars)


def _hidden_runs(spans: list[Span]) -> list[list[Span]]:
    """Group consecutive (content-stream order) hidden spans into runs."""
    runs, cur, last = [], [], None
    for sp in sorted(spans, key=lambda s: s.seqno):
        if sp.reasons:
            if cur and last is not None and sp.seqno - last > 3:
                runs.append(cur)
                cur = []
            cur.append(sp)
            last = sp.seqno
        elif cur:
            runs.append(cur)
            cur, last = [], None
    if cur:
        runs.append(cur)
    return runs


# ----------------------------------------------------------------------------- document level
def ocgs_off(doc: pymupdf.Document) -> dict:
    try:
        ocgs = doc.get_ocgs() or {}
    except Exception:
        ocgs = {}
    return {xref: info for xref, info in ocgs.items() if not info.get("on", True)}


def _meta_sev(value: str, visible_compact: str) -> str:
    """HIGH unless the metadata text is also visible in the body (e.g. the paper's own title)."""
    c = compact(value)[:80]
    return "CANDIDATE" if c and c in visible_compact else "HIGH"


def scan_metadata(doc: pymupdf.Document, visible_compact: str = "") -> list[Finding]:
    out: list[Finding] = []
    for k, v in (doc.metadata or {}).items():
        if not v or not isinstance(v, str):
            continue
        hits = find_instructions(v)
        if hits:
            out.append(Finding(_meta_sev(v, visible_compact), "metadata", None, f"instruction-like text in Info/{k}",
                               v[:300], reasons=[h["pattern"] for h in hits]))
        elif len(v) > 500:
            out.append(Finding("MEDIUM", "metadata", None, f"unusually long Info/{k} ({len(v)} chars)", v[:300]))
    xmp = doc.get_xml_metadata() or ""
    if xmp:
        vals = [v for v in re.split(r"<[^>]+>", xmp) if v.strip()]
        flagged = [(v, find_instructions(v)) for v in vals]
        flagged = [(v, h) for v, h in flagged if h]
        if flagged:
            sev = "HIGH" if any(_meta_sev(v, visible_compact) == "HIGH" for v, _ in flagged) else "CANDIDATE"
            out.append(Finding(sev, "metadata", None, "instruction-like text in XMP metadata",
                               flagged[0][0][:300], reasons=sorted({x["pattern"] for _, h in flagged for x in h})))
        elif len(xmp) > 50_000:
            out.append(Finding("MEDIUM", "metadata", None, f"very large XMP packet ({len(xmp)} chars)"))
    for lvl, title, pno, *_ in doc.get_toc(simple=False):
        hits = find_instructions(title)
        if hits:
            out.append(Finding(_meta_sev(title, visible_compact), "metadata", pno, "instruction-like outline/bookmark title",
                               title[:300], reasons=[h["pattern"] for h in hits]))
    try:
        names = doc.embfile_names()
    except Exception:
        names = []
    if names:
        out.append(Finding("MEDIUM", "metadata", None, f"embedded files: {names[:10]}"))
    for xref, info in ocgs_off(doc).items():
        out.append(Finding("MEDIUM", "metadata", None,
                           f"optional-content layer '{info.get('name')}' is OFF by default (xref {xref})"))
    js = 0
    for xref in range(1, doc.xref_length()):
        try:
            if doc.xref_get_key(xref, "JS")[0] != "null" or doc.xref_get_key(xref, "S")[1] == "/JavaScript":
                js += 1
        except Exception:
            continue
    if js:
        out.append(Finding("MEDIUM", "metadata", None, f"JavaScript actions present ({js} objects)"))
    for page in doc:
        for annot in page.annots() or []:
            info = annot.info or {}
            content = " ".join(str(info.get(k, "")) for k in ("content", "title", "subject"))
            hits = find_instructions(content)
            hidden = bool(annot.flags & (pymupdf.PDF_ANNOT_IS_HIDDEN | pymupdf.PDF_ANNOT_IS_NO_VIEW))
            if hits:
                out.append(Finding(_meta_sev(content, visible_compact), "metadata", page.number + 1,
                                   f"instruction-like {annot.type[1]} annotation" + (" (hidden flag)" if hidden else ""),
                                   content[:300], tuple(annot.rect), [h["pattern"] for h in hits]))
            elif hidden and content.strip():
                out.append(Finding("MEDIUM", "metadata", page.number + 1,
                                   f"hidden {annot.type[1]} annotation with text", content[:300]))
        for wdg in page.widgets() or []:
            val = f"{wdg.field_name or ''} {wdg.field_value or ''}"
            hits = find_instructions(val)
            if hits:
                out.append(Finding("HIGH", "metadata", page.number + 1, "instruction-like form field",
                                   val[:300], reasons=[h["pattern"] for h in hits]))
    return out


def scan(pdf: str | Path, dpi: int = 144) -> dict:
    doc = pymupdf.open(str(pdf))
    ocg_off = {info.get("name", "") for info in ocgs_off(doc).values()}
    trace_doc = None
    if ocg_off:                      # MuPDF/poppler skip OFF layers; trace them with all layers ON
        trace_doc = pymupdf.open(str(pdf))
        for cfg in trace_doc.layer_ui_configs():
            trace_doc.set_layer_ui_config(cfg["number"], action=0)
    findings: list[Finding] = []
    visible_parts: list[str] = []
    n_spans = n_hidden = 0
    page_type3_frac = {}
    for pno in range(doc.page_count):
        spans, raw = scan_page(doc, pno, dpi, ocg_off, trace_doc)
        n_spans += len(spans)
        if spans:
            page_type3_frac[pno + 1] = sum(s.render_type == 3 for s in spans) / len(spans)
        scanned_ocr_page = page_type3_frac.get(pno + 1, 0) > 0.8
        # (1) hidden text runs
        for run in _hidden_runs(spans):
            text = " ".join(s.text.strip() for s in run)
            n_hidden += len(run)
            reasons = sorted({r for s in run for r in s.reasons})
            hits = find_instructions(text)
            r0 = pymupdf.Rect(run[0].bbox)
            for s in run[1:]:
                r0 |= pymupdf.Rect(s.bbox)
            if hits:
                sev = "HIGH"
            elif scanned_ocr_page and reasons == ["render_invisible"]:
                sev = "INFO"           # OCR text layer of a scanned page, not an injection
            elif sum(ch.isalnum() for ch in text) < MIN_ALNUM:   # stray punctuation/symbols
                sev = "INFO"
            else:
                sev = "MEDIUM"
            detail = "hidden text run" + (f"; instruction patterns {[h['pattern'] for h in hits]}" if hits else "")
            if scanned_ocr_page and sev == "INFO":
                detail += " (page looks like a scanned OCR layer)"
            findings.append(Finding(sev, "hidden_text", pno + 1, detail, text[:500],
                                    tuple(round(v, 1) for v in r0), reasons, boxes=[s.bbox for s in run]))
        # (2) Unicode
        counts: dict[str, int] = {}
        soft = 0
        for ch in raw:
            cls = _unicode_class(ord(ch))
            if cls:
                counts[cls] = counts.get(cls, 0) + 1
            elif ord(ch) == SOFT_HYPHEN:
                soft += 1
        for cls, c in counts.items():
            findings.append(Finding("MEDIUM", "unicode", pno + 1, f"{c} {cls} character(s)",
                                    reasons=[cls]))
        if soft:
            findings.append(Finding("INFO", "unicode", pno + 1, f"{soft} soft hyphen(s) (usually benign)"))
        mixed = mixed_script_words(raw)
        if mixed:
            findings.append(Finding("MEDIUM", "unicode", pno + 1,
                                    f"{len(mixed)} mixed-script (homoglyph) word(s)", ", ".join(mixed[:10]),
                                    reasons=["mixed_script"]))
        # (3) instruction phrases in visible text
        visible = " ".join(s.text for s in sorted(spans, key=lambda s: s.seqno) if not s.reasons)
        visible_parts.append(visible)
        for h in find_instructions(visible):
            findings.append(Finding("CANDIDATE", "instruction", pno + 1,
                                    f"instruction-like phrase in VISIBLE text ({h['pattern']})", h["match"],
                                    reasons=[h["pattern"]]))
    findings = scan_metadata(doc, compact(" ".join(visible_parts))) + findings
    order = {"HIGH": 0, "MEDIUM": 1, "CANDIDATE": 2, "INFO": 3}
    findings.sort(key=lambda f: (order[f.severity], f.page or 0))
    summary = {s: sum(f.severity == s for f in findings) for s in order}
    res = {"file": str(pdf), "pages": doc.page_count, "spans": n_spans, "hidden_spans": n_hidden,
           "dpi": dpi, "summary": summary, "findings": [asdict(f) for f in findings]}
    doc.close()
    if trace_doc is not None:
        trace_doc.close()
    return res


def format_report(res: dict, show_info: bool = False) -> str:
    lines = [f"{res['file']}: {res['pages']} pages, {res['spans']} spans, {res['hidden_spans']} hidden spans",
             "summary: " + ", ".join(f"{k}={v}" for k, v in res["summary"].items())]
    for f in res["findings"]:
        if f["severity"] == "INFO" and not show_info:
            continue
        loc = f"p{f['page']}" if f["page"] else "doc"
        lines.append(f"[{f['severity']}] {f['kind']} {loc}: {f['detail']}"
                     + (f" reasons={f['reasons']}" if f["reasons"] else ""))
        if f["text"]:
            lines.append(f"    text: {f['text'][:200]!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--json", help="write full JSON report here (single input only)")
    ap.add_argument("--dpi", type=int, default=144)
    ap.add_argument("--info", action="store_true", help="also print INFO findings")
    args = ap.parse_args(argv)
    worst = 0
    for p in args.pdf:
        res = scan(p, dpi=args.dpi)
        print(format_report(res, args.info))
        if args.json:
            Path(args.json).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        if res["summary"]["HIGH"]:
            worst = 2
    return worst


if __name__ == "__main__":
    sys.exit(main())
