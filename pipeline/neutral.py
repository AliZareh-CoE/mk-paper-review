"""No review deliverable names an AI model or provider (operator's rule, 2026-12-26).

`neutral(text, corpus)` rewrites such names to neutral labels before a package file is written; `scan_package(pkg, corpus)` is the
final-gate check over every file of a PACKAGE_* folder (names, text, PDF text and metadata, zip members).
The manuscript's own words and its cited works keep their names: a hit is left alone when it stands next to the same word there
(`corpus`). Wording only this pipeline writes (seat ids, "raised by ... (<model>)", "by" tags) is never excused.
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

A, Z = r"(?<![A-Za-z])", r"(?![A-Za-z])"
# Sonnet/Opus/Haiku/Fable, Gemini, Llama... only capitalised or with a version number: "magnum opus" and "a fable" are words.
NAME = re.compile(
    rf"{A}(?:(?i:claude)(?!(?: [A-Z]\.| Shannon))|(?i:anthropic|chatgpt|openai|gpt|qwen|deepseek|jev|typesafe)"
    rf"|Sonnet|Opus|Haiku|Fable|Gemini|DeepMind|Llama|Mistral|Kimi|Grok|Codex){Z}"
    rf"|{A}(?i:sonnet|opus|haiku|fable|gemini|llama)-?\d"
    rf"|{A}(?i:sonnet|opus)_(?=[a-z])"
    rf"|{A}(?i:glm)(?:-?\d|_(?=[a-z])|, \d+ runs)"
    r"|models? of Google\b")
# written by this pipeline only, whatever the manuscript says
_ANY = r"(?:Claude|Sonnet|Opus|Haiku|Fable|Anthropic|GPT|Qwen|GLM-|Jev)"
OURS = [re.compile(p) for p in (
    r"claude-(?:sonnet|opus|haiku|fable)-[a-z_]+-\d+\b(?!-)",
    rf"models of (?:Anthropic|OpenAI|Google)\b",
    r"(?:Claude|review) models in the seats|Claude models in the seats",
    rf"(?:raised by|upheld\**\s+by)[^\n]{{0,200}}?\({_ANY}",
    r"Claude (?:Sonnet|Opus), (?:run \d|figure reader|supplement audit|prior-art reader)",
    r'"(?:by|backend|model)"\s*:\s*"(?i:claude|sonnet|opus|gpt|qwen|glm|gemini|deepseek|jev)[^"]*"')]

_VER = r"(?: \d+(?:\.\d+)?)?"
RULES = [(re.compile(p), r) for p, r in (
    (r"claude-opus-fresh", "second-check-fresh"),
    (r"claude-(?:sonnet|opus)-(fig|supp|laneb)\b", r"reviewer-\1"),
    (r"claude-sonnet-r([23])\b", r"reviewer-\1"),
    (r"claude-(?:sonnet|opus|haiku|fable)-([a-z_]+-\d+)\b(?!-)", r"reviewer-\1"),
    (r"claude-(?:sonnet|opus|haiku|fable)(?:-\d+)+", "review-model"),
    (r"claude-sonnet\b", "reviewer-1"),
    (r"claude-opus\b", "second-check"),
    (rf"Claude Sonnet{_VER}, run (\d)", r"Reviewer \1"),
    (rf"Claude (?:Sonnet|Opus){_VER}, (figure reader|supplement audit|prior-art reader)", r"\1"),
    (rf"(?:Claude )?\bOpus\b{_VER}", "second check"),
    (rf"(?:Claude )?\bSonnet\b{_VER}", "reviewer"),
    (rf"(?:Claude )?\b(?:Haiku|Fable)\b{_VER}", "review model"),
    (r"(?:Claude|Anthropic) models?\b", "review models"),
    (r"Jev(?: \(Typesafe API\))?|(?i:\bjev\b)", "hosted literature judge"),
    (r"(?i:jev)(?=_)|(?<=_)(?i:jev)", "judge"),
    (r"Typesafe(?: API)?", "hosted service"),
    (r"(?i:(?:sonnet|opus))_(?=[a-z])", "reviewer_"),
    (r"(?i:qwen)[\w.]*(?:-[\w.]*\w)*", "review model"),
    (r"(?i:\bglm)(?:-?\d[\w.]*(?:-\w+)*|, (?=\d+ runs))", "review model "),
    (r"(?i:glm)_(?=[a-z])", "model_"),
    (r"(?i:(?:chat)?gpt|deepseek|gemini|llama|sonnet|opus|haiku|fable)(?:-?\d[\w.]*)?(?:-\w+)*", "another model"),
    (r"(?i:claude)(?=_)|(?<=_)(?i:claude)", "reviewer"),
    (r"(?i:\bclaude\b)(?!(?: [A-Z]\.| Shannon))", "the review model"),
    (r"(?i:\banthropic\b|\bopenai\b)|DeepMind", "the model provider"),
    (r"models? of Google\b", "review models"),
    (r"Mistral|Kimi|Grok|Codex", "another model"))]


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def make_corpus(*texts: str) -> str:
    """Normalised words of the manuscript and cited works, as one space-delimited string."""
    return " " + " ".join(_words(" ".join(texts))) + " "


def job_corpus(job: Path) -> str:
    """Manuscript text and source, its reference list, and titles/abstracts of the literature records. Model answers are NOT read."""
    job, texts = Path(job), []
    for d, pats in (("manuscript", ("text_order*.txt", "text_layout.txt", "source_title.txt", "citations.json", "*.tex")),
                    ("source_build", ("**/*.tex", "**/*.bib", "**/*.bbl")), ("source_upload", ("**/*.tex", "**/*.bib", "**/*.bbl"))):
        for pat in pats:
            texts += [p.read_text(errors="replace") for p in sorted((job / d).glob(pat)) if p.is_file()]

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in ("title", "abstract", "venue", "authors") and isinstance(v, (str, list)):
                    texts.append(json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for p in sorted((job / "literature").glob("*.json*")):
        try:
            walk([json.loads(x) for x in p.read_text(errors="replace").splitlines() if x.strip()] if p.suffix == ".jsonl"
                 else json.loads(p.read_text(errors="replace")))
        except ValueError:
            continue
    return make_corpus(*texts)


def _excused(text: str, m: re.Match, corpus: str) -> bool:
    """The hit with its neighbouring word (before or after) stands in the manuscript or a cited work."""
    if not corpus.strip():
        return False
    s, e = m.start(), m.end()
    while s and text[s - 1].isalnum():
        s -= 1
    while e < len(text) and text[e].isalnum():
        e += 1
    core = _words(text[s:e])
    before, after = _words(text[max(0, s - 40):s])[-1:], _words(text[e:e + 40])[:1]
    grams = (before + core if before else [], core + after if after else [], core if len(core) > 1 else [])    # "GPT-4" is two words by itself
    return any(f" {' '.join(g)} " in corpus for g in grams if g)


def _ours(text: str) -> list[tuple[int, int]]:
    return [x.span() for p in OURS for x in p.finditer(text)]


def hits(text: str, corpus: str = "") -> list[re.Match]:
    ours = _ours(text)
    return [m for m in NAME.finditer(text) if any(a <= m.start() < b for a, b in ours) or not _excused(text, m, corpus)]


def neutral(text: str, corpus: str = "") -> str:
    """Rewrite model and provider names to neutral labels; text the manuscript or a cited work owns is left as it is."""
    for pat, repl in RULES:
        ours = _ours(text)
        text = pat.sub(lambda m: m.group(0) if not NAME.search(text, m.start(), min(len(text), m.end() + 10))
                       or (not any(a <= m.start() < b for a, b in ours) and _excused(text, m, corpus)) else m.expand(repl), text)
    return text


def _plain(t: str) -> str:
    """Undo what hides a name from a search: TeX break points and escapes, PDF line hyphenation."""
    t = t.replace(r"\allowbreak{}", "").replace(r"\_", "_").replace("­", "")
    return re.sub(r"-\n\s*", "-", t)


def _run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=300)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-200:]}")
    return r.stdout


def _texts(name: str, data: bytes):
    """(label, searchable text) of one file; zip-like files (zip, xlsx, docx) by member."""
    yield name, name
    if data[:5] == b"%PDF-":
        with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
            f.write(data)
            f.flush()
            yield name, _run(["pdftotext", f.name, "-"])
            yield f"{name} (metadata)", _run(["pdfinfo", f.name]) + _run(["pdfinfo", "-meta", f.name])
    elif data[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in z.namelist():
                yield from _texts(f"{name}!{n}", z.read(n))
    else:
        yield name, data.decode("utf-8", "replace")


def scan_package(pkg: Path, corpus: str = "") -> list[str]:
    """One problem line per file that names a model or provider; a file that cannot be read is a problem too."""
    bad, pkg = [], Path(pkg)
    for p in sorted(x for x in pkg.rglob("*") if x.is_file()):
        rel = p.relative_to(pkg).as_posix()
        try:
            for label, text in _texts(rel, p.read_bytes()):
                text = _plain(text)
                found = hits(text, corpus)
                if found:
                    m = found[0]
                    ctx = " ".join(text[max(0, m.start() - 30):m.end() + 30].split())
                    bad.append(f"model or provider name in {label}: {len(found)} hit(s), first: ...{ctx}...")
        except (OSError, RuntimeError, zipfile.BadZipFile, subprocess.TimeoutExpired) as e:
            bad.append(f"could not search {rel} for model names: {type(e).__name__} {str(e)[:120]}")
    return bad
