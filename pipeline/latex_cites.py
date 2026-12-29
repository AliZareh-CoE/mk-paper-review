"""Citations from the LaTeX source (any citation style): \\cite-family keys at each position + the .bbl entries.

Why: S0 parses numbered markers ("[12]") from the PDF; author-year papers ("Radford et al., 2021") gave 0 references and
0 markers. With the source, keys and reference entries are exact. Output has the same shape as
S0's citations.json: references {rid: text} (rid = 1..N in .bbl order), markers [{page, marker, ids, sentence, keys}].
The citing sentence is the source sentence with LaTeX stripped and each citation shown as its reference numbers; the
page is the PDF page that shares the longest run of words with it.

usage: python -m pipeline.latex_cites <src_dir> <main.tex> <manuscript_dir>   (rewrites manuscript_dir/citations.json)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CITE = re.compile(r"\\(?:cite|citep|citet|citealp|citeauthor|citeyear|parencite|textcite|autocite)\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}")
BIBITEM = re.compile(r"\\bibitem(?:\[(?:[^\[\]]|\[[^\]]*\])*\])?\{([^}]+)\}")


def _balanced_footnotes(t: str):
    """\footnote{...} with nested braces."""
    out, i = [], 0
    while True:
        j = t.find("\\footnote{", i)
        if j < 0:
            return out
        k, depth = j + len("\\footnote{"), 1
        while k < len(t) and depth:
            depth += t[k] == "{"; depth -= t[k] == "}"; k += 1
        out.append((j, k)); i = k


def lift_footnotes(t: str) -> tuple[str, list[str]]:
    """(text without \\footnote{...}, [footnote bodies]); braces may nest, so no regex."""
    spans = _balanced_footnotes(t)
    notes = [t[j + len("\\footnote{"):k - 1] for j, k in spans]
    keep, last = [], 0
    for j, k in spans:
        keep.append(t[last:j]); last = k
    return "".join(keep) + t[last:], notes


def title(src: Path, main: str) -> str | None:
    t = _expand_inputs(src, main)
    m = re.search(r"\\(?:icml|)title\{((?:[^{}]|\{[^{}]*\})+)\}", t)
    return " ".join(detex(m.group(1)).split()) if m else None


def strip_comments(t: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", t)


NEWCMD = re.compile(r"\\(?:re)?newcommand\*?\{?\\([A-Za-z]+)\}?\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}")
MATH_DROP = re.compile(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|big|Big|nolimits|limits|displaystyle|,|;|!|quad|qquad)(?![A-Za-z])")


_GREEK = dict(zip("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon "
                   "phi chi psi omega".split(), "αβγδεζηθικλμνξπρστυφχψω"))
SYMBOLS = {**_GREEK, **{g.capitalize(): c.upper() for g, c in _GREEK.items()},
           "varepsilon": "ε", "varphi": "φ", "vartheta": "θ", "ell": "ℓ", "in": " ∈ ", "notin": " ∉ ", "le": " ≤ ",
           "leq": " ≤ ", "ge": " ≥ ", "geq": " ≥ ", "neq": " ≠ ", "ne": " ≠ ", "approx": " ≈ ", "times": " × ",
           "cdot": "·", "pm": "±", "infty": "∞", "to": " → ", "sum": "Σ", "prod": "Π", "sqrt": "√", "dots": "…",
           "ldots": "…", "cdots": "⋯", "triangleq": " ≜ ", "sim": " ~ ", "partial": "∂", "nabla": "∇"}


def macros(t: str) -> dict[str, str]:
    """Argument-free \\newcommand definitions (\\PUE → P_{\\mathrm{UE}}); macros with arguments are left alone."""
    return {m.group(1): m.group(2) for m in NEWCMD.finditer(t) if not re.search(r"#\d", m.group(2))}


def math_text(m: str, defs: dict[str, str] | None = None) -> str:
    """Inline math kept as light LaTeX a model reads ("P_{UE,i}=min{P_{max},P_0PL(d_i)/G_{rx}}"); the old detex
    dropped \\min\\{…\\} and left "_,i= \\P_ ,P_0PL" in the citing sentence the judge saw."""
    for _ in range(3):   # nested user macros
        m = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])", lambda x: (defs or {}).get(x.group(1), x.group(0)), m)
    m = re.sub(r"\\(?:mathrm|mathbf|mathit|mathcal|mathbb|text|operatorname)\{([^{}]*)\}", r"\1", m)
    m = MATH_DROP.sub("", m).replace("\\{", "{").replace("\\}", "}").replace("{}", "")
    m = re.sub(r"\\([A-Za-z]+)\s*", lambda x: SYMBOLS.get(x.group(1), x.group(1) + " "), m)   # \\kappa → κ, \\min → "min "
    return re.sub(r"\s+([})\],])", r"\1", " ".join(m.split()))


def detex(t: str, defs: dict[str, str] | None = None) -> str:
    """Readable text from a LaTeX fragment (good enough for a citing sentence or a reference entry)."""
    t = re.sub(r"\\newblock|\\penalty\d+|\\protect|\\relax", " ", t)
    t = re.sub(r"\\(?:emph|textit|textbf|textsc|textrm|texttt|mbox|url|href\{[^}]*\})\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\(?:ref|eqref|autoref|cref|Cref)\{[^}]*\}", "[ref]", t)   # "Figure ," read as a hole
    t = re.sub(r"\\(?:label|footnote)\{[^}]*\}", "", t)
    t = re.sub(r"\$([^$]*)\$", lambda m: "\x00" + math_text(m.group(1), defs) + "\x01", t)
    t = t.replace("~", " ").replace("\\&", "&").replace("\\%", "%").replace("``", "\u201c").replace("''", "\u201d")
    parts = re.split(r"(\x00[^\x01]*\x01)", t)   # math segments keep their braces and words
    t = "".join(x[1:-1] if x.startswith("\x00") else re.sub(r"[{}]", "", re.sub(r"\\[a-zA-Z]+\*?", " ", x)) for x in parts)
    return " ".join(t.split())


def _bib_fields(body: str) -> dict:
    """key = {value} | "value" | number, braces balanced."""
    out, i = {}, 0
    while True:
        m = re.compile(r"\s*(\w+)\s*=\s*").match(body, i)
        if not m:
            break
        k, j = m.group(1).lower(), m.end()
        if j < len(body) and body[j] in "{\"":
            close, depth, k2 = ("}" if body[j] == "{" else "\""), 0, j
            while k2 < len(body):
                ch = body[k2]
                if body[j] == "{":
                    depth += ch == "{"; depth -= ch == "}"
                    if depth == 0:
                        break
                elif k2 > j and ch == "\"":
                    break
                k2 += 1
            out[k], i = body[j + 1:k2], k2 + 1
        else:
            v = re.compile(r"[^,}]+").match(body, j)
            out[k], i = (v.group(0).strip() if v else ""), (v.end() if v else j)
        c = re.compile(r"\s*,").match(body, i)
        if not c:
            break
        i = c.end()
    return out


def bib_entries(src: Path) -> dict[str, dict]:
    out = {}
    for bib in sorted(src.glob("*.bib")):
        t = bib.read_text(errors="replace")
        for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", t):
            start, depth, k = m.end(), 1, m.end()
            while k < len(t) and depth:
                depth += t[k] == "{"; depth -= t[k] == "}"; k += 1
            out[m.group(2)] = {"type": m.group(1).lower(), **_bib_fields(t[start:k - 1])}
    return out


def reference_string(f: dict, fallback: str) -> str:
    """IEEE-like string from .bib fields — title in quotes so resolution searches the title, DOI/arXiv id when given
    (exp: author-year .bbl entries have no quoted title; OpenAlex rejected a whole entry as a query)."""
    title = detex(f.get("title", ""))
    if not title:
        return fallback
    authors = [a.strip() for a in detex(f.get("author", "")).split(" and ") if a.strip()]
    who = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    venue = detex(f.get("journal") or f.get("booktitle") or f.get("publisher") or f.get("howpublished") or "")
    extra = (f" doi:{f['doi'].strip()}" if f.get("doi") else "") + \
            (f" arXiv:{f['eprint'].strip()}" if f.get("eprint") and "arxiv" in (f.get("archiveprefix", "") + f.get("journal", "")).lower() else "")
    return f"{who}, \u201c{title},\u201d {venue + ', ' if venue else ''}{f.get('year', '')}.{extra}".replace(" ,", ",")


def references(src: Path) -> list[tuple[str, str]]:
    """(key, entry text) in .bbl order — the order the paper's bibliography prints."""
    bbl = next(iter(sorted(src.glob("*.bbl"))), None)
    if bbl is not None:
        t = strip_comments(bbl.read_text(errors="replace"))
    else:   # inline \begin{thebibliography} in the .tex
        t = next((x for x in (strip_comments(f.read_text(errors="replace")) for f in sorted(src.rglob("*.tex")))
                  if "\\begin{thebibliography}" in x), None)
        if t is None:
            raise FileNotFoundError(f"no .bbl and no thebibliography in {src}")
        t = t[t.index("\\begin{thebibliography}"):]
    t = re.sub(r"\\end\{thebibliography\}.*", "", t, flags=re.S)
    parts = BIBITEM.split(t)
    return [(parts[i].strip(), detex(parts[i + 1])) for i in range(1, len(parts) - 1, 2)]


from pipeline.safetex import check_tree, resolve


def _expand_inputs(src: Path, main: str, depth: int = 0) -> str:
    t = strip_comments(resolve(src, main).read_text(errors="replace"))
    if depth > 5:
        return t
    def sub(m):
        name = m.group(1) if m.group(1).endswith(".tex") else m.group(1) + ".tex"
        p = resolve(src, name)          # raises on absolute, ../ and symlinks leaving the upload
        return _expand_inputs(src, name, depth + 1) if p.exists() else ""
    return re.sub(r"\\(?:input|include)\{([^}]+)\}", sub, t)


def _sentences(par: str) -> list[tuple[int, int]]:
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z\\])", par):
        out.append((start, m.start())); start = m.end()
    out.append((start, len(par)))
    return out


def _page(sentence: str, pages: list[str]) -> int:
    """Page sharing the most of the sentence's words, rare words weighted up (1/number of pages containing them).
    Exact word runs fail on author-year PDFs: the printed citation ("Radford et al., 2021") sits between the words."""
    words = set(re.findall(r"[a-z]{3,}", sentence.lower()))
    sets = [set(p.split()) for p in pages]
    df = {w: sum(w in st for st in sets) for w in words}
    score = [sum(1 / df[w] for w in words if df[w] and w in st) for st in sets]
    return 1 + max(range(len(sets)), key=lambda i: (score[i], -i)) if sets else 1


def build(src: Path, main: str, mdir: Path) -> dict:
    check_tree(src)
    refs = references(src)
    bib = bib_entries(src)
    refs = [(k, reference_string(bib[k], e) if k in bib else e) for k, e in refs]
    rid_of = {k: str(i) for i, (k, _) in enumerate(refs, 1)}
    body = _expand_inputs(src, main)
    defs = macros(strip_comments(body))
    body = re.split(r"\\begin\{thebibliography\}|\\bibliography\{", body)[0]
    pages = [" ".join(re.findall(r"[a-z]{3,}", p.lower())) for p in
             (mdir / "text_order.txt").read_text(errors="replace").split("\f")]
    markers = []
    # footnotes are their own citing context
    body, notes = lift_footnotes(body)
    for par in re.split(r"\n\s*\n", body) + notes:
        if "\\cite" not in par:
            continue
        for a, b in _sentences(par):
            s = par[a:b]
            found = list(CITE.finditer(s))
            if not found:
                continue
            shown = s
            for m in found:
                keys = [k.strip() for k in m.group(1).split(",")]
                ids = [int(rid_of[k]) for k in keys if k in rid_of]
                shown = shown.replace(m.group(0), "[" + ", ".join(map(str, ids)) + "]")
            text = detex(shown, defs)
            # "[48], [39], and [10]": separate \cite commands in one sentence are one group citation (the
            # group rule did not apply and each work had to prove the whole sentence alone)
            group = {int(rid_of[k]) for m in found for k in (x.strip() for x in m.group(1).split(",")) if k in rid_of}
            for m in found:
                keys = [k.strip() for k in m.group(1).split(",")]
                ids = [int(rid_of[k]) for k in keys if k in rid_of]
                if ids:
                    markers.append({"page": _page(text, pages), "marker": "[" + ", ".join(map(str, ids)) + "]", "ids": ids,
                                    "sentence": text, "keys": keys, "n_group": len(group)})
    out = {"reference_page": None, "references": {rid_of[k]: e for k, e in refs}, "markers": markers,
           "source": "latex", "unresolved_keys": sorted({k for m in CITE.finditer(body) for k in
                                                         (x.strip() for x in m.group(1).split(",")) if k not in rid_of})}
    (mdir / "citations.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    t = title(src, main)
    if t:
        (mdir / "source_title.txt").write_text(t)   # manuscript_head prefers it over the PDF heuristic
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path); ap.add_argument("main"); ap.add_argument("mdir", type=Path)
    a = ap.parse_args()
    o = build(a.src, a.main, a.mdir)
    print(f"references {len(o['references'])} · citation markers {len(o['markers'])} · unresolved keys {len(o['unresolved_keys'])}")


if __name__ == "__main__":
    main()
