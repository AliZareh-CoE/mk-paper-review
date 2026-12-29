"""Presentation layer of the review package: Markdown subset -> LaTeX -> PDF (tectonic, offline, CPU only).

Presentation only: the .md files are never changed and no sentence is added to the PDF body. What this layer adds,
all computed deterministically from files on disk (no model, no GPU):
  - a title block, running header (manuscript, run, document) and footer (page x of y);
  - an issues table with severity and check status, built from the ledger when the document has issue headings;
  - one colour per meaning: severity (major / minor), check status (confirmed / partial / rejected).
Design (decisions marked [ASSUMED: manager default]): Libertinus Serif text, Libertinus Math, DejaVu Sans Mono code,
A4, 2.3 cm margins, teal headings, tinted code/quote boxes, booktabs tables with computed column widths.

usage: python -m pipeline.pdf_render <doc.md> [--job <job_dir>]      -> <doc>.tex, <doc>.pdf, <doc>.qc.json
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

# ---------------------------------------------------------------- palette (one colour per meaning)
PALETTE = {"teal": "0F6E78", "ink": "1F2933", "grey": "6B7280", "rule": "C9D3D8", "tint": "F3F6F7",
           "major": "A3194B", "minor": "2F6DB5",                      # severity
           "ok": "1B7F4B", "partial": "B26A00", "rejected": "6B7280"}  # check status

# macros a $...$ span or a LaTeX snippet may use and still be typeset; anything else falls back to monospace text
MATH_OK = set("""alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi rho
sigma varsigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
frac dfrac tfrac sqrt sum prod int oint lim log ln exp sin cos tan min max sup inf arg det Pr
mathbf mathrm mathcal mathbb mathit mathsf text textbf textit emph boldsymbol bm
hat tilde bar vec dot ddot overline underline widehat widetilde
left right big Big bigg Bigg lvert rvert lVert rVert langle rangle lfloor rfloor lceil rceil
le leq ge geq ne neq approx sim simeq cong equiv propto ll gg pm mp times cdot cdots ldots dots vdots ddots circ
in notin subset subseteq cup cap infty partial nabla forall exists to rightarrow leftarrow Rightarrow Leftarrow
leftrightarrow Leftrightarrow mapsto
quad qquad hspace thinspace
mid parallel perp angle ell hbar prime star ast oplus otimes odot setminus emptyset triangleq
dB degree
""".split())
SNIPPET_EXTRA = {"cite", "ref", "eqref", "textasciitilde", "textbackslash", "ldots", "dots", "%", "&", "_", "#", "$",
                 ",", ";", ":", "!", " ", "-", "{", "}"}
# glyphs Libertinus Serif lacks (checked against the font's cmap and the eight documents' inventory)
FALLBACK_CHARS = "✓✔✘✗"
SEV_WORDS = {"major": "major", "minor": "minor"}


# ---------------------------------------------------------------- inline text
def _validate_math(body: str, snippet: bool = False) -> bool:
    if body.count("{") != body.count("}") or body.endswith("\\") or "\\\\" in body:
        return False
    depth = 0
    for ch in body:
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            return False
    ok = MATH_OK | (SNIPPET_EXTRA if snippet else set())
    for m in re.finditer(r"\\([A-Za-z]+|.)", body):
        if m.group(1) not in ok:
            return False
    return True


def _breakable(tok: str) -> str:
    """Allow a line break inside a long unbreakable token (paths, DOIs, identifiers) — marker \\x01."""
    if len(tok) < 20:
        return tok
    return re.sub(r"([/\-.,:;_=)(\]\[])(?=\w)", "\\1\x01", tok)


def _tex_text(s: str) -> str:
    """Escape one plain-text run (no math, no code)."""
    s = s.replace("\\", "\x04")
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        s = s.replace(a, b)
    return s.replace("\x04", "\\textbackslash{}")


def _status_colour(s: str) -> str:
    """Consistent colour for verdict words (applied to the already escaped text)."""
    rules = [(r"\bCONFIRMED\b|\bVALID\b|\bSUPPORTED\b", "ok"), (r"\bPARTLY\b|\bNEEDS\\_AUTHOR\b|\bCANDIDATE\b", "partial"),
             (r"\bREJECTED\b|\bINVALID\b|\bCONTRADICTED\b", "rejected")]
    for pat, col in rules:
        s = re.sub(pat, lambda m, c=col: "\\textcolor{st%s}{\\textbf{%s}}" % (c, m.group(0)), s)
    return s


def inline(s: str) -> str:
    s = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", s)        # PDF-extraction control characters
    store: list[str] = []

    def keep(tex: str) -> str:
        store.append(tex)
        return f"\x02{len(store) - 1}\x03"

    def math(m):
        body = m.group(1)
        if re.search(r"[\\^_{}=]", body) or len(body) <= 3:
            if not body.startswith(" ") and not body.endswith(" ") and _validate_math(body):
                return keep(f"\\ensuremath{{{body}}}")
        return m.group(0)
    s = re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", math, s)
    s = re.sub(r"\[(F-[0-9a-f]{8})\]", lambda m: keep("\\mbox{[%s]}" % m.group(1)), s)   # a finding id never breaks across lines
    s = re.sub(r"`([^`]+)`", lambda m: keep("\\texttt{" + _tex_text(m.group(1)).replace("\\_", "\\_\\allowbreak{}") + "}"), s)
    s = "".join(_breakable(t) for t in re.split(r"(\s+)", s))
    s = _tex_text(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\\emph{\1}", s)
    s = s.replace("\x01", "\\allowbreak{}")
    s = _status_colour(s)
    s = s.replace("✔", "\\textcolor{stok}{\\symfont ✔}").replace("✓", "\\textcolor{stok}{\\symfont ✓}")
    s = s.replace("✘", "\\textcolor{strejected}{\\symfont ✘}").replace("✗", "\\textcolor{strejected}{\\symfont ✗}")
    return re.sub(r"\x02(\d+)\x03", lambda m: store[int(m.group(1))], s)


# ---------------------------------------------------------------- LaTeX snippets (Current / Proposed)
def snippet_tex(src: str) -> str | None:
    """Typeset a manuscript LaTeX fragment (inline math in running text) if it only uses known macros, else None."""
    t = src.strip()
    if re.search(r"(?<!\\)%|\\begin|\\end|\\\[|\\\]|\$\$|\\item|\\\\", t):
        return None
    t = re.sub(r"\\cite[a-z]*\{([^}]*)\}", lambda m: "[" + m.group(1).replace("_", "\\_") + "]", t)
    t = re.sub(r"\\eqref\{([^}]*)\}", lambda m: "(" + m.group(1).replace("_", "\\_") + ")", t)
    t = re.sub(r"\\ref\{([^}]*)\}", lambda m: m.group(1).replace("_", "\\_"), t)
    if t.count("$") % 2:
        return None
    out, bad = [], False
    for k, part in enumerate(t.split("$")):
        if k % 2:                                          # math
            if not _validate_math(part):
                bad = True
            out.append(f"\\ensuremath{{{part}}}")
        else:                                              # text
            if re.search(r"\\(?![&%_#$,;:! {}~]|textasciitilde|textbackslash|emph|textbf|textit|ldots|dots)[A-Za-z]+", part):
                bad = True
            if "{" in part or "}" in part:
                depth = 0
                for ch in part:
                    depth += (ch == "{") - (ch == "}")
                    if depth < 0:
                        bad = True
            part = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", part)
            # text-mode ^ and ~ are not typesettable (XeTeX: "Missing $ inserted" — exp39 equation_corrections, "10^{-3}" in prose)
            part = part.replace("^", "\\textasciicircum{}").replace("~", "\\textasciitilde{}")
            out.append(part)
    if bad or t.count("{") != t.count("}"):
        return None
    tex = "".join(out)
    tex = re.sub(r"(?<!\\)#", r"\\#", tex)
    tex = re.sub(r"(?<!\\)&", r"\\&", tex)
    tex = re.sub(r"(?<!\\)_", r"\\_", re.sub(r"\\ensuremath\{[^}]*(\{[^}]*\}[^}]*)*\}", lambda m: m.group(0).replace("_", "\x05"), tex))
    tex = tex.replace("\x05", "_")
    tex = re.sub(r"([A-Za-z]{18,})", lambda m: m.group(1), tex)
    return tex


# ---------------------------------------------------------------- tables
def _col_weights(rows: list[list[str]]) -> list[float]:
    n = len(rows[0])
    w = []
    for c in range(n):
        cells = [r[c] if c < len(r) else "" for r in rows]
        longest = max(len(x.strip()) for x in cells)
        mean = sum(len(x.strip()) for x in cells) / len(cells)
        word = max(min(len(t), 22) * (2.5 if sum(ch.isupper() for ch in t) > 0.6 * len(t) else 1.5) * (1.12 if k == 0 else 1.0)
                   for k, x in enumerate(cells) for t in (x.split() or [""]))
        w.append(min(max(0.55 * longest + 0.45 * mean, word, 4.0), 60.0))
    tot = sum(w)
    fr = [x / tot for x in w]
    lo = 0.06 if n > 4 else 0.08
    fr = [max(f, lo) for f in fr]
    tot = sum(fr)
    return [f / tot for f in fr]


STATUS_LABEL = {"CONFIRMED": ("ok", "confirmed"), "NEEDS_AUTHOR": ("partial", "for the author"),
                "REJECTED": ("rejected", "rejected"), "CANDIDATE": ("partial", "one check only")}


def _cell(c: str) -> str:
    c = c.strip()
    if c.startswith("SEV:"):
        k = c[4:]
        return "\\textcolor{sev%s}{\\textbf{\\textsc{%s}}}" % (k, k) if k in ("major", "minor") else "—"
    if c.startswith("ST:"):
        col, lab = STATUS_LABEL.get(c[3:], ("grey", "—"))
        return "\\textcolor{st%s}{\\textbf{%s}}" % (col, lab) if col != "grey" else "—"
    return inline(c)


def table_tex(rows: list[list[str]]) -> str:
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    fr = _col_weights(rows)
    spec = "".join(">{\\RaggedRight\\arraybackslash}p{%.4f\\dimexpr\\linewidth-%d\\tabcolsep-1.5pt\\relax}" % (f, 2 * (n - 1)) for f in fr)
    head = " & ".join("\\textbf{%s}" % inline(c.strip()) for c in rows[0]) + " \\\\"
    out = ["{\\footnotesize\\setlength{\\tabcolsep}{4pt}\\renewcommand{\\arraystretch}{1.18}",
           "\\begin{longtable}{@{}%s@{}}" % spec, "\\toprule", head, "\\midrule", "\\endfirsthead",
           "\\toprule", head, "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot", "\\bottomrule", "\\endlastfoot"]
    for r in rows[1:]:
        out.append("{}" + " & ".join(_cell(c) for c in r) + " \\\\")   # "{}": a cell starting "[2]" after \\ would read as \\[2]
    out.append("\\end{longtable}}")
    return "\n".join(out)


# ---------------------------------------------------------------- issues table (from the ledger, PDF only)
ISSUE_HEAD = re.compile(r"^(#{2,3}) (?:Issue (\d+) — |(\d+)\. )(.+?)\s*$")
ID_RE = re.compile(r"\[(F-[0-9a-f]{8})\]")


def issue_index(md: str) -> list[dict]:
    lines = md.splitlines()
    out = []
    for i, ln in enumerate(lines):
        m = ISSUE_HEAD.match(ln)
        if not m:
            continue
        fid = ID_RE.search(m.group(4)) or (next((ID_RE.search(x) for x in lines[i + 1:i + 6] if ID_RE.search(x)), None)
                                           if m.group(2) else None)   # "N. title" headings carry their id in the title
        if fid:
            out.append({"n": m.group(2) or m.group(3), "title": ID_RE.sub("", m.group(4)).rstrip(" —"), "id": fid.group(1), "line": i})
    return out


def ledger_status(job: Path | None) -> dict:
    """finding id -> (severity, status). Deterministic, read from the ledger on disk."""
    if not job or not (job / "ledger" / "findings.jsonl").exists():
        return {}
    from pipeline import package as P
    from pipeline.ledger import load
    fs = load(job)
    out = {f.id: ("major" if P.is_major(f) else "minor", f.status) for f in fs}
    # the ledger was rewritten after the documents in some runs (ids drift): fall back to the issue title
    out.update({"title:" + f.claim.split(":", 1)[0].strip(): v for f, v in ((f, out[f.id]) for f in fs)})
    return out


def issues_table(items: list[dict], status: dict) -> str:
    rows = [["#", "Issue", "ID", "Severity", "Check"]]
    seen = set()
    for it in items:
        sev, st = status.get(it["id"]) or status.get("title:" + it["title"].strip()) or ("", "")
        key = (it["id"], it["title"])
        if key in seen:
            continue
        seen.add(key)
        rows.append([it["n"], it["title"], it["id"], "SEV:" + sev, "ST:" + st])
    return table_tex(rows) and "\\subsection*{Issues at a glance}\n" + table_tex(rows) + "\n" if len(rows) > 2 else ""


# ---------------------------------------------------------------- Markdown subset -> LaTeX body
def body_tex(md: str, status: dict) -> tuple[str, str, str]:
    """returns (doc title, manuscript title, body LaTeX)."""
    lines = md.splitlines()
    out: list[str] = []
    in_list = None
    table: list[list[str]] = []
    pending_label = None
    ids = {it["line"]: it for it in issue_index(md)}
    inserted_table = False
    itab = issues_table(list(ids.values()), status)
    h1 = ""
    i = 0

    def close_list():
        nonlocal in_list
        if in_list:
            out.append(f"\\end{{{in_list}}}")
            in_list = None

    def flush_table():
        nonlocal table
        if table:
            out.append(table_tex(table))
            table = []

    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            close_list(); flush_table()
            j = i + 1
            code = []
            while j < len(lines) and not lines[j].startswith("```"):
                code.append(lines[j]); j += 1
            src = "\n".join(code)
            label = pending_label
            pending_label = None
            if label:
                col = "stproposed" if label == "Proposed" else "strejected"
                typeset = snippet_tex(src) if "\\" in src or "$" in src else None
                out.append("\\begin{snip}{%s}{%s}" % (col, label))
                if typeset is not None:
                    out.append(typeset)
                    out.append("\\end{snip}")
                    out.append("\\begin{Verbatim}[breaklines=true,breakanywhere=true,fontsize=\\scriptsize,frame=leftline,"
                               "framerule=1.4pt,rulecolor=\\color{%s},framesep=7pt,xleftmargin=2pt,breaksymbolleft={},breakautoindent=false]" % col)
                    out.append(src)
                    out.append("\\end{Verbatim}")
                else:    # macros the template does not know (\\Pdcomm ...): show the LaTeX source only, wrapped
                    out.append("\\ttfamily\\small " + _tex_text(src).replace("\\_", "\\_\\allowbreak{}").replace("\\textbackslash{}", "\\textbackslash{}\\allowbreak{}"))
                    out.append("\\end{snip}")
            else:
                out.append("\\begin{Verbatim}[breaklines=true,breakanywhere=true,fontsize=\\scriptsize,frame=leftline,"
                           "framerule=1.4pt,rulecolor=\\color{rule},framesep=7pt,xleftmargin=2pt,breaksymbolleft={},breakautoindent=false]")
                out.append(src)
                out.append("\\end{Verbatim}")
            i = j + 1
            continue
        if line.startswith("|"):
            cells = line.strip().strip("|").split("|")
            if not all(re.fullmatch(r"\s*:?-+:?\s*", c) for c in cells):
                table.append(cells)
            i += 1
            continue
        flush_table()
        if line.strip() in ("Current:", "Proposed:") and any(x.startswith("```") for x in lines[i + 1:i + 3]):
            pending_label = line.strip().rstrip(":")
            i += 1
            continue
        m = re.match(r"(#{1,4}) (.*)", line)
        if m:
            close_list()
            lvl, txt = len(m.group(1)), m.group(2)
            if lvl == 1:
                if not h1:          # the first one titles the document; in the combined report each later one opens a part
                    h1 = txt
                else:
                    out.append("\\clearpage\\section*{%s}" % inline(txt))
                i += 1
                continue
            if lvl == 2 and not inserted_table and itab and (not ids or i <= min(ids) or True):
                # table goes before the first section heading that is not part of the front matter
                if not any(l.startswith("## ") for l in lines[:i]):
                    out.append(itab)
                    inserted_table = True
            if i in ids:
                sev, st = status.get(ids[i]["id"]) or status.get("title:" + ids[i]["title"].strip()) or ("", "")
                tag = ""
                if sev:
                    tag = "{\\scriptsize\\textcolor{sev%s}{\\textbf{\\textsc{%s}}}}\\enspace " % (sev, sev)
                out.append(["", "", "\\section*{%s}", "\\subsection*{%s}", "\\subsubsection*{%s}"][lvl] % (tag + inline(txt)))
            else:
                out.append(["", "", "\\section*{%s}", "\\subsection*{%s}", "\\subsubsection*{%s}"][min(lvl, 4)] % inline(txt)
                           if lvl < 4 else "\\paragraph*{%s}" % inline(txt))
            i += 1
            continue
        q = re.match(r"\s+>\s?(.*)", line)
        if q and in_list:
            out.append("\\par\\nopagebreak{\\itshape " + inline(q.group(1).rstrip()) + "}")
            i += 1
            continue
        m = re.match(r"\s*(-|\d+\.) (.*)", line)
        if m:
            kind = "itemize" if m.group(1) == "-" else "enumerate"
            if in_list != kind:
                close_list()
                out.append(f"\\begin{{{kind}}}")
                in_list = kind
            out.append("\\item\\relax " + inline(m.group(2)))   # \relax: an item starting "[F-..]" is not an optional label
            i += 1
            continue
        if line.startswith(">"):
            close_list()
            out.append("\\begin{mkquote}" + inline(line.lstrip("> ").rstrip()) + "\\end{mkquote}")
            i += 1
            continue
        if line.startswith("<sub>"):
            out.append("{\\footnotesize " + inline(re.sub(r"</?sub>", "", line)) + "}\\par")
            i += 1
            continue
        if not line.strip():
            close_list()
            out.append("")
            i += 1
            continue
        out.append(inline(line.strip()) + ("\\\\" if line.endswith("  ") and i + 1 < len(lines) and lines[i + 1].strip() else ""))
        i += 1
    close_list(); flush_table()
    if itab and not inserted_table:
        out.append(itab)
    doc_title, _, ms_title = h1.partition(" — ")
    return doc_title.strip(), ms_title.strip(), "\n".join(out)


# ---------------------------------------------------------------- front matter (title block + intro boxes)
def split_front(body: str) -> tuple[str, str]:
    """The paragraphs before the first heading: 'Target' / 'Facts' (scope box) and the italic 'Generated' note (small print)."""
    m = re.search(r"\\(?:section|subsection)\*\{", body)
    head, rest = (body[:m.start()], body[m.start():]) if m else (body, "")
    paras = [p for p in re.split(r"\n\s*\n", head) if p.strip()]
    scope = [p for p in paras if p.lstrip().startswith("\\textbf{Target")]
    note = [p for p in paras if p.lstrip().startswith("\\emph{Generated")]
    other = [p for p in paras if p not in scope and p not in note]
    box = ""
    if scope:
        box += "\\begin{scope}\n" + "\n\n".join(scope) + "\n\\end{scope}\n"
    if note:
        box += "{\\footnotesize\\color{mkgrey}" + "\n\n".join(note) + "}\\par\n"
    return box + "\n\n".join(other), rest


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,left=2.3cm,right=2.3cm,top=2.5cm,bottom=2.4cm,headheight=14pt,headsep=0.7cm]{geometry}
\usepackage{fontspec}
\setmainfont{LibertinusSerif}[Extension=.otf,UprightFont=*-Regular,BoldFont=*-Bold,ItalicFont=*-Italic,BoldItalicFont=*-BoldItalic]
\setsansfont{LibertinusSans}[Extension=.otf,UprightFont=*-Regular,BoldFont=*-Bold,ItalicFont=*-Italic]
\setmonofont{DejaVu Sans Mono}[Scale=0.84]
\newfontfamily\symfont{DejaVu Sans}
\usepackage{amsmath,mathtools}
\usepackage{unicode-math}
\setmathfont{LibertinusMath-Regular.otf}
\usepackage{booktabs,array,longtable,ragged2e,xcolor,fancyhdr,lastpage,enumitem,titlesec,needspace,fvextra,microtype,etoolbox}
\usepackage[most]{tcolorbox}
\usepackage[hidelinks,unicode]{hyperref}
\tracinglostchars=2
\tolerance=2500 \emergencystretch=3em \hbadness=10000 \hfuzz=0pt
\relpenalty=0 \binoppenalty=0 \clubpenalty=10000 \widowpenalty=10000 \displaywidowpenalty=10000
\raggedbottom \setlength{\parindent}{0pt} \setlength{\parskip}{4.5pt plus 1pt} \linespread{1.05}
\definecolor{mkteal}{HTML}{%(teal)s}\definecolor{mkink}{HTML}{%(ink)s}\definecolor{mkgrey}{HTML}{%(grey)s}
\definecolor{rule}{HTML}{%(rule)s}\definecolor{mktint}{HTML}{%(tint)s}
\definecolor{sevmajor}{HTML}{%(major)s}\definecolor{sevminor}{HTML}{%(minor)s}
\definecolor{stok}{HTML}{%(ok)s}\definecolor{stpartial}{HTML}{%(partial)s}\definecolor{strejected}{HTML}{%(rejected)s}
\definecolor{stproposed}{HTML}{%(ok)s}
\color{mkink}
\titleformat{\section}{\needspace{6\baselineskip}\raggedright\sffamily\Large\bfseries\color{mkteal}}{}{0pt}{}[{\color{rule}\titlerule}]
\titleformat{\subsection}{\needspace{5\baselineskip}\raggedright\sffamily\fontsize{11.5}{14}\selectfont\bfseries\color{mkteal}}{}{0pt}{}
\titleformat{\subsubsection}{\needspace{4\baselineskip}\raggedright\sffamily\normalsize\bfseries\color{mkink}}{}{0pt}{}
\titleformat{\paragraph}[runin]{\needspace{3\baselineskip}\bfseries\color{mkink}}{}{0pt}{}
\titlespacing*{\section}{0pt}{16pt}{8pt}\titlespacing*{\subsection}{0pt}{14pt}{5pt}\titlespacing*{\subsubsection}{0pt}{10pt}{3pt}
\setlist{itemsep=2pt,topsep=3pt,parsep=2pt,leftmargin=1.6em}
\setlength{\LTpre}{6pt}\setlength{\LTpost}{6pt}
\newtcolorbox{snip}[2]{breakable,enhanced,colback=#1!5!white,colframe=#1,boxrule=0pt,leftrule=2.2pt,toprule=0pt,bottomrule=0pt,
  rightrule=0pt,arc=0pt,left=7pt,right=6pt,top=4pt,bottom=4pt,before skip=7pt,after skip=3pt,
  title={\sffamily\scriptsize\bfseries\MakeUppercase{#2}},coltitle=#1,colbacktitle=#1!5!white,attach title to upper={\par\smallskip},
  fonttitle=\sffamily\scriptsize\bfseries,fontupper=\RaggedRight\small}
\newtcolorbox{scope}{breakable,enhanced,colback=mktint,colframe=rule,boxrule=0.5pt,arc=2pt,left=8pt,right=8pt,top=5pt,bottom=5pt,
  before skip=8pt,after skip=6pt,fontupper=\small}
\newtcolorbox{mkquote}{breakable,enhanced,colback=white,colframe=rule,boxrule=0pt,leftrule=1.5pt,toprule=0pt,bottomrule=0pt,
  rightrule=0pt,arc=0pt,left=9pt,right=2pt,top=1pt,bottom=1pt,before skip=5pt,after skip=5pt,fontupper=\itshape}
\fancypagestyle{mk}{\fancyhf{}\renewcommand{\headrulewidth}{0.4pt}\renewcommand{\headrule}{\hbox to\headwidth{\color{rule}\leaders\hrule height \headrulewidth\hfill}}
  \fancyhead[L]{\sffamily\scriptsize\color{mkgrey}%(hl)s}\fancyhead[R]{\sffamily\scriptsize\color{mkgrey}%(hr)s}
  \fancyfoot[L]{\sffamily\scriptsize\color{mkgrey}%(fl)s}\fancyfoot[R]{\sffamily\scriptsize\color{mkgrey}Page \thepage\ of \pageref{LastPage}}}
\pagestyle{mk}
\begin{document}
\thispagestyle{mk}
{\raggedright\sffamily\bfseries\fontsize{21}{25}\selectfont\color{mkteal}%(title)s\par}
\vspace{3pt}{\raggedright\itshape\large %(subtitle)s\par}
\vspace{3pt}{\sffamily\scriptsize\color{mkgrey}%(meta)s\par}
\vspace{2pt}{\color{mkteal}\rule{\linewidth}{1.1pt}}\par
"""


def _short(s: str, n: int = 70) -> str:
    return s if len(s) <= n else s[:n - 1].rsplit(" ", 1)[0] + "…"


def render_tex(md: str, job: Path | None = None, md_path: Path | None = None) -> str:
    import datetime
    status = ledger_status(job)
    doc_title, ms_title, body = body_tex(md, status)
    front, rest = split_front(body)
    run = job.name if job else (md_path.parent.name if md_path else "")
    date = datetime.date.fromtimestamp(md_path.stat().st_mtime).isoformat() if md_path and md_path.exists() else ""
    hl = inline(_short(ms_title or doc_title))
    hr = "Run " + inline(run) + (" · " + date if date else "")
    fl = "MK\\_paper\\_review · " + inline(doc_title) + " · local models only"
    meta = "Run %s · generated %s · produced on this machine, nothing left it" % (inline(run), date)
    pre = PREAMBLE % dict(PALETTE, hl=hl, hr=hr, fl=fl, title=inline(doc_title), subtitle=inline(ms_title), meta=meta)
    return pre + front + "\n" + rest + "\n\\end{document}\n"


def tectonic_bin() -> str:
    """tectonic from PATH, else ~/.local/bin/tectonic."""
    import shutil
    return shutil.which("tectonic") or str(Path.home() / ".local/bin/tectonic")


def compile_tex(tex: Path, offline: bool = True) -> dict:
    """Compile with tectonic. Offline by default (--only-cached): no request leaves the machine."""
    cmd = [tectonic_bin(), "-X", "compile", "--keep-logs"] + (["--only-cached"] if offline else []) + [tex.name]
    r = subprocess.run(cmd, cwd=tex.parent, capture_output=True, text=True, timeout=900)
    from pipeline.pdf_qc import log_defects, summarize
    pdf, log = tex.with_suffix(".pdf"), tex.with_suffix(".log")
    res = {"returncode": r.returncode, "stderr_tail": r.stderr[-1500:]}
    if pdf.exists() and r.returncode == 0:
        res.update(summarize(pdf, log))
        res["log_errors"] = log_defects(log.read_text(errors="replace"))["errors"] if log.exists() else []
    return res


def md_to_tex(md: str, job: Path | None = None) -> str:
    return render_tex(md, job)


def job_of(md_path: Path) -> Path | None:
    """<job>/deliverables/2_sources_md_tex/<doc>.md -> <job>"""
    p = md_path.resolve()
    return p.parents[2] if p.parent.name == "2_sources_md_tex" else None


def render(md_path: Path, job: Path | None = None, qc_dir: Path | None = None) -> dict:
    """<doc>.md -> <doc>.tex + <doc>.pdf next to it; QC numbers and the LaTeX log go to qc_dir (default: next to the md)."""
    job = job or job_of(md_path)
    tex = md_path.with_suffix(".tex")
    tex.write_text(render_tex(md_path.read_text(), job, md_path))
    res = compile_tex(tex)
    qc = qc_dir or md_path.parent
    qc.mkdir(parents=True, exist_ok=True)
    (qc / f"{md_path.stem}.qc.json").write_text(json.dumps(res, indent=1))
    if tex.with_suffix(".log").exists():
        (qc / f"{md_path.stem}.log").write_text(tex.with_suffix(".log").read_text(errors="replace"))
    for ext in (".log", ".aux", ".out"):
        tex.with_suffix(ext).unlink(missing_ok=True)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("md", type=Path)
    ap.add_argument("--job", type=Path)
    a = ap.parse_args()
    print(json.dumps(render(a.md, a.job), indent=1))
