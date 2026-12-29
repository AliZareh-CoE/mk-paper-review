"""A source-only upload (2026-12-25): build the job's own copy of it into something that compiles.

The upload itself is never touched and no file's content is ever edited. In the copy: archives are unpacked (safetex.extract, so the
same confinement rules), operating-system junk is dropped, the main file is found, and a file the source asks for under another
spelling (browser " (n)" suffix, letter case, other folder) is copied to the name it is asked for. Every such copy is recorded.
"""
from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from pipeline import safetex

ARCHIVES = (".zip", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz")
DUP = re.compile(r" ?\((\d+)\)(?=\.[^.]+$)")
# command -> extensions TeX adds when the name has none
WANTS = {"input": (".tex",), "include": (".tex",), "includegraphics": (".pdf", ".png", ".jpg", ".jpeg", ".eps"),
         "bibliography": (".bib",), "addbibresource": (".bib",)}
ASKS = re.compile(r"\\(input|include|includegraphics|bibliography|addbibresource)\*?\s*(?:\[[^\]]*\]\s*)?\{([^{}#\\]+)\}")


class NoMain(ValueError):
    pass


def junk(rel: Path) -> bool:
    return "__MACOSX" in rel.parts or rel.name in (".DS_Store", "Thumbs.db") or rel.name.startswith("._")


def files(root: Path) -> list[Path]:
    return sorted(p.relative_to(root) for p in root.rglob("*") if p.is_file())


def code(p: Path) -> str:
    return re.sub(r"(?<!\\)%.*", "", p.read_text(errors="replace"))


def merge(src: Path, dest: Path) -> None:
    """Move src's files into dest; a file already there is kept (an archive never replaces an uploaded file)."""
    for rel in files(src):
        if junk(rel) or (dest / rel).exists():
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src / rel), str(dest / rel))


def unpack(upload: Path, dest: Path) -> Path:
    """The upload (folder or one archive) as a clean folder at dest, archives inside it unpacked one level deep."""
    tmp = dest.with_name(dest.name + ".unpack")
    for d in (dest, tmp):
        if d.exists():
            shutil.rmtree(d)
    dest.mkdir(parents=True)
    if upload.is_dir():
        safetex.check_tree(upload)                  # before anything is copied: no escaping link or special file
        shutil.copytree(upload, dest, dirs_exist_ok=True)
    else:
        merge(safetex.extract(upload, tmp), dest)
        shutil.rmtree(tmp)
    for rel in [r for r in files(dest) if r.name.lower().endswith(ARCHIVES) and not junk(r)]:
        merge(safetex.extract(dest / rel, tmp), (dest / rel).parent)
        shutil.rmtree(tmp)
    for rel in files(dest):
        if junk(rel):
            (dest / rel).unlink()
    return dest


def plain(name: str) -> str:
    return DUP.sub("", name)


def rank(rel: Path) -> tuple:
    """Among several candidates: the latest browser copy, then the shallowest."""
    m = DUP.search(rel.name)
    return (-int(m.group(1)) if m else 0, len(rel.parts), str(rel))


def find_main(root: Path, wanted: str = "") -> Path:
    if wanted and safetex.resolve(root, wanted).is_file():
        return Path(wanted)
    texs = {r: code(root / r) for r in files(root) if r.suffix.lower() in (".tex", ".ltx")}
    pool = [r for r, t in texs.items() if "\\documentclass" in t and "\\begin{document}" in t]
    if not pool:
        raise NoMain("no .tex file with \\documentclass and \\begin{document} in the upload")
    pool = [r for r in pool if Path(plain(r.name)).stem.lower() in ("main", "paper", "manuscript", "ms", "article", "root")] or pool
    top = min(len(r.parts) for r in pool)
    pool = [r for r in pool if len(r.parts) == top]
    if len({plain(r.name).lower() for r in pool}) > 1:       # different documents, not browser copies of one: the longest
        return max(pool, key=lambda r: (len(texs[r]), str(r)))
    return min(pool, key=rank)


def match(root: Path, want: str, exts: tuple) -> Path | None:
    """The one uploaded file that `want` means: same path, else same file name; None when the choice would be a guess between folders."""
    names = [want] if Path(want).suffix.lower() in exts else [want + e for e in exts]
    have = files(root)
    for key, goal in ((lambda r: plain(str(r)).lower(), lambda n: os.path.normpath(n).lower()),
                      (lambda r: plain(r.name).lower(), lambda n: Path(n).name.lower())):
        for n in names:
            hits = sorted((r for r in have if key(r) == goal(n)), key=rank)
            if hits and len({str(r.parent) for r in hits}) == 1:
                return hits[0]
    return None


def _copy(root: Path, have: Path, want: str, aliases: dict) -> None:
    to = safetex.resolve(root, want)
    if to.exists():
        return
    to.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / have, to)
    aliases[want] = str(have)


def resolve_names(base: Path, main: str) -> tuple[str, dict]:
    """(the name to compile the main file under, {asked name: uploaded file}). Only copies; nothing is edited or removed."""
    aliases: dict = {}
    stem = re.sub(r"[^\w.-]+", "_", plain(main)).strip("_") or "main.tex"
    if stem != main:                           # TeX cannot take spaces and brackets in a job name
        shutil.copy2(base / main, base / stem)     # the chosen main wins over an older plain-named copy
        aliases[stem] = main
        main = stem
    todo, seen = [main], set()
    while todo:
        cur = todo.pop()
        if cur in seen or not (base / cur).is_file():
            continue
        seen.add(cur)
        text = code(base / cur)
        graphics = [""] + [d for g in re.findall(r"\\graphicspath\s*\{((?:\{[^{}]*\}\s*)+)\}", text) for d in re.findall(r"\{([^{}]*)\}", g)]
        for m in ASKS.finditer(text):
            cmd = m.group(1)
            exts = WANTS[cmd]
            for want in (m.group(2).split(",") if cmd == "bibliography" else [m.group(2)]):
                want = want.strip().strip('"')
                if not want:
                    continue
                safetex.resolve(base, want)
                named = Path(want).suffix.lower() in exts
                full = want if named else want + exts[0]
                dirs = graphics if cmd == "includegraphics" else [""]
                if not any((base / d / t).is_file() for d in dirs for t in [want] + [want + e for e in exts]):
                    hit = match(base, want, exts)
                    if hit:
                        full = want if named else want + hit.suffix.lower()
                        _copy(base, hit, full, aliases)
                if cmd in ("input", "include"):
                    todo.append(full)
    for rel in files(base):                    # classes, styles and .bbl files are asked for by commands that add the extension
        if DUP.search(rel.name) and rel.suffix.lower() in (".cls", ".sty", ".bst", ".bib", ".bbl"):
            best = min((r for r in files(base) if plain(str(r)) == plain(str(rel))), key=rank)
            _copy(base, best, plain(str(rel)), aliases)
    return main, aliases


def prepare(upload: Path, dest: Path, wanted_main: str = "") -> tuple[Path, str, dict]:
    """(folder to compile in, main file name, the name copies made)."""
    unpack(upload, dest)
    safetex.check_tree(dest)
    found = find_main(dest, wanted_main)
    base = dest / found.parent                 # TeX runs in the main file's folder
    main, aliases = resolve_names(base, found.name)
    return base, main, aliases
