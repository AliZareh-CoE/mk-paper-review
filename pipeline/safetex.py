"""Stranger-supplied LaTeX: nothing is read outside the job root and it compiles only in a sandbox (council 2026-12-25, 4.1)."""
from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

MAX_FILES, MAX_BYTES = 2000, 100 * 1024 * 1024
READERS = re.compile(r"\\(?:input|include|subfile|subfileinclude|import|subimport|InputIfFileExists|verbatiminput|lstinputlisting|includegraphics|"
                     r"bibliography|addbibresource|usepackage|RequirePackage|documentclass|openin\s*\\?\w+\s*=?)\*?\s*(?:\[[^\]]*\]\s*)?(?:\{([^{}]*)\}(?:\{([^{}]*)\})?|([^\s\\{}%]+))")


class UnsafeInput(ValueError):
    pass


class CompileUnavailable(RuntimeError):
    pass


def resolve(root: Path, name: str) -> Path:
    """The file `name` inside root, following symlinks; UnsafeInput if it is absolute or ends up outside."""
    name = name.strip().strip('"')
    if os.path.isabs(name) or name.startswith(("~", "|")):
        raise UnsafeInput(f"file reference leaves the upload: {name!r}")
    base = Path(root).resolve()
    p = (base / name).resolve()
    if not p.is_relative_to(base):
        raise UnsafeInput(f"file reference leaves the upload: {name!r}")
    return p


def check_tree(root: Path) -> None:
    """Refuse escaping symlinks, special files, oversize trees and any file reference that is absolute or climbs out."""
    base, n, size = Path(root).resolve(), 0, 0
    for d, dirs, files in os.walk(base):
        for name in dirs + files:
            p = Path(d) / name
            mode = p.lstat().st_mode
            if stat.S_ISLNK(mode):
                if not p.resolve().is_relative_to(base):
                    raise UnsafeInput(f"symlink leaves the upload: {p.relative_to(base)}")
                continue
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise UnsafeInput(f"special file in the upload: {p.relative_to(base)}")
            n, size = n + 1, size + p.stat().st_size
            if n > MAX_FILES or size > MAX_BYTES:
                raise UnsafeInput("upload exceeds the file-count or size limit")
            if p.suffix.lower() in (".tex", ".sty", ".cls", ".ltx", ".bbl"):
                t = re.sub(r"(?<!\\)%.*", "", p.read_text(errors="replace"))
                for m in READERS.finditer(t):
                    for ref in m.groups():
                        if ref and (ref.strip().startswith(("/", "~", "|")) or ".." in Path(ref.strip().strip('"')).parts):
                            raise UnsafeInput(f"{p.relative_to(base)} reads outside the upload: {ref.strip()!r}")


def extract(archive: Path, dest: Path) -> Path:
    """Unpack a zip or tar upload into dest: regular files and directories only, all inside dest, within the limits."""
    dest.mkdir(parents=True, exist_ok=True)
    base = dest.resolve()
    if zipfile.is_zipfile(archive):
        z = zipfile.ZipFile(archive)
        members = [(i.filename, i.file_size, i.is_dir(), stat.S_ISLNK(i.external_attr >> 16), lambda i=i: z.open(i)) for i in z.infolist()]
    elif tarfile.is_tarfile(archive):
        t = tarfile.open(archive)
        members = [(m.name, m.size, m.isdir(), not (m.isfile() or m.isdir()), lambda m=m: t.extractfile(m)) for m in t.getmembers()]
    else:
        raise UnsafeInput("the LaTeX upload is neither a directory, a zip nor a tar archive")
    if len(members) > MAX_FILES or sum(m[1] for m in members) > MAX_BYTES:
        raise UnsafeInput("archive exceeds the file-count or size limit")
    for name, _, isdir, special, opener in members:
        if special:
            raise UnsafeInput(f"archive holds a link or special file: {name}")
        p = resolve(base, name)
        if isdir:
            p.mkdir(parents=True, exist_ok=True)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        with opener() as src, p.open("wb") as out:
            shutil.copyfileobj(src, out)
    return dest


def compile_sandboxed(root: Path, main: str, work: Path, timeout: int = 180, engine: str = "", strict: bool = True) -> Path:
    """Compile a copy of the upload with no network, no view of other files, and memory/process/CPU/file-size limits.
    The bibliography is built in the same sandbox. strict=False keeps the PDF that TeX still writes after an error."""
    check_tree(root)
    resolve(root, main)
    if not shutil.which("bwrap") or not shutil.which("prlimit"):
        raise CompileUnavailable("bubblewrap is not installed on this machine")
    tex = shutil.which(engine or "xelatex", path="/usr/bin") or shutil.which("pdflatex", path="/usr/bin")
    if not tex:
        raise CompileUnavailable("no TeX engine under /usr/bin")
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(root, work, symlinks=True)
    box = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    for d in ("/usr", "/lib", "/lib64", "/bin", "/etc/texmf", "/etc/fonts", "/var/lib/texmf", "/etc/paperspecs", "/etc/papersize"):
        box += ["--ro-bind-try", d, d]
    var = Path.home() / ".texlive" / "texmf-var"      # where the format files live on machines without system-wide ones
    if var.is_dir():
        box += ["--ro-bind", str(var), str(var), "--setenv", "TEXMFVAR", str(var)]
    own = Path.home() / "texmf"                       # packages added with `tlmgr --usermode`, read-only
    if own.is_dir():
        box += ["--ro-bind", str(own), str(own), "--setenv", "TEXMFHOME", str(own)]
    box += ["--bind", str(work.resolve()), "/work", "--chdir", "/work", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--setenv", "HOME", "/work", "--setenv", "PATH", "/usr/bin:/usr/bin/vendor_perl",
            "prlimit", "--as=4000000000", "--nproc=64", "--fsize=200000000", f"--cpu={timeout}"]

    def sandbox(*cmd):
        return subprocess.run([*box, *cmd], capture_output=True, text=True, errors="replace", timeout=timeout)

    stem = Path(main).stem
    pdf = work / f"{stem}.pdf"
    pdf.unlink(missing_ok=True)                        # a PDF that came with the upload is not this source's output

    def latex():
        r = sandbox(tex, "-no-shell-escape", "-interaction=nonstopmode", *(["-halt-on-error"] if strict else []), main)
        if strict and r.returncode != 0:
            raise RuntimeError("LaTeX did not compile in the sandbox: " + r.stdout[-600:])

    latex()
    aux = work / f"{stem}.aux"
    tool = None
    if (work / f"{stem}.bcf").is_file():
        tool = "/usr/bin/vendor_perl/biber" if Path("/usr/bin/vendor_perl/biber").is_file() else "/usr/bin/biber"
    elif aux.is_file():
        data = re.findall(r"\\bibdata\{([^}]*)\}", aux.read_text(errors="replace"))
        names = [n.strip().removesuffix(".bib") for d in data for n in d.split(",")]
        if data and all((work / f"{n}.bib").is_file() for n in names if n and n != "IEEEabrv"):
            tool = "/usr/bin/bibtex"                    # a supplied .bbl is kept when its .bib is not in the upload
    if tool:
        r = sandbox(tool, stem)
        if strict and r.returncode > 1:
            raise RuntimeError("the bibliography did not build in the sandbox: " + r.stdout[-600:])
        latex()
    latex()
    if not pdf.is_file():
        raise RuntimeError("LaTeX produced no PDF")
    return pdf


def pdf_words(pdf: Path) -> Counter:
    r = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, errors="replace", check=True, timeout=120)
    return Counter(w.lower() for w in re.findall(r"[^\W\d_]{3,}", re.sub(r"-\n", "", r.stdout)))


def agreement(a: Counter, b: Counter) -> float:
    """Smaller of the two coverages of one word multiset by the other."""
    if not a or not b:
        return 0.0
    common = sum((a & b).values())
    return min(common / sum(a.values()), common / sum(b.values()))
