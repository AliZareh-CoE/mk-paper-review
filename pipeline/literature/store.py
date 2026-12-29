"""Shared paper store: a paper downloaded once is not downloaded again by a later job.

Configuration (never from a job spec or an upload): config/paper_store.json {"root": "...", "share_restricted": false};
MKPR_PAPER_STORE overrides the root, MKPR_PAPER_STORE_CONFIG names another config file. No root, or a root that does not
exist (disk not mounted): no store, and every job downloads for itself as before.

Layout under the root:
  blobs/<2 hex>/<sha256>                      the file, named by its content
  index/<sha256 of key>/<sha256>-<owner>.json one record per key and owner: source URL, licence, date
  quarantine/                                 copies of damaged files, for inspection
  locks/, tmp/
Nothing is edited in place: every file is written under tmp/, synced and renamed, the blob before its records, so a crash
leaves at most an unused file. Reads are checked against the sha256; a damaged blob is a miss and the next fetch replaces it.

Licence rule: only open-licence records are served to other jobs. The rest is served to the job that fetched it, unless
share_restricted is on. The rule is enforced here, not by file permissions: anyone who can read the root can read the files.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPEN_LICENCES = {"cc0", "pd", "public-domain", "cc-by", "cc-by-sa"}     # reuse allowed for any purpose; NC and ND are not listed
MIN_TITLE = 20                                                          # "Introduction" does not identify a paper


def norm(s: str) -> str:
    """As resolve_refs.norm, but every alphabet counts: there κ-μ and α-μ fading give the same title."""
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


def keys(*, doi: str | None = None, arxiv: str | None = None, title: str | None = None) -> list[str]:
    t = norm(title or "")
    return ([f"doi:{doi.strip().lower()}"] if doi else []) + ([f"arxiv:{arxiv}"] if arxiv else []) + (
        [f"title:{t}"] if len(t) >= MIN_TITLE else [])


def spec_key(ref: str, spec: tuple[str, str, str]) -> str:
    """A 3GPP specification: one document per cited version, release or year (library.pick_version chooses by these)."""
    v = re.search(r"\b[Vv](\d+\.\d+\.\d+)\b", ref)
    r = re.search(r"\bRel(?:ease)?\W{0,2}(\d{1,2})\b", ref, re.I)
    years = re.findall(r"\b(?:19|20)\d\d\b", ref)
    if v:
        which = f"v{v.group(1)}"
    elif r:
        which = f"rel{r.group(1)}"
    elif years:
        which = f"year{max(years)}"
    else:
        which = "newest"
    return f"spec:{''.join(spec)}|{which}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class PaperStore:
    def __init__(self, root: Path, share_restricted: bool = False):
        self.root, self.share_restricted = Path(root), share_restricted

    @classmethod
    def configured(cls) -> PaperStore | None:
        path = Path(os.environ.get("MKPR_PAPER_STORE_CONFIG") or ROOT / "config" / "paper_store.json")
        try:
            cfg = json.loads(path.read_text()) if path.exists() else {}
        except (OSError, ValueError) as e:
            print(f"paper store: unreadable config {path}: {e}")
            cfg = {}
        root = os.environ.get("MKPR_PAPER_STORE") or cfg.get("root")
        if not root:
            return None
        if not Path(root).is_dir():
            print(f"paper store: {root} is not there (disk not mounted?); this job downloads for itself")
            return None
        return cls(Path(root), cfg.get("share_restricted") is True)

    def _mkdir(self, d: Path) -> None:
        """Group-writable whatever the umask is: jobs of other users add to the same directories."""
        if d != self.root and not d.is_dir():
            self._mkdir(d.parent)
            d.mkdir(exist_ok=True)
            with contextlib.suppress(OSError):
                d.chmod(0o2770)

    def _write(self, path: Path, data: bytes) -> None:
        tmpdir = self.root / "tmp"
        self._mkdir(tmpdir)
        self._mkdir(path.parent)
        fd, tmp = tempfile.mkstemp(dir=tmpdir)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            os.fchmod(f.fileno(), 0o660)          # mkstemp gives 0600; other users of the store are in its group
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _blob(self, sha: str) -> Path:
        return self.root / "blobs" / sha[:2] / sha

    def _index(self, key: str) -> Path:
        return self.root / "index" / _sha(key.encode())

    def _read(self, sha: str) -> bytes | None:
        """The blob if it still has its sha256. A damaged one is copied to quarantine/ and left for put() to replace."""
        try:
            data = self._blob(sha).read_bytes()
        except FileNotFoundError:
            return None
        if _sha(data) == sha:
            return data
        print(f"paper store: {sha[:12]} is damaged; fetching again")
        self._write(self.root / "quarantine" / f"{sha}-{_sha(data)[:12]}", data)
        return None

    def get(self, wanted: list[str], owner: str, *, year: int | None = None, named_in: str | None = None) -> tuple[dict, bytes] | None:
        """The first stored copy this owner may use, by key in the order given. A title or arXiv match between two
        different DOIs, arXiv ids or (title) years is two different papers. `named_in`: a reference string that must
        contain the stored title, for an id that only the manuscript states."""
        ids = dict(k.split(":", 1) for k in wanted)
        for key in wanted:
            for path in sorted(self._index(key).glob("*.json")):
                try:
                    rec = json.loads(path.read_text())
                    sha, mine = rec["sha256"], rec["owner"] == owner
                    open_ = rec.get("licence") in OPEN_LICENCES
                except (OSError, ValueError, KeyError):
                    continue
                if not (mine or open_ or self.share_restricted):
                    continue
                kind = key.split(":", 1)[0]
                if kind in ("title", "arxiv") and any(ids.get(k) and rec.get(k) and ids[k] != str(rec[k]).lower() for k in ("doi", "arxiv")):
                    continue
                if kind == "title" and year and rec.get("year") and year != rec["year"]:
                    continue
                if named_in is not None and not (rec.get("title") and f" {norm(rec['title'])} " in f" {norm(named_in)} "):
                    continue
                data = self._read(sha)
                if data is not None:
                    return rec, data
        return None

    def put(self, data: bytes, under: list[str], owner: str, **meta) -> None:
        sha = _sha(data)
        if self._read(sha) is None:
            self._write(self._blob(sha), data)
        rec = {**meta, "sha256": sha, "owner": owner, "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        for k in ("doi", "arxiv"):
            rec[k] = next((x.split(":", 1)[1] for x in under if x.startswith(k + ":")), None)
        name = f"{sha}-{_sha(f'{owner} {meta.get("url")}'.encode())[:12]}.json"
        for key in under:
            self._write(self._index(key) / name, json.dumps(rec, ensure_ascii=False).encode())

    @contextlib.contextmanager
    def lock(self, key: str):
        """One fetch per paper at a time, so that jobs running together download it once. The kernel releases it if a
        process dies. A file system without locks only costs a duplicate download."""
        f = None
        try:
            self._mkdir(self.root / "locks")
            f = os.fdopen(os.open(self.root / "locks" / _sha(key.encode()), os.O_RDWR | os.O_CREAT, 0o660), "r+")
            with contextlib.suppress(OSError):    # only the creator may, and only the creator needs to
                os.fchmod(f.fileno(), 0o660)
            fcntl.flock(f, fcntl.LOCK_EX)
        except OSError as e:
            print(f"paper store: no lock ({e})")
        try:
            yield
        finally:
            if f:
                f.close()
