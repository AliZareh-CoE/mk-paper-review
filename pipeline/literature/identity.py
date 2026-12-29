"""Is a fetched full text the paper the manuscript cites?

The library matches a reference to a bibliographic record at title similarity >= 0.9 ("Part I" passes for "Part II") and then
downloads from whatever address that record gives. Before a citation is judged against the file, the file itself has to show that
it is the cited paper. Anchor is the reference as the manuscript prints it. When in doubt the answer is no (UNCHECKED), never a
guess: this refuses some right papers (body-only text with no record of its title, a title printed with extra words, an author
name the PDF spells differently).

A publisher API's text does not open like a printed page. There the identity is what the API states for the copy it served:
Elsevier's plain text opens with its own record (DOI, title, authors), and library._ieee writes IEEE Xplore's record above the body.
"""
from __future__ import annotations

import re
import unicodedata

from pipeline.literature.ingest import clean_doi
from pipeline.literature.library import ELSEVIER, IEEE_RECORD, LibraryEntry, spec_of
from pipeline.literature.store import norm
from tools.resolve_refs import QUOTES, title_of

HEAD = 3000                                            # title, authors and DOI of a paper are at its start
ABOUT_ANOTHER = re.compile(r"\b(comments? on|reply to|response to|correction to|corrigendum( to)?|erratum( to)?|retraction( of| to)?)$")
NOT_NAMES = {"and", "et", "al", "eds", "ed", "jr", "sr", "in", "the"}
# ingest.DOI_RE stops at "(", which Elsevier DOIs have: 10.1016/S1053-8119(03)00202-7
DOI_WHOLE = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>\]\}\\,;]+", re.I)
TEX = re.compile(r"\\(?:textit|textbf|textrm|textsc|texttt|textsf|emph|mathrm|mathit|text)(?![a-zA-Z])")
# Elsevier text/plain: address doi:<DOI> <EID> <DOI> <PII> <title>  <journal> … <Surname, Given> …, all on the first line
ELSEVIER_HEAD = re.compile(r"https://api\.elsevier\.com/content/article/\S+ doi:(10\.\S+) 1-s2\.0-\S+ (10\.\S+) \S+ (.+?)  (.*)")


def _compact(s: str) -> str:
    return norm(s).replace(" ", "")                    # survives hyphenation and ligatures


def _cited_title(e: LibraryEntry) -> tuple[str, str] | None:
    """(title as the reference prints it, the text before it, where the authors are)."""
    ref = TEX.sub("", re.sub(r"^\s*\[\d+\]\s*", "", e.reference))
    quoted = title_of(ref)
    if re.search(rf"[{QUOTES}]", ref) and quoted != ref.strip().rstrip(",."):
        return quoted, ref[:ref.find(quoted)]
    if not e.title:
        return None
    # unquoted styles: the resolved title has to stand in the reference as a whole, not as the start of a longer one
    words = [re.escape(w) for w in re.findall(r"[^\W_]+", e.title)]
    m = re.search(r"\b" + r"[\W_]+".join(words) + r"(?=\s*(?:$|[.?!;,](?!\s*part\b)))", ref, re.I) if words else None
    return (m.group(0), ref[:m.start()]) if m else None


def _spec_shown(e: LibraryEntry, head: str) -> bool:
    kind, series, num = spec_of(e.reference)
    if e.fulltext_source != "etsi" or not re.search(rf"\b{kind}\s+1?{series}[ .]?{num}\b", head, re.I):
        return False
    v = re.search(r"\b[Vv](\d+\.\d+\.\d+)\b", e.reference)
    r = re.search(r"\bRel(?:ease)?\W{0,2}(\d{1,2})\b", e.reference, re.I)
    if v:
        return bool(re.search(rf"\bV\s?{re.escape(v.group(1))}\b", head))
    return not r or bool(re.search(rf"\bV\s?{r.group(1)}\.\d+\.\d+\b", head))


def _names(before: str) -> set[str]:
    return {norm(w) for w in re.findall(r"[^\W\d_]{2,}", before) if w[0].isupper()} - NOT_NAMES


def _elsevier_shown(e: LibraryEntry, text: str, mine: str, want: str, names: set[str]) -> bool:
    """DOI asked for and DOI returned are the record's, the returned title is the printed one, a cited author is listed."""
    m = ELSEVIER_HEAD.match(text.split("\n", 1)[0])
    if not m or not mine or (e.fulltext_url or "").lower() != (ELSEVIER + mine).lower():
        return False
    returned, again, title, rest = m.groups()
    rest = unicodedata.normalize("NFKC", rest).casefold()
    return (clean_doi(returned) == mine == clean_doi(again) and _compact(title) == want
            and any(re.search(rf"(?<![^\W_]){re.escape(n)},", rest) for n in names))     # "Surname," as its author list has it


def _ieee_shown(text: str, mine: str, want: str, names: set[str]) -> bool:
    lines = text.split("\n", 4)
    if len(lines) < 4 or lines[0] != IEEE_RECORD:
        return False                                   # the body alone names neither the paper nor its authors
    doi, title, authors = (x.partition(": ")[2] for x in lines[1:4])
    authors = f" {norm(authors)} "
    return bool(mine) and clean_doi(doi) == mine and _compact(title) == want and any(f" {n} " in authors for n in names)


def confirmed(e: LibraryEntry, text: str) -> bool:
    head = re.split(r"(?im)^\s*(?:references|bibliography)\s*$", text[:HEAD])[0]
    if spec_of(e.reference):
        return _spec_shown(e, head)
    cited = _cited_title(e)
    if not cited or len(_compact(cited[0])) < 12:
        return False
    title, before = cited
    # a DOI in the file or in the reference that is not the record's DOI means another paper (arXiv's own DOIs aside)
    stated = {clean_doi(d) for d in DOI_WHOLE.findall(e.reference)}
    mine = clean_doi(e.doi or "")
    if stated and mine and mine not in stated:
        return False
    want, names = _compact(title), _names(before)
    if e.fulltext_source == "elsevier_tdm":
        return _elsevier_shown(e, text, mine, want, names)
    if e.fulltext_source == "ieee_xplore_oa":
        return _ieee_shown(text, mine, want, names)
    printed = {clean_doi(d) for d in DOI_WHOLE.findall(head) if not d.startswith("10.48550/")}
    if printed and not printed & (stated | {mine}):
        return False
    lines = [x.strip() for x in head.splitlines() if x.strip()]
    for i in range(len(lines)):
        for j in range(i, min(i + 5, len(lines))):
            if _compact("".join(lines[i:j + 1])) != want:          # the title on lines of its own, no more and no less
                continue
            if i and ABOUT_ANOTHER.search(norm(lines[i - 1])):
                continue
            if lines[j].endswith(":") or (j + 1 < len(lines) and norm(lines[j + 1]).startswith("part ")):
                continue
            rest = norm(" ".join(lines[:i] + lines[j + 1:]))
            rest = " " + re.sub(r"(?<=[^\W\d_])\d+\b", "", rest) + " "          # "Huang1": the affiliation mark is not the name
            return any(f" {n} " in rest for n in names)            # and one of the cited authors beside it
    return False
