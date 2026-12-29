"""Deterministic number/unit lints (numbers seat, code-first; exp16).

L1 direction  — "decreases … from X to Y" with Y > X (or increases with Y < X)
L2 unit kind  — dBm/dBW attached to a ratio quantity (loss, gain, SNR, …) with no absolute-power word
L3 arithmetic — inline "a op b = c" that does not hold
L4 overclaim  — "this result proves …" style claims on empirical evidence
L5 crossref   — the same quantity (shared context words, same unit) stated with two different values

usage: python -m pipeline.number_lints <text_file_or_pdf> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

NUM = r"[-−]?\d+(?:[.,]\d+)?"
DEC = r"(?:decreas|reduc|drop|lower|fall|fell|shrink|diminish|degrad)\w*"
INC = r"(?:increas|rais|grow|grew|improv|boost|extend|enlarg|rise|rose)\w*"
UNIT = r"(%|[A-Za-zµ/]{1,10}(?![A-Za-z]))"  # "seconds", "samples"
FROM_TO = re.compile(rf"\bfrom\s+(?:about\s+|approximately\s+|~\s*)?({NUM})\s*{UNIT}?\s+to\s+(?:about\s+|approximately\s+|~\s*)?({NUM})\s*{UNIT}?", re.I)
RATIO = re.compile(r"\b(loss|losses|gain|gains|SNRs?|SINRs?|SIRs?|ratios?|margins?|attenuation|path\s*loss)\b", re.I)
ABS = re.compile(r"\b(power|transmit\w*|P_|P\s*=|noise\s*floor|sensitivity|EIRP|dBm/Hz)", re.I)
DBM = re.compile(rf"({NUM})\s*(dBm|dBW)\b")
OVERCLAIM = re.compile(r"\b(this|these|those|the|our|such)?\s*(results?|simulations?|figures?|fig\.|table|event|data|"
                       r"numerical\s+results|experiments?|observations?|findings|curves?|this|these)\s+(\S+\s+){0,3}?"
                       r"(proves?|proved|proven|guarantees?|guaranteed|always\s+holds?)\b", re.I)
MATH_CTX = re.compile(r"\b(we\s+prove|theorem|lemma|proof|corollary|proposition)\b", re.I)
ARITH = re.compile(rf"(?<![\w.])({NUM})\s*([+\-−×·*/])\s*({NUM})\s*=\s*({NUM})(?![\w.])")


def _f(s: str) -> float:
    return float(s.replace("−", "-").replace(",", "."))


def sentences(text: str) -> list[str]:
    t = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate line breaks
    t = re.sub(r"\s+", " ", t)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", t) if s.strip()]


def lint_sentence(s: str) -> list[dict]:
    out = []
    for m in FROM_TO.finditer(s):
        before = s[max(0, m.start() - 80): m.start()]
        x, y = _f(m.group(1)), _f(m.group(3))
        if (m.group(2) or "").lower() != (m.group(4) or "").lower() and m.group(2) and m.group(4):
            continue  # different units on the two ends: not comparable
        if bool(m.group(2)) != bool(m.group(4)) and re.match(r"\s*[A-Za-z]{2,}", s[m.end():]):
            continue  # unit only on one end and a word follows the other: units differ or unknown
        if re.search(DEC, before, re.I) and not re.search(INC, before, re.I) and y > x:
            out.append({"lint": "L1_direction", "detail": f"decrease stated, but {x:g} → {y:g} is an increase", "span": m.group(0)})
        elif re.search(INC, before, re.I) and not re.search(DEC, before, re.I) and y < x:
            out.append({"lint": "L1_direction", "detail": f"increase stated, but {x:g} → {y:g} is a decrease", "span": m.group(0)})
    if RATIO.search(s) and not ABS.search(s):
        for m in DBM.finditer(s):
            out.append({"lint": "L2_unit_kind", "detail": f"{m.group(0)} (absolute power unit) in a sentence about "
                        f"'{RATIO.search(s).group(0)}' (a ratio, normally dB)", "span": m.group(0)})
    if not MATH_CTX.search(s):
        # drop inline-maths tokens (no word of ≥ 3 letters) so maths between subject and verb does not hide the
        # subject, and skip purpose clauses ("to prove", "in order to prove")
        s_words = re.sub(r"\b(in\s+order\s+)?to\s+prove\b", "to-show", s, flags=re.I)
        s_words = " ".join(w for w in s_words.split() if re.search(r"[A-Za-z]{3,}", w))
        for m in OVERCLAIM.finditer(s_words):
            if re.search(r"\b(the|its|their|these|our|such)\s+(guarantees?|proofs?)$", m.group(0), re.I):
                continue  # noun use: "revisit the guarantees of …"
            out.append({"lint": "L4_overclaim", "detail": f"'{m.group(0).strip()}': proof/guarantee verb on empirical or "
                        "observational evidence", "span": m.group(0)})
    for m in ARITH.finditer(s):
        a, op, b, c = _f(m.group(1)), m.group(2), _f(m.group(3)), _f(m.group(4))
        v = {"+": a + b, "-": a - b, "−": a - b, "×": a * b, "·": a * b, "*": a * b, "/": a / b if b else float("nan")}[op]
        if not abs(v - c) <= 0.01 * max(1.0, abs(c)):
            out.append({"lint": "L3_arithmetic", "detail": f"{m.group(0)}: left side is {v:g}", "span": m.group(0)})
    return out


STOP = set("the a an of in on at to for and or is are be by with as this that these from than it its we our was were "
           "which when where while into over under between both all each than then also can may will has have".split())
QTY = re.compile(rf"(?<![\w.])({NUM})\s*(%|dB|dBm|Hz|kHz|MHz|GHz|ms|µs|us|km/h|m/s|km|m|samples|symbols|bits)(?![\w])")


def _ctx(words: list[str], i: int, w: int = 8) -> set[str]:
    return {x for x in (re.sub(r"[^a-z]", "", t.lower()) for t in words[max(0, i - w): i] + words[i + 1: i + 1 + w])
            if len(x) >= 3 and x not in STOP}


CONTRAST = [("indoor", "outdoor"), ("uplink", "downlink"), ("train", "test"), ("training", "testing"), ("los", "nlos"),
            ("urban", "rural"), ("static", "dynamic"), ("low", "high"), ("min", "max"), ("minimum", "maximum"),
            ("first", "second"), ("single", "multiple"), ("transmit", "receive")]


def _contrast(a: str, b: str) -> bool:
    wa, wb = set(re.findall(r"[a-z]+", a.lower())), set(re.findall(r"[a-z]+", b.lower()))
    return any((p in wa and q in wb and q not in wa) or (q in wa and p in wb and p not in wa) for p, q in CONTRAST)


def crossref(sents: list[str], jacc: float = 0.5, min_ctx: int = 4) -> list[dict]:
    """L5: two mentions with the same unit, different values and highly similar surrounding words."""
    ms = []
    for si, s in enumerate(sents):
        words = s.split()
        for wi, w in enumerate(words):
            m = QTY.fullmatch(w.strip(",.;:)(")) or (QTY.fullmatch(" ".join(words[wi:wi + 2]).strip(",.;:)(")) if wi + 1 < len(words) else None)
            if m:
                ms.append({"si": si, "value": _f(m.group(1)), "unit": m.group(2), "ctx": _ctx(words, wi), "text": m.group(0)})
    out, seen = [], set()
    for a in range(len(ms)):
        for b in range(a + 1, len(ms)):
            x, y = ms[a], ms[b]
            if x["unit"] != y["unit"] or x["value"] == y["value"] or x["si"] == y["si"]:
                continue
            if len(x["ctx"]) < min_ctx or len(y["ctx"]) < min_ctx:
                continue
            if _contrast(sents[x["si"]], sents[y["si"]]):
                continue  # e.g. indoor vs outdoor configuration: two values are expected
            j = len(x["ctx"] & y["ctx"]) / len(x["ctx"] | y["ctx"])
            if j >= jacc and (x["si"], y["si"]) not in seen:
                seen.add((x["si"], y["si"]))
                out.append({"lint": "L5_crossref", "detail": f"{x['text']} vs {y['text']} in near-identical contexts (Jaccard {j:.2f})",
                            "span": f"{x['text']}|{y['text']}", "sentence_index": y["si"], "sentence": sents[y["si"]][:300],
                            "other_sentence": sents[x["si"]][:300]})
    return out


ABSTRACT = re.compile(r"Abstract\W+(.*?)(?:Index Terms|Keywords|I\.\s+I\s?NTRODUCTION|1\s+Introduction)", re.S | re.I)


def abstract_crossref(text: str) -> list[dict]:
    """L6: a quantity in the abstract restated in the body with a different value (L5 restricted to abstract × body
    pairs: headline numbers matter most and figure labels never sit in an abstract). caught the planted
    abstract "66 %" vs body "33 %"; 0 false alarms on ~70 clean and planted texts of 3 papers; 1/3 abstract plants
    (the other two state numbers the body never repeats)."""
    m = ABSTRACT.search(text)
    if not m:
        return []
    ab, body = sentences(m.group(1)), sentences(text[m.end():])
    al, out = ab + body, []
    for f in crossref(al):
        ia = [i for i, s in enumerate(al) if s == f["other_sentence"] or s[:300] == f["sentence"]]
        if any(i < len(ab) for i in ia) and any(i >= len(ab) for i in ia):
            out.append({**f, "lint": "L6_abstract_vs_body",
                        "detail": f.get("detail", "").replace("in near-identical contexts", "abstract vs body, same context")})
    return out


def lint_text(text: str) -> list[dict]:
    res = []
    sents = sentences(text)
    for i, s in enumerate(sents):
        for f in lint_sentence(s):
            res.append({**f, "sentence_index": i, "sentence": s[:300]})
    # L5 crossref() over all pairs is not in the default set;
    # its abstract × body restriction is
    return res + abstract_crossref(text)


def read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, check=True).stdout
    return path.read_text(errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path); ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    res = lint_text(read(a.path))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for r in res:
        print(f"{r['lint']}: {r['detail']}  ← {r['sentence'][:140]}")


if __name__ == "__main__":
    main()
