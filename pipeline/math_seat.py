"""Math seat v2 (S3): paper as a fixed prefix, equations reviewed in blocks, budget-forced answers.

Why: one request over 66 equations spent the whole 16k-token budget thinking and never
answered; GLM-5.3's chat template always opens <think> and has no switch. So each block runs in two
phases on llama-server's raw /completion endpoint:
  1. think: prompt + "<think>"-opened turn, n_predict = budget, stop at "</think>"
  2. answer: the same prompt + the trace + "</think>" — the model must now write the JSON
A truncated trace still yields an answer ("budget forcing"). Phase 2 extends phase 1's tokens
exactly, and every block shares the paper prefix, so llama.cpp prompt caching can reuse both;
`cache_n` is recorded per call to measure whether it does.

usage: python -m pipeline.math_seat <base_url> <manuscript_dir> <out.json> [--block 8] [--budget 6000]
                                   [--only-eq N ...]   (review only the block(s) holding these eqs)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import httpx

INSTRUCTIONS = """You are the MATHEMATICAL RIGOR reviewer on a peer-review council.
You will be given a paper (full text in reading order, and an OCR transcription of every numbered
equation from the rendered page), then asked to check a block of equations. Look for sign errors,
wrong exponents or factors, dimension or index inconsistencies, and contradictions with definitions,
with other equations, or with the text's own derivation. Use any part of the paper as evidence.
Report only errors you can justify from the paper itself. Do not report notation style.

OCR caveat (measured): summation/product limits, sub- and superscript indices are often misread or
dropped by OCR. If a flag rests on such a detail, set "ocr_sensitive": true so it is checked against
the page image before anyone believes it."""

ANSWER_SPEC = """Answer with ONLY a JSON list, no prose:
[{"equation": "<number>", "issue": "<one sentence>", "evidence": "<the equation numbers or text it contradicts>", "confidence": <0..1>, "ocr_sensitive": <true|false>}]
Return [] if you find no errors in this block."""


def paper_prefix(mdir: Path, transcription: str = "glm-ocr") -> tuple[str, list[dict]]:
    """The fixed, cacheable part of the prompt: instructions, equation table, paper text.
    transcription: "glm-ocr" (page OCR) or "latex-source" (`latex_eqs.json` from pipeline.latex_eqs)."""
    eqs = json.loads((mdir / "equations.json").read_text())
    if transcription == "latex-source":
        src = json.loads((mdir / "latex_eqs.json").read_text())
        missing = [str(e["number"]) for e in eqs if str(e["number"]) not in src]
        if missing:
            raise ValueError(f"latex_eqs.json lacks equations {missing}")
        eqs = [{**e, "transcriptions": {"latex-source": src[str(e["number"])]}} for e in eqs]
    san = mdir / "text_order_sanitized.txt"
    text = (san if san.exists() else mdir / "text_order.txt").read_text(errors="replace")
    table = "\n".join(
        f"({e['number']}) " + ((e.get("transcriptions") or {}).get(transcription) or e.get("transcription")
                               or "[no transcription]").replace("\n", " ")
        for e in eqs)
    if transcription == "latex-source":  # the OCR caveat no longer applies
        head = INSTRUCTIONS.split("\n\nOCR caveat")[0].replace(
            "an OCR transcription of every numbered\nequation from the rendered page", "the LaTeX source of every numbered equation")
        return (f"{head}\n\n=== EQUATIONS (LaTeX source) ===\n{table}\n\n"
                f"=== FULL PAPER TEXT (reading order) ===\n{text}\n\n"), eqs
    return (f"{INSTRUCTIONS}\n\n=== EQUATION TRANSCRIPTIONS (OCR) ===\n{table}\n\n"
            f"=== FULL PAPER TEXT (reading order) ===\n{text}\n\n"), eqs


def blocks(numbers: list[str], size: int) -> list[list[str]]:
    return [numbers[i:i + size] for i in range(0, len(numbers), size)]


def question(block: list[str]) -> str:
    return (f"=== YOUR TASK ===\nCheck ONLY equations {', '.join('(' + n + ')' for n in block)}. "
            f"Other equations are context.\n{ANSWER_SPEC}")


def eq_label(x) -> str:
    """'Eq. (17)', '(17)', ' 17 ' -> '17'; keeps appendix labels like 'A.1'."""
    return re.sub(r"^(eq(uation)?\.?)\s*|[()\s]", "", str(x), flags=re.I)


NO_ERROR = re.compile(r"\s*(no (error|internal|inconsistenc|issue|problem)|correct\b|consistent\b|fine\b)", re.I)


def _json_lists(text: str):
    """Every JSON list decodable from some '[' in text (strings may hold brackets, e.g. 'x[n]'),
    retrying with invalid backslash escapes doubled (models write \\' \\( \\alpha inside strings)."""
    dec = json.JSONDecoder()
    for variant in (text, re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', text)):
        found = []
        for i, ch in enumerate(variant):
            if ch != "[":
                continue
            try:
                v, _ = dec.raw_decode(variant, i)
            except json.JSONDecodeError:
                continue
            if isinstance(v, list):
                found.append(v)
        if any(v == [] or any(isinstance(f, dict) for f in v) for v in found):
            return found
    for variant in (text, re.sub(r'\\(?![\\"/bfnrtu])', r'\\\\', text)):   # last resort, after both decodings failed
        salvaged = _salvage(variant)
        if salvaged:
            return [salvaged]
    return []


def _salvage(text: str) -> list[dict] | None:
    """Complete flag objects of a list the answer budget cut off mid-object (exp28 sign_flip-1: the block's answer
    stopped at the token limit inside its last flag, the whole list failed to parse, and a correct flag on the
    planted eq. (9) was dropped in all runs). Only whole objects are kept; the unfinished one is discarded."""
    dec, i = json.JSONDecoder(), text.find("[")
    if i < 0:
        return None
    out, i = [], i + 1
    while True:
        while i < len(text) and text[i] in " \n\r\t,":
            i += 1
        if i >= len(text) or text[i] != "{":
            break
        try:
            v, i = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            break
        if isinstance(v, dict):
            out.append(v)
    return out or None


def parse_flags(text: str, block: list[str]) -> list[dict] | None:
    """Last JSON list of flag objects (or a literal []) in the answer, filtered to the block.
    None = no answer (prose only; an index list like [1] or [k] is not an answer — exp09)."""
    for raw in reversed(_json_lists(text)):
        if raw and not any(isinstance(f, dict) for f in raw):
            continue
        out = []
        for f in raw:
            if not isinstance(f, dict) or "equation" not in f:
                continue
            n = eq_label(f["equation"])
            if NO_ERROR.match(str(f.get("issue", ""))):
                continue  # model listed a checked-and-fine equation as an entry
            if n in block:
                f["equation"] = n
                out.append(f)
        return out
    return None


class Seat:
    def __init__(self, base_url: str, timeout: float = 7200, temperature: float = 0.0, seed: int = 0):
        self.url = base_url.rstrip("/")
        # run 1 greedy (as validated); runs ≥ 2 sampled with their own seed — greedy repeats are byte-identical
        #, so "found in 3 of 3 runs" meant one run counted three times
        self.temperature, self.seed = temperature, seed
        self.http = httpx.Client(timeout=timeout)

    def render(self, user: str) -> str:
        r = self.http.post(f"{self.url}/apply-template", json={"messages": [{"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["prompt"]

    def complete(self, prompt: str, n_predict: int, stop: list[str] | None = None) -> dict:
        r = self.http.post(f"{self.url}/completion", json={
            "prompt": prompt, "n_predict": n_predict, "temperature": self.temperature, "seed": self.seed,
            "cache_prompt": True, "stop": stop or [],
            # render <think>/</think> as text so the stop string can match (llama-server drops special
            # tokens from output unless preserved)
            "preserved_tokens": ["<think>", "</think>"]})
        r.raise_for_status()
        return r.json()

    def review_block(self, prefix: str, block: list[str], budget: int, answer_tokens: int = 3000) -> dict:
        prompt = self.render(prefix + question(block))
        if not prompt.rstrip().endswith("<think>"):
            prompt += "<think>"  # template contract: generation opens a think block
        t0 = time.time()
        think = self.complete(prompt, budget, stop=["</think>"])
        trace = think.get("content", "")
        forced = think.get("stop_type", "limit" if think.get("stopped_limit") else "") == "limit"
        if "</think>" in trace:  # stop string missed but the model closed its thinking and answered
            trace, answer = trace.split("</think>", 1)
            ans = {"content": answer, "timings": None, "tokens_predicted": 0}
        else:
            # open the JSON list ourselves so the answer phase cannot resume reasoning
            ans = self.complete(prompt + trace + "</think>\n[", answer_tokens)
            ans["content"] = "[" + ans.get("content", "")
        flags = parse_flags(ans.get("content", ""), block)
        return {"block": block, "flags": flags, "answer": ans.get("content", ""), "trace": trace,
                "budget_forced": forced, "wall_s": round(time.time() - t0, 1),
                "timings": {"think": think.get("timings"), "answer": ans.get("timings")},
                "tokens": {"think": think.get("tokens_predicted"), "answer": ans.get("tokens_predicted"),
                           "prompt": think.get("tokens_evaluated")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url"); ap.add_argument("mdir", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--block", type=int, default=8); ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--only-eq", nargs="*", default=None)
    ap.add_argument("--transcription", default="glm-ocr", choices=["glm-ocr", "latex-source"])
    ap.add_argument("--run", type=int, default=1, help="run index: 1 = greedy; k ≥ 2 = sampled (T 0.6, seed k)")
    a = ap.parse_args()
    prefix, eqs = paper_prefix(a.mdir, a.transcription)
    todo = blocks([str(e["number"]) for e in eqs], a.block)
    if a.only_eq:
        todo = [b for b in todo if set(b) & set(a.only_eq)]
    seat, results = Seat(a.base_url, temperature=0.0 if a.run <= 1 else 0.6, seed=0 if a.run <= 1 else a.run), []
    for b in todo:
        r = seat.review_block(prefix, b, a.budget)
        results.append(r)
        t = r["timings"]["think"] or {}
        print(f"{a.mdir.parent.name} block {b[0]}-{b[-1]}: flags={None if r['flags'] is None else [f['equation'] for f in r['flags']]}"
              f" forced={r['budget_forced']} cache_n={t.get('cache_n')} prompt_n={t.get('prompt_n')} {r['wall_s']}s", flush=True)
        a.out.write_text(json.dumps({"manuscript": str(a.mdir), "block_size": a.block, "budget": a.budget,
                                     "run": a.run, "temperature": seat.temperature, "seed": seat.seed,
                                     "results": results}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
