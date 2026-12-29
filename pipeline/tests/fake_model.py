"""A scripted stand-in for the model, plus synthetic manuscripts. FAULT=<role>:<kind> injects faults."""
import json
import os
import re
from pathlib import Path

import pymupdf

from pipeline import model_client as M

QUOTE = "The proposed estimator reduces the error by 40 percent"
FONT = "/usr/share/fonts/TTF/DejaVuSans.ttf"


def pdf(path: Path, pages=2, extra="", refs=True, turkish=False, hidden="", scan=False, scraps=False,
        ref="[1] A. Author, A baseline estimator, Journal of Tests, 2020.") -> Path:
    doc = pymupdf.open()
    font = next((p for p in (FONT, "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if Path(p).is_file()), None)
    for n in range(pages):
        page = doc.new_page()
        if scan:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 140)); pix.clear_with(200)
            page.insert_image(page.rect, pixmap=pix)
            continue
        body = [f"A Synthetic Estimator Study, page {n + 1}", "Abstract", f"{QUOTE} compared with the baseline [1].",
                "We evaluate the method on simulated data with 100 trials and report the mean error."]
        body += [f"Section {n + 1}.{i}: the experiment number {i} uses a window of {i + 3} samples and is described in detail here." for i in range(12)]
        if turkish:
            body = ["Türkçe Bir Kestirim Çalışması", "Özet", f"{QUOTE} [1]."] + [
                f"Bölüm {i}: önerilen yöntem, gürültülü ölçümlerde şaşırtıcı ölçüde düşük hata üretmiştir ve ayrıntılar aşağıdadır." for i in range(14)]
        if extra and n == 0:
            body.append(extra)
        if refs and n == pages - 1:
            body += ["References", ref]
        kw = {"fontname": "dv", "fontfile": font} if font else {}
        assert page.insert_textbox(pymupdf.Rect(50, 50, 545, 800), "\n".join(body), fontsize=9, **kw) >= 0
        if hidden and n == 0:
            page.insert_text((60, 815), hidden, fontsize=6, color=(1, 1, 1))
        if scraps and n == 0:          # two white scraps far apart: their union covers the page
            page.insert_text((20, 20), "scrapone", fontsize=8, color=(1, 1, 1))
            page.insert_text((540, 830), "scraptwo", fontsize=8, color=(1, 1, 1))
    doc.save(path)
    return path


def report(issues=True):
    return {"assessment": "fine", "strengths": [], "wrong_criticisms": [], "issues": [{
        "title": "Error reduction claim lacks an interval", "severity": "major", "location": "Abstract, page 1", "current": QUOTE,
        "problem": "No confidence interval is given.", "evidence": "Abstract.", "fix": "Report an interval.", "proposed": QUOTE + " (95% CI)",
        "check": {"code": "print('gain =', 40)", "expect": {"gain": 40}}}] if issues else []}


class Fake:
    vendor = "TestVendor"

    def __init__(self):
        self.calls = []
        self.fault = os.environ.get("FAULT", "")
        self.issues = os.environ.get("NO_ISSUES") != "1"

    def __call__(self, role, system, prompt, cwd):
        self.calls.append((role, prompt))
        stop = "end_turn"
        target, _, kind = self.fault.partition(":")
        kind, _, times = kind.partition("*")
        if target == role and sum(r == role for r, _ in self.calls) <= int(times or 999):
            if kind == "error":
                raise M.ModelError("boom")
            if kind == "timeout":
                raise M.Transient("timed out")
            if kind == "quota":
                raise M.Quota("usage limit reached")
            if kind == "die":
                os._exit(9)
            if kind == "truncated":
                stop = "max_tokens"
            if kind == "refusal":
                stop = "refusal"
            if kind == "badjson":
                return {"text": '{"issues": [ {"title": ', "stop_reason": stop, "model": "fake-1"}
        if role == "seat":
            text = json.dumps(report(self.issues))
        elif role == "adjudicate":
            ids = re.findall(r"=== ISSUE id=(\S+) ===", prompt)
            text = json.dumps({i: {"verdict": "VALID", "reason": "ok", "quote": QUOTE} for i in ids})
        elif role == "merge":
            ids = re.findall(r"(?m)^(c\d+):", prompt)
            text = json.dumps([[i] for i in ids])
        elif role == "citation":
            text = json.dumps({"verdict": "SUPPORTED", "why": "the cited paper says so"})
        else:
            text = "The manuscript studies an estimator and reports a lower error."
        return {"text": text, "stop_reason": stop, "model": "fake-1", "usage": {}}
