"""Fake downloader for the paper-store tests: an httpx client that never touches the network. It serves one work
(metadata + PDF) and appends every full-text download to $FAKE_HTTP_LOG. MKPR_HTTP=pipeline.tests.fake_library_http:make."""
import os
import time
from pathlib import Path

import httpx

TITLE = "A Study of Shared Paper Stores for Reviews"
DOI = "10.1234/store.1"
PDF_URL = "https://example.org/paper.pdf"
REF = f'[1] A. Author, "{TITLE}," Journal, 2024.'


def work() -> dict:
    loc = {"pdf_url": PDF_URL, "license": os.environ.get("FAKE_LICENSE") or None}
    return {"id": "W1", "title": TITLE, "doi": f"https://doi.org/{DOI}", "publication_year": 2024, "locations": [loc],
            "best_oa_location": loc}


def handler(req: httpx.Request) -> httpx.Response:
    if str(req.url) == PDF_URL:
        with open(os.environ["FAKE_HTTP_LOG"], "a") as f:
            f.write(f"{PDF_URL}\n")
        time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
        return httpx.Response(200, content=Path(os.environ["FAKE_PDF"]).read_bytes())
    if req.url.host == "api.openalex.org":
        return httpx.Response(200, json={"results": [work()]} if req.url.path == "/works" else work())
    if req.url.host == "export.arxiv.org":
        return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"/>')
    return httpx.Response(404)


def make() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))
