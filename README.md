# MK paper review: unattended manuscript review driver

One program takes a manuscript (PDF, or LaTeX source) through a multi-reviewer, pre-submission review and writes a report
package. A person should read every report: a finished run is not proof that the findings are right.

```
python -m pipeline.driver run   SPEC.json     # one job
python -m pipeline.driver batch SPECS.json    # a JSON list of specs, one process each, restarted after a crash
```

## Licence

MIT, see `LICENSE` (Copyright (c) 2026 Ali Zareh). Third-party licences are listed at the end.

## Privacy: the manuscript leaves your machine

The reviewers are a cloud model. The driver refuses a job unless `"local_only": "off"` is stated, which records that you have
consent to send the manuscript text to the model vendor. Do not use it on manuscripts you may not share.

## What you must supply

| Feature | Needs | Required? |
|---|---|---|
| Reviewers, second reader, merge, citation check, writer | The `claude` command-line tool, installed and logged in with your own account or API key. Calls are billed to you. | Yes |
| Reference look-up and venue suggestions | Network access to public bibliographic services (Crossref, OpenAlex, arXiv and publisher pages) | No: set `"offline": true` |
| Full text and higher rate limits from publisher APIs | Your own keys in `.env` (see `.env.example`) | No |
| Wider prior-art search (`"literature": "search"`) | A literature judge: hosted (`TYPESAFE_API_KEY`) or a local OpenAI-compatible server (`MKPR_JUDGE_URL`) | No |
| Shared store of downloaded papers | A directory named in `config/paper_store.json` (`root`) or `MKPR_PAPER_STORE` | No: empty means off |

To call a model API directly instead of the CLI, set `MKPR_CLIENT=module:callable`. The callable returns a client with the
call signature of `ClaudeCLI` in `pipeline/model_client.py`. Model names are the defaults in that class; edit them there.

The wider prior-art search and both judge routes are **not verified in this package**: no run here reached a judge. The
local judge server is not included. The search works only when the job folder is under `./jobs`.

## Requirements

- **Linux.** The driver uses `fcntl` locks and the `bubblewrap` sandbox.
- **Python 3.14** (tested). Other versions are untested. Packages are pinned in `requirements.txt`.
- **System tools:** `bwrap` (bubblewrap, with unprivileged user namespaces allowed), `prlimit`, `pdftotext`, `pdfinfo`,
  `pdffonts`, `pdftoppm` (poppler-utils), `fc-list` (fontconfig), `git` (optional), and the `claude` CLI (tested with 2.1).
- **TeX Live:** `xelatex` and `pdflatex`; packages `amsmath`, `mathtools`, `unicode-math`, `fontspec`, `geometry`,
  `booktabs`, `array`, `longtable`, `ragged2e`, `xcolor`, `fancyhdr`, `lastpage`, `enumitem`, `titlesec`, `needspace`,
  `fvextra`, `microtype`, `etoolbox`, `hyperref`, `tcolorbox`, `libertinus-fonts`, `libertinus-otf`, plus `natbib` for the
  tests. `tectonic` is optional.
- **System fonts:** DejaVu (Sans, Serif, Sans Mono, Math TeX Gyre).

## Setup

```
python3.14 -m venv .venv            # must be .venv in this folder: the reviewers' check scripts run with it
.venv/bin/pip install -r requirements.txt
cp .env.example .env && chmod 600 .env      # optional keys
claude                               # log in once, then exit
```

`third_party/JevRev` is used from source. The driver needs it on the path, so export this before running:

```
export PYTHONPATH="$PWD:$PWD/third_party/JevRev"
```

## Run one paper

The example is a short synthetic manuscript with deliberate errors, written for this package.

```
.venv/bin/python -m pipeline.driver run example/spec.json
```

Spec keys (relative paths are relative to this folder):

| Key | Meaning |
|---|---|
| `local_only` | must be `"off"` (consent, see above); the brief must not say otherwise |
| `pdf` | the manuscript PDF. Leave out to build it from `latex` |
| `latex`, `main` | source folder or archive, and its main file |
| `brief` | a text file with directions for the reviewers |
| `venue` | target journal or conference |
| `papers` | folder with full texts of cited papers, named `ref<N>.txt` |
| `slug`, `jobs_root` | job folder name and parent (default `./jobs`) |
| `offline` | `true`: no bibliographic look-ups |
| `literature` | `"search"` runs the wider prior-art search |

A new input needs a new `slug`. Running the same spec again resumes the job and reuses the cached model answers.

## Outputs and end states

Everything is in `jobs/<slug>/`. `OUTCOME.json` holds the end state, the reason and the path of the report package.

| State | Meaning | Exit code of `run` |
|---|---|---|
| `PUBLISHED` | every stage ran and the closing gate passed | 0 |
| `PUBLISHED_DEGRADED` | a report was written; the missing parts are listed on page 1 and in `reason` | 0 |
| `REJECTED` | the input was refused (no consent, scanned or oversized PDF, hidden instructions, unsafe LaTeX) | 1 |
| `FAILED` | the job could not finish; `reason` says why | 1 |

`batch` exits 0 and prints one line per job: read the states, not the exit code. Also useful: `calls.jsonl` (model calls and
token use), `RUN_STATE.json` (stages done), `answers/` (cached answers), `FINAL_GATE.json`.

Re-check a finished package: `.venv/bin/python tools/mk_review_gate.py final --package <package folder>`

## Tests

```
export PYTHONPATH="$PWD:$PWD/third_party/JevRev"
.venv/bin/python -m pytest pipeline/tests tools/tests localjev/tests
```

The tests use a scripted stand-in for the model and need no network or key. They do need TeX, `bwrap` and the fonts.

### Results on 2026-12-26

Run from an unzipped copy in an empty folder, with a new virtual environment built from `requirements.txt` only, on one
Linux machine (Python 3.14, TeX Live 2026, bubblewrap 0.13):

- **Tests: 450 passed, 0 failed, 12 skipped** (about 7 minutes).
  - 9 skips: sample files that are not shipped (hidden-instruction specimens and a development paper).
  - 3 skips: `tools/tests/test_injection_scan.py` did not find DejaVuSans at the path it looks for.
  So the hidden-text scanner is **not fully tested** by this package.
- Tests for modules that are not shipped, and tests that depended on text from real manuscripts, were removed. Some other
  test strings were replaced with invented words, so a few read oddly. The pass count is therefore
  not comparable with the sender's full suite.
- **Example job with the live model:** run twice on this code, both `PUBLISHED_DEGRADED` (reason: `no wider prior-art search
  was run`, expected because the example does not ask for it), about 5 minutes and 13 model calls each. The last run used
  about 53,000 input and 63,000 output tokens and reported 18 issues; the first reported 20. Both marked citation [1]
  `CONTRADICTED` and found the four planted errors: the 40% claim against the table, the variance against the standard
  deviation, the biased estimator called unbiased, and the misquoted note. One example is not a measure of accuracy.

## Known limits

- **Accuracy has not been established.** There is no held-out benchmark of how many real errors it finds or how many false
  ones it raises. Treat findings as leads to check.
- `PUBLISHED` and a passed closing gate check form, not truth. Some explanatory text in the report is fixed wording written
  for an earlier setup; check claims in the report about which readers or checks ran.
- Matching a reference to a downloaded paper by title can pick the wrong paper. An identity check guards the citation
  verdicts, but it is not complete.
- The DOI pattern used in some places stops at `(`, so it can cut DOIs that contain parentheses.
- Citations get a verdict only when the full text is at hand; the rest are `UNCHECKED`.
- **Seen in the example run:** the report says the cited works were "not downloaded, read or verified" whenever the wider
  literature search did not run, even though citation [1] had been checked against the supplied full text. Read
  `citation_verdicts.json` for what was really checked.
- **Seen in the example run:** the report says `Target. not given in the BRIEF` although the spec named a venue.
- A scanned PDF without a text layer is rejected. Limits: 50 MB, 150 pages.
- The report deliberately names no AI model or vendor. Tell your readers how it was produced.
- Parts of the code serve an earlier local-model mode (for example `pipeline/council.py`, `localjev/`). Comments there may
  mention tools that are not included. That mode has no launcher here and is unsupported.

## Third-party components

| Component | Where | Licence |
|---|---|---|
| JevRev 0.3.0 | `third_party/JevRev` (vendored source) | MIT; keep `third_party/JevRev/LICENSE` with its copyright line |
| PyMuPDF | pip | **AGPL-3.0** or a commercial licence from its vendor. Check this before distributing or serving the software |
| httpx, httpcore, idna | pip | BSD-3-Clause |
| h11, anyio, PyYAML, pytest, pluggy, iniconfig, openpyxl, et_xmlfile | pip | MIT |
| certifi | pip | MPL-2.0 |
| pillow | pip | MIT-CMU (HPND) |
| pypdf, numpy, scipy, sympy, mpmath, packaging, Pygments | pip | BSD (packaging: Apache-2.0 or BSD) |
| typing_extensions | pip | PSF |
| typesafe-sdk and other packages in `requirements.txt` | pip | not checked: see each package's metadata |
| TeX Live, poppler, bubblewrap, DejaVu and Libertinus fonts, `claude` CLI | system | their own terms; not redistributed here |

These labels were not audited against every installed version.
