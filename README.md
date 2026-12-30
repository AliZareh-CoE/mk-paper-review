# mk-paper-review

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)
![Platform: Linux](https://img.shields.io/badge/platform-Linux-lightgrey.svg)

An unattended driver for pre-submission manuscript review. It takes a manuscript (PDF or LaTeX source), runs several
independent reviewers, a second reader and a citation check over it, and writes a report package.

A person should read every report. A finished run is not proof that the findings are right.

## Contents

- [Quick start](#quick-start)
- [Privacy](#privacy)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)
- [Configuration](#configuration)
- [Testing](#testing)
- [Known limitations](#known-limitations)
- [Third-party components](#third-party-components)
- [License](#license)

## Quick start

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
export PYTHONPATH="$PWD:$PWD/third_party/JevRev"
.venv/bin/python -m pipeline.driver run example/spec.json
```

The example is a short synthetic manuscript with planted errors. Results are written to `jobs/<slug>/`.

## Privacy

The reviewers are a hosted model, so **the manuscript text leaves your machine**. The driver refuses a job unless its spec
contains `"local_only": "off"`, which records that you have consent to send the text to the model vendor. Do not run it on
manuscripts you are not allowed to share.

## Requirements

**Platform.** Linux. The driver uses `fcntl` locks and the `bubblewrap` sandbox.

**Python.** 3.14 (tested). Other versions are untested. Packages are pinned in `requirements.txt`.

**System tools.**
- `bwrap` (bubblewrap, with unprivileged user namespaces enabled) and `prlimit`
- poppler-utils: `pdftotext`, `pdfinfo`, `pdffonts`, `pdftoppm`
- `fc-list` (fontconfig)
- the `claude` command-line tool (tested with 2.1), logged in with your own account or API key; calls are billed to you
- `git` (optional)

**TeX Live.** `xelatex` and `pdflatex` with these packages: `amsmath`, `mathtools`, `unicode-math`, `fontspec`, `geometry`,
`booktabs`, `array`, `longtable`, `ragged2e`, `xcolor`, `fancyhdr`, `lastpage`, `enumitem`, `titlesec`, `needspace`,
`fvextra`, `microtype`, `etoolbox`, `hyperref`, `tcolorbox`, `libertinus-fonts`, `libertinus-otf`, and `natbib` for the
tests. `tectonic` is optional.

**Fonts.** DejaVu (Sans, Serif, Sans Mono, Math TeX Gyre).

## Installation

```bash
python3.14 -m venv .venv          # the venv must be .venv in this folder: the reviewers' check scripts run with it
.venv/bin/pip install -r requirements.txt
cp .env.example .env && chmod 600 .env    # optional keys
claude                            # log in once, then exit
```

`third_party/JevRev` is used from source and must be on the path:

```bash
export PYTHONPATH="$PWD:$PWD/third_party/JevRev"
```

## Usage

```bash
python -m pipeline.driver run   SPEC.json     # one job
python -m pipeline.driver batch SPECS.json    # a JSON list of specs, one process each, restarted after a crash
```

### Spec keys

Relative paths are relative to the repository folder.

| Key | Meaning |
|---|---|
| `local_only` | Must be `"off"` (consent, see [Privacy](#privacy)). The brief must not say otherwise. |
| `pdf` | The manuscript PDF. Leave out to build it from `latex`. |
| `latex`, `main` | Source folder or archive, and its main file. |
| `brief` | A text file with directions for the reviewers. |
| `venue` | Target journal or conference. |
| `papers` | Folder with full texts of cited papers, named `ref<N>.txt`. |
| `slug`, `jobs_root` | Job folder name and its parent (default `./jobs`). |
| `offline` | `true` disables bibliographic look-ups. |
| `literature` | `"search"` runs the wider prior-art search. |

A new input needs a new `slug`. Running the same spec again resumes the job and reuses the cached model answers.

## Outputs

Everything is written to `jobs/<slug>/`. `OUTCOME.json` holds the end state, the reason and the path of the report package.

| State | Meaning | Exit code of `run` |
|---|---|---|
| `PUBLISHED` | Every stage ran and the closing gate passed. | 0 |
| `PUBLISHED_DEGRADED` | A report was written; the missing parts are listed on page 1 and in `reason`. | 0 |
| `REJECTED` | The input was refused: no consent, scanned or oversized PDF, hidden instructions, or unsafe LaTeX. | 1 |
| `FAILED` | The job could not finish; `reason` says why. | 1 |

`batch` always exits 0 and prints one line per job, so read the states, not the exit code.

Other files in the job folder: `calls.jsonl` (model calls and token use), `RUN_STATE.json` (stages done), `answers/`
(cached answers) and `FINAL_GATE.json`.

To re-check a finished package:

```bash
.venv/bin/python tools/mk_review_gate.py final --package <package folder>
```

## Configuration

| Feature | Needs | Required |
|---|---|---|
| Reviewers, second reader, merge, citation check, writer | The `claude` CLI, installed and logged in | Yes |
| Reference look-up and venue suggestions | Network access to Crossref, OpenAlex, arXiv and publisher pages | No: set `"offline": true` |
| Full text and higher rate limits from publisher APIs | Your own keys in `.env` (see `.env.example`) | No |
| Wider prior-art search (`"literature": "search"`) | A literature judge: hosted (`TYPESAFE_API_KEY`) or a local OpenAI-compatible server (`MKPR_JUDGE_URL`) | No |
| Shared store of downloaded papers | A directory named in `config/paper_store.json` (`root`) or `MKPR_PAPER_STORE` | No: empty means off |

To call a model API directly instead of the CLI, set `MKPR_CLIENT=module:callable`. The callable returns a client with the
call signature of `ClaudeCLI` in `pipeline/model_client.py`. Model names are the defaults in that class.

The wider prior-art search and both judge routes are **not verified**: no run reached a judge. The local judge server is not
included, and the search works only when the job folder is under `./jobs`.

## Testing

```bash
export PYTHONPATH="$PWD:$PWD/third_party/JevRev"
.venv/bin/python -m pytest pipeline/tests tools/tests localjev/tests
```

The tests use a scripted stand-in for the model and need no network or API key. They do need TeX, `bwrap` and the fonts.

**Results, 2026-12-26** (fresh virtual environment from `requirements.txt`; Python 3.14, TeX Live 2026, bubblewrap 0.13):

- 450 passed, 0 failed, 12 skipped, in about 7 minutes.
  - 9 skips: sample files that are not included (hidden-instruction specimens and a development paper).
  - 3 skips: `tools/tests/test_injection_scan.py` did not find DejaVuSans at the path it looks for, so the hidden-text
    scanner is not fully tested.
- Example job with the live model, run twice: both `PUBLISHED_DEGRADED` (no wider prior-art search was requested), about
  5 minutes and 13 model calls each, roughly 53,000 input and 63,000 output tokens. They reported 18 and 20 issues. Both
  marked citation [1] `CONTRADICTED` and found all four planted errors: the 40% claim against the table, the variance
  against the standard deviation, the biased estimator called unbiased, and the misquoted note. One example is not a
  measure of accuracy.

## Known limitations

- **Accuracy has not been established.** There is no held-out benchmark of how many real errors it finds or how many false
  ones it raises. Treat findings as leads to check.
- `PUBLISHED` and a passed closing gate check form, not truth. Some explanatory text in the report is fixed wording written
  for an earlier setup, so check any claim about which readers or checks ran.
- Matching a reference to a downloaded paper by title can pick the wrong paper. An identity check guards the citation
  verdicts, but it is not complete.
- The DOI pattern used in some places stops at `(`, so it can cut DOIs that contain parentheses.
- Citations get a verdict only when the full text is at hand; the rest are `UNCHECKED`.
- When the wider literature search does not run, the report says the cited works were "not downloaded, read or verified",
  even if a citation was checked against supplied full text. `citation_verdicts.json` shows what was actually checked.
- The report can print `Target. not given in the BRIEF` even when the spec names a venue.
- A scanned PDF without a text layer is rejected. Limits: 50 MB and 150 pages.
- The report deliberately names no AI model or vendor. Tell your readers how it was produced.
- Parts of the code serve an earlier local-model mode (for example `pipeline/council.py` and `localjev/`). Comments there may
  mention tools that are not included. That mode has no launcher and is unsupported.

## Third-party components

| Component | Where | Licence |
|---|---|---|
| JevRev 0.3.0 | `third_party/JevRev` (vendored source) | MIT; keep `third_party/JevRev/LICENSE` |
| PyMuPDF | pip | **AGPL-3.0**, or a commercial licence from its vendor. Check this before distributing or serving the software. |
| httpx, httpcore, idna | pip | BSD-3-Clause |
| h11, anyio, PyYAML, pytest, pluggy, iniconfig, openpyxl, et_xmlfile | pip | MIT |
| certifi | pip | MPL-2.0 |
| pillow | pip | MIT-CMU (HPND) |
| pypdf, numpy, scipy, sympy, mpmath, packaging, Pygments | pip | BSD (packaging: Apache-2.0 or BSD) |
| typing_extensions | pip | PSF |
| typesafe-sdk and other packages in `requirements.txt` | pip | not checked; see each package's metadata |
| TeX Live, poppler, bubblewrap, DejaVu and Libertinus fonts, `claude` CLI | system | their own terms; not redistributed here |

These labels were not audited against every installed version.

## License

[MIT](LICENSE). Copyright (c) 2026 Ali Zareh.
