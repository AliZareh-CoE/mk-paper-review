"""`jevrev` — the mechanism. The skill in skills/jevrev/ is the operator.

Every stage reads the protocol, writes JSONL into the review directory, and
prints counts. Stages refuse to run against an unfrozen protocol, because a
criterion edited after you have seen what it excludes is a result, not a
criterion.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import fetch as fetch_mod
from . import paragraphs as para_mod
from . import screen as screen_mod
from . import search as search_mod
from .protocol import ProtocolError, ReviewProtocol
from .validate import (RecallFloorViolation, band_weights, choose_threshold, load_labels,
                       report, sweep, unsampled_bands)

PROTOCOL_NAME = "review-protocol.yaml"

TEMPLATE = ReviewProtocol(
    review_question="<one sentence: population, intervention or exposure, comparator, outcome>",
    inclusion_criteria="<what makes a paper eligible: designs, population, outcomes, dates>",
    exclusion_criteria="<what rules a paper out: designs, populations, publication types>",
    search_queries={
        # All three take boolean syntax: PubMed adds MeSH and [tiab] field tags,
        # OpenAlex searches title and abstract, Europe PMC is Lucene-style and
        # takes SRC:PPR-style field queries. `biorxiv` is Europe PMC restricted
        # to preprints. OpenAlex rejects commas and `*` wildcards.
        "pubmed": "<term AND term>",
        "openalex": "<term AND (term OR term)>",
    },
)


def _paths(directory: Path) -> dict[str, Path]:
    return {
        "protocol": directory / PROTOCOL_NAME,
        "hits": directory / "data" / "hits.jsonl",
        "screen": directory / "data" / "screen.jsonl",
        "fetch": directory / "data" / "fetch.jsonl",
        "sources": directory / "sources",
        "manifest": directory / "sources" / "MANIFEST.md",
    }


def _load(directory: Path, *, require_frozen: bool = True) -> ReviewProtocol:
    path = _paths(directory)["protocol"]
    if not path.exists():
        raise SystemExit(f"no {PROTOCOL_NAME} in {directory}. Run: jevrev init {directory}")
    protocol = ReviewProtocol.load(path)
    if require_frozen and not protocol.is_frozen:
        raise SystemExit(
            f"protocol is not frozen. Review {path}, then: jevrev freeze {directory}"
        )
    return protocol


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"missing {path}. Run the previous stage first.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(rows, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return path


# ----------------------------------------------------------------- stages

def cmd_init(args) -> int:
    directory = Path(args.directory)
    path = _paths(directory)["protocol"]
    if path.exists() and not args.force:
        raise SystemExit(f"{path} already exists (use --force to overwrite)")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "data").mkdir(exist_ok=True)
    TEMPLATE.save(path)
    print(f"wrote {path}")
    print("Fill in the question, criteria and queries, then: jevrev check", directory)
    return 0


def cmd_check(args) -> int:
    protocol = _load(Path(args.directory), require_frozen=False)
    print(f"protocol is valid  (hash {protocol.content_hash()})")
    print(f"  frozen: {protocol.frozen_at or 'NO — run: jevrev freeze ' + args.directory}")
    print(f"  screen threshold: {protocol.screen_threshold if protocol.screen_threshold is not None else 'not yet earned (nothing will be auto-excluded)'}")
    return 0


def cmd_freeze(args) -> int:
    directory = Path(args.directory)
    protocol = _load(directory, require_frozen=False)
    digest = protocol.freeze()
    protocol.save(_paths(directory)["protocol"])
    print(f"frozen {protocol.frozen_at}  (hash {digest})")
    print("Later changes must be recorded as amendments, not edits.")
    return 0


def cmd_search(args) -> int:
    directory = Path(args.directory)
    protocol = _load(directory)
    all_hits, per_db, capped = [], {}, []
    # `--limit 0` means "everything the database matches"; a cap is a decision,
    # so it has to be possible to decline it.
    limit = args.limit if args.limit > 0 else 10 ** 9
    for db, query in protocol.search_queries.items():
        try:
            result = search_mod.run_search(
                db, query, year_from=protocol.year_from, year_to=protocol.year_to,
                limit=limit, email=protocol.contact_email)
        except ValueError as exc:
            raise SystemExit(str(exc))
        per_db[db] = len(result)
        all_hits.extend(result.hits)
        total = "unknown" if result.total is None else f"{result.total}"
        print(f"  {db}: {len(result)} records of {total} matched")
        if result.capped:
            capped.append(db)

    merged = search_mod.deduplicate(all_hits)
    filled = search_mod.backfill_abstracts(merged, email=protocol.contact_email)
    unscreenable = [h for h in merged if not h.screenable]
    _write_jsonl([h.to_dict() for h in merged], _paths(directory)["hits"])

    if capped:
        print("\n  WARNING: " + ", ".join(capped) + " returned fewer records than matched. "
              "The search is capped, not complete — raise --limit (or pass --limit 0) "
              "before treating these counts as a PRISMA line.")
    print(f"\nretrieved {len(all_hits)} across {len(per_db)} databases")
    print(f"after dedupe: {len(merged)}  (removed {len(all_hits) - len(merged)})")
    print(f"abstracts backfilled from PubMed: {filled}")
    print(f"screenable: {len(merged) - len(unscreenable)}  without abstract: {len(unscreenable)}")
    if unscreenable:
        print("  (records without an abstract cannot be screened and will all escalate)")
    return 0


def cmd_screen(args) -> int:
    from .client import build_async_client

    directory = Path(args.directory)
    protocol = _load(directory)
    rows = _read_jsonl(_paths(directory)["hits"])
    records = [{"id": r["id"], "title": r["title"], "abstract": r["abstract"],
                "year": r.get("year"), "venue": r.get("venue")} for r in rows]

    def progress(done, total):
        if done % 25 == 0 or done == total:
            print(f"  screened {done}/{total}", end="\r", flush=True)

    async def run():
        client = build_async_client()
        async with client:
            return await screen_mod.screen_all_async(
                client, protocol.review_question, records,
                inclusion_criteria=protocol.inclusion_criteria,
                exclusion_criteria=protocol.exclusion_criteria,
                threshold=protocol.screen_threshold,
                band=protocol.jitter_band,
                concurrency=args.concurrency,
                on_progress=progress)

    results = asyncio.run(run())
    screen_mod.write_jsonl(results, _paths(directory)["screen"])
    counts = screen_mod.prisma_counts(results)
    print("\n" + json.dumps(counts, indent=2))
    if protocol.screen_threshold is None:
        print("\nNo validated threshold, so nothing was auto-excluded.")
        print("Label a sample by hand, then: jevrev calibrate", args.directory, "--labels <csv>")
    return 0


def cmd_calibrate(args) -> int:
    directory = Path(args.directory)
    protocol = _load(directory)
    rows = _read_jsonl(_paths(directory)["screen"])
    probabilities = {r["record_id"]: float(r["probabilities"].get("include", 0.0)) for r in rows}
    labels = load_labels(args.labels)
    print(f"{len(labels)} human-labelled records against {len(probabilities)} screened\n")
    # A label sample is drawn across the probability range, so it is not a simple
    # random sample of the pool and must not be scored as one: without weights the
    # high-probability strata, where the includes are, count far too heavily and
    # recall comes out too high. `--unweighted` is for a genuinely uniform sample.
    weights = None if args.unweighted else band_weights(probabilities, labels)
    gaps = unsampled_bands(probabilities, labels)
    for (low, high), size in gaps:
        print(f"  NOTE: {size} screened records in band {low:.2f}-{high:.2f} have no label; "
              "that band is unmeasured and contributes nothing to recall.")
    if gaps:
        print()
    for performance in sweep(probabilities, labels, weights=weights):
        print("  " + report(performance))
    try:
        best = choose_threshold(probabilities, labels, recall_floor=protocol.recall_floor,
                                weights=weights)
    except RecallFloorViolation as exc:
        print(f"\nREFUSED: {exc}")
        return 1
    print(f"\nchosen: {report(best)}")
    if args.write:
        # Deriving a threshold from hand labels against a recall floor that was
        # frozen in advance is a pre-registered procedure, not a post-hoc
        # choice -- provided this is the first one written. A second write is
        # someone adjusting a threshold they have already seen the effect of,
        # and is recorded as such.
        first_write = protocol.screen_threshold is None
        pre_registered = first_write and not args.post_hoc
        protocol.amend(
            f"screen_threshold set to {best.threshold:.2f} from {best.n} labelled records "
            f"(recall {best.recall:.3f}, floor {protocol.recall_floor:.2f}"
            + (", weighted for the sampling design)" if weights else ", unweighted)"),
            before_seeing_results=pre_registered)
        protocol.screen_threshold = best.threshold
        protocol.save(_paths(directory)["protocol"])
        timing = "before" if pre_registered else "AFTER"
        print(f"written to protocol; amendment records it as decided {timing} seeing results")
        print(f"Methods must report: recall {best.recall:.3f} on n={best.n}")
    else:
        print("(rerun with --write to record it in the protocol)")
    return 0


def cmd_fetch(args) -> int:
    directory = Path(args.directory)
    protocol = _load(directory)
    hits = {r["id"]: r for r in _read_jsonl(_paths(directory)["hits"])}
    screened = _read_jsonl(_paths(directory)["screen"])
    wanted = [hits[r["record_id"]] for r in screened if r["retrieve"] and r["record_id"] in hits]
    print(f"{len(wanted)} records passed screening\n")

    as_hits = [search_mod.SearchHit(
        source_db=h["source_db"], title=h["title"], abstract=h.get("abstract", ""),
        doi=h.get("doi"), pmid=h.get("pmid"), year=h.get("year"),
        venue=h.get("venue"), pdf_url=h.get("pdf_url")) for h in wanted]

    results = fetch_mod.fetch_all(as_hits, _paths(directory)["sources"],
                                  contact_email=protocol.contact_email)
    fetch_mod.write_manifest(results, _paths(directory)["manifest"])
    fetch_mod.write_manifest_jsonl(results, _paths(directory)["fetch"])
    retrieved = sum(r.ok for r in results)
    print(f"retrieved {retrieved}/{len(results)}")
    print(f"needs manual retrieval: {len(results) - retrieved}")
    print(f"manifest: {_paths(directory)['manifest']}")
    return 0


def cmd_rank(args) -> int:
    from .client import build_async_client

    directory = Path(args.directory)
    protocol = _load(directory)
    text = _extract_text(Path(args.pdf))
    paras = para_mod.split_paragraphs(text)
    query = args.claim or protocol.review_question
    mode = "claim" if args.claim else "topic"
    print(f"{len(paras)} paragraphs | mode={mode}\n")

    async def run():
        client = build_async_client()
        async with client:
            return await para_mod.rank_paragraphs_async(client, query, paras, mode=mode)

    ranked = asyncio.run(run())
    keep, review, drop = para_mod.partition(ranked, protocol.paragraph_threshold,
                                            band=protocol.jitter_band)
    for item in keep + review:
        marker = "KEEP  " if item in keep else "REVIEW"
        print(f"  [{item.noul:.3f}] {marker} p{item.index}: {item.snippet[:88]}")
    print(f"\nkeep={len(keep)} review={len(review)} drop={len(drop)}")
    return 0


def _extract_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError:
        raise SystemExit("pypdf is required to rank a PDF: pip install pypdf")
    return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)


def cmd_verify(args) -> int:
    directory = Path(args.directory)
    results = fetch_mod.load_manifest(_paths(directory)["fetch"])
    verdict = fetch_mod.verify(results)
    print(f"ok={len(verdict.ok)} changed={len(verdict.changed)} missing={len(verdict.missing)}")
    for record_id in verdict.changed:
        print(f"  CHANGED since download: {record_id}")
    for record_id in verdict.missing:
        print(f"  MISSING: {record_id}")
    return 0 if verdict.clean else 1


def cmd_status(args) -> int:
    directory = Path(args.directory)
    paths = _paths(directory)
    try:
        protocol = _load(directory, require_frozen=False)
    except SystemExit as exc:
        print(exc)
        return 1
    print(f"protocol: {'frozen ' + protocol.frozen_at if protocol.is_frozen else 'NOT FROZEN'}")
    print(f"threshold: {protocol.screen_threshold if protocol.screen_threshold is not None else 'not earned'}")
    for label, key in (("hits", "hits"), ("screened", "screen"), ("fetched", "fetch")):
        path = paths[key]
        count = len(path.read_text().splitlines()) if path.exists() else 0
        print(f"{label}: {count}" if path.exists() else f"{label}: -")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jevrev", description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add(name, handler, help_text):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument("directory", help="the review directory")
        sub.set_defaults(func=handler)
        return sub

    add("init", cmd_init, "scaffold a review directory").add_argument("--force", action="store_true")
    add("check", cmd_check, "validate the protocol")
    add("freeze", cmd_freeze, "freeze the protocol before searching")
    add("search", cmd_search, "search the configured databases").add_argument(
        "--limit", type=int, default=200, help="per database; 0 means every matching record")
    add("screen", cmd_screen, "screen abstracts with Jev").add_argument("--concurrency", type=int, default=8)
    calibrate = add("calibrate", cmd_calibrate, "earn a threshold from labelled records")
    calibrate.add_argument("--labels", required=True, help="CSV: id,human_include")
    calibrate.add_argument("--write", action="store_true", help="record it in the protocol")
    calibrate.add_argument("--unweighted", action="store_true",
                           help="score the sample as a simple random sample (only correct if it is one)")
    calibrate.add_argument("--post-hoc", action="store_true",
                           help="record the threshold as decided after seeing results")
    add("fetch", cmd_fetch, "download open-access full texts")
    rank = add("rank", cmd_rank, "rank a paper's paragraphs")
    rank.add_argument("--pdf", required=True)
    rank.add_argument("--claim", help="rank against one claim instead of the review question")
    add("verify", cmd_verify, "re-hash every retrieved source")
    add("status", cmd_status, "show where the review is")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ProtocolError as exc:
        print(f"protocol error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
