"""MK literature CLI with a selectable judge backend, WITHOUT editing run.py / citations.py / related.py.

  python -m pipeline.literature.run_judged <job_dir> <stage> [run.py options] --judge {local,typesafe}

--judge local (default): unchanged behaviour. --judge typesafe: `localjev.AsyncLocalJev` is replaced, before run.main() starts, by
jev_remote.async_local_jev_compat, so the stages that use the Jev-style judge call the REAL Jev API: `screen` and `cite-rank`.
The stages that talk to an OpenAI-compatible chat model (protocol drafting, cite, cite-verdict) are not Jev calls and are refused
under --judge typesafe instead of silently falling back to a local server. The key is never accepted on the command line."""
from __future__ import annotations

import sys

JEV_STAGES = {"library", "refresh", "search", "screen", "cite-rank", "workbook"}
CHAT_STAGES = {"protocol", "cite", "cite-verdict", "all"}


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv); judge = "local"
    if "--judge" in argv:
        i = argv.index("--judge"); judge = argv[i + 1]; del argv[i:i + 2]
    if judge not in ("local", "typesafe"):
        raise SystemExit("--judge must be local or typesafe")
    if judge == "typesafe":
        stage = next((a for a in argv[1:] if a in JEV_STAGES | CHAT_STAGES), None)
        if stage in CHAT_STAGES:
            raise SystemExit(f"stage '{stage}' calls a chat model, not Jev: run it with --judge local, or write the protocol by hand")
        import localjev
        from pipeline.literature import jev_remote
        localjev.AsyncLocalJev = jev_remote.async_local_jev_compat
        jev_remote.install_log_redaction()
        print("judge: typesafe (real Jev); localjev.AsyncLocalJev replaced for this process", flush=True)
    from pipeline.literature import run as R
    sys.argv = ["pipeline.literature.run", *argv]
    R.main()


if __name__ == "__main__":
    main()
