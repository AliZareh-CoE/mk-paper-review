"""Stage script: build the council's own seat prompts (packet + TASK, verbatim from pipeline/council.py) for the job; no model call."""
import sys, hashlib
from pathlib import Path
from pipeline import council as C
job = Path(sys.argv[1]); out = job / "council" / "prompts"; out.mkdir(parents=True, exist_ok=True)
for seat in C.SEATS:
    p = C.packet(job, seat) + "\n" + C.TASK.format()
    (out / f"{seat}.txt").write_text(p)
    print(seat, len(p), "chars", hashlib.sha256(p.encode()).hexdigest()[:12])
