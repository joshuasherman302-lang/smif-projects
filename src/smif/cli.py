"""`uv run smif all`, one project (`smif 4`), or your own (`smif claim 6 DPZ ana`, `smif 6 DPZ`)."""

from __future__ import annotations

import importlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from .choice import allowed, claim, folder
from .contract import save
from .data import ROOT
from .predict import Prediction, add, verify

OUT, LOG = ROOT / "outputs", ROOT / "predictions" / "log.jsonl"


def work(n: int, picks: list[str] | None = None) -> tuple[int, str, list[Prediction]]:
    """Run one project and write its files. Only plain facts travel back to the main process."""
    os.environ["SMIF_PICK"] = "|".join(picks or [])
    try:
        r = importlib.import_module(f"smif.projects.p{n:02d}").run()
        save(r, OUT, folder(n, picks or []))
    except Exception as e:  # noqa: BLE001 - one broken project must not hide the others
        return n, f"FAILED {type(e).__name__}: {e}"[:300], []
    e = r.estimates[0]
    line = f"{r.spec.title}: {e.name} {e.value:,.4g} [{e.low:,.4g}, {e.high:,.4g}]"
    return n, line, r.predictions


def main() -> None:
    want = sys.argv[1:] or ["all"]
    if want == ["check-log"]:
        print("log is intact" if verify(LOG) else "LOG WAS CHANGED")
        sys.exit(0 if verify(LOG) else 1)
    if want[0] == "claim":
        try:
            print(claim(int(want[1]), " ".join(want[2:-1]), want[-1]))
        except (ValueError, IndexError) as e:
            sys.exit(f"not claimed: {e}")
        return
    picks = [] if want == ["all"] or all(x.isdigit() and int(x) < 28 for x in want) else want[1:]
    if picks:
        try:
            allowed(int(want[0]), picks)
        except ValueError as e:
            sys.exit(str(e))
        want = want[:1]
    numbers = list(range(1, 28)) if want == ["all"] else [int(x) for x in want]
    failed = 0
    with ProcessPoolExecutor(min(3, len(numbers))) as pool:
        for n, line, predictions in pool.map(work, numbers, [picks] * len(numbers)):
            print(f"{n:2} {line}", flush=True)
            failed += line.startswith("FAILED")
            for p in predictions:
                add(LOG, p)
    print("prediction log", "intact" if verify(LOG) else "CHANGED")
    sys.exit(1 if failed else 0)
