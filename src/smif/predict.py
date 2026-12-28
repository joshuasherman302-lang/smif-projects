"""A prediction log where changing an old line breaks every line after it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Prediction:
    """An 80% range (or a chance) for something with a date and a public answer."""

    project: str
    question: str
    low: float
    high: float
    resolves: str
    source: str


def _hash(row: dict) -> str:
    body = {k: v for k, v in row.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def add(path: Path, p: Prediction, now: datetime | None = None) -> bool:
    """Add a line. Refuses a question already answered, and repeats of the same one."""
    now = now or datetime.now(UTC)
    if p.resolves <= now.date().isoformat():
        raise ValueError(f"too late: '{p.question}' resolves on {p.resolves}")
    if not p.low < p.high:
        raise ValueError("a prediction needs a range")
    rows = read(path)
    if any(r["question"] == p.question for r in rows):
        return False
    row = asdict(p) | {"utc": now.isoformat(timespec="seconds")}
    row["previous"] = rows[-1]["hash"] if rows else "start"
    row["hash"] = _hash(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return True


def verify(path: Path) -> bool:
    """True only if no line was changed, removed or moved."""
    before = "start"
    for r in read(path):
        if r["previous"] != before or r["hash"] != _hash(r):
            return False
        before = r["hash"]
    return True


def interval_score(low: float, high: float, truth: float, cover: float = 0.8) -> float:
    """Lower is better: narrow ranges win, but missing costs a lot."""
    a = 1 - cover
    return (high - low) + 2 / a * (max(low - truth, 0) + max(truth - high, 0))
