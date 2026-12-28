"""Your own company, place or portfolio, and the list that keeps every student's work distinct."""

from __future__ import annotations

import csv
import os
import re
from dataclasses import fields, is_dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .data import ROOT, fetch_json
from .sec import FIRMS, PANEL, TRAVEL, Company

CLAIMS = ROOT / "claims.csv"
# our worked example for each project that can take a student's own choice
EXAMPLE = {1: "RCL", 2: "NCLH", 4: "NCLH", 6: "WSO", 7: "MTZ", 9: "US MARKET", 12: "HCKT",
           13: "MIAMI", 19: "COST", 21: "WKC", 24: "US INDUSTRIES", 26: "12086"}  # fmt: skip
COMPANY = {1, 2, 4, 6, 7, 12, 19, 21}
KNOWN = {"RCL": "Royal Caribbean", "NCLH": "Norwegian", "WSO": "Watsco", "MTZ": "MasTec",
         "HCKT": "Hackett", "COST": "Costco", "WKC": "World Kinect", "CCL": "Carnival"}  # fmt: skip

WHOLE = {13, 24}  # a city or a portfolio is the whole choice, not just its first word


def picked() -> list[str]:
    """What the student typed after the project number."""
    return [x for x in os.environ.get("SMIF_PICK", "").split("|") if x]


def lookup(ticker: str) -> tuple[Company, str]:
    """Find any SEC filer by its ticker."""
    t = ticker.upper()
    if t in KNOWN:
        return FIRMS[t], KNOWN[t]
    j = fetch_json("https://efts.sec.gov/LATEST/search-index", keysTyped=t)
    for x in j["hits"]["hits"]:
        s = x["_source"]
        if t in re.split(r"[,\s]+", s.get("tickers") or ""):
            name = re.sub(r"\s*\(.*", "", s["entity"])
            name = re.sub(
                r",?\s+(INC|CORP|CO|LTD|PLC|LLC|HOLDINGS?|GROUP|COMPANY)\b\.?.*",
                "",
                name,
                flags=re.IGNORECASE,
            )
            ours = (FIRMS | PANEL | TRAVEL).get(t)
            return ours or Company(int(x["_id"]), t), name.title() if name.isupper() else name
    raise ValueError(f"the SEC lists no company with the ticker {t}")


def subject(project: int) -> tuple[Company, str]:
    """The company this project is about: the student's, or our example."""
    return lookup((picked() or [EXAMPLE[project]])[0])


def _swap(x: Any, words: dict[str, str]) -> Any:
    if isinstance(x, str):
        for a, b in words.items():
            x = x.replace(a, b)
        return x
    if isinstance(x, (list, tuple)):
        return type(x)(_swap(v, words) for v in x)
    if is_dataclass(x) and not isinstance(x, type):
        return replace(x, **{f.name: _swap(getattr(x, f.name), words) for f in fields(x)})
    return x


def rename(result: Any, words: dict[str, str]) -> Any:
    """Put the student's names where our example's names were, in the memo and the workbook."""
    words = {a: b for a, b in words.items() if a != b}
    if not words:
        return result
    for ws in result.book.wb:
        for cell in (c for row in ws.iter_rows() for c in row):
            if isinstance(cell.value, str) and not cell.value.startswith("="):
                cell.value = _swap(cell.value, words)
    return _swap(result, words)


def claims() -> list[dict[str, str]]:
    if not CLAIMS.exists():
        return []
    with CLAIMS.open(newline="") as f:
        return list(csv.DictReader(f))


def tidy(choice: str) -> str:
    return " ".join(re.sub(r"[^A-Za-z0-9 ]", " ", choice).upper().split())


def claim(project: int, choice: str, who: str) -> str:
    """Reserve a choice. One company or dataset belongs to one student, in every project."""
    c, who = tidy(choice), who.strip().lower()
    if not c or not who:
        raise ValueError("type the project number, your choice and a nickname")
    if c in EXAMPLE.values() or c in KNOWN:
        raise ValueError(f"{c} is our worked example, so pick another")
    for r in claims():
        if r["choice"] == c and r["who"] != who:
            raise ValueError(f"{c} is taken by {r['who']}, so pick another")
        if (r["project"], r["choice"]) == (str(project), c):
            return f"you already have {c} for project {project}"
    if project in COMPANY:
        c_, name = lookup(c)
        c_.ltm("revenue")  # fails early if the company has no usable accounts
        note = f"{name} is yours for project {project}"
    else:
        note = f"{c} is yours for project {project}"
    new = not CLAIMS.exists()
    with CLAIMS.open("a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["project", "choice", "who", "utc"])
        out.writerow([project, c, who, datetime.now(UTC).isoformat(timespec="seconds")])
    return note


def label(project: int, picks: list[str]) -> str:
    """What was chosen, as it is written in the claims list."""
    return tidy(" ".join(picks) if project in WHOLE else picks[0])


def allowed(project: int, picks: list[str]) -> None:
    """A student's own run needs a claim first. Our examples don't."""
    if not picks:
        return
    if project not in EXAMPLE:
        raise ValueError(f"project {project} takes your own data inside its code: see its page")
    if not any(
        r["project"] == str(project) and r["choice"] == label(project, picks) for r in claims()
    ):
        raise ValueError(
            f"claim it first: uv run smif claim {project} {label(project, picks)} your-nickname"
        )


def folder(project: int, picks: list[str]) -> str:
    return f"p{project:02d}" + (f"-{label(project, picks).replace(' ', '-')}" if picks else "")


__all__ = ["CLAIMS", "Path", "allowed", "claim", "folder", "lookup", "picked", "rename", "subject"]
