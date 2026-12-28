"""The seven rules. A project that misses one can't be saved."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .excel import Book
from .grade import LEAST, Item, make_sheets
from .predict import Prediction


@dataclass(frozen=True)
class Spec:
    """What the project asks and why it is hard."""

    n: int
    title: str
    question: str
    hard: str
    methods: tuple[str, ...]
    ai: str


@dataclass(frozen=True)
class Estimate:
    name: str
    value: float
    low: float
    high: float
    how: str


@dataclass(frozen=True)
class LuckTest:
    name: str
    p: float
    reading: str


@dataclass(frozen=True)
class Attack:
    """An attempt to break the result, and what happened."""

    name: str
    before: float
    after: float
    reading: str


@dataclass
class Result:
    spec: Spec
    data_until: str
    estimates: list[Estimate]
    luck: list[LuckTest]
    attacks: list[Attack]
    book: Book
    ai_items: list[Item]
    ai_labels: list[str]
    decision: str
    reasons: list[str]
    change_mind: list[str]
    limits: list[str]
    predictions: list[Prediction]


def problems(r: Result) -> list[str]:
    """Everything that stops this project from counting as finished."""
    bad = []
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", r.data_until):
        bad.append("1: say the last day of data used")
    if not r.estimates or any(not e.low <= e.value <= e.high for e in r.estimates):
        bad.append("2: every estimate needs a range that contains it")
    if any(e.low == e.high for e in r.estimates):
        bad.append("2: a range can't be a single number")
    if not r.luck or any(not 0 <= t.p <= 1 for t in r.luck):
        bad.append("2: a test against luck is missing")
    if len(r.attacks) < 3:
        bad.append("2: try at least three ways to break it")
    if len(r.book.checks) < 3:
        bad.append("3: the workbook needs at least three checks")
    if len(r.ai_items) < LEAST or len(r.ai_labels) < 2:
        bad.append("5: at least 100 items for people to mark")
    if len(r.decision.split()) < 8 or len(r.reasons) < 3 or len(r.change_mind) < 2:
        bad.append("6: the memo needs a decision, three reasons and what would change it")
    if any(not re.search(r"\d", c) for c in r.change_mind):
        bad.append("6: what would change your mind must have a number in it")
    if not r.predictions:
        bad.append("7: no prediction")
    return bad


def memo(r: Result) -> str:
    """The draft memo: decision first. Members rewrite it in their own words."""
    bullets = lambda xs: "\n".join(f"- {x}" for x in xs)
    rows = "\n".join(
        f"| {e.name} | {e.value:,.4g} | {e.low:,.4g} to {e.high:,.4g} | {e.how} |"
        for e in r.estimates
    )
    hits = "\n".join(
        f"| {a.name} | {a.before:,.4g} | {a.after:,.4g} | {a.reading} |" for a in r.attacks
    )
    return f"""# {r.spec.title}
**Question:** {r.spec.question}
**Data until:** {r.data_until}

## Decision
{r.decision}

## Why
{bullets(r.reasons)}

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
{rows}

## Could it be luck?
{bullets(f"{t.name}: p = {t.p:.3g}. {t.reading}" for t in r.luck)}

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
{hits}

## What would change this decision
{bullets(r.change_mind)}

## What this can't tell you
{bullets(r.limits)}

_Practice by students. Not advice to buy, sell or lend._
"""


def save(r: Result, out: Path, name: str = "") -> Path:
    """Write the workbook, memo, results and marking sheets. Refuses a project with a rule missing."""
    if bad := problems(r):
        raise ValueError(f"project {r.spec.n}: " + "; ".join(bad))
    folder = out / (name or f"p{r.spec.n:02d}")
    r.book.save(folder / "model.xlsx")
    text = memo(r)
    if len(text.split()) > 1100:
        raise ValueError(f"project {r.spec.n}: 6: the memo is longer than two pages")
    (folder / "memo.md").write_text(text)
    if not (folder / "marking" / "grader_A.csv").exists():
        make_sheets(r.ai_items, r.ai_labels, folder / "marking", seed=r.spec.n)
    keep = {
        "spec": asdict(r.spec),
        "data_until": r.data_until,
        "estimates": [asdict(e) for e in r.estimates],
        "luck": [asdict(t) for t in r.luck],
        "attacks": [asdict(a) for a in r.attacks],
        "decision": r.decision,
        "predictions": [asdict(p) for p in r.predictions],
    }
    (folder / "results.json").write_text(json.dumps(keep, indent=1))
    return folder
