"""AI that has to answer as data, show its evidence, and leave a record.

`Ask` is any function that takes a prompt and returns text, so the same project runs on
Google Colab's free models, a local model, or a paid one.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

Ask = Callable[[str], str]


def colab() -> Ask:
    """Google Colab's built-in models. Only works inside Colab."""
    from google.colab import ai  # type: ignore[import-not-found]

    return lambda prompt: ai.generate_text(prompt)


@dataclass
class Recorder:
    """Wrap a model so every call is saved: when, which prompt, what came back."""

    ask: Ask
    path: Path
    calls: int = 0

    def __call__(self, prompt: str) -> str:
        reply = self.ask(prompt)
        self.calls += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "prompt": prompt,
            "reply": reply,
        }
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return reply


def structured[T: BaseModel](ask: Ask, prompt: str, shape: type[T], tries: int = 3) -> T | None:
    """Answer in a fixed shape. A bad answer is sent back with the error; then we give up."""
    want = json.dumps(shape.model_json_schema())
    message = f"{prompt}\n\nReturn only JSON that fits this schema:\n{want}"
    for _ in range(tries):
        reply = ask(message)
        found = re.search(r"\{.*\}", reply, re.DOTALL)
        try:
            return shape.model_validate_json(found[0] if found else reply)
        except ValidationError as e:
            message += f"\n\nYour last answer failed: {str(e)[:400]}\nFix it. JSON only."
    return None


def vote(ask: Ask, prompt: str, shape: type[BaseModel], key: str, n=5, need=0.8) -> Any | None:
    """Ask several times and answer only if most agree. Otherwise return None: 'not sure'."""
    got = [a for a in (structured(ask, prompt, shape) for _ in range(n)) if a is not None]
    if not got:
        return None
    value, count = Counter(getattr(a, key) for a in got).most_common(1)[0]
    return value if count / n >= need else None


def squash(s: str) -> str:
    return re.sub(r"\W+", "", s).lower()


def quote_is_real(quote: str, source: str, least: int = 15) -> bool:
    return len(squash(quote)) >= least and squash(quote) in squash(source)


def loose_numbers(text: str, allowed: list[float], tol: float = 0.006) -> list[str]:
    """Numbers in a text that match nothing you supplied."""
    ok = [abs(a) for a in allowed]
    out = []
    for raw in re.findall(r"\d[\d,]*\.?\d*", text):
        v = float(raw.replace(",", "").rstrip("."))
        if v > 12 and not any(abs(v - a) <= tol * max(a, 1) + 0.051 for a in ok):
            out.append(raw)
    return out


@dataclass
class Tool:
    name: str
    help: str
    run: Callable[[str], str]


@dataclass
class Agent:
    """A small agent: it may only act through tools you gave it, for a fixed number of steps."""

    ask: Ask
    tools: list[Tool]
    steps: int = 6
    trail: list[tuple[str, str, str]] = field(default_factory=list)

    def solve(self, question: str) -> str | None:
        names = {t.name: t for t in self.tools}
        guide = "\n".join(f"- {t.name}: {t.help}" for t in self.tools)
        log = ""
        for _ in range(self.steps):
            reply = self.ask(
                f"Question: {question}\nTools:\n{guide}\nSo far:{log or ' nothing'}\n"
                "Reply with one line, either TOOL <name> | <input> or ANSWER <text>."
            ).strip()
            if reply.startswith("ANSWER"):
                return reply[6:].strip()
            m = re.match(r"TOOL (\w+) \| (.*)", reply)
            result = names[m[1]].run(m[2]) if m and m[1] in names else "No such tool."
            self.trail.append((m[1] if m else "?", m[2] if m else reply, result))
            log += f"\n{reply}\n-> {result}"
        return None


def debate(ask: Ask, claim: str, facts: str, rounds: int = 2) -> dict[str, str]:
    """One side defends, one attacks, and a judge who saw neither role decides."""
    talk = ""
    for _ in range(rounds):
        for side, job in (("FOR", "defend"), ("AGAINST", "attack")):
            said = ask(f"Facts:\n{facts}\nClaim: {claim}\n{talk}\nYou {job} the claim. Facts only.")
            talk += f"\n{side}: {said}"
    verdict = ask(
        f"Facts:\n{facts}\nClaim: {claim}\nArguments:{talk}\n"
        "Decide KEEP, WEAKEN or DROP, then give the single strongest fact."
    )
    return {"talk": talk, "verdict": verdict}
