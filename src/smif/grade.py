"""Mark AI's work with two people who can't see each other's answers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import wilson

LEAST = 100


@dataclass(frozen=True)
class Item:
    """One thing for AI to judge. `gold` is set when the right answer is known for certain."""

    text: str
    gold: str | None = None


def make_sheets(items: list[Item], labels: list[str], folder: Path, seed: int = 0) -> None:
    """Write two blind sheets in different orders, plus a key that graders must not open."""
    if len(items) < LEAST:
        raise ValueError(f"{len(items)} items: at least {LEAST} are needed")
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(items), LEAST, replace=False)
    base = pd.DataFrame({"id": pick, "text": [items[i].text for i in pick]})
    for who in "AB":
        s = base.sample(frac=1, random_state=int(rng.integers(1e9)))
        s.assign(label="", note="").to_csv(folder / f"grader_{who}.csv", index=False)
    key = pd.DataFrame({"id": range(len(items)), "gold": [i.gold for i in items]})
    key.to_csv(folder / "key_do_not_open.csv", index=False)
    (folder / "labels.txt").write_text("\n".join(labels))


def kappa(a: list[str], b: list[str]) -> float:
    """Agreement after taking out what luck would give."""
    n = len(a)
    same = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    luck = sum(ca[k] * cb[k] for k in ca) / n**2
    return (same - luck) / (1 - luck) if luck < 1 else 1.0


def score(folder: Path, ai: dict[int, str]) -> dict[str, object]:
    """Compare AI with the two people. Refuses half-finished sheets."""
    a, b = (pd.read_csv(folder / f"grader_{w}.csv").set_index("id").sort_index() for w in "AB")
    if a.label.isna().any() or b.label.isna().any() or len(a) < LEAST:
        raise ValueError("both people must label every row first")
    la, lb = a.label.astype(str), b.label.astype(str)
    agree = la[la == lb]
    right = {i: ai.get(i) == v for i, v in agree.items()}
    hits, n = sum(right.values()), len(right)
    miss = Counter((agree[i], str(ai.get(i))) for i, ok in right.items() if not ok)
    return {
        "people_agree": float((la == lb).mean()),
        "kappa": kappa(list(la), list(lb)),
        "ai_right": hits / n,
        "ai_range": wilson(hits, n),
        "to_discuss": [int(i) for i in la.index[la != lb]],
        "errors": [(t, g, c) for (t, g), c in miss.most_common()],
    }


def true_false(facts: dict[str, float], n: int = 120, seed: int = 0) -> list[Item]:
    """Statements about your own results, half of them quietly wrong in a realistic way."""
    rng, keys, out = np.random.default_rng(seed), list(facts), []
    for i in range(n):
        k = keys[i % len(keys)]
        v, kind = facts[k], int(rng.integers(0, 5))
        if rng.random() < 0.5:
            said, gold = v, "supported"
        else:
            other = facts[keys[(i + 1 + int(rng.integers(0, len(keys) - 1))) % len(keys)]]
            said = [-v, v * 1000, v / 10, v * 1.08, other][kind]
            gold = "supported" if f"{said:,.4g}" == f"{v:,.4g}" else "contradicted"
        table = "; ".join(f"{a} = {b:,.4g}" for a, b in facts.items())
        out.append(Item(f"TABLE: {table}\nCLAIM: {k} is {said:,.4g}", gold))
    return out
