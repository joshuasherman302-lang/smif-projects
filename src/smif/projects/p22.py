"""An audit sample that lets you say something about all 50,000 payments."""

from __future__ import annotations

from functools import lru_cache

from scipy.stats import gamma
from sklearn.ensemble import IsolationForest

from ..data import fetch_json
from ..kit import (
    Attack,
    Book,
    Estimate,
    Item,
    LuckTest,
    Result,
    Spec,
    filing_call,
    np,
    pd,
    stats,
)  # fmt: skip

SPEC = Spec(
    22,
    "Audit sample with a dollar guarantee",
    "After opening 150 of 50,000 payments, how much could still be wrong in the rest?",
    "Someone else hides the errors: the detector is designed on one kind of fraud and tested on "
    "three it was never told about.",
    ("dollar-unit sampling", "Stringer bound on total error", "rules, oddness model and a blend",
     "blind tests with unseen fraud types"),
    "AI writes a neutral question for each flagged payment. A second AI checks for accusing words, "
    "and people mark 100 for tone and usefulness.",
)  # fmt: skip


@lru_cache
def ledger() -> pd.DataFrame:
    """The first 50,000 payments of 2025 by the City of Chicago, in voucher order."""
    u = "https://data.cityofchicago.org/resource/s4vu-giwb.json"
    d = pd.DataFrame(
        fetch_json(
            u, **{"$limit": 50000, "$where": "check_date like '%/2025'", "$order": "voucher_number"}
        )
    )
    d["amount"] = d.amount.astype(float)
    d = d[d.amount > 0].assign(date=pd.to_datetime(d.check_date, errors="coerce"))
    return d[["vendor_name", "amount", "date"]].dropna().reset_index(drop=True)


def plant(d: pd.DataFrame, kind: str, n: int, seed: int) -> pd.DataFrame:
    """Hide n errors of one kind among real payments."""
    rng = np.random.default_rng(seed)
    x = d.sample(n, random_state=seed).copy()
    if kind == "paid twice":
        x["date"] += pd.to_timedelta(rng.integers(1, 9, n), "D")
    elif kind == "just under the limit":
        x["amount"] = rng.uniform(9_500, 9_999, n).round(2)
    elif kind == "slightly changed duplicate":
        x["amount"] = (x.amount * rng.uniform(0.995, 0.999, n)).round(2)
        x["date"] += pd.to_timedelta(rng.integers(10, 40, n), "D")
        x["vendor_name"] = x.vendor_name.str.replace(r"[.,]", "", regex=True) + " "
    else:  # a new shell company
        x["vendor_name"] = [
            f"{w} SERVICES LLC" for w in rng.choice(["APEX", "NOVA", "ORION", "DELTA"], n)
        ]
        x["amount"] = rng.uniform(40_000, 90_000, n).round(2)
    return x.assign(planted=kind)


def features(d: pd.DataFrame) -> pd.DataFrame:
    """Clues that don't depend on the type of fraud."""
    name = d.vendor_name.str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    z, g = np.log(d.amount), np.log(d.amount).groupby(name)
    near = d.assign(k=name, r=(np.log(d.amount) / 0.006).round()).sort_values(["k", "r", "date"])
    same = near.groupby(["k", "r"]).date.diff().dt.days.reindex(d.index)
    count = g.transform("size")
    return pd.DataFrame({
        "dup": same.between(0, 45).astype(float), "odd": ((z - g.transform("mean")) / (g.transform("std") + 0.3)).abs().fillna(0),
        "new": 1 / count, "size": z, "nine": (d.amount % 10_000 > 9_400).astype(float) * (d.amount < 100_000),
        "round": (d.amount % 1000 == 0).astype(float),
    })  # fmt: skip


def ways(f: pd.DataFrame) -> dict[str, np.ndarray]:
    rules = (
        2 * f.dup
        + 1.5 * f.nine
        + (f.odd > 3)
        + 1.2 * ((f.new > 0.2) & (f["size"] > 10.4))
        + 0.3 * f["round"]
    )
    x = f.assign(size=(f["size"] - f["size"].mean()) / f["size"].std())
    model = -IsolationForest(n_estimators=150, random_state=0).fit(x).score_samples(x)
    rank = lambda v: pd.Series(np.asarray(v)).rank(pct=True).to_numpy()
    return {
        "rules": rank(rules + 0.01 * rank(model)),
        "model": rank(model),
        "blend": 0.7 * rank(rules) + 0.3 * rank(model),
    }


KINDS = ("paid twice", "just under the limit", "slightly changed duplicate", "new shell company")


def exam(seed: int, look: int = 2500) -> dict[str, dict[str, float]]:
    """Share of each planted kind found when the team can open 2,500 payments."""
    d = ledger()
    all_ = pd.concat(
        [d.assign(planted=""), *[plant(d, k, 40, seed + i) for i, k in enumerate(KINDS)]],
        ignore_index=True,
    )
    out = {}
    for w, s in ways(features(all_)).items():
        top = np.argsort(-s)[:look]
        hit = all_.planted.iloc[top].value_counts()
        out[w] = {k: hit.get(k, 0) / 40 for k in KINDS}
    return out


def dollar_sample(amount: np.ndarray, n: int, seed: int) -> np.ndarray:
    step = amount.sum() / n
    start = np.random.default_rng(seed).uniform(0, step)
    return np.searchsorted(amount.cumsum(), start + step * np.arange(n))


def bound(taint: np.ndarray, total: float, n: int, sure: float = 0.95) -> float:
    """Stringer bound: the most that could be wrong, with 95% confidence."""
    t = np.sort(taint[taint > 0])[::-1]
    most = lambda k: gamma.ppf(sure, k + 1) / n
    extra = sum((most(k + 1) - most(k)) * x for k, x in enumerate(t))
    return float(total * (most(0) + extra))


def workbook(d: pd.DataFrame, pick: np.ndarray, taint: np.ndarray, limit: float) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Sample", "150 payments chosen by the dollar", (10, 16, 16, 14))
    b.head(s, 3, ["Item", "Recorded", "Should be", "Error share"])
    for i, (j, t) in enumerate(zip(pick, taint, strict=True), 4):
        a = float(d.amount.iloc[j])
        b.row(s, i, str(i - 3), [a, round(a * (1 - t), 2)], "#,##0.00")
        b.row(s, i, str(i - 3), [f"=(B{i}-C{i})/B{i}"], "0.000", 4)
    n = len(pick) + 3
    t = b.sheet("Bound", "What we can say about every payment", (46, 18))
    b.row(t, 4, "Total recorded, $", [float(d.amount.sum())], "#,##0")
    b.row(t, 5, "Payments opened", [f"=COUNT(Sample!B4:B{n})"], "0")
    b.row(t, 6, "Most likely error, $", [f"=B4*SUM(Sample!D4:D{n})/B5"], "#,##0")
    steps = [float(gamma.ppf(0.95, k + 1)) for k in range(8)]
    for k in range(8):
        b.row(t, 9 + k, f"Risk factor with {k} errors", [steps[k]], "0.000")
        b.row(t, 9 + k, "", [f"=IFERROR(LARGE(Sample!D4:D{n},{k}),0)" if k else "=1"], "0.000", 3)
    b.row(
        t,
        18,
        "Error limit, 95% sure, $",
        ["=B4/B5*(B9+" + "+".join(f"(B{9 + k}-B{8 + k})*C{9 + k}" for k in range(1, 8)) + ")"],
        "#,##0",
    )
    b.check("Limit matches Python", f"=ABS(Bound!B18/{limit:.6f}-1)<0.0001")
    b.check("Limit is above the likely error", "=Bound!B18>=Bound!B6")
    b.check("150 payments were opened", "=Bound!B5=150")
    return b


def run() -> Result:
    d = ledger()
    rounds = [exam(100 * i) for i in range(5)]
    mean = {w: float(np.mean([list(r[w].values()) for r in rounds])) for w in rounds[0]}
    best = max(mean, key=mean.get)
    n = 5 * 160
    lo, hi = stats.wilson(round(mean[best] * n), n)
    kind = {k: float(np.mean([r[best][k] for r in rounds])) for k in KINDS}
    amount, total = d.amount.to_numpy(), float(d.amount.sum())
    wrong = np.where(
        np.random.default_rng(4).random(len(d)) < 0.02,
        np.random.default_rng(5).uniform(0.05, 1, len(d)),
        0.0,
    )
    truth = float((amount * wrong).sum())
    tries = [bound(wrong[dollar_sample(amount, 150, i)], total, 150) for i in range(400)]
    kept = float(np.mean(np.array(tries) >= truth))
    pick = dollar_sample(amount, 150, 0)
    limit = bound(wrong[pick], total, 150)
    chance = 2500 / (len(d) + 160)
    p = stats.st.binomtest(round(mean[best] * n), n, chance).pvalue
    first = d[d.amount >= 10].amount.astype(str).str.lstrip("0.").str[0].astype(int)
    law = np.log10(1 + 1 / np.arange(1, 10))
    gap = float(np.abs(first.value_counts(normalize=True).sort_index().to_numpy() - law).mean())
    flagged = d.iloc[np.argsort(-ways(features(d))["rules"])[:120]]
    return Result(
        SPEC, "2025-12-31",
        [Estimate(f"Planted errors found by '{best}' when opening 5%", mean[best], lo, hi, "five blind rounds"),
         Estimate("How often the dollar limit was honest", kept, *stats.wilson(round(kept * 400), 400), "400 repeat audits")],
        [LuckTest("Finds more than opening payments at random", p, f"random would find {chance:.0%}")],
        [Attack("Exact copies", mean[best], kind["paid twice"], "the easy kind"),
         Attack("Copies with a changed name and amount", mean[best], kind["slightly changed duplicate"], "a careful thief"),
         Attack("New shell companies", mean[best], kind["new shell company"], "looks like a normal new vendor"),
         Attack("Use only the written rules", mean[best], mean["rules"], "no machine learning")],
        workbook(d, pick, wrong[pick], limit),
        [Item(f"{r.vendor_name}, ${r.amount:,.2f}, {r.date:%d %b %Y}. Write one neutral question to the client.")
         for r in flagged.itertuples()], ["neutral and useful", "neutral but vague", "accusing"],
        f"Sign off only with a stated limit: from 150 payments we can say, with 95% confidence, that "
        f"errors are below ${limit / 1e6:,.0f} million of ${total / 1e6:,.0f} million.",
        [f"The limit was honest in {kept:.0%} of 400 repeat audits, so it is careful, not lucky.",
         f"'{best}' found {mean[best]:.0%} of planted errors, but only {min(kind.values()):.0%} of the hardest kind.",
         f"First digits differ from Benford's law by {100 * gap:.1f} points on average: a clue, not proof."],
        [f"A likely error above ${total * 0.02 / 1e6:,.0f} million, 2% of all payments.",
         "Finding fewer than 50% of planted errors in the next blind round."],
        ["Real vendors: a flag is a question, never an accusation.",
         "The planted errors are ours; real fraud may look different again."],
        [filing_call("22", "should no longer be relied upon", "8-K", "8-Ks withdrawing past accounts")],
    )  # fmt: skip
