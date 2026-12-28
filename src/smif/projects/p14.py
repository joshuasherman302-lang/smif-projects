"""A fund of 40 loans that go bad together."""

from __future__ import annotations

from dataclasses import dataclass, replace

from scipy.stats import norm
from scipy.stats import t as student

from ..kit import (
    Attack,
    Book,
    Estimate,
    Item,
    LuckTest,
    Result,
    Spec,
    np,
    stats,
    yield_call,
)  # fmt: skip

SPEC = Spec(
    14,
    "Private credit fund that fails together",
    "How safe is a fund of 40 loans when its borrowers suffer in the same recession?",
    "Losses, recoveries and early repayments are linked through one economy, with fat tails, and "
    "the fund's own debt is layered on top.",
    ("t-copula default model", "recoveries that fall when defaults rise",
     "layers of risk (tranches)", "expected shortfall with sampling error"),
    "AI turns loan agreements into data: 120 clauses with exceptions and traps whose right answers "
    "are known. It must quote the exception, not just the rule.",
)  # fmt: skip


@dataclass(frozen=True)
class Fund:
    loans: int = 40
    chance: float = 0.035
    link: float = 0.20
    tail: float = 5.0
    recovery: float = 0.62
    slide: float = 0.35
    margin: float = 0.055
    years: int = 5


def losses(f: Fund, n: int = 40_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Lifetime loss and number of defaults, as a share of the fund, in many economies."""
    rng = np.random.default_rng(seed)
    economy = rng.standard_normal(n)
    fat = np.sqrt(f.tail / rng.chisquare(f.tail, n))
    own = rng.standard_normal((n, f.loans))
    health = (np.sqrt(f.link) * economy[:, None] + np.sqrt(1 - f.link) * own) * fat[:, None]
    life = 1 - (1 - f.chance) ** f.years
    bad = health < student.ppf(life, f.tail)
    share = bad.mean(1)
    noise = rng.normal(0, 0.08, n)
    back = np.clip(f.recovery - f.slide * (share - life) + noise, 0.05, 0.95)
    return share * (1 - back), share


def shortfall(x: np.ndarray, level: float = 0.99) -> float:
    return float(x[x >= np.quantile(x, level)].mean())


def layers(x: np.ndarray) -> dict[str, float]:
    """Average loss of each layer: the first 10%, the next 25%, and the safest 65%."""
    cut = {"first loss": (0.0, 0.10), "middle": (0.10, 0.35), "senior": (0.35, 1.0)}
    return {k: float(np.clip((x - a) / (b - a), 0, 1).mean()) for k, (a, b) in cut.items()}


CLAUSES = (
    ("Total debt shall not exceed {a:.2f}x EBITDA, stepping down to {b:.2f}x after 24 months.", "b"),
    ("Debt shall not exceed {a:.2f}x EBITDA, except that after any acquisition above ${c} million the "
     "limit is {b:.2f}x for four quarters.", "a"),
    ("Interest coverage shall be at least {a:.2f}x. EBITDA may include expected savings of up to {c}% "
     "of EBITDA.", "a"),
    ("Dividends are allowed only if debt is below {b:.2f}x EBITDA, tested before the payment; the "
     "general limit remains {a:.2f}x.", "b"),
)  # fmt: skip
ASKS = ("What limit applies in year three?", "What limit applies with no acquisition?",
        "What is the minimum coverage?", "What limit applies to paying a dividend?")  # fmt: skip


def clauses(n: int = 120) -> list[Item]:
    rng, out = np.random.default_rng(0), []
    for i in range(n):
        text, key = CLAUSES[i % 4]
        v = {
            "a": rng.integers(18, 30) / 4,
            "b": rng.integers(8, 17) / 4,
            "c": int(rng.integers(10, 30)),
        }
        out.append(Item(f"CLAUSE: {text.format(**v)}\nQUESTION: {ASKS[i % 4]}", f"{v[key]:.2f}"))
    return out


def workbook(f: Fund, x: np.ndarray) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("One loan", "Does the margin pay for the risk?", (40, *[12] * 6))
    for i, (k, v, z) in enumerate([("Chance of default a year", f.chance, "0.0%"), ("Recovery", f.recovery, "0%"),
                                   ("Margin over the safe rate", f.margin, "0.0%")], 4):  # fmt: skip
        b.row(s, i, k, [v], z)
    b.head(s, 9, ["Year", 1, 2, 3, 4, 5])
    b.row(
        s, 10, "Still paying at the start", ["=1", *[f"={c}10*(1-$B$4)" for c in "BCDE"]], "0.000"
    )
    b.row(s, 11, "Margin earned", [f"={c}10*(1-$B$4)*$B$6" for c in "BCDEF"], "0.0000")
    b.row(s, 12, "Expected loss", [f"={c}10*$B$4*(1-$B$5)" for c in "BCDEF"], "0.0000")
    b.row(s, 14, "Margin less loss, whole life", ["=SUM(B11:F11)-SUM(B12:F12)"], "0.0%")
    b.row(s, 15, "Break-even default rate", ["=B6/(B6+1-B5)"], "0.0%")
    t = b.sheet("Layers", "Who loses what, from 1,000 futures", (12, 12, 12, 12, 12))
    b.head(t, 3, ["Future", "Fund loss", "First loss", "Middle", "Senior"])
    for i, v in enumerate(x[:1000], 4):
        b.row(t, i, str(i - 3), [float(v), f"=MIN(B{i}/0.1,1)", f"=MAX(MIN((B{i}-0.1)/0.25,1),0)",
                                 f"=MAX((B{i}-0.35)/0.65,0)"], "0.000")  # fmt: skip
    q = "'One loan'!"
    alive = (1 - f.chance) ** np.arange(5)
    want = (alive * ((1 - f.chance) * f.margin - f.chance * (1 - f.recovery))).sum()
    b.check("Lifetime margin matches Python", f"=ABS({q}B14-{want:.10f})<0.000001")
    b.check("Layers add up to the fund", "=ABS(0.1*SUM(Layers!C4:C1003)+0.25*SUM(Layers!D4:D1003)"
            "+0.65*SUM(Layers!E4:E1003)-SUM(Layers!B4:B1003))<0.0001")  # fmt: skip
    b.check("Default rate is below break-even", f"={q}B4<{q}B15")
    return b


def run() -> Result:
    f = Fund()
    x, bad = losses(f)
    es = shortfall(x)
    lo, hi = stats.boot(x[:20_000], shortfall, 1, 300)
    earn = f.margin * f.years * (1 - bad / 2) - x
    lose = float((earn < 0).mean())
    alone, _ = losses(replace(f, link=0.0, tail=1000.0, slide=0.0))
    calm, _ = losses(replace(f, tail=1000.0))
    slump, _ = losses(replace(f, chance=0.07))
    lay = layers(x)
    test = losses(replace(f, link=0.0, tail=1000.0), 4000, 7)[1]
    p = float(stats.st.binomtest(int((bad >= 0.4).sum()), len(bad),
                                 max(float((test >= 0.4).mean()), 1e-6)).pvalue)  # fmt: skip
    return Result(
        SPEC, "2026-12-24",
        [Estimate("Loss in the worst 1% of futures", es, lo, hi, "40,000 futures"),
         Estimate("Chance the fund loses money over five years", lose, *stats.wilson(
             int(lose * 4000), 4000), "margin less losses")],
        [LuckTest("Sixteen or more defaults happen more than separate loans allow", p,
                  f"{(bad >= 0.4).mean():.2%} of futures")],
        [Attack("Pretend the loans are separate", es, shortfall(alone), "the mistake of 2008"),
         Attack("Keep the link but use a bell curve", es, shortfall(calm), "tails still matter"),
         Attack("Default rate doubles", es, shortfall(slump), "a recession")],
        workbook(f, x), clauses(), ["right", "wrong", "missed the exception"],
        f"Lend, but size the fund for a {es:.0%} loss, not the {shortfall(alone):.0%} you get by "
        "treating each loan as separate.",
        [f"The fund loses money in {lose:.1%} of futures, even with a 5.5% margin.",
         f"The first 10% layer expects to lose {lay['first loss']:.0%} of its money; the senior layer "
         f"{lay['senior']:.2%}.",
         f"One loan breaks even at a {f.margin / (f.margin + 1 - f.recovery):.0%} yearly default rate."],
        ["Default rates above 5% a year for two quarters.", "Recoveries below 50% on 10 real cases."],
        ["Default, recovery and link figures are assumptions to replace with your fund's own.",
         "Private loans are rarely sold, so losses show up late."],
        [yield_call("14", "3 Mo", "3-month")],
    )  # fmt: skip


__all__ = ["Fund", "clauses", "layers", "losses", "norm", "run"]
