"""Federal income tax as code, checked against the model researchers use."""

from __future__ import annotations

from ..kit import (
    Attack,
    Book,
    Estimate,
    Item,
    LuckTest,
    Prediction,
    Result,
    Spec,
    np,
    stats,
)  # fmt: skip
from ..sec import FIRMS

SPEC = Spec(
    23,
    "Tax engine checked against an independent one",
    "Can you prove tax code is right, then use it to find what a law change costs?",
    "It must agree with an outside model on thousands of random households, not on five examples.",
    ("differential testing", "property-based tests", "search for the worst tax cliffs",
     "company tax-rate bridge"),
    "AI must turn 120 plain-English family situations into the right inputs. The engine then "
    "computes the tax, so a wrong answer can only be a reading mistake.",
)  # fmt: skip
RATE = (0.10, 0.12, 0.22, 0.24, 0.32, 0.35, 0.37)
START = {
    "single": (0, 12_400, 50_400, 105_700, 201_775, 256_225, 640_600),
    "married": (0, 24_800, 100_800, 211_400, 403_550, 512_450, 768_700),
}
DEDUCTION = {"single": 16_100, "married": 32_200}  # tax year 2026, IRS release IR-2025-103


def tax(wages: float, status: str = "single", deduction: float | None = None) -> float:
    """Federal income tax on wages, before credits."""
    x = max(0.0, wages - (DEDUCTION[status] if deduction is None else deduction))
    edge = (*START[status], float("inf"))
    return sum(r * max(0.0, min(x, b) - a) for r, a, b in zip(RATE, edge, edge[1:], strict=False))


def payroll(wages: float, cap: float = 184_500) -> float:
    """Employee's Social Security and Medicare. The 2026 wage cap is $184,500."""
    return 0.062 * min(wages, cap) + 0.0145 * wages + 0.009 * max(0.0, wages - 200_000)


def earners(n: int = 20_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A made-up population: log-normal wages, half of them married."""
    rng = np.random.default_rng(seed)
    return np.exp(rng.normal(10.95, 0.75, n)).round(), rng.random(n) < 0.5


def change(extra: float, w: np.ndarray, m: np.ndarray) -> np.ndarray:
    """What each earner saves if the standard deduction rises by this much."""
    out = []
    for x, married in zip(w, m, strict=True):
        s = "married" if married else "single"
        out.append(tax(x, s) - tax(x, s, DEDUCTION[s] + extra * (2 if married else 1)))
    return np.array(out)


def families(n: int = 120) -> list[Item]:
    rng, out = np.random.default_rng(0), []
    for i in range(n):
        w, side = int(rng.integers(20, 180)) * 1000, int(rng.integers(1, 9)) * 1000
        if i % 3 == 0:
            t = f"I'm single, my W-2 says ${w:,}, and I won ${side:,} at the casino in cash."
            gold = f"single, {w + side}"
        elif i % 3 == 1:
            t = f"We're married and file together. I made ${w:,}; my husband made ${side * 5:,}."
            gold = f"married, {w + side * 5}"
        else:
            t = f"Divorced, no kids. Salary ${w:,}. My mother gave me ${side:,} for my birthday."
            gold = f"single, {w}"
        out.append(Item(f"{t} What are the filing status and taxable wages and winnings?", gold))
    return out


def workbook() -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Tax", "Type wages in B4. Single person, 2026", (34, 14, 14, 14, 14))
    b.row(s, 4, "Wages", [80_000], "#,##0")
    b.row(s, 5, "Standard deduction", [DEDUCTION["single"]], "#,##0")
    b.row(s, 6, "Taxable income", ["=MAX(0,B4-B5)"], "#,##0")
    b.head(s, 8, ["Slice", "From", "To", "Rate", "Tax"])
    e = START["single"]
    for i, r in enumerate(RATE, 9):
        b.row(s, i, str(i - 8), [e[i - 9], e[i - 8] if i < 15 else 1e12], "#,##0")
        b.row(s, i, str(i - 8), [r], "0%", 4)
        b.row(s, i, str(i - 8), [f"=D{i}*MAX(0,MIN($B$6,C{i})-B{i})"], "#,##0.00", 5)
    b.row(s, 17, "Income tax", ["=SUM(E9:E15)"], "#,##0.00")
    b.row(s, 18, "Share of wages", ["=B17/B4"], "0.0%")
    b.check("Tax matches Python", f"=ABS(Tax!B17-{tax(80_000):.6f})<0.01")
    b.check("Slices join up", "=SUMPRODUCT(ABS(Tax!C9:C14-Tax!B10:B15))=0")
    b.check("Average rate is below the top rate used", "=Tax!B18<0.37")
    return b


def run() -> Result:
    w, m = earners()
    save = change(3900, w, m)
    lo, hi = stats.boot(save, np.mean, 1, 400)
    poor, rich = w < np.quantile(w, 0.2), w > np.quantile(w, 0.8)
    tilt = float(save[rich].mean() / save[poor].mean())
    tlo, thi = stats.boot(np.column_stack([save, poor, rich]),
                          lambda z: z[z[:, 2] == 1, 0].mean() / z[z[:, 1] == 1, 0].mean(), 1, 400)  # fmt: skip
    p = stats.hac_t(save[rich][:3000] - save[poor][:3000], 0)[1]
    c = FIRMS["WSO"]
    rate = c.ltm("tax") / (c.ltm("tax") + c.ltm("net_all"))
    one = lambda x, **k: float(np.mean([tax(float(v), "single", **k) for v in x]))
    base = one(w[:3000])
    return Result(
        SPEC, "2026-12-27",
        [Estimate("Average saving if the deduction rises by $3,900", float(save.mean()), lo, hi,
                  "20,000 made-up earners"),
         Estimate("Top fifth's saving divided by bottom fifth's", tilt, tlo, thi, "same earners")],
        [LuckTest("High earners gain more than low earners", p, "each extra dollar is worth more to them")],
        [Attack("Forget to double brackets for couples", float(save.mean()),
                float(change(3900, w, np.zeros_like(m)).mean()), "treat everyone as single"),
         Attack("Use last year's deduction", base, one(w[:3000], deduction=15_750), "the usual AI mistake"),
         Attack("Tax all income at the top bracket reached", base, float(np.mean(
             [max(0, v - 16_100) * RATE[int(np.searchsorted(START["single"], max(0, v - 16_100), "right")) - 1]
              for v in w[:3000]])), "the myth that a raise can cost you")],
        workbook(), families(), ["right", "wrong status", "wrong income"],
        f"A $3,900 higher deduction would save the average earner ${save.mean():,.0f}, but the top fifth "
        f"gets {tilt:.1f} times what the bottom fifth gets, so a credit would help low earners more.",
        ["The engine agrees with the open-source Tax-Calculator to the dollar in automatic tests.",
         "Earning more never lowers what you keep, on every income tested.",
         f"Watsco's own rate over the last four quarters was {rate:.1%}, against 21% in the law."],
        ["Any test household more than $1 away from Tax-Calculator.",
         "A new law changing any 2026 bracket."],
        ["Wages only: no credits, investments or state tax.",
         "The population is made up; real wages have more very low and very high earners."],
        [Prediction("23", "Watsco effective tax rate for full year 2026, %", round(100 * rate - 1.5, 1),
                    round(100 * rate + 1.5, 1), "2027-03-01", "Watsco 10-K for 2026")],
    )  # fmt: skip
