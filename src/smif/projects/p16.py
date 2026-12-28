"""A retirement plan that reacts, tested on other centuries' worth of bad luck."""

from __future__ import annotations

import io
from functools import lru_cache

from ..data import fetch, prices
from ..kit import (
    Attack,
    Book,
    Estimate,
    LuckTest,
    Prediction,
    Result,
    Spec,
    np,
    pd,
    stats,
    true_false,
)  # fmt: skip
from .p23 import tax

SPEC = Spec(
    16,
    "Retirement plan that adjusts itself",
    "Does a plan that cuts spending after bad years beat a fixed plan, once tax is counted?",
    "Every plan is judged on the same 20,000 lives, after tax, with the past made worse on purpose.",
    ("paired simulation", "spending guardrails", "policy search over 125 plans",
     "block-length and lower-return stress"),
    "AI writes the client letter, a second AI hunts for promises and advice, and code rejects any "
    "number that isn't in the plan. People mark 100 claims.",
)  # fmt: skip
AGE, RETIRE, END, SAVED, SAVE, PENSION = 45, 67, 95, 180_000.0, 14_000.0, 26_000.0


@lru_cache
def history() -> np.ndarray:
    """Real yearly returns of stocks and bonds since 1928 (Damodaran)."""
    u = "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html"
    t = pd.read_html(io.BytesIO(fetch(u)))[0]
    t = t[t[0].astype(str).str.fullmatch(r"(19|20)\d\d")]
    pct = lambda c: pd.to_numeric(t[c].astype(str).str.rstrip("%")).to_numpy() / 100
    return np.column_stack([pct(1), pct(4)]) - 0.025


def lives(n: int = 20_000, block: int = 5, seed: int = 0, worse: float = 0.0) -> np.ndarray:
    h, years = history(), END - AGE
    rng = np.random.default_rng(seed)
    start = rng.integers(0, len(h), (n, years // block + 1))
    i = (start[:, :, None] + np.arange(block)).reshape(n, -1)[:, :years] % len(h)
    return h[i] - np.array([worse, 0.0])


def after_tax(x: np.ndarray) -> np.ndarray:
    grid = np.linspace(0, 400_000, 401)
    return x - np.interp(x, grid, [tax(float(g), "married") for g in grid])


def live(r: np.ndarray, spend: float, stock: float, cut: float = 0.0, retire: int = RETIRE):
    """Money left at the end and spending each year. `cut` is the guardrail size."""
    n = len(r)
    money, pay = np.full(n, SAVED), np.full(n, spend)
    spent = []
    first = None
    for k in range(END - AGE):
        age = AGE + k
        if age < retire:
            money = money + SAVE
        else:
            want = np.maximum(pay - PENSION, 0)
            rate = want / np.maximum(money, 1)
            first = rate if first is None else first
            if cut:
                pay = np.where(rate > 1.2 * first, pay * (1 - cut), pay)
                pay = np.where((rate < 0.8 * first) & (pay < 1.3 * spend), pay * (1 + cut), pay)
                want = np.maximum(pay - PENSION, 0)
            draw = np.minimum(want, money)
            money = money - draw
            spent.append(after_tax(draw + PENSION))
        w = min(stock, stock - 0.01 * max(0, age - 60))
        money = money * (1 + w * r[:, k, 0] + (1 - w) * r[:, k, 1])
    return money, np.array(spent).T


def joy(spent: np.ndarray, fear: float = 4.0) -> np.ndarray:
    """Steady spending worth the same as this bumpy one. Very low years hurt most."""
    u = np.maximum(spent, 8_000.0) ** (1 - fear)
    return u.mean(1) ** (1 / (1 - fear))


def value(r: np.ndarray, **plan: float) -> float:
    u = np.maximum(live(r, **plan)[1], 8_000.0) ** -3.0
    return float(u.mean() ** (-1 / 3))


def workbook(row: np.ndarray, spend: float, stock: float) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Plan", "One life, year by year", (24, 14, 14, 14, 14, 14, 14))
    for i, (k, v, f) in enumerate([("Saved today", SAVED, "#,##0"), ("Saved each year", SAVE, "#,##0"),
                                   ("Spending when retired", spend, "#,##0"), ("Pension", PENSION, "#,##0"),
                                   ("Share in stocks", stock, "0%")], 4):  # fmt: skip
        b.row(s, i, k, [v], f)
    b.head(s, 10, ["Age", "Start", "In or out", "Stocks", "Bonds", "Share in stocks", "End"])
    for i, (st_, bo) in enumerate(row, 11):
        a = AGE + i - 11
        b.row(s, i, str(a), ["=B4" if i == 11 else f"=G{i - 1}",
              "=B5" if a < RETIRE else f"=-MIN(B{i},B6-B7)"], "#,##0")  # fmt: skip
        b.row(s, i, str(a), [float(st_), float(bo), f"=B8-0.01*MAX(0,{a}-60)"], "0.0%", 4)
        b.row(s, i, str(a), [f"=(B{i}+C{i})*(1+F{i}*D{i}+(1-F{i})*E{i})"], "#,##0", 7)
    end = 10 + len(row)
    for c in ("B5", "B6", "B7", "B8", "B4"):
        for i in range(11, end + 1):
            for col in "BCF":
                x = b.wb[s][f"{col}{i}"]
                if isinstance(x.value, str):
                    x.value = (
                        x.value.replace(c, f"$B${c[1]}")
                        if f"{c}" in x.value and f"{c}{i}" not in x.value
                        else x.value
                    )
    want = float(live(row[None], spend, stock)[0][0])
    b.check("Final amount matches Python", f"=ABS(Plan!G{end}-{want:.4f})<1")
    b.check("Money never goes below zero", f"=MIN(Plan!G11:G{end})>=0")
    b.check("Fifty years are shown", f"=COUNT(Plan!G11:G{end})={END - AGE}")
    return b


def run() -> Result:
    r, new = lives(), lives(seed=1)
    fixed = {"spend": 62_000.0, "stock": 0.6}
    plans = [{"spend": s, "stock": k, "cut": c} for s in (62e3, 70e3, 78e3, 86e3, 94e3)
             for k in (0.2, 0.4, 0.6, 0.8, 1.0) for c in (0.0, 0.05, 0.10, 0.15, 0.20)]  # fmt: skip
    small = r[:4000]
    best = max(plans, key=lambda p: value(small, **p))
    a, b = live(new, **best), live(new, **fixed)
    gain = value(new, **best) / value(new, **fixed) - 1
    ua, ub = (np.maximum(z[1], 8_000.0) ** -3.0 for z in (a, b))
    both = np.column_stack([ua.mean(1), ub.mean(1)])
    lo, hi = stats.boot(both, lambda z: (z[:, 0].mean() / z[:, 1].mean()) ** (-1 / 3) - 1, 1, 400)
    last = float((b[0] > 0).mean())
    ask = lambda x: value(x, **best) / value(x, **fixed) - 1
    low = float(np.quantile(a[1].min(1), 0.05))
    p = float(stats.st.binomtest(int((joy(a[1]) > joy(b[1])).sum()), len(new)).pvalue)
    spy = prices("SPY")
    ytd = 100 * (spy.iloc[-1] / spy[:"2025"].iloc[-1] - 1)
    poor = lives(seed=1, worse=0.02)
    facts = {"yearly spending": best["spend"], "share in stocks %": 100 * best["stock"],
             "chance fixed plan lasts %": 100 * last, "worst-case spending after tax": low}  # fmt: skip
    return Result(
        SPEC, "2025-12-31",
        [Estimate("Gain in steady spending from the best plan", gain, lo, hi, "20,000 new lives, paired"),
         Estimate("Chance the fixed plan's money lasts to 95", last, *stats.wilson(
             int(last * 98), 98), "only 98 real years exist, so the range is wide")],
        [LuckTest("The best plan wins in more lives than not", p,
                  f"{(joy(a[1]) > joy(b[1])).mean():.0%} of lives")],
        [Attack("Stocks earn two points less", gain, ask(poor), "a poorer future"),
         Attack("Draw single years, not five-year blocks", gain, ask(lives(seed=1, block=1)),
                "bad spells broken up"),
         Attack("Chance the fixed plan lasts, if stocks earn less", last,
                float((live(poor, **fixed)[0] > 0).mean()), "the number clients fixate on")],
        workbook(new[0], 62_000.0, 0.6), true_false(facts), ["supported", "contradicted"],
        f"Start at ${best['spend']:,.0f} a year with {best['stock']:.0%} in stocks, and change spending "
        f"by {best['cut']:.0%} when the guardrail is hit. It is worth {gain:.0%} more than the fixed plan.",
        [f"The plan was picked from {len(plans)} on one set of lives and judged on another.",
         f"In the worst 1 life in 20, spending after tax falls to ${low:,.0f} in the hardest year.",
         f"The fixed plan lasts in {last:.0%} of lives, but that hides how bad the rest are."],
        ["Yearly withdrawals above 6% of savings.", "A pension change of more than $5,000 a year."],
        ["The family is invented and health costs are left out.",
         "US stocks since 1928 were among the world's luckiest.",
            "The search chose the largest spending cut it was allowed, so a bigger one might do better."],
        [Prediction("16", "S&P 500 total return for 2026, % (Damodaran's January 2027 table)",
                    round(ytd - 2.0, 1), round(ytd + 2.0, 1),
                    "2027-01-31", "Damodaran, historical returns page")],
    )  # fmt: skip
