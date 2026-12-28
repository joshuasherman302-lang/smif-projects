"""How close is each company to failing, judged by its shares and not its story?"""

from __future__ import annotations

from scipy.optimize import fsolve
from scipy.stats import norm, spearmanr

from ..choice import rename, subject
from ..data import last_price, prices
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
    sentences,
    stats,
)  # fmt: skip
from ..sec import FIRMS, TRAVEL

SPEC = Spec(
    2,
    "Default-distance ratings desk",
    "Which travel and Florida companies could stop paying their debts, and how sure can you be?",
    "It treats shares as an option on the company, solving two equations at once for each firm.",
    ("Merton structural model", "block bootstrap of daily returns",
     "stress that moves price and risk together", "check against interest coverage"),
    "AI reads debt and liquidity sentences as good or bad for a lender. It is scored against two "
    "people, then its label is tested for whether it adds anything beyond the numbers.",
)  # fmt: skip
YEAR = 252**0.5
NAMES = ["RCL", "CCL", "NCLH", "COST", "WKC", "MTZ", "R", "MAR", "HLT", "MGM", "WYNN", "LVS",
         "DAL", "UAL", "LUV", "EXPE", "BKNG", "DIS"]  # fmt: skip


def distance(e: float, vol: float, debt: float, rate: float = 0.045) -> float:
    """Merton: how many bad years' worth of movement sit between assets and debt."""

    def gap(x: np.ndarray) -> list[float]:
        a, s = np.exp(x)
        d1 = (np.log(a / debt) + rate + s * s / 2) / s
        call = a * norm.cdf(d1) - debt * np.exp(-rate) * norm.cdf(d1 - s)
        return [call / e - 1, norm.cdf(d1) * s * a / (vol * e) - 1]

    a, s = np.exp(fsolve(gap, np.log([e + debt, vol * e / (e + debt)])))
    return float((np.log(a / debt) + rate - s * s / 2) / s)


def table() -> pd.DataFrame:
    me, _ = subject(2)
    every, out = FIRMS | TRAVEL | {me.ticker: me}, {}
    for t in dict.fromkeys([*NAMES, me.ticker]):
        c = every[t]
        r = np.log(prices(t)).diff().dropna().tail(252).to_numpy()
        debt, e = c.latest("debt"), last_price(t) * c.shares()
        if debt <= 0:
            continue
        try:
            cover = c.ebit() / c.ltm("interest")
        except ValueError:
            continue

        lo, hi = stats.boot(r, lambda z, e=e, d=debt: distance(e, z.std() * YEAR, d), 10, 200)
        out[t] = {"equity": e, "debt": debt, "vol": r.std() * YEAR, "cover": cover,
                  "dd": distance(e, r.std() * YEAR, debt), "lo": lo, "hi": hi}  # fmt: skip
    return pd.DataFrame(out).T


def workbook(d: pd.DataFrame) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Ratings", "Distance to default, $ billions", (12, 11, 11, 11, 11, 11, 12, 12))
    b.head(s, 3, ["Firm", "Equity", "Debt", "Share risk", "Coverage", "Leverage", "Quick DD",
                  "Merton DD", "Chance %"])  # fmt: skip
    for i, (t, r) in enumerate(d.iterrows(), 4):
        b.row(s, i, t, [r.equity / 1e9, r.debt / 1e9], "0.0")
        b.row(s, i, t, [r.vol, r.cover], "0.00", 4)
        b.row(s, i, t, [f"=C{i}/(B{i}+C{i})", f"=(LN((B{i}+C{i})/C{i}))/(D{i}*B{i}/(B{i}+C{i}))"],
              "0.00", 6)  # fmt: skip
        b.row(s, i, t, [r.dd, f"=100*NORMSDIST(-H{i})"], "0.00", 8)
    n = len(d) + 3
    b.check("Leverage is between 0 and 1", f"=AND(MIN(Ratings!F4:F{n})>=0,MAX(Ratings!F4:F{n})<=1)")
    b.check("Every firm is rated", f"=COUNT(Ratings!H4:H{n})={len(d)}")
    b.check("Quick and full methods agree on the safest firm",
            f"=INDEX(Ratings!A4:A{n},MATCH(MAX(Ratings!G4:G{n}),Ratings!G4:G{n},0))="
            f"INDEX(Ratings!A4:A{n},MATCH(MAX(Ratings!H4:H{n}),Ratings!H4:H{n},0))")  # fmt: skip
    return b


def run() -> Result:
    d = table()
    f = lambda x, y: spearmanr(x, y).statistic
    p = stats.shuffle_p(d.dd.to_numpy(), d.cover.to_numpy(), f, 2000)
    me, name = subject(2)
    if me.ticker not in d.index:
        raise ValueError(f"{name} reports no debt or interest: pick a company that borrows")
    n, weak = d.loc[me.ticker], d.dd.drop(me.ticker).idxmin()
    shock = lambda drop, up: distance(n.equity * (1 - drop), n.vol * up, n.debt)
    out = Result(
        SPEC, "2026-12-24",
        [Estimate("Norwegian: distance to default", n.dd, n.lo, n.hi, "10-day blocks of returns"),
         Estimate(f"Next weakest firm ({weak})", d.dd[weak], d.lo[weak], d.hi[weak], "same")],
        [LuckTest("Shares and accounts rank the firms alike", p,
                  f"rank link only {f(d.dd, d.cover):.2f} across {len(d)} firms: never rely on one of them")],
        [Attack("Norwegian's shares fall 30%", n.dd, shock(0.3, 1.0), "price only"),
         Attack("Fall 30% and risk doubles", n.dd, shock(0.3, 2.0), "how crises really arrive"),
         Attack("Debt is 20% higher than reported", n.dd,
                distance(n.equity, n.vol, n.debt * 1.2), "hidden leases or guarantees")],
        workbook(d), sentences(r"debt|liquidity|credit|borrow|covenant|matur|notes|interest|loan|cash|obligation"),
        ["good for a lender", "bad for a lender", "neutral"],
        ("Lend to Norwegian only with security" if shock(0.3, 2.0) < 1 else "Norwegian can borrow without security")
        + f": its distance to default is {n.dd:.1f}, and a 30% "
        f"share fall with doubled risk takes it to {shock(0.3, 2.0):.1f}.",
        [f"Norwegian ranks {int(d.dd.rank()[me.ticker])} of {len(d)} firms, where 1 is closest to failing; {weak} is the weakest of the others.",
         "Price and account measures were built separately and are compared, not blended.",
         "The stress moves price and risk together, because that is what happened in 2020."],
        [f"Norwegian's interest coverage rising above 3.0 (now {n.cover:.1f}).",
         "Debt below 4 times yearly cash profit for two quarters."],
        ["Merton assumes all debt is due in one year and prices move smoothly.",
         "It ranks firms well but usually understates the true chance of default."],
        [Prediction("02", "Norwegian operating profit divided by interest, full year 2026",
                    round(n.cover * 0.8, 2), round(n.cover * 1.2, 2), "2027-03-05",
                    "Norwegian 10-K for 2026")],
    )  # fmt: skip
    return rename(out, {"Norwegian": name})
