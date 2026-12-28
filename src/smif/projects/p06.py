"""Value Watsco, then ask whether this kind of valuation has ever worked."""

from __future__ import annotations

from scipy.optimize import brentq
from scipy.stats import norm, spearmanr

from ..choice import rename, subject
from ..data import last_price, prices, treasury_curve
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
from ..sec import FIRMS, PANEL, Company

SPEC = Spec(
    6,
    "DCF engine that is tested on its own past",
    "What is Watsco worth, and did this method predict anything over the last ten years?",
    "The same valuation is run on nine companies for past years, seeing only what was filed then.",
    ("every owner, share and stock payment counted", "50,000 linked scenarios",
     "point-in-time backtest", "reverse DCF"),
    "AI plays a hostile valuation reviewer in a two-round debate, may use only your table, and "
    "each objection is priced by the model before you accept it.",
)  # fmt: skip
PREMIUM, FOREVER, YEARS = 0.0423, 0.03, 10
OLD = ("COST", "HD", "LOW", "KO", "PEP", "MCD", "TGT", "JNJ", "CAT")


def dcf(cash: float, growth: float, rate: float, forever: float = FOREVER) -> float:
    """Value of a cash flow whose growth fades in a straight line to the forever rate."""
    g = np.linspace(growth, forever, YEARS)
    flow = cash * np.cumprod(1 + g)
    now = (flow / (1 + rate) ** np.arange(1, YEARS + 1)).sum()
    return float(now + flow[-1] * (1 + forever) / (rate - forever) / (1 + rate) ** YEARS)


def owner_cash(c: Company, years: int = 5) -> float:
    """Normal cash flow: average margin after equipment and stock pay, on today's sales."""
    y = {k: c.annual(k).tail(years) for k in ("cfo", "capex", "sbc", "revenue")}
    free = y["cfo"] - y["capex"] - y["sbc"].reindex(y["cfo"].index).fillna(0)
    return float((free / y["revenue"]).mean() * c.ltm("revenue"))


def inputs(c: Company, rate10: float) -> dict[str, float]:
    s = c.annual("revenue").tail(6)
    return {
        "cash": owner_cash(c), "growth": float(np.clip((s.iloc[-1] / s.iloc[0]) ** 0.2 - 1, 0, 0.12)),
        "rate": rate10 + PREMIUM, "outside": c.outsiders(), "shares": c.shares(),
        "net_cash": c.latest("cash") - c.latest("debt"),
    }  # fmt: skip


def per_share(x: dict[str, float], **new: float) -> float:
    x = x | new
    return (dcf(x["cash"], x["growth"], x["rate"]) * (1 - x["outside"]) + x["net_cash"]) / x[
        "shares"
    ]


def backtest() -> pd.DataFrame:
    """Each April: value against price, then what the shares did over three years."""
    curve, out = treasury_curve(*range(2017, 2024))["10 Yr"] / 100, []
    market = prices("SPY")
    for t in OLD:
        p, total = prices(t, dividends=False), prices(t)
        for y in range(2017, 2024):
            day = pd.Timestamp(y, 4, 3)
            c = PANEL.get(t, FIRMS.get(t)).on(str(day.date()))
            try:
                v = per_share(inputs(c, float(curve.asof(day))))
            except (ValueError, IndexError, ZeroDivisionError):
                continue
            end = day + pd.DateOffset(years=3)
            later = np.log(total.asof(end) / total.asof(day)) - np.log(
                market.asof(end) / market.asof(day))  # fmt: skip
            out.append((t, y, v / p.asof(day) - 1, later))
    return pd.DataFrame(out, columns=["firm", "year", "upside", "later"]).dropna()


def scenarios(x: dict[str, float], n: int = 50_000) -> np.ndarray:
    """Growth and margin move together; rates move against growth."""
    link = np.array([[1, 0.4, 0.2], [0.4, 1, 0], [0.2, 0, 1]])
    z = np.random.default_rng(7).multivariate_normal(np.zeros(3), link, n)
    u = norm.cdf(z)
    growth = np.clip(norm.ppf(u[:, 0], x["growth"], 0.025), -0.05, 0.15)
    cash = x["cash"] * np.exp(norm.ppf(u[:, 1], -0.01, 0.15))
    rate = np.clip(norm.ppf(u[:, 2], x["rate"], 0.007), FOREVER + 0.03, None)
    g = growth[:, None] + (FOREVER - growth[:, None]) * np.arange(YEARS) / (YEARS - 1)
    flow = cash[:, None] * np.cumprod(1 + g, 1)
    t = np.arange(1, YEARS + 1)
    v = (flow / (1 + rate[:, None]) ** t).sum(1)
    v += flow[:, -1] * (1 + FOREVER) / (rate - FOREVER) / (1 + rate) ** YEARS
    return (v * (1 - x["outside"]) + x["net_cash"]) / x["shares"]


def workbook(x: dict[str, float], price: float) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Inputs", "Watsco: change the blue cells", (44, 16))
    rows = [("Owner cash flow, $m", x["cash"] / 1e6, "#,##0.0"), ("Growth in year 1", x["growth"], "0.0%"),
            ("Growth for ever", FOREVER, "0.0%"), ("10-year Treasury", x["rate"] - PREMIUM, "0.00%"),
            ("Premium for owning shares", PREMIUM, "0.00%"), ("Outside owners' share", x["outside"], "0.0%"),
            ("Cash less debt, $m", x["net_cash"] / 1e6, "#,##0.0"), ("Shares, m", x["shares"] / 1e6, "0.00"),
            ("Price, $", price, "0.00")]  # fmt: skip
    for i, (k, v, f) in enumerate(rows, 4):
        b.row(s, i, k, [v], f)
    b.row(s, 14, "Discount rate", ["=B7+B8"], "0.00%")
    m = b.sheet("DCF", "Ten years, then for ever", (30, *[11] * 10))
    cols = "BCDEFGHIJK"
    b.head(m, 3, ["Year", *range(1, 11)])
    b.row(
        m, 4, "Growth", [f"=Inputs!$B$5+(Inputs!$B$6-Inputs!$B$5)*{i}/9" for i in range(10)], "0.0%"
    )
    b.row(m, 5, "Cash flow", ["=Inputs!$B$4*(1+B4)", *[f"={a}5*(1+{c}4)" for a, c in zip(
        cols, cols[1:], strict=False)]])  # fmt: skip
    b.row(m, 6, "Value today", [f"={c}5/(1+Inputs!$B$14)^{i}" for i, c in enumerate(cols, 1)])
    b.row(
        m,
        8,
        "After year 10",
        ["=K5*(1+Inputs!$B$6)/(Inputs!$B$14-Inputs!$B$6)/(1+Inputs!$B$14)^10"],
    )
    b.row(m, 9, "Whole business", ["=SUM(B6:K6)+B8"])
    b.row(m, 10, "Less outside owners", ["=-B9*Inputs!$B$9"])
    b.row(m, 11, "Plus cash less debt", ["=Inputs!$B$10"])
    b.row(m, 12, "Value per share, $", ["=SUM(B9:B11)/Inputs!$B$11"], "0.00")
    b.row(m, 13, "Against the price", ["=B12/Inputs!$B$12-1"], "0.0%")
    b.check("Excel and Python agree to a cent", f"=ABS(DCF!B12-{per_share(x):.8f})<0.01")
    b.check("Growth for ever is below the Treasury rate", "=Inputs!B6<Inputs!B7")
    b.check("Value after year 10 is under 75%", "=DCF!B8/DCF!B9<0.75")
    return b


def run() -> Result:
    c, name = subject(6)
    price = last_price(c.ticker)
    x = inputs(c, 0.0504)
    if x["cash"] <= 0:
        raise ValueError(
            f"{name} doesn't earn cash after equipment and stock pay: a DCF can't value it"
        )
    v = per_share(x)
    d = c.rows("WeightedAverageNumberOfDilutedSharesOutstanding", "shares")
    average = float(max(d, key=lambda z: (z["end"], z["start"]))["val"])
    lo, hi = np.percentile(scenarios(x), [2.5, 97.5])
    h = backtest()
    f = lambda a, b: spearmanr(a, b).statistic
    skill = f(h.upside, h.later)
    p = stats.shuffle_p(h.upside.to_numpy(), h.later.to_numpy(), f, 2000)
    rows = h[["upside", "later"]].to_numpy()
    slo, shi = stats.boot(rows, lambda z: f(z[:, 0], z[:, 1]), 7)
    pay = c.annual("sbc")
    s = float(pay.iloc[-1]) if len(pay) else 0.0
    need = brentq(lambda g: per_share(x, growth=g) - price, -0.1, 0.6)
    facts = {"value": v, "price": price, "growth needed %": 100 * need, "cash flow m": x["cash"] / 1e6,
             "shares m": x["shares"] / 1e6, "outside owners %": 100 * x["outside"]}  # fmt: skip
    out = Result(
        SPEC, "2026-12-24",
        [Estimate("Watsco, $ a share", v, lo, hi, "50,000 linked scenarios"),
         Estimate("Did past upside predict returns? (rank link)", skill, slo, shi,
                  f"{len(h)} past valuations, in company blocks")],
        [LuckTest("Past upside and later returns", p,
                  "the method has shown skill" if p < 0.05 and skill > 0 else "no proven skill")],
        [Attack("Forget the outside owners", v, per_share(x, outside=0.0), "our first mistake"),
         Attack("Use the average share count", v, per_share(x, shares=average), "our second"),
         Attack("Ignore stock pay", v, per_share(x, cash=x["cash"] + s), "the usual shortcut"),
         Attack("Rates one point higher", v, per_share(x, rate=x["rate"] + 0.01), "real risk")],
        workbook(x, price), true_false(facts), ["supported", "contradicted"],
        f"{'Look closer at' if v > price * 1.15 else 'Do not buy'} Watsco on this model: it says ${v:.0f} against a price of ${price:.0f}, and the "
        f"price needs growth to start at {need:.0%}.",
        [f"Skipping outside owners, stock pay and some shares would have shown "
             f"${per_share(x, outside=0.0, shares=average, cash=x['cash'] + s):.0f}, not ${v:.0f}.",
         f"Over {len(h)} past cases the method's upside had a {skill:.2f} link with later returns.",
         f"The 95% range is ${lo:.0f} to ${hi:.0f}, so be humble about any single number."],
        [f"Sales growth above {need:.0%} for four quarters.", "A price below "
         f"${v * 0.85:.0f}, which leaves a 15% cushion."],
        ["Nine large survivors are an easy test; failed companies are missing.",
         "One premium is used for every company and year, and rivals' share splits are avoided."],
        [Prediction("06", "Watsco revenue for full year 2026, $ billions",
                    round(c.ltm("revenue") / 1e9 * 0.98, 2), round(c.ltm("revenue") / 1e9 * 1.02, 2),
                    "2027-03-01", "Watsco 10-K for 2026")],
    )  # fmt: skip
    return rename(out, {"Watsco": name})
