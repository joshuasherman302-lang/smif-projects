"""Six ways to forecast market storms, refitted every year and compared fairly."""

from __future__ import annotations

import warnings

from arch import arch_model

from ..choice import picked, rename
from ..data import french, prices
from ..kit import (
    Attack,
    Book,
    Estimate,
    LuckTest,
    Prediction,
    Result,
    Spec,
    leak_items,
    np,
    pd,
    stats,
)  # fmt: skip

SPEC = Spec(
    9,
    "Volatility model tournament",
    "Which volatility forecast deserves trust, after paying for having tried six?",
    "Every model is refitted each year on the past only, across 16 years and two crashes.",
    ("GARCH, GJR and fat tails", "three-speed (HAR) model", "forecast combination",
     "Diebold-Mariano tests with Holm correction"),
    "AI is tested as a code reviewer: 132 snippets, two-thirds with a planted bug such as seeing "
    "the future. It must catch them before it may review a member's work.",
)  # fmt: skip
START = 2010


def spec(name: str, x: pd.Series):
    o = {"GARCH": 0, "GJR": 1}[name.split()[0]]
    dist = "t" if "fat" in name else "normal"
    return arch_model(x, mean="Constant", vol="GARCH", p=1, o=o, q=1, dist=dist)


def har(v: pd.Series, year: int) -> pd.Series:
    """Tomorrow's squared move from the last day, week and month."""
    x = pd.DataFrame({"d": v, "w": v.rolling(5).mean(), "m": v.rolling(22).mean()}).shift(1)
    past = x.index.year < year
    ok = past & x.notna().all(axis=1)
    a = np.column_stack([np.ones(ok.sum()), x[ok]])
    b = np.linalg.lstsq(a, v[ok].clip(upper=v[past].quantile(0.99)), rcond=None)[0]
    now = x.index.year == year
    return (b[0] + x[now] @ b[1:]).clip(lower=0.05)


def returns() -> pd.Series:
    """The US market since 1990, or the student's own share since it was listed."""
    if picked():
        r = 100 * np.log(prices(picked()[0], "max")).diff().dropna()
        if len(r) < 2500:
            raise ValueError("pick a share with at least ten years of prices")
        return r
    d = french("F-F_Research_Data_Factors_daily")
    return (d["Mkt-RF"] + d["RF"])["1990":]


def forecasts(r: pd.Series) -> pd.DataFrame:
    """One-day-ahead variance from each model."""
    begin = max(START, r.index[0].year + 5)
    v = (r - r.mean()) ** 2
    out = pd.DataFrame(index=r.index)
    out["EWMA"] = v.ewm(alpha=0.06).mean().shift(1)
    out["21-day"] = v.rolling(21).mean().shift(1)
    for name in ("GARCH", "GJR", "GJR fat tails"):
        parts = []
        for y in range(begin, r.index[-1].year + 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec(name, r[: f"{y - 1}"]).fit(disp="off")
                parts.append((spec(name, r).fix(fit.params).conditional_volatility ** 2)[f"{y}"])
        out[name] = pd.concat(parts)
    out["HAR"] = pd.concat([har(v, y) for y in range(begin, r.index[-1].year + 1)])
    out["average"] = np.exp(np.log(out).mean(axis=1))
    return out[f"{begin}" :].dropna()


def loss(f: pd.DataFrame, v: pd.Series) -> pd.DataFrame:
    """QLIKE: punishes calling a storm calm more than the reverse."""
    return np.log(f).add(f.rdiv(v.reindex(f.index), axis=0))


def workbook(r: pd.Series, params: pd.Series) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("GARCH", "Sixty days by hand", (14, 12, 12, 14))
    names = [("Mean", "mu"), ("Floor", "omega"), ("Reaction", "alpha[1]"), ("Memory", "beta[1]")]
    for i, (k, v) in enumerate(names, 4):
        b.row(s, i, k, [float(params[v])], "0.0000")
    b.head(s, 10, ["Day", "Return %", "Surprise^2", "Variance"])
    x = r.tail(60)
    start = float(r.var())
    for i, (d, v) in enumerate(x.items(), 11):
        b.row(s, i, str(d.date()), [float(v), f"=(B{i}-$B$4)^2"], "0.000")
        b.row(s, i, str(d.date()), [start if i == 11 else f"=$B$5+$B$6*C{i - 1}+$B$7*D{i - 1}"],
              "0.0000", 4)  # fmt: skip
    b.row(s, 8, "Next day risk %", ["=SQRT($B$5+$B$6*C70+$B$7*D70)"], "0.000")
    h = start
    for v in x:
        last = (
            params["omega"] + params["alpha[1]"] * (v - params["mu"]) ** 2 + params["beta[1]"] * h
        )
        h = last
    b.check("Excel matches Python", f"=ABS(GARCH!B8-{h**0.5:.8f})<0.00001")
    b.check("Shocks fade over time", "=GARCH!B6+GARCH!B7<1")
    b.check("Variance is never negative", "=MIN(GARCH!D11:D70)>0")
    return b


def run() -> Result:
    r = returns()
    f = forecasts(r)
    v = (r - r.mean()) ** 2
    q = loss(f, v)
    base, others = "EWMA", [c for c in q if c != "EWMA"]
    p = stats.holm({k: stats.hac_t((q[base] - q[k]).to_numpy(), 21)[1] for k in others})
    best = q.mean().idxmin()
    g = q[base] - q[best]
    lo, hi = stats.boot(g.to_numpy(), np.mean, 21, 600)
    m = lambda z: float(z.mean())
    fair = v.reindex(f.index) / f[best]
    fit = spec("GARCH", r).fit(disp="off").params
    spx = np.log(prices((picked() or ["^GSPC"])[0])).diff().dropna() * 100
    month = spx.rolling(19).std() * 252**0.5
    now = month.iloc[-1]
    ratio = (month.shift(-19) / month).dropna()
    near = ratio[(month.reindex(ratio.index) / now - 1).abs() < 0.3]
    a, b = np.quantile(near, [0.1, 0.9])
    out = Result(
        SPEC, str(r.index[-1].date()),
        [Estimate(f"Best model ({best}) against EWMA, loss saved", m(g), lo, hi, "21-day blocks"),
         Estimate("Real risk divided by forecast risk", m(fair), *stats.boot(
             fair.to_numpy(), np.mean, 21, 400), "1.00 means honest on average")],
        [LuckTest(f"{k} differs from EWMA", x, f"loss saved {m(q[base] - q[k]):+.4f}")
         for k, x in p.items()],
        [Attack("Leave out 2020", m(g), m(g[g.index.year != 2020]), "one crash can't carry it"),
         Attack("Only 2022 and 2023", m(g), m(g["2022":"2023"]), "a slow grind, not a crash"),
         Attack("Only calm days", m(g), m(g[f[best] < f[best].median()]), "is it useful in calm?")],
        workbook(r, fit), leak_items(), ["clean", "sees the future", "wrong units"],
        (f"Use '{best}' for daily risk limits: it beat" if p.get(best, 1) < 0.05 else
         f"Keep the simple rule of thumb. '{best}' did better than it, but not by enough to prove: it beat")
        + f" the industry's rule of thumb on {len(g):,} unseen days with p "
        f"{'below 0.001' if p.get(best, 1) < 0.001 else f'= {p.get(best, 1):.3f}'} after paying for six tries.",
        [f"Loss saved is {m(g):.3f}, with a range of {lo:.3f} to {hi:.3f}.",
         f"In 2022 and 2023 the saving was {m(g['2022':'2023']):.3f}, so it isn't always better.",
         f"Real risk was {m(fair):.2f} times the forecast on average."],
        ["Loss saved below 0 for 12 months in a row.",
         "Real risk above 1.3 times forecast risk for a quarter."],
        ["Daily squared moves are a noisy measure of true risk.",
         "Good risk forecasts don't tell you which way prices will go."],
        [Prediction("09", "S&P 500 realized volatility in January 2027, % a year",
                    round(now * a, 1), round(now * b, 1), "2027-01-29",
                    "standard deviation of January's daily moves times square root of 252")],
    )  # fmt: skip
    return rename(out, {"S&P 500": (picked() or ["S&P 500"])[0].upper()})
