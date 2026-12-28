"""Daily risk limits that still hold when markets change character."""

from __future__ import annotations

from scipy.stats import genpareto, norm

from ..choice import picked
from ..data import french, prices
from ..kit import (
    Attack,
    Book,
    Estimate,
    LuckTest,
    Result,
    Spec,
    leak_items,
    np,
    pd,
    stats,
    yield_call,
)  # fmt: skip

SPEC = Spec(
    24,
    "Risk limits that survive regime change",
    "Which daily loss limit keeps its promise in every decade, and how bad are the days beyond it?",
    "Five methods make a promise every day for 25 years. Each must pass tests on how often, how "
    "bunched and how large its misses are.",
    ("filtered historical simulation", "extreme value theory for the tail",
     "tests of count, bunching and size", "joint score for limit and shortfall"),
    "AI explains today's number to a non-expert and is marked on whether it says 'can't lose more "
    "than', the classic false claim. It also reviews 132 code snippets for hidden look-ahead.",
)  # fmt: skip
Q, WINDOW = 0.01, 500


def limits(r: pd.Series) -> dict[str, pd.DataFrame]:
    """For each method: the 1% limit and the average loss beyond it, known the day before."""
    vol = ((r**2).ewm(alpha=0.06).mean() ** 0.5).shift(1)
    z = r / vol
    out = {}
    past = r.rolling(WINDOW)
    out["history"] = pd.DataFrame(
        {"var": past.quantile(Q), "es": past.apply(_tail, raw=True)}
    ).shift(1)
    m, s = past.mean().shift(1), past.std().shift(1)
    beyond = norm.pdf(norm.ppf(Q)) / Q
    out["bell curve"] = pd.DataFrame({"var": m + norm.ppf(Q) * s, "es": m - beyond * s})
    out["fast bell curve"] = pd.DataFrame({"var": norm.ppf(Q) * vol, "es": -beyond * vol})
    zp = z.rolling(WINDOW)
    out["scaled history"] = pd.DataFrame({"var": zp.quantile(Q).shift(1) * vol,
                                          "es": zp.apply(_tail, raw=True).shift(1) * vol})  # fmt: skip
    rows = {}
    x = z.to_numpy()
    for i in range(WINDOW + 40, len(x), 21):  # refit the tail once a month
        loss = -x[max(20, i - 1000) : i]
        u = np.quantile(loss, 0.93)
        c, _, b = genpareto.fit(loss[loss > u] - u, floc=0)
        c = float(np.clip(c, -0.3, 0.4))
        v = u + b / c * ((0.07 / Q) ** c - 1) if abs(c) > 1e-6 else u + b * np.log(0.07 / Q)
        rows[z.index[i]] = (-v, -(v + b - c * u) / (1 - c))
    t = pd.DataFrame(rows, index=["var", "es"]).T.reindex(z.index).ffill()
    out["extreme value"] = t.mul(vol, axis=0)
    return out


def _tail(a: np.ndarray) -> float:
    k = max(1, int(len(a) * Q))
    return float(np.partition(a, k)[:k].mean())


def bunched(h: np.ndarray) -> float:
    """p-value for 'a miss today says nothing about tomorrow' (Christoffersen)."""
    a, b = h[:-1], h[1:]
    n01, n11 = int((~a & b).sum()), int((a & b).sum())
    n00, n10 = int((~a & ~b).sum()), int((a & ~b).sum())
    p, p0, p1 = (n01 + n11) / len(a), n01 / (n00 + n01), max(n11 / max(n10 + n11, 1), 1e-9)
    ll = lambda s, f, q: s * np.log(q) + f * np.log(1 - q)
    return float(
        stats.st.chi2.sf(
            -2 * (ll(n01 + n11, n00 + n10, p) - ll(n01, n00, p0) - ll(n11, n10, p1)), 1
        )
    )


def score(r: pd.Series, f: pd.DataFrame) -> pd.Series:
    """Fissler-Ziegel: rewards getting the limit and the loss beyond it right together."""
    hit = (r <= f["var"]).astype(float)
    return -hit * (f["var"] - r) / (Q * f.es) + f["var"] / f.es + np.log(-f.es) - 1


def workbook(r: pd.Series, f: pd.DataFrame) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Days", "The last 750 days on $1 million", (14, 13, 13, 10, 13))
    b.head(s, 3, ["Day", "Profit, $", "Limit, $", "Miss", "Beyond, $"])
    d = pd.DataFrame({"r": r, "v": f["var"]}).tail(750)
    for i, (day, x) in enumerate(d.iterrows(), 4):
        b.row(s, i, str(day.date()), [1e6 * x.r, 1e6 * x.v], "#,##0")
        b.row(s, i, str(day.date()), [f"=IF(B{i}<C{i},1,0)", f"=D{i}*(C{i}-B{i})"], "#,##0", 4)
    t = b.sheet("Report", "One-page risk report", (44, 16))
    b.row(t, 4, "Limit for tomorrow's kind of day, $", ["=-Days!C753"], "#,##0")
    b.row(t, 5, "Misses in 750 days", ["=SUM(Days!D4:D753)"], "0")
    b.row(t, 6, "Misses promised", ["=750*0.01"], "0.0")
    b.row(t, 7, "Average loss beyond the limit, $", ["=IF(B5=0,0,SUM(Days!E4:E753)/B5)"], "#,##0")
    b.row(t, 8, "Color", ['=IF(B5<=12,"green",IF(B5<=17,"yellow","red"))'])
    b.check("Misses match Python", f"=Report!B5={int((d.r < d.v).sum())}")
    b.check("The limit is always a loss", "=MAX(Days!C4:C753)<0")
    b.check("Every day is there", "=COUNT(Days!B4:B753)=750")
    return b


def portfolio() -> pd.Series:
    """Ten US industries in equal parts, or the student's own shares in equal parts."""
    if not picked():
        return french("10_Industry_Portfolios_daily")["1998":].mean(axis=1) / 100
    if len(picked()) < 5:
        raise ValueError("name at least five shares")
    d = pd.concat([prices(t, "max") for t in picked()], axis=1).dropna().pct_change().dropna()
    if len(d) < 2500:
        raise ValueError("your youngest share needs at least ten years of prices")
    return d.mean(axis=1)


def run() -> Result:
    r = portfolio()
    f = limits(r)
    ok = pd.concat([x["var"] for x in f.values()], axis=1).notna().all(axis=1)
    r = r[ok]
    f = {k: x[ok] for k, x in f.items()}
    miss = {k: (r < x["var"]).to_numpy() for k, x in f.items()}
    n = len(r)
    p = stats.holm({k: stats.kupiec(int(h.sum()), n, Q) for k, h in miss.items()})
    fz = {k: score(r, x) for k, x in f.items()}
    best = min(fz, key=lambda k: fz[k].mean())
    h = miss[best]
    lo, hi = stats.boot(h.astype(float), lambda z: 100 * z.mean(), 21, 800)
    sever = (r / f[best].es)[h]
    slo, shi = stats.boot(sever.to_numpy(), np.mean, 1, 800)
    dm = stats.hac_t((fz["history"] - fz[best]).to_numpy(), 21)
    decade = pd.Series(h, r.index).groupby(r.index.year // 5 * 5).mean() * 100
    old = r.index[0].year < 2006
    a, z, storm = ("2007-07", "2009-06", "2007 to 2009") if old else ("2020-02", "2020-12", "2020")
    crisis = pd.Series(h, r.index)[a:z].mean() * 100
    bell = 100 * miss["bell curve"].mean()
    return Result(
        SPEC, str(r.index[-1].date()),
        [Estimate(f"Days beyond the 1% limit, '{best}', %", 100 * h.mean(), lo, hi, "21-day blocks"),
         Estimate("Size of a miss against what was forecast", float(sever.mean()), slo, shi, "1.00 is honest")],
        [LuckTest(f"'{k}' keeps the 1% promise", v, f"{int(miss[k].sum())} misses, {n * Q:.0f} promised")
         for k, v in p.items()]
        + [LuckTest(f"'{best}' misses come in bunches", bunched(h), "low means they still do"),
           LuckTest(f"'{best}' scores better than plain history", dm[1], f"t = {dm[0]:.1f}")],
        [Attack("Worst five-year stretch", 100 * h.mean(), float(decade.max()), f"starting {decade.idxmax()}"),
         Attack(f"The {storm} crisis", 100 * h.mean(), float(crisis), "the crisis alone"),
         Attack("Use a bell curve instead", 100 * h.mean(), float(bell), "the textbook method")],
        workbook(r, f[best]), leak_items(seed=9), ["clean", "sees the future", "wrong units"],
        ("" if p[best] > 0.05 else "No method kept its promise, so add a safety margin. ")
        + f"Set limits with '{best}': it was beaten on {100 * h.mean():.2f}% of {n:,} days against a "
        f"promise of 1%, while the bell curve was beaten on {bell:.2f}%.",
        [f"In the {storm} crisis it was beaten on {crisis:.1f}% of days, so limits must be cut in a storm.",
         f"When it was beaten, the loss was {sever.mean():.2f} times the forecast on average.",
         f"All {len(f)} methods were tested on the same days and charged for it."],
        ["More than 17 misses in any 750 days.", "Misses averaging over 1.3 times the forecast loss."],
        ["One mix of US industries: no bonds, options or currencies.",
         "A limit says how often, never how much worse it can get."],
        [yield_call("24", "2 Yr", "2-year")],
    )  # fmt: skip
