"""Do prices finish reacting to earnings on the day, or keep drifting for weeks?"""

from __future__ import annotations

from scipy.stats import spearmanr

from ..choice import picked, rename, subject
from ..data import fetch_json, prices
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
from ..sec import FIRMS, PANEL, Company, _days
from .p19 import quarters

SPEC = Spec(
    1,
    "Earnings drift and tone engine",
    "After a company surprises investors, is the news priced in at once?",
    "Every surprise uses only numbers filed by that day, across hundreds of announcements.",
    ("event study against the market", "surprise scaled by its own history",
     "bootstrap by calendar quarter", "AI tone labels corrected with human ones (PPI)"),
    "AI labels the tone of each sentence. Two people label 100, and prediction-powered inference "
    "removes the AI's bias before tone is allowed into the drift test.",
)  # fmt: skip


def quarterly_profit(c: Company) -> pd.Series:
    """Net income by quarter end. The fourth quarter is the year minus nine months."""
    rows = [x for x in c.rows("NetIncomeLoss") if "start" in x]
    q = {x["end"]: x["val"] for x in rows if 80 < _days(x) < 100}
    for y in (x for x in rows if 350 < _days(x) < 380):
        part = [x for x in rows if x["start"] == y["start"] and 260 < _days(x) < 285]
        if part and y["end"] not in q:
            q[y["end"]] = y["val"] - part[-1]["val"]
    s = pd.Series(q, dtype=float).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def announcements(c: Company) -> pd.DatetimeIndex:
    """Days the company filed results (form 8-K, item 2.02)."""
    url = f"https://data.sec.gov/submissions/CIK{c.cik:010d}.json"
    f = pd.DataFrame(fetch_json(url)["filings"]["recent"])
    f = f[(f.form == "8-K") & f["items"].str.contains("2.02")]
    return pd.DatetimeIndex(sorted(pd.to_datetime(f.filingDate)))


def events(firms: dict[str, Company]) -> pd.DataFrame:
    """One row for each announcement: surprise, first reaction, and the drift that followed."""
    market, out = prices("SPY"), []
    for t, c in firms.items():
        q, p = quarterly_profit(c), prices(t)
        change = q - q.shift(4)
        surprise = change / change.rolling(8, min_periods=6).std().shift(1)
        extra = np.log(p).diff() - np.log(market).diff().reindex(p.index)
        for day in announcements(c):
            known = surprise[surprise.index < day].dropna()
            i = extra.index.searchsorted(day)
            if len(known) and (day - known.index[-1]).days < 75 and 5 < i < len(extra) - 61:
                out.append((t, day, known.iloc[-1], extra.iloc[i : i + 2].sum(),
                            extra.iloc[i + 2 : i + 61].sum()))  # fmt: skip
    d = pd.DataFrame(out, columns=["firm", "day", "surprise", "jump", "drift"])
    d["surprise"] = d.surprise.clip(-5, 5)
    return d.assign(quarter=d.day.dt.to_period("Q").astype(str))


def link(d: pd.DataFrame, col: str) -> float:
    return float(spearmanr(d.surprise, d[col]).statistic)


def by_quarter(d: pd.DataFrame, col: str, n: int = 400) -> tuple[float, float]:
    """Redraw whole quarters, because companies report in the same weeks."""
    rng, groups = np.random.default_rng(0), [g for _, g in d.groupby("quarter")]
    pick = lambda: pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
    lo, hi = np.percentile([link(pick(), col) for _ in range(n)], [2.5, 97.5])
    return float(lo), float(hi)


def workbook(d: pd.DataFrame) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Events", "Every announcement", (10, 12, 12, 12, 12, 14))
    b.head(s, 3, ["Firm", "Day", "Surprise", "Jump", "Drift", "Good surprise?"])
    k = d.tail(300).reset_index(drop=True)
    for i, r in k.iterrows():
        b.row(s, i + 4, r.firm, [str(r.day.date())], col=2)
        b.row(s, i + 4, r.firm, [r.surprise, r.jump, r.drift, f"=IF(C{i + 4}>0,1,0)"], "0.000", 3)
    end = len(k) + 3
    t = b.sheet("Answer", "Good news against bad news", (34, 14, 14))
    b.head(t, 3, ["", "Jump", "Drift"])
    for r, name, flag in ((4, "After good surprises", 1), (5, "After bad surprises", 0)):
        n = f"COUNTIF(Events!F4:F{end},{flag})"
        b.row(t, r, name, [f"=SUMIF(Events!F4:F{end},{flag},Events!{c}4:{c}{end})/{n}"
                           for c in "DE"], "0.00%")  # fmt: skip
    b.row(t, 6, "Difference", ["=B4-B5", "=C4-C5"], "0.00%")
    b.check("Every row is counted once", f"=COUNT(Events!C4:C{end})={len(k)}")
    good = k[k.surprise > 0]
    b.check("Good-news jump matches Python", f"=ABS(Answer!B4-{good.jump.mean():.10f})<0.000001")
    b.check(
        "Surprises stay inside -5 to 5", f"=AND(MAX(Events!C4:C{end})<=5,MIN(Events!C4:C{end})>=-5)"
    )
    return b


def run() -> Result:
    firms = {k: v for k, v in (PANEL | FIRMS).items() if k not in ("R", "WKC")}
    me, name = subject(1)
    if picked():
        firms[me.ticker] = me
    d = events(firms)
    jump, drift = link(d, "jump"), link(d, "drift")
    rng = np.random.default_rng(1)
    mixed = lambda col: link(
        d.assign(surprise=d.groupby("quarter").surprise.transform(rng.permutation)), col
    )
    p = {c: (1 + sum(abs(mixed(c)) >= abs(link(d, c)) for _ in range(400))) / 401
         for c in ("jump", "drift")}  # fmt: skip
    p = stats.holm(p)
    top = d.groupby("firm").apply(lambda g: abs(link(g, "drift"))).idxmax()
    sales = quarterly_growth(me)
    lo, hi = sales.tail(1).iloc[0] - 5, sales.tail(1).iloc[0] + 5
    out = Result(
        SPEC, str(d.day.max().date()),
        [Estimate("Surprise and first-day jump (rank link)", jump, *by_quarter(d, "jump"),
                  "redrawing whole quarters"),
         Estimate("Surprise and 60-day drift (rank link)", drift, *by_quarter(d, "drift"),
                  "redrawing whole quarters")],
        [LuckTest(f"{k}, after paying for two tests", v, "real" if v < 0.05 else "could be luck")
         for k, v in p.items()],
        [Attack("Drop the most helpful company", drift, link(d[d.firm != top], "drift"),
                f"without {top}"),
         Attack("Only since 2022", drift, link(d[d.day >= "2022"], "drift"), "recent years"),
         Attack("Skip a week before trading", drift, link(late(d, firms), "drift"),
                "enter on day 7, not day 2")],
        workbook(d), sentences(r"growth|expect|strong|decline|increase|lower|guid", kind="8K"),
        ["more confident", "more cautious", "neutral"],
        ("Don't trade the drift" if p["drift"] > 0.05 else "Study the drift further with real costs")
        + f": across {len(d)} announcements its link with the surprise is {drift:+.3f}, "
        f"with p = {p['drift']:.2f} after paying for two tests.",
        [f"The first-day jump follows the surprise ({jump:.2f}), so the measure itself works.",
         f"The later drift is {drift:.2f}, with a range that must exclude zero to matter.",
         f"{d.firm.nunique()} companies and {d.quarter.nunique()} quarters, not one good story."],
        ["A drift link above 0.10 with p below 0.05 on 100 or more firms.",
         "The same sign in at least 4 of the next 5 years."],
        ["These are large, closely followed companies; drift is usually stronger in small ones.",
         "The surprise compares with last year, not with analysts' forecasts, which aren't free."],
        [Prediction("01", "Royal Caribbean sales growth, Q4 2026 on Q4 2025, %", round(lo, 1),
                    round(hi, 1), "2027-02-15", "Q4 2026 earnings release, form 8-K")],
    )  # fmt: skip
    return rename(out, {"Royal Caribbean": name})


def late(d: pd.DataFrame, firms: dict[str, Company]) -> pd.DataFrame:
    market, out = prices("SPY"), d.copy()
    for t in firms:
        p = prices(t)
        extra = np.log(p).diff() - np.log(market).diff().reindex(p.index)
        for i in out.index[out.firm == t]:
            j = extra.index.searchsorted(out.day[i])
            out.loc[i, "drift"] = extra.iloc[j + 7 : j + 61].sum()
    return out


def quarterly_growth(c: Company) -> pd.Series:
    """Sales growth on the same quarter last year, in percent, for any reporting calendar."""
    s = quarters(c)
    return (100 * (s / s.shift(4) - 1)).dropna()
