"""Screen a company's accounts against every US filer, using signals that predict trouble."""

from __future__ import annotations

from functools import lru_cache

from ..choice import rename, subject
from ..data import fetch_json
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

SPEC = Spec(
    7,
    "Quality-of-earnings screen against every US filer",
    "Which warning signs in MasTec's accounts have really predicted worse profits elsewhere?",
    "Each red flag must first prove itself on thousands of companies before it may accuse one.",
    ("cross-section of all SEC filers", "next-year test of every flag", "robust regression",
     "Holm correction for testing five flags"),
    "AI extracts risks with exact quotes, a second AI attacks each one, and code rejects any quote "
    "that isn't in the filing. People mark 100 sentences for risk type.",
)  # fmt: skip
WANT = {"net": "NetIncomeLoss", "cfo": "NetCashProvidedByUsedInOperatingActivities",
        "assets": "Assets", "ar": "AccountsReceivableNetCurrent", "goodwill": "Goodwill",
        "equity": "StockholdersEquity"}  # fmt: skip
FLAGS = {
    "profit above cash": lambda a, b: (a.net - a.cfo) / a.assets,
    "customers paying slower": lambda a, b: a.ar / a.assets - b.ar / b.assets,
    "assets swelling": lambda a, b: a.assets / b.assets - 1,
    "goodwill heavy": lambda a, b: a.goodwill / a.assets,
    "thin equity": lambda a, b: -a.equity / a.assets,
}


@lru_cache
def everyone(year: int) -> pd.DataFrame:
    """One line for each company that filed for the year."""
    out = {}
    for k, tag in WANT.items():
        when = f"CY{year}" if k in ("net", "cfo") else f"CY{year}Q4I"
        url = f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/{when}.json"
        out[k] = pd.Series({x["cik"]: x["val"] for x in fetch_json(url)["data"]}, dtype=float)
    d = pd.DataFrame(out)
    return d[d.assets > 50e6]


def study(year: int) -> pd.DataFrame:
    """Flags in one year, and how profit changed in the next."""
    a, b, c = everyone(year), everyone(year - 1), everyone(year + 1)
    ids = a.index.intersection(b.index).intersection(c.index)
    a, b, c = a.loc[ids], b.loc[ids], c.loc[ids]
    d = pd.DataFrame({k: f(a, b) for k, f in FLAGS.items()})
    d["now"], d["next"] = a.net / a.assets, c.net / a.assets
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.clip(d.quantile(0.01), d.quantile(0.99), axis=1)
    return d.assign(worse=d.now - d.next, year=year)


def power(d: pd.DataFrame, flag: str) -> float:
    """Extra fall in profit (points of assets) in the worst fifth against the rest."""
    z = d[[flag, "worse"]].dropna()
    top = z[flag] >= z[flag].quantile(0.8)
    return float(100 * (z.worse[top].mean() - z.worse[~top].mean()))


def alike(d: pd.DataFrame, flag: str) -> float:
    """The same test, but only between companies with a similar profit this year."""
    z = d[[flag, "now", "worse"]].dropna()
    band = pd.qcut(z.now, 10, labels=False, duplicates="drop")
    return float(np.mean([power(g, flag) for _, g in z.groupby(band)]))


def workbook(d: pd.DataFrame, me: pd.Series, place: dict[str, float], cik: int) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Firm", "Its flags, worked out from the accounts, $ millions", (34, 14, 14, 16))
    a, p = everyone(2025).loc[cik] / 1e6, everyone(2024).loc[cik] / 1e6
    b.head(s, 3, ["", "2025", "2024", "Percentile"])
    for i, k in enumerate(WANT, 4):
        b.row(s, i, k, [float(a[k]), float(p[k])])
    f = ["=(B4-B5)/B6", "=B7/B6-C7/C6", "=B6/C6-1", "=B8/B6", "=-B9/B6"]
    for i, (k, x) in enumerate(zip(FLAGS, f, strict=True), 12):
        b.row(s, i, k, [x], "0.000")
        b.row(s, i, k, [place[k]], "0%", 4)
    b.check("First flag matches Python", f"=ABS(Firm!B12-{me['profit above cash']:.10f})<0.000001")
    b.check("Growth flag matches Python", f"=ABS(Firm!B14-{me['assets swelling']:.10f})<0.000001")
    b.check("Percentiles are between 0 and 1", "=AND(MIN(Firm!D12:D16)>=0,MAX(Firm!D12:D16)<=1)")
    return b


def run() -> Result:
    d = pd.concat([study(y) for y in (2021, 2022, 2023, 2024)])
    score = {k: power(d, k) for k in FLAGS}
    p = {}
    for k in FLAGS:
        z = d[[k, "worse"]].dropna()
        top = (z[k] >= z[k].quantile(0.8)).to_numpy()
        w = z.worse.to_numpy()
        se = np.sqrt(w[top].var() / top.sum() + w[~top].var() / (~top).sum())
        p[k] = float(2 * stats.st.norm.sf(abs((w[top].mean() - w[~top].mean()) / se)))
    p = stats.holm(p)
    best = max((k for k in FLAGS if p[k] < 0.05), key=score.get, default="profit above cash")
    z = d[[best, "worse"]].dropna().to_numpy()

    def f(q: np.ndarray) -> float:
        t = q[:, 0] >= np.quantile(q[:, 0], 0.8)
        return float(100 * (q[t, 1].mean() - q[~t, 1].mean()))

    lo, hi = stats.boot(z, f, 1, 300)
    a, b = everyone(2025), everyone(2024)
    ids = a.index.intersection(b.index)
    now = pd.DataFrame({k: g(a.loc[ids], b.loc[ids]) for k, g in FLAGS.items()})
    c, name = subject(7)
    if c.cik not in now.index or now.loc[c.cik].isna().any():
        raise ValueError(f"{name} is missing one of the six lines this screen needs: pick another")
    me = now.loc[c.cik]
    place = {k: float((now[k].dropna() < me[k]).mean()) for k in FLAGS}
    m, half = place["goodwill heavy"], 0.02
    proven = [k for k in FLAGS if p[k] < 0.05 and score[k] > 0]
    worst = [k for k in proven if place[k] > 0.8]
    big = d[d.now.abs() < 0.2]
    out = Result(
        SPEC, "2026-12-24",
        [Estimate(f"'{best}': extra fall in profit next year, points", score[best], lo, hi,
                  f"{len(d):,} company-years"),
         Estimate("MasTec's goodwill, share of filers below it", m, m - half, min(1, m + half),
                  "sampling error of a rank")],
        [LuckTest(k, v, f"worst fifth fell {score[k]:+.1f} points more") for k, v in p.items()],
        [Attack("Compare only firms equally profitable today", score[best], alike(d, best),
                "removes the 'good year fades' explanation"),
         Attack("Drop companies with extreme profits", score[best], power(big, best), "typical firms"),
         Attack("Only the latest year", score[best], power(d[d.year == 2024], best), "2024 to 2025"),
         Attack("Only the earliest year", score[best], power(d[d.year == 2021], best), "2021 to 2022")],
        workbook(d, me, place, c.cik), sentences(r"risk|customer|depend|litigation|impair|contract|adverse"),
        ["customer risk", "accounting risk", "legal risk", "market risk", "no risk"],
        (f"Price this in before signing: MasTec is in the worst fifth on {', '.join(worst)}."
         if worst else
         f"The accounts don't stop the deal: MasTec is not in the worst fifth on any of the {len(proven)} "
         "flags that proved themselves on other companies. Look at customers and contracts next."),
        [f"Proven flags: {', '.join(proven) or 'none'}.",
         f"MasTec's profit-above-cash flag is at the {place['profit above cash']:.0%} mark of all filers.",
         "Flags that failed the test are shown but not used, even when they sound worrying."],
        ["Profit-above-cash moving past the 80% mark.",
         "Any customer above 25% of sales in the next 10-K."],
        ["Averages over thousands of firms say little about one firm's fraud.",
         "Companies that stopped filing vanish from the test, which hides the worst cases."],
        [Prediction("07", "MasTec revenue for full year 2026, $ billions",
                    round(c.ltm("revenue") / 1e9 * 0.98, 1), round(c.ltm("revenue") / 1e9 * 1.05, 1),
                    "2027-03-05", "MasTec 10-K for 2026")],
    )  # fmt: skip
    return rename(out, {"MasTec": name})
