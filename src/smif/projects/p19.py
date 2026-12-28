"""Forecast sales for 25 companies at once, so one lucky company can't fool you."""

from __future__ import annotations

from sklearn.linear_model import RidgeCV

from ..choice import rename, subject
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
from ..sec import FIRMS, PANEL, TAGS, TRAVEL, Company, _days

SPEC = Spec(
    19,
    "Company-wide forecasting contest",
    "Does any forecasting method beat 'last year plus recent growth' across many companies?",
    "Five methods compete on 25 companies, every range is tested, and the finance note is generated "
    "only from numbers that add up.",
    ("pooled model learned across companies", "conformal ranges by company",
     "Diebold-Mariano test clustered by quarter", "price, volume and mix bridge"),
    "AI forecasts 100 companies whose names are hidden, so it can't recall the answer. Its miss is "
    "compared with the best simple method on the same quarters.",
)  # fmt: skip


def quarters(c: Company) -> pd.Series:
    """Sales by quarter. The last quarter is the year less the first nine months."""
    out: dict[str, float] = {}
    for tag in TAGS["revenue"]:
        u = sorted((x for x in c.rows(tag) if "start" in x), key=lambda x: x["filed"])
        q = {x["end"]: x["val"] for x in u if 75 < _days(x) < 125}
        long = {}
        for x in u:
            if _days(x) >= 125:
                long.setdefault(x["start"], {})[x["end"]] = x["val"]
        for ends in long.values():
            e = sorted(ends)
            for a, b in zip(e, e[1:], strict=False):
                gap = (pd.Timestamp(b) - pd.Timestamp(a)).days
                if b not in q and 75 < gap < 125:
                    q[b] = ends[b] - ends[a]
        out = {**q, **out}
    s = pd.Series(out, dtype=float).sort_index()
    s.index = pd.to_datetime(s.index)
    return s[s > 0]["2012":]


def simple(x: np.ndarray) -> dict[str, float]:
    """Forecasts of growth on the same quarter last year."""
    g = x[4:] / x[:-4] - 1
    return {"same as last year": 0.0, "recent growth": g[-1], "average growth": g[-4:].mean(),
            "half recent growth": g[-1] / 2 + g[-4:].mean() / 2}  # fmt: skip


def contest(firms: dict[str, Company]) -> pd.DataFrame:
    rows = []
    for t, c in firms.items():
        s = quarters(c)
        gaps = s.index.to_series().diff().dt.days
        if len(s) < 20 or gaps.tail(20).max() > 130:
            continue
        for i in range(12, len(s)):
            x, y = s.to_numpy()[:i], s.iloc[i]
            g = x[4:] / x[:-4] - 1
            f = simple(x)
            rows.append({"firm": t, "when": s.index[i].to_period("Q"), "real": y / x[-4] - 1, **f,
                         "g1": g[-1], "g2": g[-2], "g4": g[-4:].mean(), "jump": g[-1] - g[-2]})  # fmt: skip
    d = pd.DataFrame(rows)
    number = d.columns.difference(["firm", "when"])
    d[number] = d[number].astype(float).clip(-0.6, 1.0)  # reopening after 2020 grew 50-fold
    d["learned"] = np.nan
    cols = ["g1", "g2", "g4", "jump"]
    for w in sorted(d.when.unique()):
        past, now = d[d.when < w], d.when == w
        if len(past) > 150:
            d.loc[now, "learned"] = (
                RidgeCV(np.logspace(-3, 2, 8)).fit(past[cols], past.real).predict(d.loc[now, cols])
            )
    return d.dropna()


WAYS = ["same as last year", "recent growth", "average growth", "half recent growth", "learned"]


def miss(d: pd.DataFrame, way: str) -> float:
    return float((d[way] - d.real).abs().mean())


def workbook(d: pd.DataFrame) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Gap", "Why did sales miss the plan? Invented example", (26, *[12] * 8))
    b.head(
        s,
        3,
        [
            "Product",
            "Plan units",
            "Plan price",
            "Real units",
            "Real price",
            "Volume",
            "Mix",
            "Price",
        ],
    )
    rows = [("Basic", 1000, 20, 1150, 19), ("Plus", 600, 35, 540, 36), ("Pro", 400, 60, 380, 60)]
    for i, (k, *v) in enumerate(rows, 4):
        b.row(s, i, k, v, "#,##0.00")
        b.row(
            s,
            i,
            k,
            [f"=(D$7-B$7)*B{i}/B$7*C{i}", f"=(D{i}-D$7*B{i}/B$7)*C{i}", f"=D{i}*(E{i}-C{i})"],
            "#,##0",
            6,
        )
    b.row(s, 7, "Total units", ["=SUM(B4:B6)"], "#,##0")
    b.row(s, 7, "Total units", ["=SUM(D4:D6)"], "#,##0", 4)
    b.row(s, 9, "Plan sales", ["=SUMPRODUCT(B4:B6,C4:C6)"], "#,##0")
    b.row(s, 10, "Real sales", ["=SUMPRODUCT(D4:D6,E4:E6)"], "#,##0")
    b.row(s, 11, "Explained", ["=SUM(F4:H6)"], "#,##0")
    t = b.sheet("Contest", "Average miss, points of growth", (24, 14, 14))
    b.head(t, 3, ["Method", "Miss", "Rank"])
    for i, w in enumerate(WAYS, 4):
        b.row(t, i, w, [miss(d, w)], "0.0%")
        b.row(t, i, w, [f"=RANK(B{i},B$4:B$8,1)"], "0", 3)
    b.check("Volume, mix and price explain the whole gap", "=ABS(Gap!B11-(Gap!B10-Gap!B9))<0.001")
    b.check("Mix nets out on units", "=ABS(SUM(Gap!D4:D6)-Gap!D7)<0.001")
    b.check("One method is ranked first", "=COUNTIF(Contest!C4:C8,1)>=1")
    return b


def hidden(d: pd.DataFrame) -> list:
    from ..kit import Item

    k = d.sample(150, random_state=2)
    text = "A company's yearly sales growth in the last quarters was {:.1%}, then {:.1%}; its average is {:.1%}. Next?"
    return [Item(text.format(r.g2, r.g1, r.g4), f"{r.real:.3f}") for r in k.itertuples()]


def run() -> Result:
    me, name = subject(19)
    d = contest(FIRMS | PANEL | TRAVEL | {me.ticker: me})
    m = {w: miss(d, w) for w in WAYS}
    best = min(m, key=m.get)
    base = "recent growth"
    gain = ((d[base] - d.real).abs() - (d[best] - d.real).abs()).groupby(d.when).mean()
    if best == base:
        best = sorted(m, key=m.get)[1]
        gain = ((d[base] - d.real).abs() - (d[best] - d.real).abs()).groupby(d.when).mean()
    v = float(gain.mean())
    lo, hi = stats.boot(gain.to_numpy(), np.mean, 4, 1000)
    t, p = stats.hac_t(gain.to_numpy(), 4)
    c = d[d.firm == me.ticker]
    if len(c) < 20:
        raise ValueError(f"{name} needs at least 8 years of quarterly sales: pick another")
    err = (c.real - c[base]).to_numpy()
    half = stats.conformal(err[:-8], 0.8)
    inside = float((np.abs(err[-8:]) <= half).mean())
    s = quarters(me)
    nxt = s.iloc[-4] * (1 + simple(s.to_numpy())[base]) / 1e9
    crash = d[(d.when >= "2020Q1") & (d.when <= "2021Q4")]
    calm = d.drop(crash.index)
    facts = {f"{k}: average miss %": 100 * x for k, x in m.items()}
    win = "recent growth" if v <= 0 or p > 0.05 else best
    out = Result(
        SPEC, str(s.index[-1].date()),
        [Estimate(f"Miss removed by '{best}', points of growth", 100 * v, 100 * lo, 100 * hi, "one-year blocks"),
         Estimate("Costco: last 8 quarters inside the 80% range", inside, *stats.wilson(
             round(8 * inside), 8), "8 quarters only")],
        [LuckTest(f"'{best}' against '{base}'", p, f"t = {t:.1f} over {len(gain)} quarters")],
        [Attack("Leave out 2020 and 2021", 100 * v, 100 * (miss(calm, base) - miss(calm, best)), "no pandemic"),
         Attack("Only 2020 and 2021", 100 * v, 100 * (miss(crash, base) - miss(crash, best)), "only the pandemic"),
         Attack("Only Costco", 100 * v, 100 * (miss(c, base) - miss(c, best)), "one company can mislead")],
        workbook(d), true_false(facts), ["supported", "contradicted"],
        f"Use '{win}' for the plan and spend the saved time on reasons for the gap: '{best}' made the "
        f"typical miss {abs(100 * v):.1f} points {'smaller' if v > 0 else 'larger'}.",
        [f"{d.firm.nunique()} companies and {len(d):,} forecasts were tested.",
         f"The methods miss by {100 * min(m.values()):.1f} to {100 * max(m.values()):.1f} points on average.",
         f"For Costco the 80% range is plus or minus {half:.1%}, and it held {inside:.0%} of the time."],
        ["A new method that cuts the miss by 1 point or more on all companies.",
         "Two quarters in a row outside the 80% range."],
        ["Large US companies only, with sales they reported themselves.",
         "Company guidance isn't used, and it often beats all of these."],
        [Prediction("19", "Costco sales, next quarter to be reported, $ billions",
                    round(nxt * (1 - half), 1), round(nxt * (1 + half), 1), "2027-04-30",
                    "Costco 10-Q or earnings release")],
    )  # fmt: skip
    return rename(out, {"Costco": name})
