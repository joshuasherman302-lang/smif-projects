"""Price Miami homes with a promise about the error, and check the model isn't unfair."""

from __future__ import annotations

import io
from functools import lru_cache

import statsmodels.api as sm
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor

from ..data import CACHE, fetch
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
    pd,
    stats,
)  # fmt: skip

SPEC = Spec(
    15,
    "Miami home pricing with fair, guaranteed ranges",
    "Can a model price homes in areas it has never seen, without overcharging cheaper ones?",
    "Whole neighbourhoods are hidden, every price comes with a tested range, and it must pass the "
    "fairness test that tax assessors use.",
    ("spatial cross-validation", "stacking trees, neighbours and a line",
     "conformal price ranges", "price-related bias (PRB) test"),
    "AI reads 120 rental ads with traps, such as 'was $3,900, now $3,650', into clean data. The "
    "right answers are known, so its error rate has no excuses.",
)  # fmt: skip


@lru_cache
def homes() -> pd.DataFrame:
    d = fetch_openml(data_id=43093, as_frame=True, parser="auto", data_home=str(CACHE)).frame
    d = d.astype(float)
    cell = lambda x: (x * 25).round().astype(int).astype(str)
    return d.assign(area=cell(d.LATITUDE) + "_" + cell(d.LONGITUDE), y=np.log(d.SALE_PRC))


def columns(d: pd.DataFrame) -> list[str]:
    return [c for c in d if c not in ("SALE_PRC", "PARCELNO", "area", "y")]


def models(d: pd.DataFrame, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """Three opinions on the same homes."""
    x = d[columns(d)]
    z = (x - x.iloc[tr].mean()) / x.iloc[tr].std()
    y = d.y.to_numpy()
    where = z[["LATITUDE", "LONGITUDE", "TOT_LVG_AREA", "structure_quality"]] * [3, 3, 1.5, 1]
    return np.column_stack([
        HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, random_state=0)
        .fit(x.iloc[tr], y[tr]).predict(x.iloc[te]),
        KNeighborsRegressor(12, weights="distance").fit(where.iloc[tr], y[tr]).predict(where.iloc[te]),
        RidgeCV().fit(z.iloc[tr], y[tr]).predict(z.iloc[te]),
    ])  # fmt: skip


@lru_cache
def out_of_area(hide: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Forecasts for every home, made without its neighbourhood (or, if asked, at random)."""
    d = homes()
    cut = (
        GroupKFold(5).split(d, d.y, d.area)
        if hide
        else KFold(5, shuffle=True, random_state=0).split(d)
    )
    p = np.zeros((len(d), 3))
    for tr, te in cut:
        p[te] = models(d, tr, te)
    w = RidgeCV(np.logspace(-3, 3, 9)).fit(p, d.y)
    return p, w.predict(p)


def off(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.median(np.abs(np.exp(p - y) - 1)))


def prb(sale: np.ndarray, guess: np.ndarray) -> tuple[float, float]:
    """Price-related bias: how much the ratio of guess to price changes as price doubles."""
    ratio = guess / sale
    mid = np.median(ratio)
    value = 0.5 * sale + 0.5 * guess / mid
    x = sm.add_constant(np.log(value / np.median(value)) / np.log(2))
    r = sm.OLS((ratio - mid) / mid, x).fit(cov_type="HC1")
    return float(r.params[1]), float(r.pvalues[1])


def deal(price: float, rent: float, insurance: float, rate: float, growth: float) -> float:
    """Cash left in year one after the loan, as a share of the money put in."""
    loan, i = 0.75 * price, rate / 12
    pay = 12 * loan * i / (1 - (1 + i) ** -360)
    return (12 * rent * (1 + growth) * 0.70 - 0.018 * price - insurance - pay) / (0.28 * price)


def ads(n: int = 120) -> list[Item]:
    rng, out = np.random.default_rng(0), []
    form = (
        "Bright {b}/{c} in Little Havana! Was ${old}, now ${new}/mo. HOA $310 incl. Pets +$50.",
        "{b} bed {c} bath, ${new} monthly, first+last+security (${tot}) to move in.",
        "${wk}/week or ${new}/month, {b}bd/{c}ba near Brickell. ${old} in season (Dec-Apr).",
    )
    for i in range(n):
        new = int(rng.integers(36, 90)) * 50
        v = {"b": int(rng.integers(1, 5)), "c": int(rng.integers(1, 4)), "new": f"{new:,}",
             "old": f"{new + 50 * int(rng.integers(2, 20)):,}", "tot": f"{3 * new:,}", "wk": new // 4 + 90}  # fmt: skip
        out.append(
            Item(f"AD: {form[i % 3].format(**v)}\nWhat is the normal rent for a month?", str(new))
        )
    return out


def workbook(d: pd.DataFrame, p: np.ndarray, half: float) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Homes", "400 homes the model had never seen", (10, 13, 13, 12, 13, 13, 10))
    b.head(s, 3, ["Home", "Sale price", "Model", "Ratio", "Low", "High", "Inside?"])
    k = np.random.default_rng(0).choice(len(d), 400, replace=False)
    for i, j in enumerate(k, 4):
        b.row(s, i, str(i - 3), [float(d.SALE_PRC.iloc[j]), float(np.exp(p[j]))], "#,##0")
        b.row(s, i, str(i - 3), [f"=C{i}/B{i}"], "0.00", 4)
        b.row(s, i, str(i - 3), [f"=C{i}*EXP(-Score!$B$4)", f"=C{i}*EXP(Score!$B$4)"], "#,##0", 5)
        b.row(s, i, str(i - 3), [f"=IF(AND(B{i}>=E{i},B{i}<=F{i}),1,0)"], "0", 7)
    t = b.sheet("Score", "Is the promise kept?", (40, 14))
    b.row(t, 4, "Half-width of the range (log)", [half], "0.000")
    b.row(t, 5, "Share inside the range", ["=AVERAGE(Homes!G4:G403)"], "0.0%")
    b.row(t, 6, "Middle ratio of model to price", ["=MEDIAN(Homes!D4:D403)"], "0.000")
    b.row(
        t,
        7,
        "Price-related differential",
        ["=AVERAGE(Homes!D4:D403)/(SUM(Homes!C4:C403)/SUM(Homes!B4:B403))"],
        "0.000",
    )
    b.check("At least 86% are inside a 90% range", "=Score!B5>=0.86")
    b.check("Middle ratio is within 5% of 1", "=ABS(Score!B6-1)<0.05")
    b.check("Assessors' limit: differential 0.95 to 1.05", "=AND(Score!B7>0.95,Score!B7<1.05)")
    return b


def run() -> Result:
    d = homes()
    y, sale = d.y.to_numpy(), d.SALE_PRC.to_numpy()
    parts, p = out_of_area()
    _, easy = out_of_area(False)
    e = off(y, p)
    areas = d.area.to_numpy()
    names = np.unique(areas)
    rng = np.random.default_rng(0)
    err = np.abs(np.exp(p - y) - 1)
    by = {a: err[areas == a] for a in names}
    b = [
        np.median(np.concatenate([by[a] for a in rng.choice(names, len(names))]))
        for _ in range(400)
    ]
    lo, hi = np.percentile(b, [2.5, 97.5])
    fit = np.isin(areas, rng.permutation(names)[: len(names) // 2])
    half = stats.conformal((y - p)[fit])
    inside = np.abs(y - p)[~fit] <= half
    bias, bp = prb(sale, np.exp(p))
    cheap = sale[~fit] < np.quantile(sale, 0.25)
    index = pd.read_csv(io.BytesIO(fetch(
        "https://www.fhfa.gov/hpi/download/quarterly_datasets/hpi_at_metro.csv")), header=None, na_values="-")  # fmt: skip
    miami = index[index[0].str.contains("Miami-Miami Beach-Kendall")]
    m = miami[4].astype(float).to_numpy()
    then = float(miami[miami[2] == 2016][4].astype(float).mean())
    cash = [deal(600_000, 3_900, i, r, g) for i, r, g in ((6000, 0.07, 0.03), (12000, 0.085, 0.0))]
    g = 100 * (m[-1] / m[-5] - 1)
    return Result(
        SPEC, "2026-09-30",
        [Estimate("Typical error in areas never seen", e, lo, hi, f"redrawing {len(names)} areas"),
         Estimate("Real price is inside the 90% range", inside.mean(), *stats.wilson(
             int(inside.sum() / 20), int(len(inside) / 20)), "areas held out twice; neighbours count once in 20")],
        [LuckTest("Model treats cheap and dear homes differently (PRB)", bp,
                  f"ratio moves {bias:+.1%} each time price doubles; assessors allow 5%")],
        [Attack("Let it see the neighbours", e, off(y, easy), "the score most projects report"),
         Attack("Straight line only", e, off(y, parts[:, 2]), "is the hard model worth it?"),
         Attack("Range on the cheapest quarter of homes", inside.mean(), float(inside[cheap].mean()),
                "a promise for all isn't a promise for each")],
        workbook(d, p, half), ads(), ["right", "wrong price", "wrong unit"],
        f"Use the model to shortlist homes, not to set an offer: in a new area it is typically off by "
        f"{e:.0%}, and its 90% range is about {np.exp(half) - 1:.0%} above and {1 - np.exp(-half):.0%} below.",
        [f"Showing it the neighbours makes the error look like {off(y, easy):.0%}, which is misleading.",
         f"The bias test gives {bias:+.1%} for each doubling of price.",
         f"A $600,000 home renting at $3,900 loses {-cash[0]:.0%} of the money put in during year one, "
         f"and {-cash[1]:.0%} with dearer insurance and loans."],
        ["Error above 12% on 100 sales from this year.", "Bias above 5% for each doubling of price."],
        [f"Sales are from 2016; Miami prices are now {m[-1] / then:.1f} times that level.",
         "Condition, views and flood history are not in the data."],
        [Prediction("15", "Miami house price index, Q4 2026 on Q4 2025, %", round(g - 2.5, 1),
                    round(g + 2.5, 1), "2027-02-26", "FHFA metro index, Miami-Miami Beach-Kendall")],
    )  # fmt: skip
