"""How much cash is enough, and where should it sit?"""

from __future__ import annotations

import pandas as pd
from scipy.optimize import linprog

from ..data import fetch_json, treasury_curve
from ..kit import (
    Attack,
    Book,
    Estimate,
    LuckTest,
    Prediction,
    Result,
    Spec,
    np,
    stats,
    true_false,
)  # fmt: skip

SPEC = Spec(
    20,
    "Cash desk with a tested safety buffer",
    "How much cash must be kept ready so that a shortfall happens once in twenty quarters?",
    "It forecasts a range and not a number, then chooses which Treasury bills to buy so that even "
    "the bad path is covered.",
    ("tax-calendar regression", "quantile forecasts tested out of sample",
     "bill ladder by linear programming", "three rival forecasts from over 160 start dates"),
    "AI drafts answers for investors from approved facts, a second AI looks for anything that sounds "
    "like a forecast or promise, and people mark 100 claims.",
)  # fmt: skip
WEEKS = 13


def balance() -> pd.Series:
    """The US Treasury's account at the Federal Reserve, $ billions, each Friday."""
    u = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance"
    j = fetch_json(u, **{
        "filter": "record_date:gte:2022-05-01,account_type:eq:Treasury General Account (TGA) Closing Balance",
        "page[size]": 10000, "sort": "record_date", "fields": "record_date,open_today_bal"})["data"]  # fmt: skip
    s = pd.Series({pd.Timestamp(x["record_date"]): float(x["open_today_bal"]) / 1000 for x in j})
    return s.resample("W-FRI").last().ffill()


def calendar(days: pd.DatetimeIndex) -> np.ndarray:
    """What the date alone tells you: tax weeks and the time of the month."""
    week = (days.day - 1) // 7
    tax = lambda months: (days.month.isin(months) & (days.day >= 15) & (days.day <= 21)).astype(
        float
    )
    return np.column_stack([np.ones(len(days)), tax([4]), tax([6, 9, 12, 1]),
                            *[(week == k).astype(float) for k in (1, 2, 3)]])  # fmt: skip


def paths(flow: pd.Series, at: int) -> dict[str, np.ndarray]:
    """Forecast of the running total over the next 13 weeks, using only the past."""
    past, ahead = flow.iloc[:at], flow.index[at : at + WEEKS]
    b = np.linalg.lstsq(
        np.vstack([calendar(past.index), 2 * np.eye(6)]), np.r_[past, np.zeros(6)], rcond=None
    )[0]
    year = past.iloc[-52 : -52 + WEEKS].to_numpy() if at >= 65 else np.zeros(WEEKS)
    return {"no change": np.zeros(WEEKS), "same weeks last year": year.cumsum(),
            "tax calendar": (calendar(ahead) @ b).cumsum()}  # fmt: skip


def contest(flow: pd.Series) -> pd.DataFrame:
    rows = []
    for i in range(66, len(flow) - WEEKS):
        real = flow.iloc[i : i + WEEKS].to_numpy().cumsum()
        rows.append({k: np.abs(real - f).mean() for k, f in paths(flow, i).items()}
                    | {"dip": real.min(), "date": flow.index[i]})  # fmt: skip
    return pd.DataFrame(rows).set_index("date")


def ladder(
    cash: float, need: np.ndarray, rates: dict[int, float]
) -> tuple[float, dict[int, float]]:
    """Buy bills lasting 4, 8 or 13 weeks so each week's need is covered. Maximize interest."""
    terms = list(rates)
    gain = [-rates[t] * t / 52 for t in terms] + [-0.005 * WEEKS / 52]
    a, b = [], []
    for w in range(WEEKS):  # cash not yet back must leave enough for the need so far
        a.append([1.0 if t > w + 1 else 0.0 for t in terms] + [0.0])
        b.append(cash - need[: w + 1].max())
    r = linprog(gain, A_ub=a, b_ub=b, A_eq=[[1.0] * 4], b_eq=[cash], bounds=[(0, None)] * 4)
    return float(-r.fun), dict(zip(terms, r.x[:3].round(1).tolist(), strict=True))


def workbook(flow: pd.Series, need: float, best: dict[int, float], rates: dict[int, float]) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("13 weeks", "A company with $50 million, scaled to the bad path", (26, *[10] * 13))
    b.head(s, 3, ["Week", *range(1, 14)])
    shape = np.minimum(np.linspace(need / WEEKS, need, WEEKS), need)
    b.row(s, 4, "Cash needed so far, $m", [float(x) for x in shape], "0.0")
    for i, t in enumerate(best, 5):
        b.row(
            s,
            i,
            f"{t}-week bills held",
            [f"=IF({w}<{t},$B$1{i - 4},0)" for w in range(1, 14)],
            "0.0",
        )
    cols = "BCDEFGHIJKLMN"
    b.row(s, 9, "Cash ready", [f"=$B$14-{c}5-{c}6-{c}7" for c in cols], "0.0")
    for i, (t, x) in enumerate(best.items(), 11):
        b.row(s, i, f"Buy {t}-week bills, $m", [x], "0.0")
        b.row(s, i, f"Buy {t}-week bills, $m", [rates[t]], "0.00%", 3)
    b.row(s, 14, "Total cash, $m", [50.0], "0.0")
    b.row(
        s, 15, "Interest over 13 weeks, $m", ["=B11*C11*4/52+B12*C12*8/52+B13*C13*13/52"], "0.000"
    )
    q = "'13 weeks'!"
    b.check("Every week is covered", f"=SUMPRODUCT(--({q}B9:N9<{q}B4:N4-0.11))=0")
    b.check("Bills never exceed the cash", f"={q}B11+{q}B12+{q}B13<={q}B14+0.01")
    b.check("Interest beats leaving it in the bank", f"={q}B15>{q}B14*0.005*13/52")
    return b


def run() -> Result:
    w = balance()
    flow = w.diff().dropna()
    c = contest(flow)
    ways = ["no change", "same weeks last year", "tax calendar"]
    m = c[ways].mean()
    gain = (c["no change"] - c["tax calendar"]).to_numpy()
    t, p = stats.hac_t(gain, WEEKS)
    lo, hi = stats.boot(gain, np.mean, WEEKS, 800)
    half = len(c) // 2
    buffer = float(-c.dip.quantile(0.05))
    blo, bhi = stats.boot(c.dip.to_numpy(), lambda z: -np.quantile(z, 0.05), WEEKS, 800)
    early = float(-c.dip.iloc[:half].quantile(0.05))
    broke = float((c.dip.iloc[half:] < -early).mean())
    y = treasury_curve(2026).iloc[-1] / 100
    rates = {4: float(y["1 Mo"]), 8: float(y["2 Mo"]), 13: float(y["3 Mo"])}
    need = 50 * buffer / float(w.tail(52).mean())
    earn, best = ladder(50.0, np.linspace(need / WEEKS, need, WEEKS), rates)
    now = float(w.iloc[-1])
    move = (w.shift(-5) - w).dropna()
    move = move[move.index.month.isin([12, 1])] if len(move) > 200 else move
    facts = {**{f"{k}: average miss, $bn": float(v) for k, v in m.items()}, "buffer $bn": buffer}
    good = p < 0.05 and lo > 0
    return Result(
        SPEC, str(w.index[-1].date()),
        [Estimate("Buffer for the worst 1 quarter in 20, $ billions", buffer, blo, bhi, "13-week blocks"),
         Estimate("Error removed by the tax calendar, $ billions", float(gain.mean()), lo, hi, "13-week blocks")],
        [LuckTest("Tax calendar beats 'no change'", p, f"t = {t:.1f} from {len(c)} overlapping starts")],
        [Attack("Set the buffer on the first half only", buffer, early,
                f"it was then breached {broke:.0%} of the time, against 5% promised"),
         Attack("Forecast with last year's weeks", float(m["no change"]), float(m["same weeks last year"]),
                "average miss: sounds sensible, does worse"),
         Attack("Interest on $50m if all kept in the bank, $m", earn, 50 * 0.005 * 13 / 52, "the cost of doing nothing")],
        workbook(flow, need, best, rates), true_false(facts), ["supported", "contradicted"],
        f"For the US Treasury's account, hold ${buffer:,.0f} billion ready and put the rest in bills. "
        + ("The tax calendar improves the forecast." if good else
           "Don't pay for a clever forecast: none has been shown to beat 'no change'."),
        [f"The buffer's own range is ${blo:,.0f} to ${bhi:,.0f} billion, from under five years of data.",
         f"For a company with $50 million, the bill ladder earns ${1000 * earn:,.0f} thousand in 13 weeks.",
         f"A buffer set on early data was breached {broke:.0%} of the time later, so review it often."],
        ["Two breaches of the buffer within 4 quarters.", "Three-month bills below 1%."],
        [f"Start dates overlap, so {len(c)} tests are really about {len(c) // 13} separate quarters.",
         "The debt limit moves this account in ways no calendar shows."],
        [Prediction("20", "US Treasury cash balance on 29 January 2027, $ billions",
                    round(now + float(move.quantile(0.1))), round(now + float(move.quantile(0.9))),
                    "2027-01-30", "Daily Treasury Statement, closing balance")],
    )  # fmt: skip


__all__ = ["contest", "ladder", "run"]
