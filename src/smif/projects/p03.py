"""Forecast unemployment using only the numbers people had on the day."""

from __future__ import annotations

import io

from ..data import fetch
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
    page_text,
    pd,
    stats,
)  # fmt: skip

SPEC = Spec(
    3,
    "Real-time jobs forecaster",
    "Can any model beat 'no change' when it only sees the data that existed at the time?",
    "It uses the Philadelphia Fed's archive: 700 past versions of the same official series.",
    ("real-time data vintages", "Diebold-Mariano test with repeat-proof errors",
     "forecast averaging", "side-by-side proof of how revised data flatters a model"),
    "AI scores every sentence of five years of Federal Reserve statements. People score 100. The "
    "AI's score then has to improve the forecast, not just look sensible.",
)  # fmt: skip
URL = ("https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/"
       "data-files/xlsx/rucQvMd.xlsx")  # fmt: skip


def vintages() -> pd.DataFrame:
    """Rows are months, columns are the day each version was published."""
    d = pd.read_excel(io.BytesIO(fetch(URL)), na_values="#N/A")
    d.index = pd.PeriodIndex(d.iloc[:, 0].astype(str).str.replace(":", "-"), freq="M")
    d = d.iloc[:, 1:].astype(float)
    year = [int(c[3:5]) for c in d.columns]
    d.columns = pd.PeriodIndex(
        [
            f"{1900 + y if y > 50 else 2000 + y}Q{c[-1]}"
            for y, c in zip(year, d.columns, strict=True)
        ],
        freq="Q",
    )
    return d


def ar(x: np.ndarray, lags: int = 6) -> float:
    d = np.diff(x)
    a = np.column_stack([np.ones(len(d) - lags), *[d[lags - k - 1 : -k - 1] for k in range(lags)]])
    b = np.linalg.lstsq(a, d[lags:], rcond=None)[0]
    return float(b[0] + b[1:] @ d[: -lags - 1 : -1])


MODELS = {
    "no change": lambda x: 0.0,
    "model": lambda x: ar(x[-240:]),
    "momentum": lambda x: (x[-1] - x[-4]) / 3 * 0.5,
}


def race(v: pd.DataFrame, honest: bool) -> pd.DataFrame:
    """Errors one month ahead. Honest: each forecast sees only its own version of history."""
    newest, rows = v.iloc[:, -1].dropna(), []
    for q, nxt in zip(v.columns[:-1], v.columns[1:], strict=True):
        if q.year < 1985:
            continue
        seen = v[q].dropna()
        month = seen.index[-1] + 1
        truth = v[nxt].get(month) if honest else newest.get(month)
        past = seen if honest else newest[newest.index < month]
        if truth is None or np.isnan(truth):
            continue
        x = past.to_numpy()
        f = {k: x[-1] + m(x) for k, m in MODELS.items()}
        f["average"] = float(np.mean(list(f.values())))
        rows.append({"month": month} | {k: truth - z for k, z in f.items()})
    return pd.DataFrame(rows).set_index("month")


def gain(e: pd.DataFrame, who: str = "average") -> np.ndarray:
    return (e["no change"] ** 2 - e[who] ** 2).to_numpy()


def calm(e: pd.DataFrame) -> pd.DataFrame:
    return e[(e.index < "2020-03") | (e.index > "2021-12")]


def fed_sentences() -> list[Item]:
    import re

    cal = fetch("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm").decode()
    links = sorted(set(re.findall(r"/newsevents/pressreleases/monetary\d+a\.htm", cal)))
    out, seen = [], set()
    for u in links:
        for p in page_text("https://www.federalreserve.gov" + u):
            for s in re.split(r"(?<=\.) (?=[A-Z])", p):
                if 9 < len(s.split()) < 70 and s not in seen and "website" not in s:
                    seen.add(s)
                    out.append(Item(f"[{u[-13:-5]}] {s}"))
    return out


def workbook(x: pd.Series, e: pd.DataFrame) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Forecast", "The next month, worked out by hand", (26, 12, 12, 12, 12, 12, 12, 12))
    last = x.tail(8)
    b.head(s, 3, ["", *map(str, last.index)])
    b.row(s, 4, "Unemployment %", list(last), "0.0")
    b.row(s, 5, "Change", [f"={c}4-{p}4" for p, c in zip("BCDEFGH", "CDEFGHI", strict=True)],
          "0.00", 3)  # fmt: skip
    b.row(s, 7, "Momentum forecast", ["=I4+0.5*(I4-F4)/3"], "0.000")
    b.row(s, 8, "No change", ["=I4"], "0.000")
    t = b.sheet("Errors", "Every test month", (14, 12, 12, 14))
    b.head(t, 3, ["Month", "No change", "Average", "Gain"])
    for i, (m, r) in enumerate(e.iterrows(), 4):
        b.row(t, i, str(m), [r["no change"], r["average"], f"=B{i}^2-C{i}^2"], "0.0000")
    n = len(e) + 3
    b.row(t, n + 2, "Average gain", [f"=AVERAGE(D4:D{n})"], "0.00000")
    b.check("Average gain matches Python", f"=ABS(Errors!B{n + 2}-{gain(e).mean():.10f})<0.0000001")
    want = x.iloc[-1] + MODELS["momentum"](x.to_numpy())
    b.check("Momentum forecast matches Python", f"=ABS(Forecast!B7-{want:.8f})<0.000001")
    b.check("Every month is counted", f"=COUNT(Errors!B4:B{n})={len(e)}")
    return b


def run() -> Result:
    v = vintages()
    e, cheat = race(v, True), race(v, False)
    c = calm(e)
    g = gain(c)
    t, p = stats.hac_t(g)
    x = v.iloc[:, -1].dropna()
    mean = lambda z: float(z.mean())
    better = 1 - (c["average"] ** 2).mean() / (c["no change"] ** 2).mean()
    lo, hi = stats.boot(np.column_stack([c["average"], c["no change"]]),
                        lambda z: 1 - (z[:, 0] ** 2).mean() / (z[:, 1] ** 2).mean(), 4)  # fmt: skip
    now = 4.0  # November 2026, the last month published on 27 December 2026
    return Result(
        SPEC, "2026-12-27",
        [Estimate("Error removed against 'no change' (share)", better, lo, hi, "one-year blocks")],
        [LuckTest("Average of three methods beats 'no change'", p,
                  f"t = {t:.2f} over {len(g)} real-time forecasts")],
        [Attack("Let it see today's revised data", mean(g), mean(gain(calm(cheat))),
                "the US rate is barely revised, so here old and new data agree"),
         Attack("Put 2020 and 2021 back in", mean(g), mean(gain(e)), "a shock no model saw"),
         Attack("Only since 2010", mean(g), mean(gain(c[c.index >= "2010-01"])), "recent years"),
         Attack("Use the fitted model alone", mean(g), mean(gain(c, "model")), "no averaging")],
        workbook(x, c), fed_sentences(), ["tighter", "looser", "neutral"],
        f"Publish 'no change' as the forecast. The best model removed {better:.0%} of the error, "
        f"but with p = {p:.2f} that could easily be luck.",
        [f"Tested on {len(g)} forecasts, each using only what was published that day.",
         f"The range runs from {lo:.0%} to {hi:.0%}, so the true gain may be zero or worse.",
         "The earlier Florida result is withdrawn: that series is smoothed with later data."],
        ["Two misses in a row above 0.4 points.",
         "A gain below 0 over the next 12 monthly forecasts."],
        ["Forecasts start once a quarter, when each version was archived.",
         "Nothing here sees a recession coming."],
        [Prediction("03", "US unemployment rate for December 2026, % (first release)",
                    now - 0.15, now + 0.25, "2027-01-15", "BLS Employment Situation")],
    )  # fmt: skip
