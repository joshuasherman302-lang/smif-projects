"""An exam for AI that reads company accounts, marked by the SEC's own numbers."""

from __future__ import annotations

import re
from functools import lru_cache

from ..choice import rename, subject
from ..kit import (
    Attack,
    Book,
    Estimate,
    Item,
    LuckTest,
    Prediction,
    Result,
    Spec,
    finance_pages,
    np,
    pd,
    stats,
)  # fmt: skip
from ..sec import FIRMS

SPEC = Spec(
    21,
    "Exam for AI that reads accounts",
    "Before you trust any AI with a balance sheet, how good is a reader that isn't AI at all?",
    "It builds the baseline an AI has to beat, names five kinds of mistake, and catches errors with "
    "accounting rules even when nobody knows the right answer.",
    ("table reader built from rules", "error types: digit, scale, sign, year, line",
     "accounting identities as lie detectors", "XBRL facts as the answer key"),
    "Each AI gets the same pages, must return number, unit, page and exact words, and is scored by "
    "passage as well as by page. Scale errors are counted apart, because they look right.",
)  # fmt: skip
LINES = {
    "revenue": r"^(total )?(net )?(revenues?|sales)\b|^net sales", "net income": r"^net (income|earnings|\(?loss)",
    "assets": r"^total assets", "liabilities": r"^total liabilities$|^total liabilities\b(?! and)",
    "inventory": r"^inventor", "current assets": r"^total current assets",
    "current liabilities": r"^total current liabilities", "capex": r"^(purchases?|additions?|payments?).*(property|equipment)",
    "cash": r"^cash and cash equivalents", "operating cash": r"^net cash.*operating",
}  # fmt: skip
NUMBER = r"\(?-?\$?\s?\d[\d,]*\.?\d*\)?"


def value(s: str) -> float:
    v = float(re.sub(r"[^\d.]", "", s) or "nan")
    return -v if "(" in s or "-" in s else v


@lru_cache
def pages() -> dict[tuple[str, int], str]:
    return {(e["doc_name"], e["evidence_page_num"]): e["evidence_text_full_page"]
            for q in finance_pages() for e in q["evidence"]}  # fmt: skip


def read(page: str) -> dict[str, list[float]]:
    """Find each line and the numbers that follow it. No AI: just rules."""
    rows = [re.sub(r"\s+", " ", x).strip() for x in page.split("\n")]
    out: dict[str, list[float]] = {}
    for i, row in enumerate(rows):
        for k, rule in LINES.items():
            if k in out or not re.search(rule, row, re.IGNORECASE):
                continue
            tail = " ".join(rows[i : i + 9])
            tail = re.sub(rule, "", tail, count=1, flags=re.IGNORECASE)
            found = [value(x) for x in re.findall(NUMBER, tail)]
            found = [x for x in found if abs(x) > 31 and not 1990 <= x <= 2030]
            if found:
                out[k] = found[:3]
    return out


def scale(page: str) -> str:
    m = re.search(
        r"\(?(?:in|dollars in|amounts in) (millions|thousands|billions)", page, re.IGNORECASE
    )
    m = m or re.search(r"\((millions|thousands)\)", page, re.IGNORECASE)
    return m[1].lower() if m else "?"


STYLES = ("in millions", "in thousands", "older year first", "header cut off")
SHOWN = {"revenue": "Total revenues", "net": "Net income (loss)", "assets": "Total assets",
         "cfo": "Net cash provided by operating activities"}  # fmt: skip
ASKED = {"revenue": "revenue", "net": "net income", "assets": "assets", "cfo": "operating cash"}


def render(now: pd.Series, before: pd.Series, year: int, style: str) -> str:
    """A statement page built from true SEC numbers, in one of four layouts."""
    unit = 1e3 if style == "in thousands" else 1e6
    show = lambda v: f"({abs(v) / unit:,.0f})" if v < 0 else f"{v / unit:,.0f}"
    pair = lambda k: (before[k], now[k]) if style == "older year first" else (now[k], before[k])
    years = (year - 1, year) if style == "older year first" else (year, year - 1)
    head = (
        "" if style == "header cut off" else f"({'in thousands' if unit == 1e3 else 'in millions'})"
    )
    lines = [f"{name}\n{show(pair(k)[0])}\n{show(pair(k)[1])}" for k, name in SHOWN.items()]
    return f"Selected financial data {head}\n{years[0]}\n{years[1]}\n" + "\n".join(lines)


def exam() -> pd.DataFrame:
    """Every company-year in all four layouts, with four questions on each page."""
    rows = []
    for firm, g in accounts().groupby(level=0):
        for i in range(1, len(g)):
            year = int(g.index[i][1])
            for style in STYLES:
                page = render(g.iloc[i], g.iloc[i - 1], year, style)
                got, size = read(page), {"thousands": 1e3, "millions": 1e6}.get(scale(page), 1.0)
                for k, line in ASKED.items():
                    x = got.get(line, [np.nan])[0] * size / 1e6
                    rows.append({"firm": firm, "year": year, "style": style, "line": SHOWN[k],
                                 "truth": g.iloc[i][k] / 1e6, "got": x, "page": page})  # fmt: skip
    return pd.DataFrame(rows)


def verdict(got: float, truth: float, tol: float = 0.006) -> str:
    if np.isnan(got):
        return "not found"
    if abs(got - truth) <= tol * abs(truth):
        return "right"
    if abs(got + truth) <= tol * abs(truth):
        return "sign"
    if any(abs(got * s - truth) <= tol * abs(truth) for s in (1e3, 1e-3, 1e6, 1e-6)):
        return "scale"
    a, b = sorted(str(int(abs(got))), reverse=True), sorted(str(int(abs(truth))), reverse=True)
    return "digits" if a == b else "wrong line or year"


def accounts() -> pd.DataFrame:
    """Real, matching facts for several firms, used to test the lie detectors."""
    me, out = subject(21)[0], {}
    every = FIRMS | {me.ticker: me}
    for t in dict.fromkeys(["RCL", "CCL", "WSO", "HCKT", "WKC", "COST", me.ticker]):
        c = every[t]
        d = pd.DataFrame({k: c.annual(k) for k in ("revenue", "ebit", "net", "cfo")})
        d["assets"], d["equity"] = _yearly(c, "Assets"), _yearly(c, "StockholdersEquity")
        d["liabilities"] = (
            d.assets - d.equity - _yearly(c, "MinorityInterest").reindex(d.index).fillna(0)
        )
        d["outsiders"] = d.assets - d.equity - d.liabilities
        out[t] = d
    return pd.concat(out).dropna()


def _yearly(c, tag: str) -> pd.Series:
    x = {r["end"][:4]: r["val"] for r in c.rows(tag) if r["form"].startswith("10-K")}
    return pd.Series({int(k): v for k, v in x.items()}, dtype=float).sort_index()


def lies(row: pd.Series, before: pd.Series | None) -> bool:
    """True when the numbers can't all be right."""
    broke = abs(row.assets - row.liabilities - row.equity - row.outsiders) > 0.002 * abs(row.assets)
    odd = row.net > row.revenue or row.ebit > row.revenue or row.revenue <= 0
    jump = before is not None and any(
        not 0.2 < abs(row[k] / before[k]) < 5 for k in ("revenue", "assets") if before[k])  # fmt: skip
    return bool(broke or odd or jump)


def detector(d: pd.DataFrame, seed: int = 0) -> tuple[dict[str, float], float]:
    """Plant one mistake at a time and see how many the rules notice."""
    rng = np.random.default_rng(seed)
    bad = {"scale": lambda v: v / 1000, "sign": lambda v: -v, "digits": lambda v: v * 1.09}
    caught: dict[str, list[bool]] = {k: [] for k in bad}
    false = []
    for _, g in d.groupby(level=0):
        for i in range(1, len(g)):
            row, before = g.iloc[i], g.iloc[i - 1]
            false.append(lies(row, before))
            for k, f in bad.items():
                col = str(rng.choice(["revenue", "assets", "liabilities", "equity", "ebit", "net"]))
                caught[k].append(lies(row.copy().replace({row[col]: f(row[col])}), before))
    return {k: float(np.mean(v)) for k, v in caught.items()}, float(np.mean(false))


def workbook(e: pd.DataFrame) -> Book:
    e = e.head(400)
    b = Book(SPEC.title)
    s = b.sheet("Marking", "Rules decide the verdict, not opinion", (22, 14, 14, 12, 12, 12))
    b.head(s, 3, ["Line", "Filing", "Reader", "Right", "Scale error", "Not found"])
    for i, r in enumerate(e.itertuples(), 4):
        b.row(s, i, r.line, [r.truth, 0.0 if np.isnan(r.got) else r.got], "#,##0.0")
        b.row(s, i, r.line, [f"=IF(ABS(C{i}-B{i})<=0.006*ABS(B{i}),1,0)",
                             f"=IF(AND(D{i}=0,C{i}<>0,OR(ABS(C{i}*1000-B{i})<=0.006*ABS(B{i}),"
                             f"ABS(C{i}/1000-B{i})<=0.006*ABS(B{i}))),1,0)", f"=IF(C{i}=0,1,0)"], "0", 4)  # fmt: skip
    n = len(e) + 3
    b.row(s, n + 2, "Share", [f"=AVERAGE({c}4:{c}{n})" for c in "DEF"], "0.0%", 4)
    ok = float(np.mean([verdict(r.got, r.truth) == "right" for r in e.itertuples()]))
    b.check("Score matches Python", f"=ABS(Marking!D{n + 2}-{ok:.10f})<0.000001")
    b.check(
        "No item is counted twice",
        f"=SUMPRODUCT(--(Marking!D4:D{n}+Marking!E4:E{n}+Marking!F4:F{n}>1))=0",
    )
    b.check("Every question is marked", f"=COUNT(Marking!D4:D{n})={len(e)}")
    return b


def run() -> Result:
    e = exam()
    v = [verdict(r.got, r.truth) for r in e.itertuples()]
    hits = v.count("right")
    d = accounts()
    caught, false = detector(d)
    every = float(np.mean(list(caught.values())))
    n = 3 * (len(d) - 6)
    lo, hi = stats.wilson(round(every * n), n)
    right = pd.Series([x == "right" for x in v]).groupby(e["style"].to_numpy()).mean()
    k, name = subject(21)
    last = float(k.annual("net").iloc[-1]) / 1e6
    qs = e.sample(240, random_state=0)
    p = stats.st.binomtest(round(every * n), n, max(false, 1e-3)).pvalue
    out = Result(
        SPEC, "2026-12-27",
        [Estimate("Rule-based reader: share exactly right", hits / len(e), *stats.wilson(hits, len(e)),
                  f"{len(e)} questions, true SEC numbers"),
         Estimate("Planted mistakes caught by accounting rules", every, lo, hi, f"{n} planted mistakes")],
        [LuckTest("Rules flag planted mistakes more than true accounts", p, f"false alarms {false:.0%}")],
        [Attack("Catch rate for wrong scale", every, caught["scale"], "thousands read as millions"),
         Attack("Catch rate for wrong sign", every, caught["sign"], "a loss read as a profit"),
         Attack("Catch rate for a 9% digit slip", every, caught["digits"], "the quiet, dangerous one"),
         Attack("Reader when the header is cut off", hits / len(e), float(right["header cut off"]),
                "right digits, wrong scale"),
         Attack("Reader when the older year comes first", hits / len(e),
                float(right["older year first"]), "it reads last year's number")],
        workbook(e), [Item(f"{q.page}\n\nQUESTION: {q.line} for {q.year}, in $ millions?", f"{q.truth:.1f}")
         for q in qs.itertuples()],
        ["right", "wrong scale", "wrong sign", "wrong line or year", "made up"],
        f"Don't let AI fill a model unchecked. It must beat {hits / len(e):.0%}, the score of simple "
        f"rules, and pass the accounting checks, which catch {every:.0%} of planted mistakes.",
        [f"The checks catch {caught['scale']:.0%} of scale mistakes but only {caught['digits']:.0%} of small digit slips.",
         f"They raise a false alarm on {false:.0%} of true accounts.",
         f"World Kinect {'lost' if last < 0 else 'made'} ${abs(last):,.0f} million in its last full year: always read the sign."],
        ["An AI scoring above 95% on all 150 questions, marked by two people.",
         "Digit slips caught more than 80% of the time."],
        ["The rules know ten common lines; real reports have hundreds.",
         "Pages are rebuilt from SEC numbers in four layouts; scanned reports are messier."],
        [Prediction("21", "World Kinect revenue for full year 2026, $ billions",
                    round(k.ltm("revenue") / 1e9 * 0.95, 1), round(k.ltm("revenue") / 1e9 * 1.05, 1),
                    "2027-03-05", "World Kinect 10-K for 2026")],
    )  # fmt: skip
    return rename(out, {"World Kinect": name})
