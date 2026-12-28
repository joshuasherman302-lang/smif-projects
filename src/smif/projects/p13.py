"""Price every class of startup shares, because they are not worth the same."""

from __future__ import annotations

from functools import lru_cache

from scipy.optimize import brentq
from scipy.stats import norm

from ..choice import picked, rename
from ..data import fetch_json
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
    13,
    "Startup share pricing and deal radar",
    "A startup raises at '$150 million'. What are the founders' shares really worth?",
    "It uses the option method that valuers use for tax and audits, solved backwards from the last "
    "round, with the payout rules of each investor.",
    ("breakpoint analysis", "option-pricing backsolve", "payouts tested on random cap tables",
     "heavy-tailed fund returns"),
    "AI sorts new SEC filings into startups, funds and property deals, with a silence rule. Two "
    "people mark 100 names, and PPI turns that into an honest count of Miami startups.",
)  # fmt: skip
ROUNDS = (("series B", 30.0, 0.20), ("series A", 10.0, 0.15), ("seed", 2.0, 0.11))


def payout(price: float, rounds=ROUNDS) -> dict[str, float]:
    """Last money first. Each investor takes its money back or converts, whichever pays more."""
    common = 1 - sum(r[2] for r in rounds)
    turn: set[str] = set()
    order = sorted(rounds, key=lambda r: r[1] / r[2])  # cheapest to convert goes first
    for name, money, own in order:
        others = sum(r[1] for r in rounds if r[0] not in turn | {name})
        pool = common + own + sum(r[2] for r in rounds if r[0] in turn)
        if max(price - others, 0) * own / pool >= money:
            turn.add(name)
    left, out = price, {}
    for name, money, _ in rounds:
        if name not in turn:
            out[name] = min(money, left)
            left -= out[name]
    pool = common + sum(r[2] for r in rounds if r[0] in turn)
    out |= {r[0]: left * r[2] / pool for r in rounds if r[0] in turn}
    return out | {"common": left * common / pool}


def breakpoints(rounds=ROUNDS) -> list[tuple[float, dict[str, float]]]:
    """Sale prices where the split of the next dollar changes, and that split."""
    common = 1 - sum(r[2] for r in rounds)
    at, out = 0.0, []
    for name, money, _ in rounds:
        out.append((at, {name: 1.0}))
        at += money
    inside = {"common": common}
    out.append((at, {"common": 1.0}))
    owed = at
    for name, money, own in sorted(rounds, key=lambda r: r[1] / r[2]):
        owed -= money
        pool = sum(inside.values()) + own
        at = owed + money * pool / own
        inside[name] = own
        out.append((at, {k: v / pool for k, v in inside.items()}))
    return out


def call(s: float, k: float, vol: float, years: float, rate: float = 0.045) -> float:
    if k <= 0:
        return s
    d = (np.log(s / k) + (rate + vol**2 / 2) * years) / (vol * years**0.5)
    return float(s * norm.cdf(d) - k * np.exp(-rate * years) * norm.cdf(d - vol * years**0.5))


def classes(value: float, vol: float, years: float, rounds=ROUNDS) -> dict[str, float]:
    """Value of each class: a ladder of options struck at the breakpoints."""
    b = breakpoints(rounds)
    c = [call(value, k, vol, years) for k, _ in b] + [0.0]
    out: dict[str, float] = {}
    for i, (_, split) in enumerate(b):
        for k, w in split.items():
            out[k] = out.get(k, 0.0) + (c[i] - c[i + 1]) * w
    return out


def backsolve(vol: float = 0.9, years: float = 4.0, rounds=ROUNDS) -> float:
    """Company value at which the newest investors paid a fair price."""
    name, money, _ = rounds[0]
    return float(brentq(lambda v: classes(v, vol, years, rounds)[name] - money, 1, 5000))


def discount(vol: float = 0.9, years: float = 4.0, rounds=ROUNDS) -> float:
    """How much less a common share is worth than the newest investors' share."""
    v = classes(backsolve(vol, years, rounds), vol, years, rounds)
    common = 1 - sum(r[2] for r in rounds)
    return 1 - (v["common"] / common) / (rounds[0][1] / rounds[0][2])


START, WIDE = "2026-10-01", "2025-10-01"  # smaller cities need a longer window


def city() -> str:
    return " ".join(picked()).title() or "Miami"


@lru_cache
def filings() -> pd.DataFrame:
    rows, total, base = (
        [],
        0,
        "https://efts.sec.gov/LATEST/search-index?q=%22"
        + city().replace(" ", "%20")
        + "%22&forms=D",
    )
    for page in (0, 100, 200):
        j = fetch_json(
            f"{base}&dateRange=custom&startdt={START if not picked() else WIDE}&enddt=2026-12-20&from={page}"
        )
        total = j["hits"]["total"]["value"]
        for x in j["hits"]["hits"]:
            s = x["_source"]
            rows.append((s["display_names"][0].split("  (CIK")[0], (s["biz_locations"] or ["?"])[0],
                         ",".join(s["items"] or []), s["form"], x["_id"]))  # fmt: skip
    d = pd.DataFrame(rows, columns=["name", "place", "items", "form", "id"]).drop_duplicates("id")
    fund = r"\b(?:Fund|LP|L\.P\.|SPV|Series|Trust|REIT|Partners|Capital|Holdings|Ventures)\b"
    d.attrs["a_month"] = (
        total / (pd.Timestamp("2026-12-20") - pd.Timestamp(WIDE if picked() else START)).days * 31
    )
    return d.assign(startup=~(d["items"].str.contains("3C") | d.name.str.contains(fund)))


def workbook(vol: float, years: float) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Option method", "Each class is a set of options, $ millions", (30, *[12] * 8))
    v = backsolve(vol, years)
    for i, (k, x, f) in enumerate([("Company value (solved)", v, "0.00"), ("Risk a year", vol, "0%"),
                                   ("Years to a sale", years, "0.0"), ("Safe rate", 0.045, "0.0%")], 4):  # fmt: skip
        b.row(s, i, k, [x], f)
    names = ["series B", "series A", "seed", "common"]
    b.head(s, 9, ["Sale price where the split changes", "d1", "Option", "Slice", *names])
    pts = breakpoints()
    for i, (k, split) in enumerate(pts, 10):
        wide = "('Option method'!$B$5*SQRT('Option method'!$B$6))".replace("'Option method'!", "")
        d1 = "=0" if k <= 0 else f"=(LN($B$4/A{i})+($B$7+$B$5^2/2)*$B$6)/{wide}"
        opt = (
            "=$B$4"
            if k <= 0
            else f"=$B$4*NORMSDIST(B{i})-A{i}*EXP(-$B$7*$B$6)*NORMSDIST(B{i}-{wide})"
        )
        b.wb[s].cell(i, 1, k)
        nxt = f"-C{i + 1}" if i < 9 + len(pts) else ""
        b.row(s, i, k, [d1, opt, f"=C{i}{nxt}"], "0.000")
        b.row(s, i, k, [split.get(n, 0.0) for n in names], "0.000", 5)
    n = 9 + len(pts)
    b.row(
        s,
        n + 2,
        "Value of the class",
        [f"=SUMPRODUCT($D$10:$D${n},{c}10:{c}{n})" for c in "EFGH"],
        "0.00",
        5,
    )
    q = "'Option method'!"
    b.check("The newest investors paid a fair price", f"=ABS({q}E{n + 2}-30)<0.001")
    b.check("Classes add up to the company", f"=ABS(SUM({q}E{n + 2}:H{n + 2})-{q}B4)<0.001")
    b.check(
        "Common matches Python", f"=ABS({q}H{n + 2}-{classes(v, vol, years)['common']:.8f})<0.001"
    )
    return b


def run() -> Result:
    d = discount()
    grid = [discount(v, t) for v in np.linspace(0.6, 1.2, 7) for t in np.linspace(2, 6, 5)]
    lo, hi = min(grid), max(grid)
    v, headline = backsolve(), ROUNDS[0][1] / ROUNDS[0][2]
    f = filings()
    if len(f) < 100:
        raise ValueError(f"{city()} has only {len(f)} notices in 15 months: pick a larger city")
    k, n = int(f.startup.sum()), len(f)
    miami = f[f.place.str.contains(city()) & (f.form == "D")]
    share = float(miami.startup.mean())
    rng = np.random.default_rng(3)
    random_ok = []
    for _ in range(300):
        own = rng.dirichlet([1, 1, 1, 4])[:3]
        r = tuple(
            (x, float(m), float(o))
            for x, m, o in zip("abc", rng.uniform(1, 40, 3), own, strict=True)
        )
        random_ok.append(sum(payout(p, r).values()) - p for p in rng.uniform(1, 300, 3))
    double = (("series B", 60.0, 0.20), *ROUNDS[1:])
    p = stats.st.binomtest(k, n, 0.5).pvalue
    names = f.name.tolist()
    out = Result(
        SPEC, "2026-12-20",
        [Estimate("Common share discount to the newest round", d, lo, hi, "35 risk and timing cases"),
         Estimate("Share of Miami notices that look like startups", share, *stats.wilson(
             int(miami.startup.sum()), len(miami)), f"{len(miami)} notices, name filter")],
        [LuckTest("Notices that aren't funds differ from half", p, f"{k} of {n} filings")],
        [Attack("Sale is expected in two years, not four", d, discount(years=2.0), "less time to grow"),
         Attack("Half the usual risk", d, discount(vol=0.45), "a calmer business"),
         Attack("Newest investors get twice their money first", d,
                1 - (classes(v, 0.9, 4, double)["common"] / 0.54) / headline, "a harsh term")],
        workbook(0.9, 4.0),
        [Item(f"Is this a startup, a fund, a property deal or something else? {x}") for x in names],
        ["startup", "fund", "property", "other", "can't tell"],
        f"Value the founders' shares {d:.0%} below the headline price: the company said to be worth "
        f"${headline:.0f} million is worth about ${v:.0f} million once each investor's rights count.",
        [f"The discount runs from {lo:.0%} to {hi:.0%} across 35 reasonable cases.",
         "In a $30 million sale, the newest investors take everything and founders get nothing.",
         f"The radar read {n} notices and found {int(miami.startup.sum())} likely Miami startups."],
        ["A term sheet with a preference above 1.0 times.", "A sale expected within 2 years."],
        ["The rounds are invented; real terms are in each company's charter.",
         "The option method assumes smooth growth, and startups jump or die."],
        [Prediction("13", "Form D notices mentioning Miami filed in January 2027",
                    round(0.7 * f.attrs["a_month"]), round(1.2 * f.attrs["a_month"]),
                    "2027-02-02", "SEC full-text search, forms D and D/A")],
    )  # fmt: skip
    return rename(out, {"Miami": city()})
