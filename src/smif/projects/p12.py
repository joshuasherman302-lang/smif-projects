"""A leveraged buyout with two loans, a tax limit on interest, and a price you should not pay."""

from __future__ import annotations

from dataclasses import dataclass, replace

from scipy.optimize import brentq

from ..choice import rename, subject
from ..data import last_price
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

SPEC = Spec(
    12,
    "Buyout engine that finds your walk-away price",
    "What is the most you could pay for The Hackett Group and still earn 20% a year?",
    "Two loans, a cash sweep, covenants and the US limit on interest deductions, in 20,000 futures "
    "drawn from the company's own swings.",
    ("sources and uses", "senior loan with cash sweep and a junior loan that compounds",
     "walk-away price solver", "profit paths fitted to history"),
    "One AI writes the case for the deal and another attacks it. Each number is traced to the model, "
    "and people mark 100 claims as supported or not.",
)  # fmt: skip


@dataclass(frozen=True)
class Deal:
    ebitda: float
    price: float
    senior: float = 3.0
    junior: float = 1.0
    senior_rate: float = 0.095
    junior_rate: float = 0.13
    tax: float = 0.25
    capex: float = 0.17
    da: float = 0.12
    fees: float = 0.03
    managers: float = 0.10
    years: int = 5
    exit: float = 9.0


def run_deal(d: Deal, growth: np.ndarray) -> dict[str, np.ndarray]:
    """Many futures at once. `growth` has one row for each future and one column for each year."""
    n = len(growth)
    e = np.full(n, d.ebitda)
    s, j = np.full(n, d.senior * d.ebitda), np.full(n, d.junior * d.ebitda)
    equity = d.price * (1 + d.fees) - s[0] - j[0]
    broke, cover = np.zeros(n, bool), np.full(n, np.inf)
    for t in range(d.years):
        e = e * (1 + growth[:, t])
        interest = s * d.senior_rate
        allowed = np.minimum(interest + j * d.junior_rate, 0.30 * np.maximum(e, 0))
        tax = np.maximum(0, d.tax * (e * (1 - d.da) - allowed))
        cash = e * (1 - d.capex) - tax - interest
        s = s - np.clip(cash, None, s)  # a shortfall is drawn on the loan
        j = j * (1 + d.junior_rate)
        cover = np.minimum(cover, e / interest)
        broke |= (s > 5.0 * np.maximum(e, 1e-9)) | (e < 1.25 * interest)
    left = np.maximum(d.exit * e - s - j, 0)
    gain = np.maximum(left - equity, 0)
    back = left - d.managers * gain
    irr = np.where(back > 0, (np.maximum(back, 1e-9) / equity) ** (1 / d.years) - 1, -1.0)
    return {"irr": irr, "times": back / equity, "broke": broke, "cover": cover,
            "equity": np.full(n, equity), "debt": s + j, "back": back}  # fmt: skip


def one(d: Deal, g: float) -> float:
    return float(run_deal(d, np.full((1, d.years), g))["irr"][0])


def paths(past: np.ndarray, mean: float, n: int = 20_000) -> np.ndarray:
    """Yearly growth with the company's own shocks and a partial bounce after a bad year."""
    rng = np.random.default_rng(5)
    shock = past - past.mean()
    z = rng.choice(shock, (n, 5)) + rng.normal(0, 0.03, (n, 5))
    out = np.empty_like(z)
    before = np.zeros(n)
    for t in range(5):
        out[:, t] = np.clip(mean - 0.3 * before + z[:, t], -0.6, 0.8)
        before = out[:, t] - mean
    return out


def workbook(d: Deal, g: float) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Inputs", "Deal terms, $ millions", (42, 14))
    rows = [("EBITDA after stock pay", d.ebitda, "0.0"), ("Price for the whole business", d.price, "0.0"),
            ("Senior loan, times EBITDA", d.senior, "0.0"), ("Junior loan, times EBITDA", d.junior, "0.0"),
            ("Senior rate", d.senior_rate, "0.0%"), ("Junior rate (added to the loan)", d.junior_rate, "0.0%"),
            ("Tax", d.tax, "0%"), ("Equipment, share of EBITDA", d.capex, "0%"),
            ("Depreciation, share of EBITDA", d.da, "0%"), ("Fees", d.fees, "0%"),
            ("Managers' share of the gain", d.managers, "0%"), ("Sale multiple", d.exit, "0.0"),
            ("Growth", g, "0.0%")]  # fmt: skip
    a = {}
    for i, (k, v, f) in enumerate(rows, 4):
        b.row(s, i, k, [v], f)
        a[i] = f"Inputs!$B${i}"
    m = b.sheet("LBO", "Five years", (34, *[12] * 6))
    b.head(m, 3, ["", "Start", 1, 2, 3, 4, 5])
    c = "CDEFG"
    p = "BCDEF"
    b.row(m, 4, "EBITDA", [f"={a[4]}", *[f"={x}4*(1+{a[16]})" for x in p]])
    b.row(m, 5, "Senior interest", [f"={x}10*{a[8]}" for x in p], col=3)
    b.row(
        m,
        6,
        "Interest that cuts tax",
        [f"=MIN({y}5+{x}11*{a[9]},0.3*{y}4)" for x, y in zip(p, c, strict=True)],
        col=3,
    )
    b.row(m, 7, "Tax", [f"=MAX(0,{a[10]}*({y}4*(1-{a[12]})-{y}6))" for y in c], col=3)
    b.row(m, 8, "Cash for the loan", [f"={y}4*(1-{a[11]})-{y}7-{y}5" for y in c], col=3)
    b.row(
        m,
        10,
        "Senior loan",
        [f"={a[6]}*{a[4]}", *[f"={x}10-MIN({y}8,{x}10)" for x, y in zip(p, c, strict=True)]],
    )
    b.row(m, 11, "Junior loan", [f"={a[7]}*{a[4]}", *[f"={x}11*(1+{a[9]})" for x in p]])
    b.row(m, 12, "Debt / EBITDA", [f"=({x}10+{x}11)/{x}4" for x in "BCDEFG"], "0.0")
    b.row(m, 14, "Our money in", [f"={a[5]}*(1+{a[13]})-B10-B11"])
    b.row(m, 15, "Sale less debt", [f"=MAX({a[15]}*G4-G10-G11,0)"])
    b.row(m, 16, "Our money back", [f"=B15-{a[14]}*MAX(B15-B14,0)"])
    b.row(m, 17, "Times our money", ["=B16/B14"], "0.00")
    b.row(m, 18, "Return a year", ["=B17^(1/5)-1"], "0.0%")
    b.row(m, 20, "Money in: loans + ours", ["=B10+B11+B14"])
    b.row(m, 21, "Money out: price + fees", [f"={a[5]}*(1+{a[13]})"])
    b.check("Return matches Python", f"=ABS(LBO!B18-{one(d, g):.8f})<0.0001")
    b.check("Sources equal uses", "=ABS(LBO!B20-LBO!B21)<0.001")
    b.check("No loan below zero", "=MIN(LBO!B10:G11)>=0")
    return b


def run() -> Result:
    c, name = subject(12)
    e = (c.annual("ebit") + c.annual("da")).dropna()
    past = e.pct_change().dropna().clip(-0.5, 0.5).to_numpy()
    now = c.ebitda() / 1e6
    if now <= 0 or len(past) < 3:
        raise ValueError(f"{name} needs positive profit and four years of history: pick another")
    ask = (last_price(c.ticker) * 1.30 * c.shares() + c.latest("debt") - c.latest("cash")) / 1e6
    d = Deal(ebitda=now, price=ask, exit=ask / now, capex=min(0.3, c.ltm("capex") / 1e6 / now))
    g = paths(past, 0.04)
    r = run_deal(d, g)
    mid = float(np.median(r["irr"]))
    lo, hi = np.percentile(r["irr"], [2.5, 97.5])
    most = brentq(
        lambda p: np.median(run_deal(replace(d, price=p), g)["irr"]) - 0.20, now * 4.6, ask * 1.5
    )
    rng = np.random.default_rng(1)
    draws = [brentq(lambda p, h=g[rng.integers(0, len(g), 300)]: np.median(
        run_deal(replace(d, price=p), h)["irr"]) - 0.20, now * 4.3, ask * 1.6) for _ in range(60)]  # fmt: skip
    broke = float(r["broke"].mean())
    pays = (r["irr"] >= 0.20).mean()
    med = lambda x: float(np.median(run_deal(x, g)["irr"]))
    share = lambda v: (v - c.latest("debt") / 1e6 + c.latest("cash") / 1e6) / (c.shares() / 1e6)
    facts = {"return %": 100 * mid, "price paid": ask, "walk-away price": most, "EBITDA": now,
             "broken covenants %": 100 * broke, "entry multiple": ask / now}  # fmt: skip
    p = float(
        stats.st.binomtest(int((e.pct_change().dropna() > 0.04).sum()), len(past), 0.5).pvalue
    )
    out = Result(
        SPEC, "2026-12-24",
        [Estimate("Return a year at a 30% premium", mid, lo, hi, "20,000 futures"),
         Estimate("Most we could pay for 20% a year, $m", most, *np.percentile(draws, [2.5, 97.5]),
                  "redrawing the futures")],
        [LuckTest("Has growth above 4% been more than chance?", p,
                  f"{(e.pct_change().dropna() > 0.04).sum()} of {len(past)} past years")],
        [Attack("Borrow one turn less", mid, med(replace(d, senior=2.0)), "less debt, safer"),
         Attack("Rates two points higher", mid, med(replace(d, senior_rate=0.115)), "dearer loan"),
         Attack("Sell for two turns less", mid, med(replace(d, exit=d.exit - 2)), "the real danger"),
         Attack("Add stock pay back to profit", mid, med(replace(
             d, ebitda=now + c.ltm("sbc") / 1e6, exit=ask / (now + c.ltm("sbc") / 1e6))),
             "how sellers present it")],
        workbook(d, 0.04), true_false(facts), ["supported", "contradicted"],
        f"{'Pass' if most < ask else 'Bid'} at ${ask:,.0f} million. Our walk-away price is ${most:,.0f} million, or about "
        f"${share(most):.2f} a share against ${last_price(c.ticker):.2f} today.",
        [f"The middle future returns {mid:.0%} a year, and only {pays:.0%} of futures reach 20%.",
         f"The loan promises break in {broke:.0%} of futures.",
         f"Profit fell {-e.pct_change().iloc[-1]:.0%} in the last full year, so growth is a hope."],
        [f"A price below ${most:.0f} million.", "Two quarters in a row with profit up over 10%."],
        [f"Only {len(past)} past years shape the futures.",
         "No plan for improving the business is included, which is what a buyer is paid for."],
        [Prediction("12", "Hackett total revenue, full year 2026, $m",
                    round(c.ltm("revenue") / 1e6 * 0.96), round(c.ltm("revenue") / 1e6 * 1.03),
                    "2027-03-10", "Hackett 10-K for 2026, total revenue")],
    )  # fmt: skip
    return rename(out, {"The Hackett Group": name, "Hackett": name})


__all__ = ["Deal", "one", "pd", "run", "run_deal"]
