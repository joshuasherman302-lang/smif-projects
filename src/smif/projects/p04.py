"""What is Norwegian worth, and how much of the answer is just who you compared it with?"""

from __future__ import annotations

from itertools import combinations

from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..choice import lookup, picked, rename, subject
from ..data import last_price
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
from ..sec import FIRMS, TRAVEL, Company

SPEC = Spec(
    4,
    "Comparable companies with every peer group tried",
    "What is Norwegian worth, and how much of that depends on the peers you picked?",
    "It prices Norwegian under thousands of peer groups, then lets growth, margin and debt "
    "explain the differences.",
    ("last four quarters", "outside owners and all shares in enterprise value",
     "every peer group of 3 to 6 firms", "ridge regression left-one-out"),
    "An AI agent proposes peers using only a lookup tool. It is judged on 120 pairs marked by two "
    "people, and on whether its peers predict held-out multiples better than industry codes.",
)  # fmt: skip


def line(c: Company) -> dict[str, float]:
    sales = c.ltm("revenue")
    year = c.annual("revenue")
    e = c.ebitda()
    return {
        "ev": c.ev(), "ebitda": e, "sales": sales, "multiple": c.ev() / e,
        "growth": sales / year.iloc[-2] - 1, "margin": e / sales,
        "leverage": (c.latest("debt") - c.latest("cash")) / e, "shares": c.shares(),
        "net_debt": c.latest("debt") - c.latest("cash"),
    }  # fmt: skip


def firms() -> dict[str, Company]:
    """The target first, then its peers. Students name at least four peers of their own."""
    me, others = subject(4)[0], picked()[1:]
    if not picked():
        return {k: FIRMS[k] for k in ("NCLH", "CCL", "RCL")} | TRAVEL
    if len(others) < 4:
        raise ValueError("name at least four peers after your company, the closest one first")
    return {me.ticker: me} | {t.upper(): lookup(t)[0] for t in others}


def table() -> pd.DataFrame:
    want = firms()
    out = {}
    for t, c in want.items():
        try:
            out[t] = line(c)
        except ValueError:
            continue
    d = pd.DataFrame(out).T
    return d[(d.multiple > 0) & (d.multiple < 40)]


def per_share(multiple: float, n: pd.Series) -> float:
    return float((multiple * n.ebitda - n.net_debt) / n.shares)


def every_group(d: pd.DataFrame, who: str) -> np.ndarray:
    peers = [t for t in d.index if t != who]
    m = d.multiple
    return np.array([per_share(m[list(g)].median(), d.loc[who])
                     for k in range(3, min(7, len(peers) + 1)) for g in combinations(peers, k)])  # fmt: skip


def fitted(d: pd.DataFrame, who: str) -> float:
    """Multiple explained by growth, margin and debt, learned without the target."""
    x, y = d[["growth", "margin", "leverage"]], np.log(d.multiple)
    rest = d.index != who
    m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 20)))
    return float(np.exp(m.fit(x[rest], y[rest]).predict(x.loc[[who]])[0]))


def miss(d: pd.DataFrame) -> tuple[float, float]:
    """Typical error when each firm is priced without itself: fitted, then plain median."""
    f = [abs(np.log(fitted(d, t) / d.multiple[t])) for t in d.index]
    m = [abs(np.log(d.multiple.drop(t).median() / d.multiple[t])) for t in d.index]
    return float(np.mean(f)), float(np.mean(m))


def workbook(d: pd.DataFrame, cruise: float) -> Book:
    who, near, top = list(firms())[:3]
    b = Book(SPEC.title)
    s = b.sheet("Comps", "Last four quarters, $ millions", (10, *[12] * 9))
    b.head(
        s, 3, ["Firm", "Price", "Shares", "Outsiders", "Debt", "Cash", "EV", "EBITDA", "EV/EBITDA"]
    )
    for i, t in enumerate(d.index, 4):
        c = firms()[t]
        price = last_price(t)
        out = d.ev[t] - price * c.shares() - d.net_debt[t]
        b.row(s, i, t, [price], "0.00")
        b.row(s, i, t, [z / 1e6 for z in (c.shares(), out, c.latest("debt"), c.latest("cash"))],
              "#,##0.0", 3)  # fmt: skip
        b.row(s, i, t, [f"=B{i}*C{i}+D{i}+E{i}-F{i}", d.ebitda[t] / 1e6, f"=G{i}/H{i}"],
              "#,##0.0", 7)  # fmt: skip
    r = {t: i for i, t in enumerate(d.index, 4)}
    v = b.sheet("Value", "Norwegian at each rival's price", (34, 14, 14, 16))
    b.head(v, 3, ["", "Carnival", "Royal Caribbean", "Middle of all peers"])
    n, last = r[who], len(d) + 3
    others = [f"Comps!I{i}" for t, i in r.items() if t != who]
    b.row(v, 4, "EV/EBITDA", [f"=Comps!I{r[near]}", f"=Comps!I{r[top]}",
                              f"=MEDIAN({','.join(others)})"], "0.0")  # fmt: skip
    b.row(v, 5, "Norwegian per share, $", [
        f"=({c}4*Comps!H{n}-Comps!E{n}+Comps!F{n}-Comps!D{n})/Comps!C{n}" for c in "BCD"], "0.00")  # fmt: skip
    b.check("Carnival-level value matches Python", f"=ABS(Value!B5-{cruise:.8f})<0.001")
    b.check("No negative multiples", f"=MIN(Comps!I4:I{last})>0")
    b.check("Every firm has a multiple", f"=COUNT(Comps!I4:I{last})={len(d)}")
    return b


ASKS = (
    "Would a banker put {a} and {b} in the same peer group for a valuation? Say why.",
    "Name the biggest reason {a} is NOT comparable to {b}.",
    "Which has steadier profits, {a} or {b}? Answer from their business model only.",
    "Which should trade at a higher EV/EBITDA, {a} or {b}, and why?",
    "Do {a} and {b} sell to the same customers? Answer yes, no or partly, with one fact.",
    "If {a} bought {b}, which cost would fall first?",
)


def pairs(d: pd.DataFrame) -> list[Item]:
    """Questions about every pair of firms, for two people to mark."""
    two = [(a, b) for a in d.index for b in d.index if a < b]
    return [Item(q.format(a=a, b=b)) for q in ASKS * 2 for a, b in two][:150]


def verdict(price: float, cheap: float, near: float) -> str:
    """The conclusion must follow the numbers, whichever company was picked."""
    if 0.2 < cheap < 0.8:
        call = "no clear mispricing"
    elif cheap >= 0.8:
        call = "it looks cheap, so find out what other investors fear before acting"
    else:
        call = "it looks expensive, so find out what growth buyers are paying for"
    return (f"{call}. At ${price:.2f} it is cheap in {cheap:.0%} of peer groups, and worth "
            f"${near:.0f} at the price level of Carnival.")  # fmt: skip


def run() -> Result:
    who, near, top = list(firms())[:3]
    d = table()
    if not {who, near, top} <= set(d.index):
        raise ValueError("your company or its first two peers have no usable profit: pick others")
    n = d.loc[who]
    all_ = every_group(d, who)
    cruise = per_share(d.multiple[near], n)
    price = last_price(who)
    fit = per_share(fitted(d, who), n)
    ours, plain = miss(d)
    y = np.log(d.multiple.to_numpy())
    p = stats.shuffle_p(y, np.arange(len(y)), lambda a, _: miss(
        d.assign(multiple=np.exp(a)))[0] - miss(d.assign(multiple=np.exp(a)))[1], 60)  # fmt: skip
    old = firms()[who].annual("ebit").iloc[-1] + firms()[who].annual("da").iloc[-1]
    lo, mid, hi = np.percentile(all_, [2.5, 50, 97.5])
    cheap = float((all_ > price).mean())
    out = Result(
        SPEC, "2026-12-24",
        [Estimate("Norwegian per share, all peer groups", mid, lo, hi,
                  f"{len(all_):,} peer groups"),
         Estimate("Chance a peer group calls it cheap", cheap, *stats.wilson(
             int(cheap * 40), 40), "treating 40 groups as independent")],
        [LuckTest("Growth, margin and debt explain multiples", p,
                  f"typical miss {ours:.0%}, against {plain:.0%} for a plain median")],
        [Attack("Use only Carnival", mid, cruise, "the closest business"),
         Attack("Use only Royal Caribbean", mid, per_share(d.multiple[top], n), "the best run"),
         Attack("Let growth, margin and debt set the multiple", mid, fit, "regression"),
         Attack("Use last year's accounts", cruise,
                float((d.multiple[near] * old - n.net_debt) / n.shares), "stale data")],
        workbook(d, cruise), pairs(d), ["yes", "no", "unsure"],
        "Norwegian: " + verdict(price, cheap, cruise),
        [f"The middle of {len(all_):,} peer groups is ${mid:.0f}, with a range of ${lo:.0f} to ${hi:.0f}.",
         f"The closest peer trades at {d.multiple[near]:.1f} times EBITDA and the group's middle is {d.multiple.drop(who).median():.1f}.",
         "One turn of EBITDA moves the value by "
         f"${n.ebitda / n.shares:.2f} a share."],
        [f"Debt below 4 times EBITDA (now {n.leverage:.1f}).",
         "Margins within 3 points of Carnival's for four quarters."],
        ["Prices are one day's close.", "Leases are treated the way each company reports them."],
        [Prediction("04", "Norwegian revenue for full year 2026, $ billions",
                    round(n.sales / 1e9 * 0.985, 2), round(n.sales / 1e9 * 1.03, 2), "2027-03-05",
                    "Norwegian 10-K for 2026")],
    )  # fmt: skip
    return rename(
        out,
        dict(
            zip(
                ("Norwegian", "Carnival", "Royal Caribbean"),
                (lookup(t)[1] for t in (who, near, top)),
                strict=True,
            )
        ),
    )
