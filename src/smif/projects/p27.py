"""Match two sets of books when nothing lines up neatly."""

from __future__ import annotations

from difflib import SequenceMatcher

from scipy.optimize import linear_sum_assignment

from ..kit import (
    Attack,
    Book,
    Estimate,
    Item,
    LuckTest,
    Result,
    Spec,
    np,
    pd,
    stats,
    yield_call,
)  # fmt: skip

SPEC = Spec(
    27,
    "Reconciliation engine and fund price control",
    "Which differences between our books and the bank's matter, and is today's price safe to publish?",
    "Names are misspelled, trades arrive in pieces and splits are missed. The engine must match them "
    "all and then decide whether the fund's price can go out.",
    ("best overall matching (assignment problem)", "grouped trades", "mutation testing of every rule",
     "price error against the industry's half-cent limit"),
    "AI explains each break and names the document that would prove it. Rules decide first, AI may "
    "only choose from allowed causes, and 120 breaks with known causes score it.",
)  # fmt: skip
WORDS = [
    "ATLANTIC",
    "SUMMIT",
    "HARBOR",
    "PIONEER",
    "CEDAR",
    "GRANITE",
    "LIBERTY",
    "ORCHID",
    "FALCON",
    "RIDGE",
]
KINDS = ["ENERGY", "FOODS", "BANCORP", "MEDICAL", "SOFTWARE", "RETAIL", "MOTORS", "WATER"]
CAUSES = (
    "missing at bank",
    "missing in books",
    "wrong amount",
    "split not booked",
    "wrong price",
    "wrong currency",
)


def books(seed: int, n: int = 160) -> pd.DataFrame:
    """Invented holdings: what the fund thinks it owns."""
    r = np.random.default_rng(seed)
    names = [f"{a} {b} {c}" for a in WORDS for b in KINDS for c in ("INC", "PLC")]
    return pd.DataFrame({"name": r.permutation(names)[:n], "shares": r.integers(100, 9000, n) * 10.0,
                         "price": r.uniform(8, 400, n).round(2)})  # fmt: skip


def spoil(name: str, r: np.random.Generator) -> str:
    """The way another system might spell the same company."""
    how = int(r.integers(0, 4))
    if how == 0:
        return name.replace("INC", "INCORPORATED").replace("PLC", "P.L.C.")
    if how == 1:
        i = int(r.integers(1, len(name) - 2))
        return name[:i] + name[i + 1] + name[i] + name[i + 2 :]
    return name.replace(" ", "-") if how == 2 else name


def bank(b: pd.DataFrame, seed: int, breaks: int = 12) -> tuple[pd.DataFrame, dict[str, str]]:
    """The bank's copy: other spellings, trades in pieces, and planted breaks."""
    r = np.random.default_rng(seed + 1000)
    rows, truth = [], {}
    hurt = r.permutation(len(b))[:breaks]
    for i, x in enumerate(b.itertuples()):
        shares, price = x.shares, x.price
        if i in hurt:
            cause = CAUSES[int(np.where(hurt == i)[0][0]) % len(CAUSES)]
            truth[x.name] = cause
            if cause == "missing at bank":
                continue
            if cause == "missing in books":
                truth.pop(x.name)
                fake = f"{r.choice(WORDS)} {r.choice(['LOGISTICS', 'AIRWAYS', 'TEXTILES'])} {r.choice(['SA', 'AG'])}"
                truth[fake] = cause
                rows.append(
                    (fake, float(r.integers(100, 5000)), round(float(r.uniform(10, 90)), 2))
                )
            elif cause == "wrong amount":
                shares = shares + float(r.choice([-1, 1])) * 10 * float(r.integers(1, 60))
            elif cause == "split not booked":
                k = float(r.choice([2, 3, 4]))
                shares, price = shares * k, round(price / k, 2)
            elif cause == "wrong price":
                price = round(price * float(r.choice([0.9, 1.1, 1.04])), 2)
            else:
                price = round(price * 0.86, 2)
        name = spoil(x.name, r)
        if shares > 3000 and r.random() < 0.2:
            part = float(np.floor(shares * r.uniform(0.2, 0.8) / 10) * 10)
            rows += [(name, part, price), (name, shares - part, price)]
        else:
            rows.append((name, shares, price))
    d = pd.DataFrame(rows, columns=["name", "shares", "price"]).sample(frac=1, random_state=seed)
    return d.reset_index(drop=True), truth


def tidy(s: str) -> str:
    s = s.upper().replace("INCORPORATED", "INC").replace("P.L.C.", "PLC").replace("-", " ")
    return " ".join(s.replace(".", "").split())


def match(a: pd.DataFrame, k: pd.DataFrame) -> pd.DataFrame:
    """Pair names so the total likeness is as high as possible, then compare."""
    b = (
        k.assign(key=k.name.map(tidy))
        .groupby("key")
        .agg(shares=("shares", "sum"), price=("price", "mean"), name=("name", "first"))
    )
    left = [tidy(x) for x in a.name]
    like = np.array([[1.0 if x == y else SequenceMatcher(None, x, y).ratio() if x[0] == y[0] or x[:2] == y[1::-1] else 0.0
                      for y in b.index] for x in left])  # fmt: skip
    i, j = linear_sum_assignment(-like)
    pair = {p: q for p, q in zip(i, j, strict=True) if like[p, q] >= 0.90}
    rows = [(a.name[p], a.shares[p], a.price[p], *(b.iloc[pair[p]][["shares", "price"]] if p in pair else (np.nan, np.nan)))
            for p in range(len(a))]  # fmt: skip
    rows += [
        (b.name.iloc[q], np.nan, np.nan, b.shares.iloc[q], b.price.iloc[q])
        for q in range(len(b))
        if q not in pair.values()
    ]
    return pd.DataFrame(
        rows, columns=["name", "our_shares", "our_price", "bank_shares", "bank_price"]
    )


def cause(r) -> str:
    if np.isnan(r.bank_shares):
        return "missing at bank"
    if np.isnan(r.our_shares):
        return "missing in books"
    q, p = r.bank_shares / r.our_shares, r.bank_price / r.our_price
    if abs(q - 1) > 1e-9:
        return (
            "split not booked"
            if q >= 1.5 and abs(q - round(q)) < 1e-9 and abs(q * p - 1) < 0.01
            else "wrong amount"
        )
    if abs(p - 1) < 1e-3:
        return "ok"
    return "wrong currency" if abs(p - 0.86) < 0.002 else "wrong price"


def audit(seed: int, breaks: int = 12) -> tuple[int, int, int, pd.DataFrame]:
    """Breaks planted, breaks named correctly, and false alarms."""
    a = books(seed)
    k, truth = bank(a, seed, breaks)
    m = match(a, k)
    m["cause"] = [cause(r) for r in m.itertuples()]
    said = dict(zip(m.name, m.cause, strict=True))
    right = sum(said.get(n) == c for n, c in truth.items())
    false = sum(c != "ok" and n not in truth for n, c in said.items())
    return len(truth), right, false, m


def both_named(seeds: range) -> float:
    """Two mistakes on one holding: how often does the engine name both?"""
    full = []
    for s in seeds:
        a = books(s, 40)
        k = a.assign(shares=a.shares + 50, price=(a.price * 1.04).round(2))
        full += [cause(r) == "wrong amount and price" for r in match(a, k).itertuples()]
    return float(np.mean(full))


def linked(start: list[float], end: list[float]) -> float:
    return float(np.prod([b / a for a, b in zip(start, end, strict=True)]) - 1)


def workbook(m: pd.DataFrame) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Matched", "Our books against the bank", (28, 12, 11, 12, 11, 14, 14, 14, 12))
    b.head(
        s,
        3,
        [
            "Name",
            "Our shares",
            "Our price",
            "Bank shares",
            "Bank price",
            "Our value",
            "Bank value",
            "Difference",
            "Break",
        ],
    )
    for i, r in enumerate(m.itertuples(), 4):
        z = [
            0.0 if np.isnan(x) else float(x)
            for x in (r.our_shares, r.our_price, r.bank_shares, r.bank_price)
        ]
        b.row(s, i, r.name, z, "#,##0.00")
        b.row(s, i, r.name, [f"=B{i}*C{i}", f"=D{i}*E{i}", f"=G{i}-F{i}",
                             f"=IF(OR(ABS(B{i}-D{i})>0.001,ABS(C{i}-E{i})>0.001*C{i}),1,0)"], "#,##0", 6)  # fmt: skip
    n = len(m) + 3
    t = b.sheet("Price", "Can today's price go out?", (48, 18))
    b.row(t, 4, "Holdings at our figures", [f"=SUM(Matched!F4:F{n})"], "#,##0")
    b.row(t, 5, "Cash", [2_000_000.0], "#,##0")
    b.row(t, 6, "Bills owed", [350_000.0], "#,##0")
    b.row(t, 7, "Fee a year", [0.01], "0.00%")
    b.row(t, 8, "Units", [10_000_000.0], "#,##0")
    b.row(t, 9, "Price per unit", ["=(B4+B5-B6-(B4+B5-B6)*B7/365)/B8"], "0.0000")
    b.row(
        t,
        10,
        "Price per unit at the bank's figures",
        [f"=(SUM(Matched!G4:G{n})+B5-B6)*(1-B7/365)/B8"],
        "0.0000",
    )
    b.row(t, 11, "Gap, share of price", ["=ABS(B10/B9-1)"], "0.000%")
    b.row(t, 12, "Publish?", ['=IF(B11<=0.005,"yes","HOLD")'])
    b.row(t, 13, "Breaks to clear", [f"=SUM(Matched!I4:I{n})"], "0")
    b.check("Break count matches Python", f"=Price!B13={int((m.cause != 'ok').sum())}")
    b.check(
        "Differences add up",
        f"=ABS(SUM(Matched!H4:H{n})-SUM(Matched!G4:G{n})+SUM(Matched!F4:F{n}))<0.01",
    )
    b.check("Price is above zero", "=Price!B9>0")
    return b


def run() -> Result:
    days = [audit(s) for s in range(30)]
    planted, right, false = (sum(d[i] for d in days) for i in range(3))
    clean = sum(audit(s, 0)[2] for s in range(100, 120))
    tough = [audit(s, 48) for s in range(200, 210)]
    m = days[0][3]
    gaps = []
    for *_, x in days:
        ours, theirs = (x.our_shares * x.our_price).sum(), (x.bank_shares * x.bank_price).sum()
        gaps.append(abs(theirs / ours - 1))
    exact = [len(set(books(s).name) - set(bank(books(s), s)[0].name)) for s in range(10)]
    items = []
    for s in range(300, 312):
        x = audit(s)[3]
        for r in x[x.cause != "ok"].itertuples():
            items.append(Item(f"{r.name}: ours {r.our_shares:,.0f} at {r.our_price:.2f}; bank {r.bank_shares:,.0f} at "
                              f"{r.bank_price:.2f}. Cause, proving document, who to ask?", r.cause))  # fmt: skip
    p = stats.st.binomtest(right, planted, 1 / 6).pvalue
    big = float(np.mean(np.array(gaps) > 0.005))
    lines = 30 * 160
    good, bad = [100.0, 112.0, 150.0], [110.0, 118.0, 147.0]
    return Result(
        SPEC, "2026-12-27",
        [Estimate("Breaks found and named correctly", right / planted, *stats.wilson(right, planted), f"{planted} planted breaks in 30 days"),
         Estimate("False alarms for each 1,000 lines", 1000 * false / lines, *(1000 * v for v in stats.wilson(false, lines)), f"{lines:,} lines")],
        [LuckTest("Naming causes beats guessing", p, "six causes, so guessing is right 17% of the time")],
        [Attack("Two mistakes on one holding", right / planted, both_named(range(3)),
                "it names only the first, so a person must reopen each one"),
         Attack("Four times as many breaks in a day", right / planted, sum(d[1] for d in tough) / sum(d[0] for d in tough), "a very bad day"),
         Attack("Match on exact spelling only", right / planted, 1 - float(np.mean(exact)) / 160, "share of names that even line up"),
         Attack("Days with nothing wrong: alarms", 0.0, float(clean), "twenty clean days")],
        workbook(m), items, list(CAUSES),
        f"Hold the price whenever the gap is above 0.5%: that happened on {big:.0%} of our invented test days, and the "
        f"engine named {right / planted:.0%} of the causes without help.",
        [f"It matched misspelled and split trades with {false} false alarms in {lines:,} lines.",
         "A split changes no money but is still a break, and it is named correctly.",
         f"Linking each month gives a true return of {linked(good, bad):.1%}; the simple sum says 47%."],
        ["One break above 0.5% of the fund that the engine missed.", "More than 5 false alarms in a day."],
        ["A perfect score here proves the rules work on our own invented files, not on real ones.",
         "It doesn't cover bonds, currencies held as cash, or trades that settle late."],
        [yield_call("27", "1 Yr", "1-year")],
    )  # fmt: skip
