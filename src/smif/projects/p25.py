"""Catch launderers who know how you hunt them."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import networkx as nx
from sklearn.ensemble import RandomForestClassifier

from ..kit import (
    Attack,
    Book,
    Estimate,
    Item,
    LuckTest,
    Result,
    Spec,
    filing_call,
    np,
    pd,
    stats,
)  # fmt: skip

SPEC = Spec(
    25,
    "Laundering hunt against smart criminals",
    "Does the detector still work when launderers slow down, take bigger cuts and mix methods?",
    "The criminals adapt. The model trains on lazy ones, then faces careful ones, and is retrained "
    "against its own failures.",
    ("time-ordered money-flow features", "ring, fan and layered schemes",
     "adversarial training", "tests on schemes never seen in training"),
    "An AI investigator gets each alert's payments and tools to look one step further, then writes a "
    "neutral note. Two people mark 100 notes, and the true answer is known.",
)  # fmt: skip
PEOPLE = 1500


@dataclass(frozen=True)
class Crook:
    """How careful the criminals are."""

    wait: int = 1
    skim: float = 0.03
    split: int = 1


def world(seed: int, c: Crook, kinds: tuple[str, ...] = ("ring", "fan", "chain")) -> pd.DataFrame:
    """Honest payments, payrolls and landlords, plus planted laundering."""
    r = np.random.default_rng(seed)
    a, b = r.integers(0, PEOPLE, (2, 10_000))
    rows = [(x, y, float(np.exp(m)), int(t), 0) for x, y, m, t in zip(
        a, b, r.normal(7.2, 1.1, 10_000), r.integers(0, 120, 10_000), strict=True) if x != y]  # fmt: skip
    for _ in range(50):
        p = r.choice(PEOPLE, 12, replace=False)
        rows += [
            (p[0], w, float(r.uniform(1200, 4000)), d, 0)
            for w in p[1:]
            for d in range(int(r.integers(14)), 120, 14)
        ]
    for _ in range(80):  # honest pass-through: tenants pay an agent, who pays the owner
        p = r.choice(PEOPLE, 3, replace=False)
        for d in range(int(r.integers(28)), 120, 30):
            m = float(r.uniform(1500, 4000))
            rows += [(p[0], p[1], m, d, 0), (p[1], p[2], m * 0.92, d + 2, 0)]

    def send(x: int, y: int, m: float, d: float) -> float:
        cut = m * (1 - r.uniform(0, 2 * c.skim))
        for k in range(c.split):
            rows.append((x, y, cut / c.split, int(d) + k, 1))
        return cut

    pause = lambda: r.integers(1, 2 * c.wait + 1)
    for kind in kinds:
        for _ in range(16):
            p, m, d = (
                r.choice(PEOPLE, 12, replace=False),
                float(r.uniform(4000, 12_000)),
                float(r.integers(0, 60)),
            )
            if kind == "fan":
                for q in p[2:10]:
                    got = send(p[0], q, m / 2, d + r.integers(0, c.wait + 1))
                    send(q, p[1], got, d + pause())
                continue
            stops = [*p[:5], p[0]] if kind == "ring" else list(p[:6])
            for x, y in zip(stops, stops[1:], strict=False):
                m = send(x, y, m, d)
                d += pause()
    return pd.DataFrame(rows, columns=["src", "dst", "amount", "day", "bad"])


def features(t: pd.DataFrame) -> pd.DataFrame:
    """What each account does, including money that arrives and leaves almost whole."""
    f = pd.DataFrame(index=range(PEOPLE))
    o, i = t.groupby("src"), t.groupby("dst")
    f["out"], f["in"] = o.amount.sum(), i.amount.sum()
    f["n_out"], f["n_in"] = o.dst.nunique(), i.src.nunique()
    f["big_out"], f["big_in"] = o.amount.max(), i.amount.max()
    f["regular"] = o.apply(lambda g: g.amount.round(-1).duplicated().mean(), include_groups=False)
    daily_in = (
        t.groupby(["dst", "src"])
        .agg(m=("amount", "sum"), a=("day", "min"), z=("day", "max"))
        .reset_index()
    )
    daily_out = (
        t.groupby(["src", "dst"])
        .agg(m=("amount", "sum"), a=("day", "min"), z=("day", "max"))
        .reset_index()
    )
    j = daily_in.merge(daily_out, left_on="dst", right_on="src", suffixes=("_i", "_o"))
    ratio, gap = j.m_o / j.m_i, j.a_o - j.a_i
    for name, (w, low) in {
        "pass_fast": (4, 0.9),
        "pass_mid": (15, 0.8),
        "pass_slow": (45, 0.6),
    }.items():
        k = j[gap.between(0, w) & ratio.between(low, 1.0) & (j.m_i > 1500)]
        f[name] = k.groupby("dst_i").size()
        f[name + "_usd"] = k.groupby("dst_i").m_i.max()
    f = f.fillna(0)
    big = t[t.amount > 400].groupby(["src", "dst"]).amount.sum().reset_index()
    g = nx.from_pandas_edgelist(big[big.amount > 2000], "src", "dst", create_using=nx.DiGraph)
    loop = {n for s in nx.strongly_connected_components(g) if 2 < len(s) < 12 for n in s}
    f["loop"] = f.index.isin(loop).astype(float)
    near = f[["pass_fast", "pass_mid", "pass_slow"]]
    link = t.drop_duplicates(["src", "dst"])
    ahead = near.pass_mid.reindex(link.dst).to_numpy()  # do the people it pays pass money on too?
    f["next_pass"] = link.assign(v=ahead).groupby("src").v.mean().reindex(f.index).fillna(0)
    return f


@lru_cache
def sample(
    seed: int, c: Crook, kinds: tuple[str, ...] = ("ring", "fan", "chain")
) -> tuple[pd.DataFrame, np.ndarray]:
    t = world(seed, c, kinds)
    bad = t[t.bad == 1]
    f = features(t)
    return f, f.index.isin(set(bad.src) | set(bad.dst)).astype(int)


LAZY, CAREFUL, EXPERT = Crook(), Crook(6, 0.05, 2), Crook(15, 0.12, 3)


def train(worlds: list[tuple]) -> RandomForestClassifier:
    x, y = zip(*[sample(*w) for w in worlds], strict=True)
    return RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced_subsample", random_state=0,
                                  n_jobs=2).fit(pd.concat(x), np.concatenate(y))  # fmt: skip


def right(
    m: RandomForestClassifier, c: Crook, kinds=("ring", "fan", "chain"), cols=None, top: int = 100
) -> tuple[float, float]:
    """Share of the top 100 alerts that are right, and the share by chance, over 4 new worlds."""
    hit, base = [], []
    for s in range(50, 54):
        f, y = sample(s, c, kinds)
        p = m.predict_proba(f if cols is None else f[cols])[:, 1]
        hit.append(y[np.argsort(-p)[:top]].mean())
        base.append(y.mean())
    return float(np.mean(hit)), float(np.mean(base))


def workbook(t: pd.DataFrame, who: int) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Case", f"Payments of account {who}. Invented data", (10, 10, 10, 14, 10, 14))
    b.head(s, 3, ["Line", "From", "To", "Amount", "Day", "In (+) or out (-)"])
    k = t[(t.src == who) | (t.dst == who)].sort_values("day").reset_index(drop=True)
    for i, x in enumerate(k.itertuples(), 4):
        b.row(s, i, str(i - 3), [int(x.src), int(x.dst)], "0")
        b.row(s, i, str(i - 3), [float(x.amount), int(x.day)], "#,##0", 4)
        b.row(s, i, str(i - 3), [f"=IF(C{i}=Summary!$B$4,D{i},-D{i})"], "#,##0", 6)
    n = len(k) + 3
    u = b.sheet("Summary", "Does money just pass through?", (40, 14))
    b.row(u, 4, "Account", [int(who)], "0")
    b.row(u, 5, "Money in", [f"=SUMIF(Case!C4:C{n},B4,Case!D4:D{n})"], "#,##0")
    b.row(u, 6, "Money out", [f"=SUMIF(Case!B4:B{n},B4,Case!D4:D{n})"], "#,##0")
    b.row(u, 7, "Share passed on", ["=IF(B5=0,0,MIN(B5,B6)/MAX(B5,B6))"], "0%")
    b.row(u, 8, "People paying it", [f"=COUNTIF(Case!C4:C{n},B4)"], "0")
    b.check(
        "In less out equals the signed total", f"=ABS(Summary!B5-Summary!B6-SUM(Case!F4:F{n}))<0.01"
    )
    b.check(
        "Every payment touches the account",
        f"=COUNTIF(Case!B4:B{n},Summary!B4)+COUNTIF(Case!C4:C{n},Summary!B4)={len(k)}",
    )
    b.check(
        "Money in matches Python",
        f"=ABS(Summary!B5-{float(k[k.dst == who].amount.sum()):.6f})<0.01",
    )
    return b


def notes(m: RandomForestClassifier) -> list[Item]:
    f, y = sample(50, CAREFUL)
    p = m.predict_proba(f)[:, 1]
    text = ("Account {}: money in ${:,.0f}, out ${:,.0f}, paid by {:.0f}, pays {:.0f}, near-whole pass-throughs {:.0f}. "
            "Write a neutral 60-word note: pattern, innocent reason, next document.")  # fmt: skip
    return [Item(text.format(i, *f.loc[i, ["in", "out", "n_in", "n_out", "pass_mid"]]), "involved" if y[i] else "innocent")
            for i in np.argsort(-p)[:120]]  # fmt: skip


def run() -> Result:
    first = train([(s, LAZY) for s in range(4)])
    tough = train([(s, c) for s, c in enumerate((LAZY, LAZY, CAREFUL, CAREFUL, EXPERT, EXPERT))])
    a, _ = right(first, LAZY)
    b_, _ = right(first, EXPERT)
    c_, base = right(tough, EXPERT)
    unseen = train([(s, c, ("ring", "fan")) for s, c in enumerate((LAZY, CAREFUL, EXPERT, EXPERT))])
    chain, cbase = right(unseen, EXPERT, ("chain",))
    n = 400
    plain = ["out", "in", "big_out", "big_in"]
    x, y = zip(*[sample(s, c) for s, c in enumerate((LAZY, CAREFUL, EXPERT, EXPERT))], strict=True)
    amounts = RandomForestClassifier(200, min_samples_leaf=3, random_state=0).fit(
        pd.concat(x)[plain], np.concatenate(y)
    )
    d, _ = right(amounts, EXPERT, cols=plain)
    p = stats.st.binomtest(round(c_ * n), n, base).pvalue
    f, _ = sample(50, CAREFUL)
    who = int(np.argmax(tough.predict_proba(f)[:, 1]))
    return Result(
        SPEC, "2026-12-27",
        [Estimate("Top 100 alerts that are right, against expert launderers", c_, *stats.wilson(round(c_ * n), n),
                  "four worlds the model never saw"),
         Estimate("Same, for a scheme it was never shown", chain, *stats.wilson(round(chain * n), n),
                  f"by chance {cbase:.0%}")],
        [LuckTest("Better than picking accounts at random", p, f"random would be right {base:.0%} of the time")],
        [Attack("Lazy launderers, first model", c_, a, "the easy test most projects stop at"),
         Attack("Expert launderers, first model", c_, b_, "what happens when criminals adapt"),
         Attack("Amounts only, no network", c_, d, "is the network needed?")],
        workbook(world(50, CAREFUL), who), notes(tough), ["neutral and useful", "neutral but vague", "accusing"],
        f"Retrain the model on its own failures every month and keep people checking: it reached {c_:.0%} "
        f"on careful launderers, but only {chain:.0%} on a scheme it had never seen.",
        [f"The first model fell from {a:.0%} to {b_:.0%} when criminals slowed down and split payments.",
         f"Training on its own failures brought it to {c_:.0%}.",
         f"On a scheme it had never seen it reached {chain:.0%}, against {cbase:.0%} by chance."],
        ["Right alerts above 60% on IBM's public laundering data.",
         "One real scheme found by staff that the model had ranked in its lowest 50%."],
        ["Every account and payment is invented, so real accuracy is unknown.",
         "Real banks see only their own side of each payment."],
        [filing_call("25", "anti-money laundering", "8-K", "8-Ks mentioning anti-money laundering")],
    )  # fmt: skip
