"""Try 60 portfolio rules, then admit how much of the winner is luck."""

from __future__ import annotations

from itertools import product

from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

from ..data import french
from ..kit import (
    Attack,
    Book,
    Estimate,
    LuckTest,
    Result,
    Spec,
    leak_items,
    np,
    pd,
    price_call,
    stats,
)  # fmt: skip

SPEC = Spec(
    10,
    "Portfolio lab that counts its own attempts",
    "After trying 60 rules on 49 industries, is the best one better than splitting money equally?",
    "The winner is charged for every rule that was tried, and must survive data it wasn't picked on.",
    ("risk parity and hierarchical risk parity", "shrunk covariance", "trading costs",
     "deflated Sharpe ratio and probability of overfitting"),
    "An AI agent may propose new rules as code, but each one runs in a sandbox, is checked for "
    "looking ahead, and adds to the count that the winner must pay for.",
)  # fmt: skip


def cov(x: np.ndarray, how: str) -> np.ndarray:
    if how == "shrunk":
        return LedoitWolf().fit(x).covariance_
    return np.cov(x.T) + 1e-6 * np.eye(x.shape[1])


def inverse_risk(x: np.ndarray, how: str) -> np.ndarray:
    w = 1 / np.sqrt(np.diag(cov(x, how)))
    return w / w.sum()


def least_risk(x: np.ndarray, how: str) -> np.ndarray:
    s = cov(x, how)
    keep = np.ones(len(s), bool)
    while True:  # drop short positions until none are left
        w = np.zeros(len(s))
        v = np.linalg.solve(s[np.ix_(keep, keep)], np.ones(keep.sum()))
        w[keep] = v / v.sum()
        if (w >= -1e-9).all():
            return np.clip(w, 0, None)
        keep &= w > 0


def tree(x: np.ndarray, how: str) -> np.ndarray:
    """Hierarchical risk parity: group look-alikes, then split risk down the tree."""
    s = cov(x, how)
    d = np.sqrt(np.diag(s))
    far = np.sqrt(np.clip((1 - s / np.outer(d, d)) / 2, 0, 1))
    np.fill_diagonal(far, 0)
    order = leaves_list(linkage(squareform(far, checks=False), "single"))
    w, todo = np.ones(len(s)), [order]

    def risk(i: np.ndarray) -> float:
        p = 1 / np.diag(s)[i]
        p /= p.sum()
        return float(p @ s[np.ix_(i, i)] @ p)

    while todo:
        c = todo.pop()
        if len(c) > 1:
            a, b = c[: len(c) // 2], c[len(c) // 2 :]
            share = 1 - risk(a) / (risk(a) + risk(b))
            w[a] *= share
            w[b] *= 1 - share
            todo += [a, b]
    return w


def momentum(x: np.ndarray, how: str) -> np.ndarray:
    past = x[-12:-1].sum(0)
    w = np.where(past >= np.median(past), 1 / np.sqrt(np.diag(cov(x, how))), 0)
    return w / w.sum()


RULES = {"inverse risk": inverse_risk, "least risk": least_risk, "tree": tree, "momentum": momentum}
GRID = list(product(RULES, ("plain", "shrunk"), (60, 90, 120), (1, 3, 6)))[:60]


def backtest(r: pd.DataFrame, rule, how: str, look: int, hold: int, cost: float) -> np.ndarray:
    """Monthly returns after costs. Weights use only months before the one being earned."""
    x, n = r.to_numpy(), r.shape[1]
    w, out = np.full(n, 1 / n), []
    for i in range(120, len(x)):
        fee = 0.0
        if (i - 120) % hold == 0:
            new = rule(x[i - look : i], how) if rule else np.full(n, 1 / n)
            fee = cost * np.abs(new - w).sum()
            w = new
        out.append(x[i] @ w - fee)
        w = w * (1 + x[i])
        w /= w.sum()
    return np.array(out)


def lab(r: pd.DataFrame, cost: float = 0.001) -> pd.DataFrame:
    d = {f"{a}, {b}, {c}m, every {h}m": backtest(r, RULES[a], b, c, h, cost) for a, b, c, h in GRID}
    d["equal"] = backtest(r, None, "", 60, 1, cost)
    return pd.DataFrame(d, index=r.index[120:])


def workbook(e: pd.DataFrame, best: str) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Returns", "Monthly returns above cash", (12, 13, 13, 13, 13, 13))
    b.head(s, 3, ["Month", "Winner", "Equal", "Difference", "Growth: winner", "Growth: equal"])
    for i, (d, x) in enumerate(e[[best, "equal"]].iterrows(), 4):
        b.row(s, i, d.strftime("%Y-%m"), [x[best], x["equal"], f"=B{i}-C{i}",
              f"=(1+B{i})*{'1' if i == 4 else f'E{i - 1}'}",
              f"=(1+C{i})*{'1' if i == 4 else f'F{i - 1}'}"], "0.0000")  # fmt: skip
    n = len(e) + 3
    t = b.sheet("Score", "Return for risk", (30, 14, 14))
    b.head(t, 3, ["", "Winner", "Equal"])
    cols = {"B": "B", "C": "C"}
    b.row(t, 4, "Average a year", [f"=12*AVERAGE(Returns!{c}4:{c}{n})" for c in cols], "0.0%")
    b.row(t, 5, "Risk a year", [f"=STDEV(Returns!{c}4:{c}{n})*SQRT(12)" for c in cols], "0.0%")
    b.row(t, 6, "Sharpe ratio", ["=B4/B5", "=C4/C5"], "0.00")
    b.check(
        "Sharpe matches Python", f"=ABS(Score!B6-{stats.sharpe(e[best].to_numpy()):.8f})<0.00001"
    )
    b.check("Every month is there", f"=COUNT(Returns!B4:B{n})={len(e)}")
    b.check(
        "Differences add up",
        f"=ABS(SUM(Returns!D4:D{n})-SUM(Returns!B4:B{n})+SUM(Returns!C4:C{n}))<0.000001",
    )
    return b


def run() -> Result:
    r = (french("49_Industry_Portfolios") / 100)["1980":].dropna(axis=1)
    cash = french("F-F_Research_Data_Factors")["RF"] / 100
    d = lab(r)
    e = d.sub(cash.reindex(d.index), axis=0)
    s = e.apply(lambda x: stats.sharpe(x.to_numpy()))
    rules = [c for c in e if c != "equal"]
    best = s[rules].idxmax()
    gap = (e[best] - e["equal"]).to_numpy()
    pair = e[[best, "equal"]].to_numpy()
    diff = lambda z: stats.sharpe(z[:, 0]) - stats.sharpe(z[:, 1])
    lo, hi = stats.boot(pair, diff, 12, 800)
    odds = stats.overfit_odds(e[rules].to_numpy())
    spread = [diff(np.column_stack([e[c], e["equal"]])) for c in rules]
    dsr = stats.deflated_sharpe(gap, [stats.sharpe((e[c] - e["equal"]).to_numpy()) for c in rules])
    half = len(e) // 2
    first = e[rules].iloc[:half].apply(lambda x: stats.sharpe(x.to_numpy())).idxmax()
    late = e.iloc[half:]
    dear = lab(r, 0.005).sub(cash.reindex(d.index), axis=0)
    v = diff(pair)
    yes = dsr > 0.95 and lo > 0
    return Result(
        SPEC, str(r.index[-1].date()),
        [Estimate("Winner's Sharpe less equal weight", v, lo, hi, "one-year blocks"),
         Estimate("Chance the winner was picked by luck", odds, *stats.wilson(round(odds * 70), 70),
                  "70 ways to split the history")],
        [LuckTest("Winner beats equal weight after counting 60 tries", 1 - dsr,
                  "real" if dsr > 0.95 else "not proven")],
        [Attack("Pick on the first half, judge on the second", v,
                diff(late[[first, "equal"]].to_numpy()), first),
         Attack("Costs five times higher", v, diff(dear[[best, "equal"]].to_numpy()), "0.5% a trade"),
         Attack("Use the middle rule, not the best", v, float(np.median(spread)), "no cherry-picking")],
        workbook(e, best), leak_items(seed=3), ["clean", "sees the future", "wrong units"],
        (f"Use '{best}' with a small share of the fund." if yes else
         "Split the money equally and keep the rest as research:")
        + f" the best of 60 rules led by {v:.2f}, but the chance it was picked by luck is {odds:.0%}.",
        [f"The lead has a range of {lo:.2f} to {hi:.2f}.",
         f"Picked on the first half only, the lead was {diff(late[[first, 'equal']].to_numpy()):.2f} after.",
         f"All 60 rules are shown, including the {sum(x < 0 for x in spread)} that lost."],
        ["Chance of luck below 10% with 5 more years of data.",
         "A lead that stays above 0.10 with 0.5% trading costs."],
        ["Industry portfolios can't be bought exactly as measured.",
         "Everyone has seen this history, so some rules were already chosen by it."],
        [price_call("10", "SPY", "S&P 500 fund")],
    )  # fmt: skip
