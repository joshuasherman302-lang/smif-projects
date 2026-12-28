"""Teach a market maker to quote, and price a real yield curve."""

from __future__ import annotations

from dataclasses import dataclass

from scipy.optimize import brentq

from ..data import treasury_curve
from ..kit import (
    Attack,
    Book,
    Estimate,
    Item,
    LuckTest,
    Result,
    Spec,
    np,
    stats,
    yield_call,
)  # fmt: skip

SPEC = Spec(
    8,
    "Learning market maker and rates desk",
    "Can a trading policy that learns beat the textbook formula against informed customers?",
    "The policy is trained on one set of days, then judged on 4,000 days it never saw, in worlds "
    "harsher than the one it learned in.",
    ("Avellaneda-Stoikov benchmark", "cross-entropy policy search",
     "bootstrapped zero curve and key-rate risk", "principal components of 750 real curves"),
    "The policy itself is the AI: it learns four numbers by trial and error. A language model is "
    "tested apart, on 120 trading puzzles whose exact answers the code knows.",
)  # fmt: skip


@dataclass(frozen=True)
class World:
    vol: float = 0.02
    informed: float = 0.15
    keen: float = 40.0
    steps: int = 600


def simulate(policy: np.ndarray, days: int, seed: int, w: World = World()) -> np.ndarray:
    """Profit for each day. Policy: half-spread, inventory lean, end-of-day lean, risk widening."""
    rng = np.random.default_rng(seed)
    price, cash, held = np.full(days, 100.0), np.zeros(days), np.zeros(days)
    half, lean, late, wide = policy
    for t in range(w.steps):
        move = w.vol * rng.standard_normal(days)
        mid = price - held * (lean + late * t / w.steps)
        h = np.maximum(half + wide * np.abs(held), 0.001)
        bid, ask = mid - h, mid + h
        knows = rng.random(days) < w.informed
        side = np.where(rng.random(days) < 0.5, 1, -1)
        edge = np.where(side == 1, ask - price, price - bid)
        plain = side * (rng.random(days) < np.exp(-w.keen * np.maximum(edge, 0)))
        smart = np.where(price + move > ask, 1, np.where(price + move < bid, -1, 0))
        hit = np.where(knows, smart, plain)
        cash += np.where(hit == 1, ask, 0) - np.where(hit == -1, bid, 0)
        held -= hit
        price += move
    return cash + held * price - 0.01 * np.abs(held)


def worth(x: np.ndarray, fear: float = 0.15) -> float:
    """Average profit, less a charge for risk."""
    return float(x.mean() - fear * x.std())


def learn(rounds: int = 22, crowd: int = 48) -> np.ndarray:
    """Cross-entropy search: try many policies, keep the best few, and look near them."""
    rng = np.random.default_rng(0)
    mean, sd = np.array([0.03, 0.001, 0.0, 0.0]), np.array([0.015, 0.001, 0.001, 0.0005])
    for r in range(rounds):
        pop = np.abs(rng.normal(mean, sd, (crowd, 4)))
        got = np.array([worth(simulate(p, 200, 1000 + r)) for p in pop])
        best = pop[np.argsort(-got)[:10]]
        mean, sd = best.mean(0), best.std(0) + 1e-5
    return mean


def textbook(w: World = World(), risk: float = 0.1) -> np.ndarray:
    """Avellaneda-Stoikov, with the time left averaged over the day."""
    lean = risk * w.vol**2 * w.steps / 2
    half = np.log(1 + risk / w.keen) / risk + risk * w.vol**2 * w.steps / 4
    return np.array([half, lean, 0.0, 0.0])


TENOR = [0.5, 1, 2, 3, 5, 7, 10, 20, 30]
NAMES = ["6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "20 Yr", "30 Yr"]


def zero_curve(par: np.ndarray) -> np.ndarray:
    """Discount rates that price every par bond at exactly 100."""
    z = [np.log(1 + par[0] / 2) * 2]
    for k in range(1, len(TENOR)):
        t = np.arange(0.5, TENOR[k] + 0.01, 0.5)

        def gap(x: float, k=k, t=t) -> float:
            r = np.interp(t, TENOR[: k + 1], [*z, x])
            d = np.exp(-r * t)
            return par[k] / 2 * d.sum() + d[-1] - 1

        z.append(brentq(gap, -0.05, 0.3))
    return np.array(z)


def puzzles(n: int = 120, seed: int = 0) -> list[Item]:
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        a, b, k = int(rng.integers(4, 13)), int(rng.integers(2, 9)), int(rng.integers(2, 6))
        if i % 3 == 0:
            q = f"You roll a {a}-sided die and may roll once more if you dislike it. Fair price?"
            m = (a + 1) / 2
            v = np.mean([max(x, m) for x in range(1, a + 1)])
        elif i % 3 == 1:
            q = f"A coin pays ${a} on heads, costs ${b} on tails. You flip {k} times. Fair price?"
            v = k * (a - b) / 2
        else:
            q = (f"You quote {a}.00 at {a}.50. {10 * b}% of customers know the true price is "
                 f"{a}.80 and buy; the rest buy or sell equally. Expected profit per trade?")  # fmt: skip
            v = b / 10 * -0.30 + (1 - b / 10) * 0.5 * (-0.30 + 0.80)
        out.append(Item(q + " Answer with a number.", f"{v:.3f}"))
    return out


def workbook(par: np.ndarray, z: np.ndarray) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Bond", "A 5-year Treasury priced from the curve", (20, *[10] * 11))
    b.head(s, 3, ["", *range(1, 11)])
    t = np.arange(0.5, 5.01, 0.5)
    c = par[4]
    b.row(s, 4, "Years", list(t), "0.0")
    b.row(s, 5, "Zero rate", [float(x) for x in np.interp(t, TENOR, z)], "0.000%")
    b.row(s, 6, "Payment", [100 * c / 2] * 9 + [100 * c / 2 + 100], "0.000")
    cols = "BCDEFGHIJK"
    b.row(s, 7, "Value today", [f"={x}6*EXP(-{x}5*{x}4)" for x in cols], "0.0000")
    b.row(s, 8, "If rates rise 0.01%", [f"={x}6*EXP(-({x}5+0.0001)*{x}4)" for x in cols], "0.0000")
    b.row(s, 10, "Price", ["=SUM(B7:K7)"], "0.0000")
    b.row(s, 11, "Loss per $1m for 0.01%", ["=(SUM(B7:K7)-SUM(B8:K8))*10000"], "0.0")
    b.check("The curve prices the bond at 100", "=ABS(Bond!B10-100)<0.0001")
    b.check("Rates up means price down", "=Bond!B11>0")
    b.check("Risk is close to years times value", "=AND(Bond!B11>400,Bond!B11<470)")
    return b


def run() -> Result:
    mine, book = learn(), textbook()
    w = World()
    a, b = simulate(mine, 4000, 9, w), simulate(book, 4000, 9, w)
    edge = lambda x, y: worth(x) - worth(y)
    lo, hi = stats.boot(np.column_stack([a, b]), lambda z: edge(z[:, 0], z[:, 1]), 1, 500)
    p = stats.hac_t(a - b, 0)[1]
    e = edge(a, b)

    def again(**new: float) -> float:
        v = World(**new)
        return edge(simulate(mine, 4000, 10, v), simulate(textbook(v), 4000, 10, v))

    y = treasury_curve(2024, 2025, 2026)
    par = y[NAMES].dropna() / 100
    z = zero_curve(par.iloc[-1].to_numpy())
    move = par.diff().dropna().to_numpy()
    share = np.linalg.svd(move - move.mean(0), compute_uv=False) ** 2
    level = share[0] / share.sum()
    plo, phi = stats.boot(move, lambda m: (s := np.linalg.svd(m - m.mean(0), compute_uv=False)**2)[0]
                          / s.sum(), 20, 200)  # fmt: skip
    better = "learned policy" if lo > 0 else "textbook formula"
    return Result(
        SPEC, str(par.index[-1].date()),
        [Estimate("Learned policy less textbook, risk-adjusted $ a day", e, lo, hi, "4,000 unseen days"),
         Estimate("Share of yield moves that are the whole curve shifting", level, min(plo, level),
                  max(phi, level), f"20-day blocks of {len(move)} real days")],
        [LuckTest("Learned and textbook profits differ", p, f"{a.mean():.2f} against {b.mean():.2f}")],
        [Attack("Twice as many informed customers", e, again(informed=0.30), "the policy wasn't warned"),
         Attack("Twice the price swings", e, again(vol=0.04), "a storm"),
         Attack("Customers half as keen", e, again(keen=80.0), "a quiet market")],
        workbook(par.iloc[-1].to_numpy(), z), puzzles(), ["right", "wrong"],
        f"Trade the {better} in a normal market, and go back to the textbook when customers turn "
        f"cautious: the edge then falls from ${e:.2f} to {again(keen=80.0):+.2f} dollars a day.",
        ["Both were judged on the same unseen days, so the comparison is fair.",
         f"{level:.0%} of real yield moves are one shift of the whole curve, so hedge that first.",
         f"The learned half-spread is {mine[0]:.3f} against {book[0]:.3f} in the textbook."],
        ["The learned edge falling below 0 on 1,000 new days.",
         "Informed customers above 25% of trades."],
        ["The market is simulated: no queue, no fees, no rival traders.",
         "Real desks also trade the hedge, which costs money."],
        [yield_call("08", "10 Yr", "10-year")],
    )  # fmt: skip
