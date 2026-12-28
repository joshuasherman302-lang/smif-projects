"""A credit score that is explainable, calibrated, and checked for fairer versions of itself."""

from __future__ import annotations

from functools import lru_cache

from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from ..data import CACHE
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
    price_call,
    stats,
)  # fmt: skip

SPEC = Spec(
    17,
    "Credit score with a full validation file",
    "Is a more powerful credit model worth it once it must explain itself and treat people fairly?",
    "It is validated the way US bank regulators now expect: a rival model, real outcomes, limits, "
    "and a search for a fairer model that is just as good.",
    ("points scorecard", "monotonic boosting as the rival", "calibration",
     "search for less unequal models"),
    "AI writes rejection letters from reason codes. Code checks each letter names the true top "
    "reasons and no banned one, and two people mark 100 for clarity.",
)  # fmt: skip
NAMES = ["limit", "sex", "education", "marriage", "age", *[f"late_{i}" for i in range(1, 7)],
         *[f"bill_{i}" for i in range(1, 7)], *[f"paid_{i}" for i in range(1, 7)], "bad"]  # fmt: skip
USE = {"late_now": 1, "late_worst": 1, "late_count": 1, "used": 1, "paid_share": -1, "limit_log": -1,
       "bill_trend": 1}  # fmt: skip
PLAIN = {"late_now": "your latest payment was late", "late_worst": "a past payment was very late",
         "late_count": "you were late several times", "used": "you use most of your credit limit",
         "paid_share": "you paid a small part of your bill", "limit_log": "your credit limit is low",
         "bill_trend": "your balance has been rising"}  # fmt: skip


@lru_cache
def people() -> pd.DataFrame:
    d = fetch_openml(data_id=42477, as_frame=True, parser="auto", data_home=str(CACHE)).frame
    d = d.astype(float).set_axis(NAMES, axis=1)
    late, bill, paid = (d[[f"{k}_{i}" for i in range(1, 7)]] for k in ("late", "bill", "paid"))
    due = bill.shift(-1, axis=1).clip(lower=1)
    return d.assign(
        late_now=d.late_1.clip(lower=0), late_worst=late.max(axis=1).clip(lower=0),
        late_count=(late > 0).sum(axis=1), used=(bill.mean(axis=1) / d.limit).clip(0, 1.5),
        paid_share=(paid / due).clip(0, 1).mean(axis=1), limit_log=np.log(d.limit),
        bill_trend=((d.bill_1 - d.bill_6) / d.limit).clip(-1, 1),
    )  # fmt: skip


class Card:
    """Points: each input is cut into bands, and each band is worth a fixed number of points."""

    def __init__(self, x: pd.DataFrame, y: np.ndarray, cols: list[str], bands: int = 6) -> None:
        self.cols, self.edges, self.woe = cols, {}, {}
        for c in cols:
            e = np.unique(np.quantile(x[c], np.linspace(0, 1, bands + 1)))[1:-1]
            k = np.digitize(x[c], e)
            t = np.array(
                [[((k == i) & (y == v)).sum() + 0.5 for v in (0, 1)] for i in range(len(e) + 1)]
            )
            w = np.log(t[:, 0] / t[:, 0].sum()) - np.log(t[:, 1] / t[:, 1].sum())
            iso = IsotonicRegression(increasing=USE[c] < 0).fit(np.arange(len(w)), w, t.sum(1))
            self.edges[c], self.woe[c] = e, iso.predict(np.arange(len(w)))
        self.fit = LogisticRegression(C=1.0).fit(self.table(x), y)
        self.step = 20 / np.log(2)

    def table(self, x: pd.DataFrame) -> np.ndarray:
        return np.column_stack([self.woe[c][np.digitize(x[c], self.edges[c])] for c in self.cols])

    def points(self, x: pd.DataFrame) -> np.ndarray:
        return -self.fit.coef_[0] * self.table(x) * self.step

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return 600 - self.step * (np.log(50) + self.fit.intercept_[0]) + self.points(x).sum(1)

    def chance(self, x: pd.DataFrame) -> np.ndarray:
        return self.fit.predict_proba(self.table(x))[:, 1]

    def reasons(self, x: pd.DataFrame, k: int = 2) -> list[list[str]]:
        best = np.array([(-self.fit.coef_[0][i] * self.woe[c] * self.step).max()
                         for i, c in enumerate(self.cols)])  # fmt: skip
        return [[self.cols[i] for i in np.argsort(-row)[:k]] for row in best - self.points(x)]


def equal(score: np.ndarray, sex: np.ndarray, cut: float = 0.3) -> float:
    """Lower approval rate divided by the higher one, when the riskiest 30% are refused."""
    ok = score > np.quantile(score, cut)
    a, b = ok[sex == 1].mean(), ok[sex == 2].mean()
    return float(min(a, b) / max(a, b))


def workbook(m: Card, x: pd.DataFrame) -> Book:
    b = Book(SPEC.title)
    s = b.sheet(
        "Card", "Points for each answer. Pick a band (0 to 5) in column B", (24, 9, *[9] * 8)
    )
    b.head(s, 3, ["Fact", "Band", *range(6), "Points"])
    one = x.iloc[[0]]
    for i, c in enumerate(m.cols, 4):
        p = -m.fit.coef_[0][m.cols.index(c)] * m.woe[c] * m.step
        b.row(s, i, c, [int(np.digitize(one[c], m.edges[c])[0])], "0")
        b.row(s, i, c, [float(p[j]) if j < len(p) else 0.0 for j in range(6)], "0.0", 3)
        b.row(s, i, c, [f"=INDEX(C{i}:H{i},B{i}+1)"], "0.0", 9)
    n = 3 + len(m.cols)
    start = 600 - m.step * (np.log(50) + m.fit.intercept_[0])
    b.row(s, n + 2, "Starting points", [float(start)], "0.0")
    b.row(s, n + 3, "Score", [f"=B{n + 2}+SUM(I4:I{n})"], "0")
    b.row(s, n + 4, "Good payers for each bad one", [f"=50*2^((B{n + 3}-600)/20)"], "0.0")
    b.row(s, n + 5, "Chance of missing payments", [f"=1/(1+B{n + 4})"], "0.0%")
    b.check("Score matches Python", f"=ABS(Card!B{n + 3}-{m.score(one)[0]:.8f})<0.001")
    b.check("Chance matches Python", f"=ABS(Card!B{n + 5}-{m.chance(one)[0]:.8f})<0.0001")
    b.check("Bands are valid", f"=AND(MIN(Card!B4:B{n})>=0,MAX(Card!B4:B{n})<=5)")
    return b


def run() -> Result:
    d = people()
    a, t = train_test_split(d, test_size=0.35, random_state=0, stratify=d.bad)
    ya, yt, sex = a.bad.to_numpy(), t.bad.to_numpy(), t.sex.to_numpy()
    cols = list(USE)
    card = Card(a, ya, cols)
    rival = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0,
                                           monotonic_cst=[USE[c] for c in cols]).fit(a[cols], ya)  # fmt: skip
    s, r = card.chance(t), rival.predict_proba(t[cols])[:, 1]
    auc = float(roc_auc_score(yt, s))
    z = np.column_stack([yt, s, r])
    f = lambda k: lambda q: float(roc_auc_score(q[:, 0], q[:, k]))
    lo, hi = stats.boot(z, f(1), 1, 300)
    gap = lambda q: f(2)(q) - f(1)(q)
    glo, ghi = stats.boot(z, gap, 1, 300)
    p = float(
        np.mean(
            [gap(z[i]) <= 0 for i in np.random.default_rng(0).integers(0, len(z), (300, len(z)))]
        )
    )
    fair = {}
    for c in cols:
        k = [x for x in cols if x != c]
        m = Card(a, ya, k)
        fair[c] = (float(roc_auc_score(yt, m.chance(t))), equal(m.score(t), sex))
    now = equal(card.score(t), sex)
    ok = {c: v for c, v in fair.items() if v[0] > auc - 0.005}
    alt = max(ok, key=lambda c: ok[c][1]) if ok else cols[0]
    why = card.reasons(t.head(120))
    items = [
        Item(f"Reasons: {PLAIN[a_]}; {PLAIN[b_]}. Write a 60-word refusal letter.")
        for a_, b_ in why
    ]
    young = t[t.age < 30]
    late = float(
        np.abs(
            pd.Series(yt).groupby(pd.qcut(s, 10, labels=False, duplicates="drop")).mean()
            - pd.Series(s).groupby(pd.qcut(s, 10, labels=False, duplicates="drop")).mean()
        ).max()
    )
    return Result(
        SPEC, "2005-10-31",
        [Estimate("Scorecard AUC on unseen people", auc, lo, hi, f"{len(t):,} people"),
         Estimate("Extra AUC from the stronger model", gap(z), glo, ghi, "same people, paired")],
        [LuckTest("The stronger model's lead", max(p, 1 / 300), "share of redraws where it had no lead")],
        [Attack("Only people under 30", auc, float(roc_auc_score(young.bad, card.chance(young))), "a group it saw less"),
         Attack("Take away the payment history", auc, float(roc_auc_score(yt, Card(
             a, ya, ["used", "paid_share", "limit_log", "bill_trend"]).chance(t))), "new customers"),
         Attack(f"Fairness if '{alt}' is dropped", now, fair[alt][1], f"AUC becomes {fair[alt][0]:.3f}")],
        workbook(card, t), items, ["clear and true", "unclear", "wrong reason"],
        f"Use the points scorecard. The stronger model adds only {gap(z):.3f} of AUC, and the card can "
        "give every rejected person two true reasons.",
        [f"The worst gap between promised and real default in any tenth of people is {late:.1%}.",
         f"Approval rates for men and women have a ratio of {now:.2f}; below 0.80 would need explaining.",
         f"We tried {len(cols)} simpler cards; the fairest one that is as good scores {fair[alt][1]:.2f}."],
        ["The stronger model leading by more than 0.03 on newer data.",
         "Promised and real default differing by over 5 points in any tenth."],
        ["The data is from Taiwan in 2005, so it can't be used on people today.",
         "People who were refused a card aren't in it, which hides part of the risk."],
        [price_call("17", "COF", "Capital One")],
    )  # fmt: skip
