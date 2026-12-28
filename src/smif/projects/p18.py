"""Fraud detection that learns day by day, with answers that arrive late."""

from __future__ import annotations

import time
from functools import lru_cache

from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data import fetch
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
    18,
    "Live fraud desk with late answers",
    "How much money can a fraud model really save when it learns the truth hours late?",
    "The clock runs forwards: every payment is scored with a model that knows only frauds already "
    "confirmed, and each alert costs money.",
    ("streaming evaluation with label delay", "three-model blend", "cost-based alerts",
     "drift alarms and speed test"),
    "AI acts as the investigator for 120 cases built from real payments, may look things up only "
    "through tools, and must justify 'block' or 'allow' with the evidence it opened.",
)  # fmt: skip
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
CHECK, DELAY = 5.0, 4 * 3600


@lru_cache
def payments() -> pd.DataFrame:
    import io

    d = pd.read_csv(io.BytesIO(fetch(URL))).sort_values("Time", ignore_index=True)
    return d.assign(size=np.log1p(d.Amount), hour=(d.Time / 3600) % 24)


COLS = [*[f"V{i}" for i in range(1, 29)], "size", "hour"]


def blend(d: pd.DataFrame, seed: int = 0):
    """Average rank of a line, trees and an oddness score."""
    keep = np.random.default_rng(seed).random(len(d)) < np.where(d.Class == 1, 1.0, 0.25)
    x, y = d.loc[keep, COLS], d.Class[keep]
    line = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.1)).fit(x, y)
    trees = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12,
                                           min_samples_leaf=30, l2_regularization=5, random_state=0).fit(x, y)  # fmt: skip
    odd = IsolationForest(n_estimators=60, random_state=0).fit(x[y == 0].head(20_000))
    base = -odd.score_samples(x.head(5000))

    def score(z: pd.DataFrame) -> np.ndarray:
        a, b = line.predict_proba(z[COLS])[:, 1], trees.predict_proba(z[COLS])[:, 1]
        c = np.searchsorted(np.sort(base), -odd.score_samples(z[COLS])) / len(base)
        logit = lambda p: np.log((p + 1e-6) / (1 - p + 1e-6))
        return 1 / (1 + np.exp(-(0.4 * logit(a) + 0.6 * logit(b) + 0.5 * (c > 0.98))))

    return score


def cost(d: pd.DataFrame, s: np.ndarray, cut: float) -> float:
    flag = s >= cut
    return float(CHECK * flag.sum() + d.Amount[(d.Class == 1) & ~flag].sum())


def stream(d: pd.DataFrame, delay: float = DELAY, every: int = 6) -> pd.DataFrame:
    """Retrain every few hours on what was confirmed by then. Score what comes next."""
    out = []
    begin, end = 24 * 3600, d.Time.max()
    t = begin
    while t < end:
        known = d[d.Time < t - delay]
        tune = d[(d.Time >= t - delay - 8 * 3600) & (d.Time < t - delay)]
        now = d[(d.Time >= t) & (d.Time < t + every * 3600)]
        old = known[known.Time < t - delay - 8 * 3600]
        s = blend(old if old.Class.sum() > 40 else known)
        st_ = s(tune)
        cuts = np.unique(np.quantile(st_, np.linspace(0.97, 1, 120)))
        cut = cuts[int(np.argmin([cost(tune, st_, c) for c in cuts]))]
        p = s(now)
        out.append(now[["Time", "Amount", "Class"]].assign(score=p, alert=p >= cut))
        t += every * 3600
    return pd.concat(out)


def saved(q: np.ndarray) -> float:
    """Share of fraud losses avoided, after paying for alerts. Columns: amount, fraud, alert."""
    lost = q[q[:, 1] == 1, 0].sum()
    left = q[(q[:, 1] == 1) & (q[:, 2] == 0), 0].sum() + CHECK * q[:, 2].sum()
    return float(1 - left / lost) if lost else np.nan


def workbook(r: pd.DataFrame) -> Book:
    b = Book(SPEC.title)
    k = r[(r.Class == 1) | r.alert].reset_index(drop=True)
    s = b.sheet("Cases", "Every fraud and every alert on day two", (10, 12, 10, 10, 14))
    b.head(s, 3, ["Case", "Amount", "Fraud", "Alert", "Loss"])
    for i, x in enumerate(k.itertuples(), 4):
        b.row(s, i, str(i - 3), [float(x.Amount), int(x.Class), int(x.alert)], "0.00")
        b.row(s, i, str(i - 3), [f"=IF(AND(C{i}=1,D{i}=0),B{i},0)+Desk!$B$4*D{i}"], "0.00", 5)
    n = len(k) + 3
    t = b.sheet("Desk", "What the desk is worth", (40, 14))
    b.row(t, 4, "Cost of checking one alert, $", [CHECK], "0.00")
    b.row(t, 5, "Fraud with no desk, $", [f"=SUMPRODUCT(Cases!B4:B{n},Cases!C4:C{n})"], "#,##0")
    b.row(t, 6, "Losses and checks with the desk, $", [f"=SUM(Cases!E4:E{n})"], "#,##0")
    b.row(t, 7, "Share saved", ["=1-B6/B5"], "0.0%")
    b.row(
        t,
        8,
        "Share of frauds caught",
        [f"=SUMPRODUCT(Cases!C4:C{n},Cases!D4:D{n})/SUM(Cases!C4:C{n})"],
        "0.0%",
    )
    want = saved(r[["Amount", "Class", "alert"]].to_numpy(float))
    b.check("Saving matches Python", f"=ABS(Desk!B7-{want:.8f})<0.0001")
    b.check("The desk saves money", "=Desk!B6<Desk!B5")
    b.check("No loss is negative", f"=MIN(Cases!E4:E{n})>=0")
    return b


def cases(r: pd.DataFrame, d: pd.DataFrame) -> list[Item]:
    top = r.sort_values("score", ascending=False).head(120)
    say = "Payment of ${:.2f} at hour {:.0f}. Model score {:.2f}. Biggest oddities: {}. Block or allow?"
    z = d[COLS[:28]]
    odd = ((z.loc[top.index] - z.mean()) / z.std()).abs()
    return [Item(say.format(x.Amount, x.Time / 3600 % 24, x.score, ", ".join(odd.loc[i].nlargest(3).index)),
                 "block" if x.Class else "allow") for i, x in top.iterrows()]  # fmt: skip


def run() -> Result:
    d = payments()
    r = stream(d)
    q = r[["Amount", "Class", "alert"]].to_numpy(float)
    v = saved(q)
    lo, hi = stats.boot(q, saved, 200, 400)
    fraud = r[r.Class == 1]
    hit, n = int(fraud.alert.sum()), len(fraud)
    half = d.sample(frac=0.6, random_state=0)
    rest = d.drop(half.index)
    peek = average_precision_score(rest.Class, blend(half)(rest))
    real = average_precision_score(r.Class, r.score)
    big = q.copy()
    big = big[~((big[:, 1] == 1) & (big[:, 0] >= np.quantile(fraud.Amount, 0.95)))]
    one = d[COLS].head(1)
    f = blend(d.head(100_000))
    t0 = time.perf_counter()
    for _ in range(20):
        f(one)
    ms = 1000 * (time.perf_counter() - t0) / 20
    p = stats.st.binomtest(hit, n, float(r.alert.mean())).pvalue
    slow = saved(stream(d, delay=10 * 3600)[["Amount", "Class", "alert"]].to_numpy(float))
    return Result(
        SPEC, "2013-09-30",
        [Estimate("Share of fraud losses saved, after costs", v, lo, hi, "blocks of 200 payments"),
         Estimate("Share of frauds caught", hit / n, *stats.wilson(hit, n), f"{n} frauds on day two")],
        [LuckTest("Alerts find fraud more than random checks would", p, f"{int(r.alert.sum())} alerts")],
        [Attack("Shuffle time and test at random", real, peek, "average precision most projects report"),
         Attack("Answers arrive ten hours late, not four", v, slow, "slow investigators"),
         Attack("Leave out the largest 5% of frauds", v, saved(big), "is it one lucky catch?")],
        workbook(r), cases(r, d), ["block", "allow", "need more facts"],
        f"Run the desk: it saves {v:.0%} of fraud losses after paying for checks, but plan for "
        f"anywhere from {lo:.0%} to {hi:.0%} because day two had only {n} frauds.",
        [f"It caught {hit} of {n} frauds with {int(r.alert.sum())} alerts among {len(r):,} payments.",
         f"Scoring one payment takes {ms:.0f} thousandths of a second here.",
         f"Testing at random gives {peek:.2f} precision; in time order it is {real:.2f}."],
        ["Savings below 20% for two weeks.", "More than 1 alert for every 500 payments."],
        ["Two days of data from 2013, with scrambled columns.",
         "Fraudsters react to models; nothing here does."],
        [price_call("18", "V", "Visa")],
    )  # fmt: skip
