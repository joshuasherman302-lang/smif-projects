"""Read financial news with a model that can say 'not sure', and test it honestly."""

from __future__ import annotations

import io
import zipfile
from functools import lru_cache

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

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
    11,
    "News reader with guaranteed error limits",
    "How well can a model read financial news when the experts themselves disagree?",
    "It is trained on easy sentences and judged on the ones that split the experts.",
    ("stacked word and character models", "calibrated chances", "conformal answer sets",
     "power test: how strong must a signal be to be found?"),
    "FinBERT, a general assistant and this small model sit the same exam. PPI then corrects each "
    "one's daily index, because a biased reader gives a biased trading signal.",
)  # fmt: skip
URL = ("https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/"
       "FinancialPhraseBank-v1.0.zip")  # fmt: skip
LABELS = ["negative", "neutral", "positive"]


@lru_cache
def bank(agree: str) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(fetch(URL)))
    raw = z.read(f"FinancialPhraseBank-v1.0/Sentences_{agree}Agree.txt").decode("latin1")
    d = pd.DataFrame(
        [x.rsplit("@", 1) for x in raw.strip().splitlines()], columns=["text", "label"]
    )
    return d.assign(label=d.label.str.strip()).drop_duplicates("text")


def model(kind: str = "full"):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3)
    if kind == "simple":
        return make_pipeline(word, LogisticRegression(C=10, class_weight="balanced", max_iter=2000))
    svm = LinearSVC(C=0.4, class_weight="balanced")
    return make_pipeline(make_union(word, char), CalibratedClassifierCV(svm, cv=3))


def split() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train, set the limits, test on agreed sentences, test on disputed ones."""
    d = bank("75").sample(frac=1, random_state=0).reset_index(drop=True)
    hard = bank("50")
    hard = hard[~hard.text.isin(d.text)]
    n = len(d)
    return d[: int(0.6 * n)], d[int(0.6 * n) : int(0.75 * n)], d[int(0.75 * n) :], hard


def macro(y: np.ndarray, g: np.ndarray) -> float:
    return float(f1_score(y, g, average="macro", labels=LABELS))


def workbook(y: np.ndarray, g: np.ndarray) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Results", "Truth down, model across", (16, 12, 12, 12, 12, 12, 12))
    b.head(s, 3, ["", *LABELS, "Total", "Found", "Right"])
    for i, a in enumerate(LABELS, 4):
        n = [int(((y == a) & (g == c)).sum()) for c in LABELS]
        col = "BCD"[i - 4]
        b.row(s, i, a, [*n, f"=SUM(B{i}:D{i})"], "0")
        b.row(s, i, a, [f"={col}{i}/E{i}", f"={col}{i}/SUM({col}4:{col}6)"], "0.00", 6)
    b.row(
        s,
        8,
        "F1, averaged",
        ["=(" + "+".join(f"2*F{i}*G{i}/(F{i}+G{i})" for i in (4, 5, 6)) + ")/3"],
        "0.0000",
    )
    b.row(s, 9, "Accuracy", ["=(B4+C5+D6)/SUM(E4:E6)"], "0.0%")
    b.check("F1 matches Python", f"=ABS(Results!B8-{macro(y, g):.10f})<0.000001")
    b.check("Every sentence is counted", f"=SUM(Results!E4:E6)={len(y)}")
    b.check(
        "Better than guessing neutral",
        "=Results!B9>MAX(E4:E6)/SUM(E4:E6)".replace("E4:E6", "Results!E4:E6"),
    )
    return b


def smallest_signal(n: int, tries: int = 300) -> float:
    """Weakest link with next-day returns that n days would reveal 8 times in 10."""
    rng = np.random.default_rng(0)
    for link in np.arange(0.02, 0.6, 0.02):
        x = rng.standard_normal((tries, n))
        y = link * x + np.sqrt(1 - link**2) * rng.standard_normal((tries, n))
        r = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y, strict=True)])
        if (np.abs(r) > 1.96 / n**0.5).mean() >= 0.8:
            return float(link)
    return 0.6


def run() -> Result:
    a, lim, easy, hard = split()
    m, simple = model().fit(a.text, a.label), model("simple").fit(a.text, a.label)
    y, g = easy.label.to_numpy(), m.predict(easy.text)
    base = simple.predict(easy.text)
    f = macro(y, g)
    codes = {k: i for i, k in enumerate(LABELS)}
    num = np.column_stack([[codes[v] for v in z] for z in (y, g, base)])
    score = lambda z, c: float(f1_score(z[:, 0], z[:, c], average="macro"))
    lo, hi = stats.boot(num, lambda z: score(z, 1), 1, 400)
    right, was = g == y, base == y
    p = stats.st.binomtest(int((right & ~was).sum()), max(int((right != was).sum()), 1)).pvalue
    pl = m.predict_proba(lim.text)
    cut = stats.conformal(1 - pl[np.arange(len(lim)), [codes[v] for v in lim.label]], 0.9)
    sets = lambda d: m.predict_proba(d.text) >= 1 - cut
    cover = lambda d: float(sets(d)[np.arange(len(d)), [codes[v] for v in d.label]].mean())
    one = float((sets(easy).sum(1) == 1).mean())
    fh = macro(hard.label.to_numpy(), m.predict(hard.text))
    typo = easy.text.str.replace("e", "", regex=False)
    items = pd.concat([easy, hard]).sample(300, random_state=1)
    need = smallest_signal(250)
    return Result(
        SPEC, "2026-12-27",
        [Estimate("Score on sentences experts agree on (F1)", f, lo, hi, f"{len(easy)} unseen sentences"),
         Estimate("Truth is inside the model's answer set", cover(easy), *stats.wilson(
             round(cover(easy) * len(easy)), len(easy)), "promised 90%")],
        [LuckTest("Full model differs from the simple one", p,
                  f"F1 {f:.2f} against {macro(y, base):.2f}")],
        [Attack("Sentences that split the experts", f, fh, f"{len(hard)} disputed sentences"),
         Attack("Remove every letter e", f, macro(y, m.predict(typo)), "messy text"),
         Attack("Coverage promise on disputed sentences", cover(easy), cover(hard),
                "promises only hold for similar text")],
        workbook(y, g), [Item(t, k) for t, k in zip(items.text, items.label, strict=True)], LABELS,
        f"Use the reader to sort news, not to trade: it scores {f:.2f} on clear sentences but "
        f"{fh:.2f} on the ones experts argue about.",
        [f"It gives a single answer {one:.0%} of the time and says 'not sure' otherwise.",
         f"The 90% promise held at {cover(easy):.0%} on clear text and {cover(hard):.0%} on disputed text.",
         f"With one year of days, only a link of {need:.2f} or stronger could be proven. Real news "
         "signals are usually far weaker."],
        ["F1 above 0.85 on 100 headlines two members labelled themselves.",
         "A link with next-day returns above 0.05 on 5 years of dated news."],
        ["These sentences are from Nordic company news before 2014.",
         "FinBERT learned from this same collection, so its score here would be flattered."],
        [price_call("11", "QQQ", "Nasdaq-100 fund")],
    )  # fmt: skip
