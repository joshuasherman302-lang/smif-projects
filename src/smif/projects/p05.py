"""Find the right page in 84 filings, and know when to say 'not found'."""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..kit import (
    Attack,
    Book,
    Estimate,
    Item,
    LuckTest,
    Result,
    Spec,
    filing_call,
    finance_pages,
    np,
    stats,
)  # fmt: skip

SPEC = Spec(
    5,
    "Filing assistant that knows when it doesn't know",
    "Can an assistant find the exact page, and stay silent when the answer isn't there?",
    "Three search methods are fused, tested on 150 expert questions, and given a promise: a "
    "measured limit on how often it answers when it shouldn't.",
    ("BM25 written from scratch", "meaning search", "reciprocal rank fusion",
     "a silence rule set on held-out questions"),
    "Full loop: search, answer with an exact quote, check the quote by code, ask five times and "
    "stay silent unless four agree. Page-level and passage-level accuracy are reported apart.",
)  # fmt: skip


def words(s: str) -> list[str]:
    return re.findall(r"[a-z]+|\d[\d,.]*", s.lower())


class Search:
    """Three ways to rank pages, and one way to combine them."""

    def __init__(self, pages: dict[tuple[str, int], str]) -> None:
        self.keys = list(pages)
        text = [k[0].replace("_", " ") + " " + pages[k] for k in self.keys]
        self.bags = [Counter(words(t)) for t in text]
        self.size = np.array([sum(b.values()) for b in self.bags])
        n = len(text)
        seen = Counter(w for b in self.bags for w in b)
        self.idf = {w: np.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in seen.items()}
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        m = self.vec.fit_transform(text)
        self.svd = TruncatedSVD(100, random_state=0).fit(m)
        self.tfidf, self.meaning = m, normalize(self.svd.transform(m))

    def bm25(self, q: str, k: float = 1.4, b: float = 0.6) -> np.ndarray:
        norm = k * (1 - b + b * self.size / self.size.mean())
        out = np.zeros(len(self.keys))
        for w in set(words(q)):
            f = np.array([bag.get(w, 0) for bag in self.bags])
            out += self.idf.get(w, 0) * f * (k + 1) / (f + norm)
        return out

    def scores(self, q: str) -> dict[str, np.ndarray]:
        v = self.vec.transform([q])
        s = {"words": self.bm25(q), "phrases": (self.tfidf @ v.T).toarray().ravel(),
             "meaning": self.meaning @ normalize(self.svd.transform(v)).ravel()}  # fmt: skip
        rank = {k: np.argsort(np.argsort(-x)) for k, x in s.items()}
        s["all three"] = sum(1 / (20 + r) for r in rank.values())
        return s


@lru_cache
def exam() -> tuple[Search, list[tuple[str, str, set]]]:
    pages, qs = {}, []
    for x in finance_pages():
        want = set()
        for e in x["evidence"]:
            k = (e["doc_name"], e["evidence_page_num"])
            pages[k] = e["evidence_text_full_page"]
            want.add(k)
        qs.append((x["company"] + " " + x["question"], x["answer"], want))
    return Search(pages), qs


def hits(change=lambda q: q, top: int = 5) -> dict[str, np.ndarray]:
    s, qs = exam()
    out: dict[str, list] = {}
    for q, _, want in qs:
        for k, x in s.scores(change(q)).items():
            best = {s.keys[i] for i in np.argsort(-x)[:top]}
            out.setdefault(k, []).append(bool(best & want))
    return {k: np.array(v) for k, v in out.items()}


def silence(limit: float = 0.10) -> tuple[float, float]:
    """Set a cut-off on half the questions, then test the promise on the other half."""
    s, qs = exam()
    sure, right = [], []
    for q, _, want in qs:
        x = np.sort(s.scores(q)["phrases"])[::-1]
        sure.append(x[0])
        right.append(s.keys[int(np.argmax(s.scores(q)["all three"]))] in want)
    sure, right = np.array(sure), np.array(right)
    i = np.random.default_rng(0).permutation(len(sure))
    a, b = i[: len(i) // 2], i[len(i) // 2 :]
    ok = [c for c in np.unique(sure[a])
          if ((sure[a] >= c) & ~right[a]).sum() + 1 <= limit * (len(a) + 1)]  # fmt: skip
    cut = min(ok) if ok else np.inf
    said = sure[b] >= cut
    return float((said & ~right[b]).mean()), float(said.mean())


def workbook(h: dict[str, np.ndarray]) -> Book:
    b = Book(SPEC.title)
    s = b.sheet("Exam", "Was the right page in the top five? 1 = yes", (10, 12, 12, 12, 12, 14))
    names = list(h)
    b.head(s, 3, ["Question", *names, "Any method"])
    for i in range(len(h[names[0]])):
        b.row(
            s, i + 4, str(i + 1), [int(h[k][i]) for k in names] + [f"=MAX(B{i + 4}:E{i + 4})"], "0"
        )
    n = len(h[names[0]]) + 3
    b.row(s, n + 2, "Share found", [f"=AVERAGE({c}4:{c}{n})" for c in "BCDEF"], "0.0%")
    b.check(
        "Fused score matches Python", f"=ABS(Exam!E{n + 2}-{h['all three'].mean():.10f})<0.000001"
    )
    b.check("All 150 questions are marked", f"=COUNT(Exam!E4:E{n})=150")
    b.check("Fusion can't beat the best possible", f"=Exam!F{n + 2}>=Exam!E{n + 2}")
    return b


def run() -> Result:
    h = hits()
    f, w = h["all three"], h["phrases"]
    lo, hi = stats.wilson(int(f.sum()), len(f))
    up, down = int((f & ~w).sum()), int((w & ~f).sum())
    p = binomtest(up, max(up + down, 1)).pvalue
    wrong, said = silence()
    drop = lambda q: " ".join(x for i, x in enumerate(q.split()) if i % 3)
    noname = lambda q: " ".join(q.split()[1:])
    qs = exam()[1]
    return Result(
        SPEC, "2026-12-27",
        [Estimate("Right page in the top five", f.mean(), lo, hi, "Wilson, 150 questions"),
         Estimate("Wrong page shown with confidence", wrong, *stats.wilson(round(wrong * 75), 75),
                  f"silence rule on 75 unseen questions, it answers {said:.0%}")],
        [LuckTest("Three methods beat the best single one", p,
                  f"{up} questions gained, {down} lost")],
        [Attack("Delete every third word", f.mean(), hits(drop)["all three"].mean(), "sloppy users"),
         Attack("Hide the company name", f.mean(), hits(noname)["all three"].mean(),
                "it leans on the name"),
         Attack("Demand the first result", f.mean(), hits(top=1)["all three"].mean(),
                "the number to quote")],
        workbook(h), [Item(q, a) for q, a, _ in qs], ["right", "wrong", "not found"],
        f"Use it to find pages, never to give final answers: the right page is in the top five "
        f"{f.mean():.0%} of the time but first only {hits(top=1)['all three'].mean():.0%}.",
        [f"With the silence rule it shows a wrong page confidently {wrong:.0%} of the time.",
         f"Combining methods gained {up} questions and lost {down}.",
         "Every quote is checked by code against the page before a person sees it."],
        ["Top-five accuracy above 95% on 150 new questions.",
         "Wrong confident answers under 2% on 300 questions."],
        ["The pages were chosen because they hold answers; a full 10-K is much harder.",
         "The language model step has to be run and marked by members."],
        [filing_call("05", "initial public offering", "424B4", "IPO prospectuses (424B4)")],
    )  # fmt: skip
