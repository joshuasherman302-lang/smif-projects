"""What most projects need, in one import."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import stats
from .contract import Attack, Estimate, LuckTest, Prediction, Result, Spec
from .data import fetch, fetch_json, finance_pages, prices, treasury_curve
from .excel import Book
from .grade import Item, true_false

__all__ = [
    "Attack", "Book", "Estimate", "Item", "LuckTest", "Prediction", "Result", "Spec",
    "filing_call",    "finance_pages", "leak_items", "np", "page_text", "pd", "price_call", "sentences", "stats", "true_false", "yield_call",
]  # fmt: skip


def sentences(words: str, n: int = 150, kind: str = "") -> list[Item]:
    """Real sentences from company filings that mention any of these words."""
    out, seen = [], set()
    for q in finance_pages():
        for e in q["evidence"]:
            if kind and kind not in e["doc_name"]:
                continue
            page = re.sub(r"\s+", " ", e["evidence_text_full_page"])
            for s in re.split(r"(?<=[.!?]) (?=[A-Z])", page):
                if s not in seen and 9 < len(s.split()) < 70 and re.search(words, s, re.IGNORECASE):
                    seen.add(s)
                    out.append(Item(f"[{e['doc_name']}] {s}"))
    return out[:n] if len(out) >= 100 or not kind else sentences(words, n)


LEAKS = {
    "clean": [
        "w = rule(r.iloc[i-{n}:i]); pnl.append(w @ r.iloc[i])",
        "vol = r.rolling({n}).std().shift(1); size = target / vol",
        "model.fit(X[:t]); score = model.predict(X[t:t+{n}])",
        "z = (x - x.rolling({n}).mean().shift(1)) / x.rolling({n}).std().shift(1)",
    ],
    "sees the future": [
        "w = rule(r.iloc[i-{n}:i+1]); pnl.append(w @ r.iloc[i])",
        "vol = r.rolling({n}).std(); size = target / vol; pnl = size * r",
        "scaler.fit(X); model.fit(scaler.transform(X[:t])); model.predict(X[t:t+{n}])",
        "z = (x - x.rolling({n}, center=True).mean()) / x.std()",
    ],
    "wrong units": [
        "r = 100 * p.pct_change(); var = {n}/1e6 + 0.1*r**2; loss = value * var**0.5",
        "annual = daily.std() * 252  # from {n} days",
        "rate = 5.0; pv = cash / (1 + rate) ** {n}",
        "fee = 0.10 * traded  # 10 basis points, {n} trades",
    ],
}


def leak_items(n: int = 132, seed: int = 0) -> list[Item]:
    """Short pieces of finance code, some with a planted bug. The answer is known."""
    rng, out = np.random.default_rng(seed), []
    kinds = list(LEAKS)
    for i in range(n):
        gold = kinds[i % 3]
        line = LEAKS[gold][int(rng.integers(0, 4))].format(n=int(rng.integers(20, 260)))
        out.append(Item(f"r and p are daily returns and prices, up to today.\n{line}", gold))
    return out


def price_call(project: str, ticker: str, name: str, days: int = 24) -> Prediction:
    """80% range for a price on 29 January 2027, from ten years of moves of the same length."""
    p = prices(ticker, dividends=False)
    lo, hi = np.log(p).diff(days).dropna().quantile([0.1, 0.9])
    now = float(p.iloc[-1])
    return Prediction(project, f"{name} ({ticker}) closing price on 29 January 2027, $",
                      round(now * float(np.exp(lo)), 1), round(now * float(np.exp(hi)), 1),
                      "2027-01-29", "any price site, closing price")  # fmt: skip


def yield_call(project: str, tenor: str, name: str, days: int = 24) -> Prediction:
    """80% range for a Treasury yield on 29 January 2027, from three years of moves."""
    y = treasury_curve(2024, 2025, 2026)[tenor].dropna()
    lo, hi = (y.shift(-days) - y).dropna().quantile([0.1, 0.9])
    now = float(y.iloc[-1])
    return Prediction(project, f"{name} Treasury yield on 29 January 2027, %", round(now + lo, 2),
                      round(now + hi, 2), "2027-01-29", "US Treasury daily par yield curve")  # fmt: skip


def filing_call(project: str, words: str, form: str, name: str) -> Prediction:
    """Filings expected in January 2027: the last five months' low and high, widened by 15%."""
    n = []
    for m, last in (("07", 31), ("08", 31), ("09", 30), ("10", 31), ("11", 30)):
        u = f"https://efts.sec.gov/LATEST/search-index?q=%22{words.replace(' ', '%20')}%22&forms={form}"
        j = fetch_json(f"{u}&dateRange=custom&startdt=2026-{m}-01&enddt=2026-{m}-{last}")
        n.append(j["hits"]["total"]["value"])
    return Prediction(project, f"{name} filed in January 2027", round(0.85 * min(n)),
                      round(1.15 * max(n)), "2027-02-02", f"SEC full-text search: '{words}'")  # fmt: skip


def page_text(url: str) -> list[str]:
    """Paragraphs of a web page, without the markup."""
    import html

    raw = fetch(url).decode("utf8", "ignore")
    found = re.findall(r"(?s)<p[^>]*>(.*?)</p>", raw)
    text = [html.unescape(re.sub(r"<[^>]+>", "", p)) for p in found]
    return [re.sub(r"\s+", " ", p).strip() for p in text]
