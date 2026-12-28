"""Ranges, tests against luck, and corrections for trying many ideas."""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
from scipy import stats as st

Array = np.ndarray


def hac_t(x: Array, lags: int | None = None) -> tuple[float, float]:
    """t and p for a mean when neighbouring values move together (Newey-West)."""
    x = np.asarray(x, float)
    n = len(x)
    lags = int(4 * (n / 100) ** (2 / 9)) + 1 if lags is None else lags
    d = x - x.mean()
    s = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    t = x.mean() / np.sqrt(max(s, 1e-300) / n)
    return float(t), float(2 * st.t.sf(abs(t), n - 1))


def boot(
    data: Array, f: Callable[[Array], float], block: int = 1, n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% range by redrawing rows in blocks, so runs of good and bad stay together."""
    rng, m = np.random.default_rng(seed), len(data)
    k = m // block + 1
    out = []
    for _ in range(n):
        i = (rng.integers(0, m, k)[:, None] + np.arange(block)).ravel()[:m] % m
        out.append(f(data[i]))
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def wilson(hits: int, n: int) -> tuple[float, float]:
    """95% range for a share, honest even when the sample is small."""
    r = st.binomtest(hits, n).proportion_ci(method="wilson")
    return float(r.low), float(r.high)


def shuffle_p(x: Array, y: Array, f: Callable[[Array, Array], float], n=1000, seed=0) -> float:
    """How often shuffling x does as well as the real order."""
    rng, real = np.random.default_rng(seed), abs(f(x, y))
    return float((1 + sum(abs(f(rng.permutation(x), y)) >= real for _ in range(n))) / (n + 1))


def holm(p: dict[str, float]) -> dict[str, float]:
    """Raise p-values to pay for testing several ideas at once."""
    out, worst = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda z: z[1])):
        worst = max(worst, min(1.0, v * (len(p) - i)))
        out[k] = worst
    return out


def sharpe(x: Array, per_year: int = 12) -> float:
    return float(np.mean(x) / np.std(x, ddof=1) * per_year**0.5)


def deflated_sharpe(best: Array, tried: list[float], per_year: int = 12) -> float:
    """Chance the best strategy is truly above zero after counting every one you tried."""
    sr = sharpe(best, per_year) / per_year**0.5
    v = np.std(np.array(tried) / per_year**0.5, ddof=1)
    n, g = len(tried), 0.5772156649
    lucky = v * ((1 - g) * st.norm.ppf(1 - 1 / n) + g * st.norm.ppf(1 - 1 / (n * np.e)))
    a, k = st.skew(best), st.kurtosis(best, fisher=False)
    z = (sr - lucky) * np.sqrt(len(best) - 1) / np.sqrt(1 - a * sr + (k - 1) / 4 * sr**2)
    return float(st.norm.cdf(z))


def overfit_odds(returns: Array, parts: int = 8) -> float:
    """How often the best strategy on half the data ranks below the middle on the rest."""
    blocks = np.array_split(np.arange(len(returns)), parts)
    bad = []
    for pick in combinations(range(parts), parts // 2):
        a = np.concatenate([blocks[i] for i in pick])
        b = np.concatenate([blocks[i] for i in range(parts) if i not in pick])
        s = lambda r: r.mean(0) / r.std(0)
        win = int(np.argmax(s(returns[a])))
        out = s(returns[b])
        bad.append(st.rankdata(out)[win] / (len(out) + 1) < 0.5)
    return float(np.mean(bad))


def conformal(miss: Array, cover: float = 0.9) -> float:
    """Half-width that covers new cases this often, whatever the model."""
    n = len(miss)
    return float(np.quantile(np.abs(miss), min(1.0, np.ceil((n + 1) * cover) / n)))


def kupiec(breaks: int, n: int, p: float) -> float:
    """p-value for 'the number of breaks is what was promised'."""
    f = min(max(breaks / n, 1e-9), 1 - 1e-9)
    ll = breaks * np.log(p / f) + (n - breaks) * np.log((1 - p) / (1 - f))
    return float(st.chi2.sf(-2 * ll, 1))


def ppi_mean(ai_all: Array, ai_checked: Array, people: Array) -> tuple[float, float, float]:
    """Average for every item, using AI labels corrected by the ones people checked."""
    fix = np.asarray(people, float) - np.asarray(ai_checked, float)
    a = np.asarray(ai_all, float)
    m = a.mean() + fix.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + fix.var(ddof=1) / len(fix))
    return float(m), float(m - 1.96 * se), float(m + 1.96 * se)
