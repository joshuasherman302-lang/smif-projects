"""Download once, keep the copy, and record where every number came from."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(os.environ.get("SMIF_HOME", Path(__file__).resolve().parents[2]))
CACHE = Path(os.environ.get("SMIF_CACHE", ROOT / "data"))
CONTACT = os.environ.get("SMIF_CONTACT", "student-finance-project (generic client)")
RETRY = (0, 2, 6, 15)


def fetch(url: str, **params: Any) -> bytes:
    """Return the page. A saved copy is reused, so results can be repeated exactly."""
    CACHE.mkdir(parents=True, exist_ok=True)
    full = requests.Request("GET", url, params=params).prepare().url or url
    path = CACHE / hashlib.sha256(full.encode()).hexdigest()[:24]
    if path.exists():
        return path.read_bytes()
    agent = "Mozilla/5.0" if "finance.yahoo" in url else CONTACT
    for wait in RETRY:
        time.sleep(wait)
        try:
            reply = requests.get(full, headers={"User-Agent": agent}, timeout=45)
        except requests.exceptions.RequestException as e:  # busy server: wait and try again
            trouble = type(e).__name__
            continue
        trouble = f"HTTP {reply.status_code}"
        if reply.status_code == 200:
            path.write_bytes(reply.content)
            _record(full, reply.content)
            return reply.content
    raise RuntimeError(f"{trouble} from {full[:120]}")


def _record(url: str, content: bytes) -> None:
    book = CACHE / "sources.csv"
    new = not book.exists()
    with book.open("a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["retrieved_utc", "sha256", "bytes", "url"])
        now = datetime.now(UTC).isoformat(timespec="seconds")
        out.writerow([now, hashlib.sha256(content).hexdigest(), len(content), url])


def fetch_json(url: str, **params: Any) -> Any:
    return json.loads(fetch(url, **params))


def prices(ticker: str, span: str = "10y", dividends: bool = True) -> pd.Series:
    """Daily closing prices from Yahoo Finance, adjusted for splits and, if asked, dividends."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    when = {"range": span}
    if span == "max":  # daily prices since listing need exact dates, up to last midnight
        when = {"period1": 0, "period2": int(time.time()) // 86400 * 86400}
    r = fetch_json(url, interval="1d", **when)["chart"]["result"][0]
    close = r["indicators"].get("adjclose", [{}])[0].get("adjclose")
    if not dividends or not close:
        close = r["indicators"]["quote"][0]["close"]
    days = pd.to_datetime(r["timestamp"], unit="s").normalize()
    return pd.Series(close, index=days, name=ticker, dtype=float).dropna()


def last_price(ticker: str) -> float:
    """The latest unadjusted price in the saved copy."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    meta = fetch_json(url, range="10y", interval="1d")["chart"]["result"][0]["meta"]
    return float(meta["regularMarketPrice"])


def french(name: str) -> pd.DataFrame:
    """First table of a file in Ken French's data library, in percent."""
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
    z = zipfile.ZipFile(io.BytesIO(fetch(f"{base}/{name}_CSV.zip")))
    rows = [x.split(",") for x in z.read(z.namelist()[0]).decode("latin1").splitlines()]
    top = next(i for i, x in enumerate(rows) if len(x) > 3 and not x[0].strip())
    body: list[list[str]] = []
    for x in rows[top + 1 :]:
        if not x[0].strip().isdigit():
            break
        body.append(x)
    d = pd.DataFrame(body, columns=["date", *[c.strip() for c in rows[top][1:]]])
    d = d.set_index("date").astype(float)
    fmt = "%Y%m%d" if len(body[0][0].strip()) == 8 else "%Y%m"
    d.index = pd.to_datetime(d.index.str.strip(), format=fmt)
    return d.where(d > -99)


def treasury_curve(*years: int) -> pd.DataFrame:
    """Daily US Treasury par yields in percent, oldest first."""
    base = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates"
    frames = []
    for y in years:
        text = fetch(
            f"{base}/daily-treasury-rates.csv/{y}/all",
            type="daily_treasury_yield_curve",
            field_tdr_date_value=y,
            _format="csv",
        )
        frames.append(pd.read_csv(io.BytesIO(text)))
    d = pd.concat(frames)
    d["Date"] = pd.to_datetime(d["Date"])
    return d.set_index("Date").sort_index()


def finance_pages() -> list[dict[str, Any]]:
    """FinanceBench: 150 questions on real filings, with answers and the right page."""
    base = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data"
    text = fetch(f"{base}/financebench_open_source.jsonl").decode()
    return [json.loads(x) for x in text.splitlines()]
