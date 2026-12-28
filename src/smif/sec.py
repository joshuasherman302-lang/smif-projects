"""Company accounts as they were known on any past day."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import pandas as pd

from .data import fetch_json, last_price

TAGS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "ebit": ("OperatingIncomeLoss",),
    # the income-statement line first: the cash-flow line can include other items
    "da": ("DepreciationAndAmortization", "DepreciationDepletionAndAmortization"),
    "net": ("NetIncomeLoss",),
    "net_all": ("ProfitLoss", "NetIncomeLoss"),
    "tax": ("IncomeTaxExpenseBenefit",),
    "cfo": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsToAcquireOtherPropertyPlantAndEquipment",
    ),
    "sbc": ("ShareBasedCompensation",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "debt": (
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        "DebtLongtermAndShorttermCombinedAmount",
        "LongTermDebt",
        "LongTermDebtNoncurrent",
    ),
    "nci": ("MinorityInterest",),
    "equity": ("StockholdersEquity",),
    "assets": ("Assets",),
    "receivables": ("ReceivablesNetCurrent", "AccountsReceivableNetCurrent"),
    "pretax": (
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic",
    ),
    "interest": (
        "InterestExpenseNonoperating",
        "InterestExpenseOperating",
        "InterestExpense",
        "InterestExpenseDebt",
    ),
}


def _days(x: dict) -> int:
    return (pd.Timestamp(x["end"]) - pd.Timestamp(x["start"])).days


@dataclass
class Company:
    """One SEC filer. Set `asof` to see only what had been filed by that day."""

    cik: int
    ticker: str = ""
    asof: str = "2100-01-01"
    shares_override: float | None = None
    _facts: dict = field(default_factory=dict, repr=False)

    @cached_property
    def facts(self) -> dict:
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{self.cik:010d}.json"
        return self._facts or fetch_json(url)["facts"]

    def on(self, day: str) -> Company:
        """The same company, seen from a past day."""
        return Company(self.cik, self.ticker, day, None, self.facts)

    def rows(self, tag: str, unit: str = "USD") -> list[dict]:
        found = self.facts["us-gaap"].get(tag, {}).get("units", {}).get(unit, [])
        # proxy statements reuse the same tags for different numbers, so read reports only
        ok = lambda f: f.startswith(("10-K", "10-Q"))
        return [x for x in found if x["filed"] <= self.asof and ok(x["form"])]

    def annual(self, line: str) -> pd.Series:
        """Full-year values by the year they ended. Later filings correct earlier ones."""
        out: dict[int, float] = {}
        for tag in TAGS[line]:
            got: dict[int, float] = {}
            for x in sorted(self.rows(tag), key=lambda x: x["filed"]):
                if x["form"].startswith("10-K") and "start" in x and 350 < _days(x) < 380:
                    got[int(x["end"][:4])] = x["val"]
            out = {**got, **out}
        return pd.Series(out, dtype=float).sort_index()

    def ltm(self, line: str) -> float:
        """Last four quarters: full year + this year so far - same part of last year."""
        best: tuple[str, float] | None = None
        for tag in TAGS[line]:
            u = [x for x in self.rows(tag) if "start" in x]
            if not u:
                continue
            end = max(x["end"] for x in u)
            now = max((x for x in u if x["end"] == end), key=lambda x: (_days(x), x["filed"]))
            value = _roll(now, u)
            if value is not None and (best is None or end > best[0]):
                best = (end, value)
        if best is None:
            raise ValueError(f"{self.ticker or self.cik}: no last-four-quarters {line}")
        return best[1]

    def latest(self, line: str) -> float:
        """Most recent balance-sheet value, or 0 if the company has never reported one."""
        for tag in TAGS[line]:
            u = [x for x in self.rows(tag) if "start" not in x]
            if u:
                x = max(u, key=lambda x: (x["end"], x["filed"]))
                newest = max(y["end"] for y in self.rows("Assets"))
                if (pd.Timestamp(newest) - pd.Timestamp(x["end"])).days < 100:
                    return float(x["val"])
        return 0.0

    def shares(self) -> float:
        """Shares on the front page of the latest filing, or the diluted average if larger."""
        if self.shares_override:
            return self.shares_override
        units = self.facts.get("dei", {}).get("EntityCommonStockSharesOutstanding", {})
        cover = [x for x in units.get("units", {}).get("shares", []) if x["filed"] <= self.asof]
        d = self.rows("WeightedAverageNumberOfDilutedSharesOutstanding", "shares")
        diluted = max(d, key=lambda x: (x["end"], x["start"]))["val"] if d else 0
        front = max(cover, key=lambda x: x["end"])["val"] if cover else 0
        return float(max(front, diluted))

    def outsiders(self) -> float:
        """Share of profit that belongs to outside owners of the subsidiaries."""
        a, b = self.ltm("net_all"), self.ltm("net")
        return max(0.0, 1 - b / a) if a > 0 else 0.0

    def ebit(self) -> float:
        """Operating profit, or profit before tax plus interest when it isn't reported."""
        try:
            return self.ltm("ebit")
        except ValueError:
            return self.ltm("pretax") + self.ltm("interest")

    def ebitda(self) -> float:
        return self.ebit() + self.ltm("da")

    def ev(self, price: float | None = None) -> float:
        """Price of the whole business: every owner, every lender, less cash."""
        price = price if price is not None else last_price(self.ticker)
        e = price * self.shares()
        k = self.outsiders()
        nci = max(self.latest("nci"), e * k / (1 - k))
        return e + nci + self.latest("debt") - self.latest("cash")


def _roll(now: dict, u: list[dict]) -> float | None:
    if _days(now) > 350:
        return float(now["val"])
    start = pd.Timestamp(now["start"])
    near = lambda a, b: abs((pd.Timestamp(a) - pd.Timestamp(b)).days) < 9
    was = [
        x
        for x in u
        if near(x["start"], start - pd.DateOffset(years=1)) and abs(_days(x) - _days(now)) < 9
    ]
    full = [x for x in u if near(x["end"], start) and 350 < _days(x) < 380]
    if not was or not full:
        return None
    newest = lambda z: max(z, key=lambda x: x["filed"])["val"]
    return float(newest(full) + now["val"] - newest(was))


def _more(**ciks: int) -> dict[str, Company]:
    return {t: Company(c, t) for t, c in ciks.items()}


PANEL = _more(
    AAPL=320193,
    MSFT=789019,
    KO=21344,
    PEP=77476,
    WMT=104169,
    HD=354950,
    MCD=63908,
    NKE=320187,
    JNJ=200406,
    CAT=18230,
    LOW=60667,
    TGT=27419,
    SBUX=829224,
    LEN=920760,
)
TRAVEL = _more(
    MAR=1048286,
    HLT=1585689,
    LVS=1300514,
    MGM=789570,
    WYNN=1174922,
    BKNG=1075531,
    DAL=27904,
    UAL=100517,
    LUV=92380,
    EXPE=1324424,
    DIS=1744489,
)
FIRMS = {
    "RCL": Company(884887, "RCL"),
    "CCL": Company(815097, "CCL"),
    "NCLH": Company(1513761, "NCLH"),
    # Common plus Class B on the cover of the 10-Q for September 2026
    "WSO": Company(105016, "WSO", shares_override=35_977_548 + 5_372_539),
    "MTZ": Company(15615, "MTZ"),
    "HCKT": Company(1057379, "HCKT"),
    "COST": Company(909832, "COST"),
    "R": Company(85961, "R"),
    "WKC": Company(789460, "WKC"),
}
