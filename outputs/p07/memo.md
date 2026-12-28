# Quality-of-earnings screen against every US filer
**Question:** Which warning signs in MasTec's accounts have really predicted worse profits elsewhere?
**Data until:** 2026-12-24

## Decision
The accounts don't stop the deal: MasTec is not in the worst fifth on any of the 2 flags that proved themselves on other companies. Look at customers and contracts next.

## Why
- Proven flags: profit above cash, assets swelling.
- MasTec's profit-above-cash flag is at the 68% mark of all filers.
- Flags that failed the test are shown but not used, even when they sound worrying.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| 'profit above cash': extra fall in profit next year, points | 5.446 | 4.86 to 6.132 | 16,047 company-years |
| MasTec's goodwill, share of filers below it | 0.7239 | 0.7039 to 0.7439 | sampling error of a rank |

## Could it be luck?
- profit above cash: p = 1.12e-71. worst fifth fell +5.4 points more
- assets swelling: p = 8.21e-30. worst fifth fell +3.5 points more
- customers paying slower: p = 5.18e-27. worst fifth fell -5.2 points more
- thin equity: p = 1.37e-11. worst fifth fell -2.1 points more
- goodwill heavy: p = 0.273. worst fifth fell +0.3 points more

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Compare only firms equally profitable today | 5.446 | 5.253 | removes the 'good year fades' explanation |
| Drop companies with extreme profits | 5.446 | 3.278 | typical firms |
| Only the latest year | 5.446 | 4.841 | 2024 to 2025 |
| Only the earliest year | 5.446 | 5.269 | 2021 to 2022 |

## What would change this decision
- Profit-above-cash moving past the 80% mark.
- Any customer above 25% of sales in the next 10-K.

## What this can't tell you
- Averages over thousands of firms say little about one firm's fraud.
- Companies that stopped filing vanish from the test, which hides the worst cases.

_Practice by students. Not advice to buy, sell or lend._
