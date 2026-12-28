# Company-wide forecasting contest
**Question:** Does any forecasting method beat 'last year plus recent growth' across many companies?
**Data until:** 2026-11-22

## Decision
Use 'recent growth' for the plan and spend the saved time on reasons for the gap: 'learned' made the typical miss 1.1 points larger.

## Why
- 34 companies and 1,352 forecasts were tested.
- The methods miss by 9.0 to 17.9 points on average.
- For Costco the 80% range is plus or minus 6.6%, and it held 100% of the time.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Miss removed by 'learned', points of growth | -1.096 | -2.585 to -0.03599 | one-year blocks |
| Costco: last 8 quarters inside the 80% range | 1 | 0.6756 to 1 | 8 quarters only |

## Could it be luck?
- 'learned' against 'recent growth': p = 0.119. t = -1.6 over 42 quarters

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Leave out 2020 and 2021 | -1.096 | -0.6304 | no pandemic |
| Only 2020 and 2021 | -1.096 | -3.185 | only the pandemic |
| Only Costco | -1.096 | -0.002799 | one company can mislead |

## What would change this decision
- A new method that cuts the miss by 1 point or more on all companies.
- Two quarters in a row outside the 80% range.

## What this can't tell you
- Large US companies only, with sales they reported themselves.
- Company guidance isn't used, and it often beats all of these.

_Practice by students. Not advice to buy, sell or lend._
