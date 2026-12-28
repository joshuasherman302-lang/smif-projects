# Volatility model tournament
**Question:** Which volatility forecast deserves trust, after paying for having tried six?
**Data until:** 2026-10-30

## Decision
Use 'GJR' for daily risk limits: it beat the industry's rule of thumb on 4,233 unseen days with p below 0.001 after paying for six tries.

## Why
- Loss saved is 0.084, with a range of 0.052 to 0.115.
- In 2022 and 2023 the saving was 0.003, so it isn't always better.
- Real risk was 1.01 times the forecast on average.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Best model (GJR) against EWMA, loss saved | 0.084 | 0.05196 to 0.1147 | 21-day blocks |
| Real risk divided by forecast risk | 1.013 | 0.9498 to 1.072 | 1.00 means honest on average |

## Could it be luck?
- average differs from EWMA: p = 3.75e-07. loss saved +0.0560
- GJR differs from EWMA: p = 5.68e-06. loss saved +0.0840
- 21-day differs from EWMA: p = 7.54e-06. loss saved -0.0650
- GJR fat tails differs from EWMA: p = 1.4e-05. loss saved +0.0786
- GARCH differs from EWMA: p = 3.07e-05. loss saved +0.0456
- HAR differs from EWMA: p = 0.982. loss saved -0.0004

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Leave out 2020 | 0.084 | 0.08418 | one crash can't carry it |
| Only 2022 and 2023 | 0.084 | 0.002761 | a slow grind, not a crash |
| Only calm days | 0.084 | 0.08147 | is it useful in calm? |

## What would change this decision
- Loss saved below 0 for 12 months in a row.
- Real risk above 1.3 times forecast risk for a quarter.

## What this can't tell you
- Daily squared moves are a noisy measure of true risk.
- Good risk forecasts don't tell you which way prices will go.

_Practice by students. Not advice to buy, sell or lend._
