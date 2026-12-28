# Real-time jobs forecaster
**Question:** Can any model beat 'no change' when it only sees the data that existed at the time?
**Data until:** 2026-12-27

## Decision
Publish 'no change' as the forecast. The best model removed 7% of the error, but with p = 0.35 that could easily be luck.

## Why
- Tested on 160 forecasts, each using only what was published that day.
- The range runs from -4% to 18%, so the true gain may be zero or worse.
- The earlier Florida result is withdrawn: that series is smoothed with later data.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Error removed against 'no change' (share) | 0.06609 | -0.03757 to 0.1793 | one-year blocks |

## Could it be luck?
- Average of three methods beats 'no change': p = 0.35. t = 0.94 over 160 real-time forecasts

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Let it see today's revised data | 0.002045 | 0.001697 | the US rate is barely revised, so here old and new data agree |
| Put 2020 and 2021 back in | 0.002045 | -0.3457 | a shock no model saw |
| Only since 2010 | 0.002045 | -0.001132 | recent years |
| Use the fitted model alone | 0.002045 | 0.00219 | no averaging |

## What would change this decision
- Two misses in a row above 0.4 points.
- A gain below 0 over the next 12 monthly forecasts.

## What this can't tell you
- Forecasts start once a quarter, when each version was archived.
- Nothing here sees a recession coming.

_Practice by students. Not advice to buy, sell or lend._
