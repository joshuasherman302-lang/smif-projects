# Risk limits that survive regime change
**Question:** Which daily loss limit keeps its promise in every decade, and how bad are the days beyond it?
**Data until:** 2026-10-30

## Decision
Set limits with 'scaled history': it was beaten on 1.06% of 6,712 days against a promise of 1%, while the bell curve was beaten on 2.29%.

## Why
- In the 2007 to 2009 crisis it was beaten on 1.0% of days, so limits must be cut in a storm.
- When it was beaten, the loss was 1.05 times the forecast on average.
- All 5 methods were tested on the same days and charged for it.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Days beyond the 1% limit, 'scaled history', % | 1.058 | 0.8045 to 1.326 | 21-day blocks |
| Size of a miss against what was forecast | 1.049 | 0.9747 to 1.13 | 1.00 is honest |

## Could it be luck?
- 'bell curve' keeps the 1% promise: p = 3.77e-19. 154 misses, 67 promised
- 'fast bell curve' keeps the 1% promise: p = 2.28e-13. 137 misses, 67 promised
- 'history' keeps the 1% promise: p = 4.39e-06. 110 misses, 67 promised
- 'scaled history' keeps the 1% promise: p = 1. 71 misses, 67 promised
- 'extreme value' keeps the 1% promise: p = 1. 66 misses, 67 promised
- 'scaled history' misses come in bunches: p = 0.000918. low means they still do
- 'scaled history' scores better than plain history: p = 0.00137. t = 3.2

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Worst five-year stretch | 1.058 | 1.272 | starting 2010 |
| The 2007 to 2009 crisis | 1.058 | 0.9921 | the crisis alone |
| Use a bell curve instead | 1.058 | 2.294 | the textbook method |

## What would change this decision
- More than 17 misses in any 750 days.
- Misses averaging over 1.3 times the forecast loss.

## What this can't tell you
- One mix of US industries: no bonds, options or currencies.
- A limit says how often, never how much worse it can get.

_Practice by students. Not advice to buy, sell or lend._
