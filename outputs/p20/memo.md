# Cash desk with a tested safety buffer
**Question:** How much cash must be kept ready so that a shortfall happens once in twenty quarters?
**Data until:** 2026-12-25

## Decision
For the US Treasury's account, hold $357 billion ready and put the rest in bills. Don't pay for a clever forecast: none has been shown to beat 'no change'.

## Why
- The buffer's own range is $196 to $499 billion, from under five years of data.
- For a company with $50 million, the bill ladder earns $428 thousand in 13 weeks.
- A buffer set on early data was breached 0% of the time later, so review it often.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Buffer for the worst 1 quarter in 20, $ billions | 357 | 196.2 to 499.2 | 13-week blocks |
| Error removed by the tax calendar, $ billions | -1.506 | -9.64 to 5.805 | 13-week blocks |

## Could it be luck?
- Tax calendar beats 'no change': p = 0.711. t = -0.4 from 163 overlapping starts

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Set the buffer on the first half only | 357 | 422.3 | it was then breached 0% of the time, against 5% promised |
| Forecast with last year's weeks | 106 | 157.1 | average miss: sounds sensible, does worse |
| Interest on $50m if all kept in the bank, $m | 0.4284 | 0.0625 | the cost of doing nothing |

## What would change this decision
- Two breaches of the buffer within 4 quarters.
- Three-month bills below 1%.

## What this can't tell you
- Start dates overlap, so 163 tests are really about 12 separate quarters.
- The debt limit moves this account in ways no calendar shows.

_Practice by students. Not advice to buy, sell or lend._
