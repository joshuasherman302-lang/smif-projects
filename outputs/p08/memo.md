# Learning market maker and rates desk
**Question:** Can a trading policy that learns beat the textbook formula against informed customers?
**Data until:** 2026-12-24

## Decision
Trade the learned policy in a normal market, and go back to the textbook when customers turn cautious: the edge then falls from $0.33 to -0.06 dollars a day.

## Why
- Both were judged on the same unseen days, so the comparison is fair.
- 86% of real yield moves are one shift of the whole curve, so hedge that first.
- The learned half-spread is 0.027 against 0.031 in the textbook.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Learned policy less textbook, risk-adjusted $ a day | 0.3321 | 0.3017 to 0.3643 | 4,000 unseen days |
| Share of yield moves that are the whole curve shifting | 0.8615 | 0.8411 to 0.8806 | 20-day blocks of 744 real days |

## Could it be luck?
- Learned and textbook profits differ: p = 7.4e-155. 4.43 against 4.00

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Twice as many informed customers | 0.3321 | 0.2598 | the policy wasn't warned |
| Twice the price swings | 0.3321 | 1.131 | a storm |
| Customers half as keen | 0.3321 | -0.05719 | a quiet market |

## What would change this decision
- The learned edge falling below 0 on 1,000 new days.
- Informed customers above 25% of trades.

## What this can't tell you
- The market is simulated: no queue, no fees, no rival traders.
- Real desks also trade the hedge, which costs money.

_Practice by students. Not advice to buy, sell or lend._
