# Insurance pricing, reserves and the 1-in-100 flood
**Question:** What should drivers pay, and how bad could one Miami flood year be?
**Data until:** 2026-11-16

## Decision
Buy flood protection above $91 million a year: a 1-in-100 year is about $626 million, but the data allow anything from $136 to $2,014 million.

## Why
- A layer paying $100 million above $100 million is worth about $5.7 million a year before profit.
- The pricing model collects 0.96 for every 1.00 of claims on unseen drivers.
- The reserve of 18.7 million carries an error of 2.4 million either way.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Miami-Dade flood year, 1 in 100, $ millions of today | 626.1 | 136.5 to 2,014 | 400 redrawn histories |
| Pricing: how well it sorts drivers (Gini) | 0.303 | 0.2356 to 0.3606 | 50,000 unseen policies |
| Reserve on the classic triangle | 1.868e+07 | 1.388e+07 to 2.348e+07 | Mack's formula |

## Could it be luck?
- Blend sorts drivers better than the line alone: p = 0.005. lead 0.023

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Forget the worst year (1992) | 626.1 | 759.1 | the answer jumps when one year changes, so treat it as rough |
| Only years since 2000 | 626.1 | 1,230 | newer buildings and policies |
| Use a bell curve | 626.1 | 212.3 | dangerously low |

## What would change this decision
- Any new year above $500 million in Miami-Dade.
- Drivers' claims above 1.1 times what was collected for 2 years.

## What this can't tell you
- Only federal flood policies are counted, and many homes have none.
- Prices were raised 3% a year by assumption, and the sea is rising.

_Practice by students. Not advice to buy, sell or lend._
