# Default-distance ratings desk
**Question:** Which travel and Florida companies could stop paying their debts, and how sure can you be?
**Data until:** 2026-12-24

## Decision
Lend to Norwegian only with security: its distance to default is 2.1, and a 30% share fall with doubled risk takes it to 0.5.

## Why
- Norwegian ranks 1 of 15 firms, where 1 is closest to failing; MTZ is the weakest of the others.
- Price and account measures were built separately and are compared, not blended.
- The stress moves price and risk together, because that is what happened in 2020.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Norwegian: distance to default | 2.126 | 1.835 to 2.44 | 10-day blocks of returns |
| Next weakest firm (MTZ) | 2.916 | 2.351 to 3.581 | same |

## Could it be luck?
- Shares and accounts rank the firms alike: p = 0.379. rank link only 0.25 across 15 firms: never rely on one of them

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Norwegian's shares fall 30% | 2.126 | 2.017 | price only |
| Fall 30% and risk doubles | 2.126 | 0.5238 | how crises really arrive |
| Debt is 20% higher than reported | 2.126 | 2.066 | hidden leases or guarantees |

## What would change this decision
- Norwegian's interest coverage rising above 3.0 (now 1.9).
- Debt below 4 times yearly cash profit for two quarters.

## What this can't tell you
- Merton assumes all debt is due in one year and prices move smoothly.
- It ranks firms well but usually understates the true chance of default.

_Practice by students. Not advice to buy, sell or lend._
