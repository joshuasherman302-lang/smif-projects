# Portfolio lab that counts its own attempts
**Question:** After trying 60 rules on 49 industries, is the best one better than splitting money equally?
**Data until:** 2026-10-01

## Decision
Split the money equally and keep the rest as research: the best of 60 rules led by 0.11, but the chance it was picked by luck is 14%.

## Why
- The lead has a range of 0.03 to 0.19.
- Picked on the first half only, the lead was 0.06 after.
- All 60 rules are shown, including the 18 that lost.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Winner's Sharpe less equal weight | 0.1115 | 0.02606 to 0.1869 | one-year blocks |
| Chance the winner was picked by luck | 0.1429 | 0.07949 to 0.2434 | 70 ways to split the history |

## Could it be luck?
- Winner beats equal weight after counting 60 tries: p = 0.715. not proven

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Pick on the first half, judge on the second | 0.1115 | 0.06101 | momentum, plain, 90m, every 3m |
| Costs five times higher | 0.1115 | 0.0274 | 0.5% a trade |
| Use the middle rule, not the best | 0.1115 | 0.01472 | no cherry-picking |

## What would change this decision
- Chance of luck below 10% with 5 more years of data.
- A lead that stays above 0.10 with 0.5% trading costs.

## What this can't tell you
- Industry portfolios can't be bought exactly as measured.
- Everyone has seen this history, so some rules were already chosen by it.

_Practice by students. Not advice to buy, sell or lend._
