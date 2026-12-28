# Retirement plan that adjusts itself
**Question:** Does a plan that cuts spending after bad years beat a fixed plan, once tax is counted?
**Data until:** 2025-12-31

## Decision
Start at $86,000 a year with 80% in stocks, and change spending by 20% when the guardrail is hit. It is worth 25% more than the fixed plan.

## Why
- The plan was picked from 125 on one set of lives and judged on another.
- In the worst 1 life in 20, spending after tax falls to $33,655 in the hardest year.
- The fixed plan lasts in 95% of lives, but that hides how bad the rest are.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Gain in steady spending from the best plan | 0.2479 | 0.2433 to 0.2533 | 20,000 new lives, paired |
| Chance the fixed plan's money lasts to 95 | 0.9504 | 0.8861 to 0.978 | only 98 real years exist, so the range is wide |

## Could it be luck?
- The best plan wins in more lives than not: p = 0. 90% of lives

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Stocks earn two points less | 0.2479 | 0.1019 | a poorer future |
| Draw single years, not five-year blocks | 0.2479 | 0.2358 | bad spells broken up |
| Chance the fixed plan lasts, if stocks earn less | 0.9504 | 0.8576 | the number clients fixate on |

## What would change this decision
- Yearly withdrawals above 6% of savings.
- A pension change of more than $5,000 a year.

## What this can't tell you
- The family is invented and health costs are left out.
- US stocks since 1928 were among the world's luckiest.
- The search chose the largest spending cut it was allowed, so a bigger one might do better.

_Practice by students. Not advice to buy, sell or lend._
