# Private credit fund that fails together
**Question:** How safe is a fund of 40 loans when its borrowers suffer in the same recession?
**Data until:** 2026-12-24

## Decision
Lend, but size the fund for a 42% loss, not the 15% you get by treating each loan as separate.

## Why
- The fund loses money in 5.7% of futures, even with a 5.5% margin.
- The first 10% layer expects to lose 50% of its money; the senior layer 0.11%.
- One loan breaks even at a 13% yearly default rate.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Loss in the worst 1% of futures | 0.4197 | 0.4048 to 0.4296 | 40,000 futures |
| Chance the fund loses money over five years | 0.0574 | 0.05047 to 0.06488 | margin less losses |

## Could it be luck?
- Sixteen or more defaults happen more than separate loans allow: p = 0. 8.92% of futures

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Pretend the loans are separate | 0.4197 | 0.1475 | the mistake of 2008 |
| Keep the link but use a bell curve | 0.4197 | 0.3621 | tails still matter |
| Default rate doubles | 0.4197 | 0.4958 | a recession |

## What would change this decision
- Default rates above 5% a year for two quarters.
- Recoveries below 50% on 10 real cases.

## What this can't tell you
- Default, recovery and link figures are assumptions to replace with your fund's own.
- Private loans are rarely sold, so losses show up late.

_Practice by students. Not advice to buy, sell or lend._
