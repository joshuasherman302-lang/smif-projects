# Earnings drift and tone engine
**Question:** After a company surprises investors, is the news priced in at once?
**Data until:** 2026-09-29

## Decision
Don't trade the drift: across 705 announcements its link with the surprise is -0.003, with p = 0.93 after paying for two tests.

## Why
- The first-day jump follows the surprise (0.08), so the measure itself works.
- The later drift is -0.00, with a range that must exclude zero to matter.
- 20 companies and 39 quarters, not one good story.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Surprise and first-day jump (rank link) | 0.08172 | 0.01622 to 0.1501 | redrawing whole quarters |
| Surprise and 60-day drift (rank link) | -0.002749 | -0.09247 to 0.0778 | redrawing whole quarters |

## Could it be luck?
- jump, after paying for two tests: p = 0.0399. real
- drift, after paying for two tests: p = 0.925. could be luck

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Drop the most helpful company | -0.002749 | 0.008154 | without AAPL |
| Only since 2022 | -0.002749 | 0.08759 | recent years |
| Skip a week before trading | -0.002749 | 0.002655 | enter on day 7, not day 2 |

## What would change this decision
- A drift link above 0.10 with p below 0.05 on 100 or more firms.
- The same sign in at least 4 of the next 5 years.

## What this can't tell you
- These are large, closely followed companies; drift is usually stronger in small ones.
- The surprise compares with last year, not with analysts' forecasts, which aren't free.

_Practice by students. Not advice to buy, sell or lend._
