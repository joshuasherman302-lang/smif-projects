# Reconciliation engine and fund price control
**Question:** Which differences between our books and the bank's matter, and is today's price safe to publish?
**Data until:** 2026-12-27

## Decision
Hold the price whenever the gap is above 0.5%: that happened on 93% of our invented test days, and the engine named 100% of the causes without help.

## Why
- It matched misspelled and split trades with 0 false alarms in 4,800 lines.
- A split changes no money but is still a break, and it is named correctly.
- Linking each month gives a true return of 13.6%; the simple sum says 47%.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Breaks found and named correctly | 1 | 0.9894 to 1 | 360 planted breaks in 30 days |
| False alarms for each 1,000 lines | 0 | 0 to 0.7997 | 4,800 lines |

## Could it be luck?
- Naming causes beats guessing: p = 7.34e-281. six causes, so guessing is right 17% of the time

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Two mistakes on one holding | 1 | 0 | it names only the first, so a person must reopen each one |
| Four times as many breaks in a day | 1 | 1 | a very bad day |
| Match on exact spelling only | 1 | 0.2625 | share of names that even line up |
| Days with nothing wrong: alarms | 0 | 0 | twenty clean days |

## What would change this decision
- One break above 0.5% of the fund that the engine missed.
- More than 5 false alarms in a day.

## What this can't tell you
- A perfect score here proves the rules work on our own invented files, not on real ones.
- It doesn't cover bonds, currencies held as cash, or trades that settle late.

_Practice by students. Not advice to buy, sell or lend._
