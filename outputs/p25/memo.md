# Laundering hunt against smart criminals
**Question:** Does the detector still work when launderers slow down, take bigger cuts and mix methods?
**Data until:** 2026-12-27

## Decision
Retrain the model on its own failures every month and keep people checking: it reached 98% on careful launderers, but only 72% on a scheme it had never seen.

## Why
- The first model fell from 97% to 52% when criminals slowed down and split payments.
- Training on its own failures brought it to 98%.
- On a scheme it had never seen it reached 72%, against 6% by chance.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Top 100 alerts that are right, against expert launderers | 0.975 | 0.9546 to 0.9864 | four worlds the model never saw |
| Same, for a scheme it was never shown | 0.725 | 0.6793 to 0.7665 | by chance 6% |

## Could it be luck?
- Better than picking accounts at random: p = 1.39e-255. random would be right 20% of the time

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Lazy launderers, first model | 0.975 | 0.9675 | the easy test most projects stop at |
| Expert launderers, first model | 0.975 | 0.5225 | what happens when criminals adapt |
| Amounts only, no network | 0.975 | 0.5075 | is the network needed? |

## What would change this decision
- Right alerts above 60% on IBM's public laundering data.
- One real scheme found by staff that the model had ranked in its lowest 50%.

## What this can't tell you
- Every account and payment is invented, so real accuracy is unknown.
- Real banks see only their own side of each payment.

_Practice by students. Not advice to buy, sell or lend._
