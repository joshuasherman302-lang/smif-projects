# Miami home pricing with fair, guaranteed ranges
**Question:** Can a model price homes in areas it has never seen, without overcharging cheaper ones?
**Data until:** 2026-09-30

## Decision
Use the model to shortlist homes, not to set an offer: in a new area it is typically off by 9%, and its 90% range is about 29% above and 23% below.

## Why
- Showing it the neighbours makes the error look like 7%, which is misleading.
- The bias test gives -3.2% for each doubling of price.
- A $600,000 home renting at $3,900 loses 11% of the money put in during year one, and 19% with dearer insurance and loans.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Typical error in areas never seen | 0.08725 | 0.07884 to 0.09663 | redrawing 90 areas |
| Real price is inside the 90% range | 0.8747 | 0.836 to 0.9042 | areas held out twice; neighbours count once in 20 |

## Could it be luck?
- Model treats cheap and dear homes differently (PRB): p = 1.49e-36. ratio moves -3.2% each time price doubles; assessors allow 5%

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Let it see the neighbours | 0.08725 | 0.06828 | the score most projects report |
| Straight line only | 0.08725 | 0.1647 | is the hard model worth it? |
| Range on the cheapest quarter of homes | 0.8747 | 0.8114 | a promise for all isn't a promise for each |

## What would change this decision
- Error above 12% on 100 sales from this year.
- Bias above 5% for each doubling of price.

## What this can't tell you
- Sales are from 2016; Miami prices are now 2.4 times that level.
- Condition, views and flood history are not in the data.

_Practice by students. Not advice to buy, sell or lend._
