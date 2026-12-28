# Credit score with a full validation file
**Question:** Is a more powerful credit model worth it once it must explain itself and treat people fairly?
**Data until:** 2005-10-31

## Decision
Use the points scorecard. The stronger model adds only 0.015 of AUC, and the card can give every rejected person two true reasons.

## Why
- The worst gap between promised and real default in any tenth of people is 8.5%.
- Approval rates for men and women have a ratio of 0.97; below 0.80 would need explaining.
- We tried 7 simpler cards; the fairest one that is as good scores 0.97.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Scorecard AUC on unseen people | 0.7388 | 0.7275 to 0.7502 | 10,500 people |
| Extra AUC from the stronger model | 0.01482 | 0.01175 to 0.01807 | same people, paired |

## Could it be luck?
- The stronger model's lead: p = 0.00333. share of redraws where it had no lead

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Only people under 30 | 0.7388 | 0.7541 | a group it saw less |
| Take away the payment history | 0.7388 | 0.6184 | new customers |
| Fairness if 'used' is dropped | 0.9655 | 0.9676 | AUC becomes 0.739 |

## What would change this decision
- The stronger model leading by more than 0.03 on newer data.
- Promised and real default differing by over 5 points in any tenth.

## What this can't tell you
- The data is from Taiwan in 2005, so it can't be used on people today.
- People who were refused a card aren't in it, which hides part of the risk.

_Practice by students. Not advice to buy, sell or lend._
