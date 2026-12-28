# News reader with guaranteed error limits
**Question:** How well can a model read financial news when the experts themselves disagree?
**Data until:** 2026-12-27

## Decision
Use the reader to sort news, not to trade: it scores 0.81 on clear sentences but 0.43 on the ones experts argue about.

## Why
- It gives a single answer 90% of the time and says 'not sure' otherwise.
- The 90% promise held at 91% on clear text and 64% on disputed text.
- With one year of days, only a link of 0.20 or stronger could be proven. Real news signals are usually far weaker.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Score on sentences experts agree on (F1) | 0.8074 | 0.7755 to 0.8423 | 862 unseen sentences |
| Truth is inside the model's answer set | 0.9084 | 0.8872 to 0.9258 | promised 90% |

## Could it be luck?
- Full model differs from the simple one: p = 0.371. F1 0.81 against 0.81

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Sentences that split the experts | 0.8074 | 0.4342 | 1390 disputed sentences |
| Remove every letter e | 0.8074 | 0.6673 | messy text |
| Coverage promise on disputed sentences | 0.9084 | 0.6353 | promises only hold for similar text |

## What would change this decision
- F1 above 0.85 on 100 headlines two members labelled themselves.
- A link with next-day returns above 0.05 on 5 years of dated news.

## What this can't tell you
- These sentences are from Nordic company news before 2014.
- FinBERT learned from this same collection, so its score here would be flattered.

_Practice by students. Not advice to buy, sell or lend._
