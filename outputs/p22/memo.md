# Audit sample with a dollar guarantee
**Question:** After opening 150 of 50,000 payments, how much could still be wrong in the rest?
**Data until:** 2025-12-31

## Decision
Sign off only with a stated limit: from 150 payments we can say, with 95% confidence, that errors are below $204 million of $4,983 million.

## Why
- The limit was honest in 100% of 400 repeat audits, so it is careful, not lucky.
- 'model' found 30% of planted errors, but only 6% of the hardest kind.
- First digits differ from Benford's law by 1.4 points on average: a clue, not proof.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Planted errors found by 'model' when opening 5% | 0.295 | 0.2644 to 0.3275 | five blind rounds |
| How often the dollar limit was honest | 1 | 0.9905 to 1 | 400 repeat audits |

## Could it be luck?
- Finds more than opening payments at random: p = 5.75e-111. random would find 5%

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Exact copies | 0.295 | 0.265 | the easy kind |
| Copies with a changed name and amount | 0.295 | 0.15 | a careful thief |
| New shell companies | 0.295 | 0.06 | looks like a normal new vendor |
| Use only the written rules | 0.295 | 0.1862 | no machine learning |

## What would change this decision
- A likely error above $100 million, 2% of all payments.
- Finding fewer than 50% of planted errors in the next blind round.

## What this can't tell you
- Real vendors: a flag is a question, never an accusation.
- The planted errors are ours; real fraud may look different again.

_Practice by students. Not advice to buy, sell or lend._
