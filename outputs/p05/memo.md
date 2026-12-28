# Filing assistant that knows when it doesn't know
**Question:** Can an assistant find the exact page, and stay silent when the answer isn't there?
**Data until:** 2026-12-27

## Decision
Use it to find pages, never to give final answers: the right page is in the top five 78% of the time but first only 37%.

## Why
- With the silence rule it shows a wrong page confidently 5% of the time.
- Combining methods gained 5 questions and lost 7.
- Every quote is checked by code against the page before a person sees it.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Right page in the top five | 0.78 | 0.7072 to 0.8388 | Wilson, 150 questions |
| Wrong page shown with confidence | 0.05333 | 0.02093 to 0.1293 | silence rule on 75 unseen questions, it answers 13% |

## Could it be luck?
- Three methods beat the best single one: p = 0.774. 5 questions gained, 7 lost

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Delete every third word | 0.78 | 0.64 | sloppy users |
| Hide the company name | 0.78 | 0.6933 | it leans on the name |
| Demand the first result | 0.78 | 0.3667 | the number to quote |

## What would change this decision
- Top-five accuracy above 95% on 150 new questions.
- Wrong confident answers under 2% on 300 questions.

## What this can't tell you
- The pages were chosen because they hold answers; a full 10-K is much harder.
- The language model step has to be run and marked by members.

_Practice by students. Not advice to buy, sell or lend._
