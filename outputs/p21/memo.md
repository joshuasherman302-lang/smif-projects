# Exam for AI that reads accounts
**Question:** Before you trust any AI with a balance sheet, how good is a reader that isn't AI at all?
**Data until:** 2026-12-27

## Decision
Don't let AI fill a model unchecked. It must beat 49%, the score of simple rules, and pass the accounting checks, which catch 58% of planted mistakes.

## Why
- The checks catch 62% of scale mistakes but only 44% of small digit slips.
- They raise a false alarm on 2% of true accounts.
- World Kinect lost $614 million in its last full year: always read the sign.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Rule-based reader: share exactly right | 0.4916 | 0.4646 to 0.5187 | 1312 questions, true SEC numbers |
| Planted mistakes caught by accounting rules | 0.5772 | 0.5148 to 0.6373 | 246 planted mistakes |

## Could it be luck?
- Rules flag planted mistakes more than true accounts: p = 2.3e-159. false alarms 2%

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Catch rate for wrong scale | 0.5772 | 0.622 | thousands read as millions |
| Catch rate for wrong sign | 0.5772 | 0.6707 | a loss read as a profit |
| Catch rate for a 9% digit slip | 0.5772 | 0.439 | the quiet, dangerous one |
| Reader when the header is cut off | 0.4916 | 0 | right digits, wrong scale |
| Reader when the older year comes first | 0.4916 | 0.03963 | it reads last year's number |

## What would change this decision
- An AI scoring above 95% on all 150 questions, marked by two people.
- Digit slips caught more than 80% of the time.

## What this can't tell you
- The rules know ten common lines; real reports have hundreds.
- Pages are rebuilt from SEC numbers in four layouts; scanned reports are messier.

_Practice by students. Not advice to buy, sell or lend._
