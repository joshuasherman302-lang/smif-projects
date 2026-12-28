# Live fraud desk with late answers
**Question:** How much money can a fraud model really save when it learns the truth hours late?
**Data until:** 2013-09-30

## Decision
Run the desk: it saves 54% of fraud losses after paying for checks, but plan for anywhere from 37% to 68% because day two had only 211 frauds.

## Why
- It caught 174 of 211 frauds with 754 alerts among 140,021 payments.
- Scoring one payment takes 21 thousandths of a second here.
- Testing at random gives 0.82 precision; in time order it is 0.80.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Share of fraud losses saved, after costs | 0.5354 | 0.3746 to 0.6822 | blocks of 200 payments |
| Share of frauds caught | 0.8246 | 0.7677 to 0.87 | 211 frauds on day two |

## Could it be luck?
- Alerts find fraud more than random checks would: p = 0. 754 alerts

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Shuffle time and test at random | 0.8027 | 0.817 | average precision most projects report |
| Answers arrive ten hours late, not four | 0.5354 | 0.4984 | slow investigators |
| Leave out the largest 5% of frauds | 0.5354 | 0.4939 | is it one lucky catch? |

## What would change this decision
- Savings below 20% for two weeks.
- More than 1 alert for every 500 payments.

## What this can't tell you
- Two days of data from 2013, with scrambled columns.
- Fraudsters react to models; nothing here does.

_Practice by students. Not advice to buy, sell or lend._
