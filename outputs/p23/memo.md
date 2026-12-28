# Tax engine checked against an independent one
**Question:** Can you prove tax code is right, then use it to find what a law change costs?
**Data until:** 2026-12-27

## Decision
A $3,900 higher deduction would save the average earner $679, but the top fifth gets 8.8 times what the bottom fifth gets, so a credit would help low earners more.

## Why
- The engine agrees with the open-source Tax-Calculator to the dollar in automatic tests.
- Earning more never lowers what you keep, on every income tested.
- Watsco's own rate over the last four quarters was 20.3%, against 21% in the law.

| Result | Value | 95% range | How the range was made |
|---|---|---|---|
| Average saving if the deduction rises by $3,900 | 678.7 | 672.8 to 684.5 | 20,000 made-up earners |
| Top fifth's saving divided by bottom fifth's | 8.797 | 8.438 to 9.223 | same earners |

## Could it be luck?
- High earners gain more than low earners: p = 0. each extra dollar is worth more to them

## How we tried to break it
| Attack | Before | After | What it means |
|---|---|---|---|
| Forget to double brackets for couples | 678.7 | 612.5 | treat everyone as single |
| Use last year's deduction | 9,482 | 9,538 | the usual AI mistake |
| Tax all income at the top bracket reached | 9,482 | 1.273e+04 | the myth that a raise can cost you |

## What would change this decision
- Any test household more than $1 away from Tax-Calculator.
- A new law changing any 2026 bracket.

## What this can't tell you
- Wages only: no credits, investments or state tax.
- The population is made up; real wages have more very low and very high earners.

_Practice by students. Not advice to buy, sell or lend._
