# 27 finance projects that must prove their answers

Each project answers one hard question, shows how sure it is, tries to break itself, and makes a dated prediction that can be checked later. A project that skips any of the seven rules can't be saved.

## Get it
```bash
git clone https://github.com/joshuasherman302-lang/smif-projects
```

In Google Colab, run these in one cell. No installation is needed on your computer:

```bash
!git clone https://github.com/joshuasherman302-lang/smif-projects
%cd smif-projects
!pip -q install uv
!uv run smif 6
```

## Run it
You need [uv](https://docs.astral.sh/uv/getting-started/installation/), a free tool that installs the exact software versions listed in `uv.lock`.

```bash
uv run smif all
```

One project, for example number 4:

```bash
uv run smif 4
```

The SEC asks who is calling, so set your own name and college email first:

```bash
export SMIF_CONTACT="Your Name your@email.edu"
```

The first run downloads about 340 MB of public data and keeps it in `data/`. After that it takes about two minutes.

Then run the tests:

```bash
uv run pytest
```

## Use your own company or data
Our examples can't be handed in, and two students can't use the same choice.

1. **Check the list.** Taken choices are in `claims.csv`, once the first claim is in.
2. **Claim yours.** [Open a new issue](https://github.com/joshuasherman302-lang/smif-projects/issues/new?title=Claim%3A%20project%20__%2C%20my%20choice%20is%20__) and fill in the title. The first person to post gets it.
3. **Run it** on your own copy:

```bash
uv run smif claim 6 CHD your-nickname
```

```bash
uv run smif 6 CHD
```

Your files go to `outputs/p06-CHD/`.

**For whoever runs the list:** for each new issue, run the claim command with the student's GitHub name. If it's taken, the command says by whom. Then save the list:

```bash
git add claims.csv && git commit -m "New claims" && git push
```

| What you bring | Projects | What to type after the number |
|---|---|---|
| Your own company | 1, 2, 4, 6, 7, 12, 19, 21 | Its ticker. For 4, add four to eight rivals |
| Your own share or portfolio | 9, 24 | One ticker, or at least five |
| Your own place | 13, 26 | A city, or a county number and name |
| Your own dataset | The other 15 | Claim it, then change the loading step in that project's file |

If a company doesn't suit a project, the code says why. The conclusion is worked out from your numbers.

## The seven rules, and where they live
| Rule | What the code does | File |
|---|---|---|
| 1. Correct numbers | Uses the last four quarters, counts every owner and share, and can see a company as it looked on any past day | `sec.py` |
| 2. Proof | Every result has a range, a test against luck and at least three attempts to break it | `stats.py`, `contract.py` |
| 3. Real Excel | Every project writes a workbook with live formulas and checks that must say PASS | `excel.py` |
| 4. Professional code | Small functions, locked versions, automatic tests, one command | `tests/` |
| 5. Graded AI | Makes two blind sheets of 100 items, refuses half-finished ones, lists the errors | `grade.py`, `ai.py` |
| 6. Judgment | A two-page memo that starts with a decision and says what number would change it | `contract.py` |
| 7. Prediction log | Each line locks the one before it, so an edited or late prediction is caught | `predict.py` |

## What you get for each project
`outputs/p04/` holds `memo.md`, `model.xlsx` and `results.json`. Running a project also makes a `marking` folder with the blind sheets and the answer key. Those stay on your computer.

## What only people can do
- **Mark the AI.** Two of you each fill in one sheet in `marking/` without talking. Then `grade.score()` reports agreement, accuracy and every error.
- **Run a language model.** `ai.py` works with any model you give it. In Colab, `ai.colab()` is free.
- **Publish the prediction log the same day.** Put it on GitHub. The public date is what proves you didn't write it later.
- **Rewrite the memo** in your own words.
- **Make it yours.** If you hand in the same project as everyone else, it's worth nothing in an interview. Change the company or the data, and add one method of your own.

Practice by students. Nothing here is advice to buy, sell or lend.
