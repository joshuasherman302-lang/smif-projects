"""The engine must catch the mistakes it was built to catch."""

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from smif import ai, grade, predict, stats
from smif.sec import Company


def row(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


def firm(rows, asof="2100-01-01"):
    facts = {"us-gaap": {"NetIncomeLoss": {"units": {"USD": rows}}}}
    return Company(1, "X", asof, None, facts)


ROWS = [
    row("2024-01-01", "2024-12-31", 100, "2025-02-01", "10-K"),
    row("2024-01-01", "2024-06-30", 40, "2024-08-01"),
    row("2025-01-01", "2025-06-30", 70, "2025-08-01"),
]


def test_last_four_quarters_adds_new_and_drops_old():
    assert firm(ROWS).ltm("net") == 100 + 70 - 40


def test_a_past_day_cannot_see_later_filings():
    assert firm(ROWS, "2025-07-01").ltm("net") == 100


def test_proxy_statements_are_ignored():
    fake = row("2025-01-01", "2025-06-30", 999, "2025-09-01", "DEF 14A")
    assert firm([*ROWS, fake]).ltm("net") == 130


def test_hac_t_is_smaller_when_values_repeat():
    x = np.repeat(np.random.default_rng(0).normal(0.3, 1, 60), 6)
    plain = x.mean() / (x.std() / len(x) ** 0.5)
    assert abs(stats.hac_t(x, 6)[0]) < 0.6 * abs(plain)


def test_hac_t_rarely_cries_wolf():
    rng = np.random.default_rng(1)
    p = [stats.hac_t(rng.normal(0, 1, 200))[1] for _ in range(400)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.09


def test_deflated_sharpe_sees_through_many_tries():
    r = np.random.default_rng(2).normal(0, 0.04, (240, 200))
    s = [stats.sharpe(c) for c in r.T]
    assert max(s) > 0.5 and stats.deflated_sharpe(r[:, int(np.argmax(s))], s) < 0.9


def test_conformal_covers_new_cases():
    x = np.random.default_rng(3).standard_t(3, 4000)
    assert abs((np.abs(x[2000:]) <= stats.conformal(x[:2000])).mean() - 0.9) < 0.03


def test_ppi_fixes_a_biased_labeller():
    rng = np.random.default_rng(4)
    truth = rng.random(5000) < 0.3
    machine = truth | (rng.random(5000) < 0.2)
    _, lo, hi = stats.ppi_mean(machine, machine[:500], truth[:500])
    assert machine.mean() > 0.4 and lo < 0.3 < hi


class Pick(BaseModel):
    label: str


def test_structured_repairs_then_gives_up():
    replies = iter(["no idea", '{"label": "good"}'])
    assert ai.structured(lambda _: next(replies), "x", Pick).label == "good"
    assert ai.structured(lambda _: "never json", "x", Pick) is None


def test_vote_stays_silent_when_unsure():
    flip = iter(['{"label":"a"}', '{"label":"b"}'] * 5)
    assert ai.vote(lambda _: next(flip), "x", Pick, "label", n=4) is None
    assert ai.vote(lambda _: '{"label":"a"}', "x", Pick, "label") == "a"


def test_quotes_and_numbers_are_checked():
    page = "Revenue rose 12 percent to $4,512 million in fiscal 2025."
    assert ai.quote_is_real("rose 12 percent to $4,512", page)
    assert not ai.quote_is_real("rose 15 percent to $4,512", page)
    assert ai.loose_numbers("Sales were 4,512 and margin 37.5", [4512]) == ["37.5"]


def test_agent_only_uses_its_tools_and_stops():
    script = iter(["TOOL add | 2 3", "TOOL shell | rm", "ANSWER 5"])
    tool = ai.Tool("add", "adds", lambda s: str(sum(map(int, s.split()))))
    a = ai.Agent(lambda _: next(script), [tool])
    assert a.solve("2+3?") == "5"
    assert [t[2] for t in a.trail] == ["5", "No such tool."]
    assert ai.Agent(lambda _: "TOOL add | 1 1", [tool], steps=3).solve("?") is None


def test_marking_needs_two_people_and_finds_the_error_rate(tmp_path):
    rng = np.random.default_rng(5)
    items = [grade.Item(f"item {i}", "yes" if rng.random() < 0.5 else "no") for i in range(300)]
    grade.make_sheets(items, ["yes", "no"], tmp_path)
    with pytest.raises(ValueError):
        grade.score(tmp_path, {})
    for w in "AB":
        d = pd.read_csv(tmp_path / f"grader_{w}.csv")
        d["label"] = [items[i].gold for i in d.id]
        d.to_csv(tmp_path / f"grader_{w}.csv", index=False)
    flip = {"yes": "no", "no": "yes"}
    machine = {i: x.gold if rng.random() < 0.8 else flip[x.gold] for i, x in enumerate(items)}
    s = grade.score(tmp_path, machine)
    assert s["kappa"] == 1 and s["ai_range"][0] < 0.8 < s["ai_range"][1] and s["errors"]


def test_log_cannot_be_edited_or_backdated(tmp_path):
    log, now = tmp_path / "log.jsonl", datetime(2026, 12, 27, tzinfo=UTC)
    for i in range(3):
        predict.add(log, predict.Prediction("4", f"q{i}", 1, 2, "2027-02-01", "x"), now)
    assert predict.verify(log)
    rows = log.read_text().splitlines()
    log.write_text("\n".join([rows[0], rows[1].replace('"high": 2', '"high": 9'), rows[2]]))
    assert not predict.verify(log)
    log.write_text("\n".join([rows[0], rows[2]]))
    assert not predict.verify(log)
    with pytest.raises(ValueError):
        predict.add(log, predict.Prediction("4", "old", 1, 2, "2026-12-01", "x"), now)


def test_true_false_items_are_labelled_correctly():
    facts = {"sales": 1200.0, "profit": 85.0, "debt": 430.0}
    for item in grade.true_false(facts):
        name, said = item.text.split("CLAIM: ")[1].split(" is ")
        same = said == f"{facts[name]:,.4g}"
        assert (item.gold == "supported") == same
    json.dumps([i.text for i in grade.true_false(facts)])
