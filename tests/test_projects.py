"""All seven rules, for all 27 projects, plus checks against outside answers."""

import importlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as some

from smif.contract import memo, problems
from smif.data import ROOT
from smif.predict import read, verify

OUT = ROOT / "outputs"
ALL = range(1, 28)


@pytest.mark.parametrize("n", ALL)
def test_saved_project_keeps_the_rules(n):
    """Run `uv run smif all` first."""
    folder = OUT / f"p{n:02d}"
    r = json.loads((folder / "results.json").read_text())
    assert all(e["low"] <= e["value"] <= e["high"] and e["low"] < e["high"] for e in r["estimates"])
    assert r["luck"] and len(r["attacks"]) >= 3 and r["predictions"]
    text = (folder / "memo.md").read_text()
    assert len(text.split()) <= 1100 and "nan" not in re.findall(r"[a-z]+", text.lower())
    if not (folder / "marking").exists():
        return  # marking sheets and answer keys are never uploaded, so a fresh copy has none
    a, b = ((folder / "marking" / f"grader_{w}.csv").read_text() for w in "AB")
    assert a != b and "gold" not in a.splitlines()[0]


@pytest.mark.parametrize("n", ALL)
def test_workbook_recalculates_and_passes_its_checks(n):
    """An independent engine works out every formula, as Excel would."""
    import formulas

    path = OUT / f"p{n:02d}" / "model.xlsx"
    done = formulas.ExcelModel().loads(str(path)).finish().calculate()
    cells = {k.upper(): v for k, v in done.items() if hasattr(v, "value")}
    top = next(v for k, v in cells.items() if k.endswith("CHECKS'!B3"))
    assert top.value[0, 0] == "PASS"


def test_prediction_log_is_intact():
    log = ROOT / "predictions" / "log.jsonl"
    rows = read(log)
    assert verify(log) and {r["project"] for r in rows} == {f"{n:02d}" for n in ALL}
    assert all(r["resolves"] > r["utc"][:10] for r in rows)


def test_every_project_module_is_documented():
    for n in ALL:
        m = importlib.import_module(f"smif.projects.p{n:02d}")
        assert m.__doc__ and m.SPEC.n == n and len(m.SPEC.methods) >= 4
    assert problems and memo


def test_tax_matches_the_researchers_model():
    """Tax-Calculator is built and used by policy researchers. 400 random households."""
    pd = pytest.importorskip("pandas")
    tc = pytest.importorskip("taxcalc")
    from smif.projects.p23 import tax

    rng = np.random.default_rng(0)
    w = np.r_[rng.uniform(0, 250_000, 300), rng.uniform(250_000, 1_200_000, 100)].round()
    mars = rng.integers(1, 3, 400)
    d = pd.DataFrame({"RECID": range(1, 401), "MARS": mars, "e00200": w, "e00200p": w, "e00200s": 0.0,
                      "FLPDYR": 2026, "age_head": 40, "age_spouse": np.where(mars == 2, 40, 0)})  # fmt: skip
    c = tc.Calculator(
        policy=tc.Policy(), records=tc.Records(data=d, start_year=2026, gfactors=None, weights=None)
    )
    c.advance_to_year(2026)
    c.calc_all()
    theirs = c.array("taxbc")
    ours = np.array(
        [tax(x, "single" if m == 1 else "married") for x, m in zip(w, mars, strict=True)]
    )
    assert np.abs(ours - theirs).max() < 1


@settings(max_examples=300, deadline=None)
@given(some.floats(0, 2e6), some.floats(0, 1e5))
def test_a_raise_never_costs_you(wages, more):
    from smif.projects.p23 import tax

    assert tax(wages) <= tax(wages + more) + 1e-6 <= tax(wages) + 0.37 * more + 1e-3


def test_reserve_matches_published_answers():
    """Mack (1993): 18,680,856 to pay with a standard error of 2,447,095."""
    from smif.projects.p26 import TRIANGLE, mack

    still, error = mack(TRIANGLE)
    assert abs(still - 18_680_856) < 1 and abs(error - 2_447_095) < 500


@settings(max_examples=200, deadline=None)
@given(
    some.floats(1, 500),
    some.lists(some.tuples(some.floats(1, 50), some.floats(0.02, 0.25)), min_size=1, max_size=3),
)
def test_sale_money_is_never_lost_or_created(price, deals):
    from smif.projects.p13 import payout

    rounds = tuple((f"r{i}", m, o) for i, (m, o) in enumerate(deals))
    out = payout(price, rounds)
    assert abs(sum(out.values()) - price) < 1e-6 and min(out.values()) >= -1e-9


def test_option_ladder_agrees_with_simulated_sales():
    from smif.projects.p13 import classes, payout

    z = np.random.default_rng(0).standard_normal(60_000)
    end = 140 * np.exp((0.045 - 0.5 * 0.8**2) * 4 + 0.8 * 2 * z)
    common = np.mean([payout(float(x))["common"] for x in end[:20_000]]) * np.exp(-0.18)
    assert abs(classes(140, 0.8, 4)["common"] / common - 1) < 0.05


def test_buyout_with_nothing_happening_returns_the_money():
    from smif.projects.p12 import Deal, one

    flat = Deal(
        ebitda=100,
        price=1000,
        senior=1e-9,
        junior=1e-9,
        tax=0,
        capex=1.0,
        fees=0,
        managers=0,
        exit=10,
    )
    assert abs(one(flat, 0.0)) < 1e-6


def test_curve_prices_every_bond_at_par():
    from smif.projects.p08 import TENOR, zero_curve

    par = np.array([0.047, 0.048, 0.0485, 0.0485, 0.0486, 0.0493, 0.0504, 0.0546, 0.0543])
    z = zero_curve(par)
    for k, years in enumerate(TENOR[1:], 1):
        t = np.arange(0.5, years + 0.01, 0.5)
        d = np.exp(-np.interp(t, TENOR, z) * t)
        assert abs(par[k] / 2 * d.sum() + d[-1] - 1) < 1e-6


def test_no_personal_details_or_folders_are_saved():
    for f in Path(OUT).rglob("*.*"):
        if f.suffix in (".md", ".json", ".csv"):
            assert "/Users/" not in f.read_text()
