"""Every student's project must be their own, and its conclusion must follow their numbers."""

import pytest

from smif import choice
from smif.projects.p04 import verdict


@pytest.fixture(autouse=True)
def empty_list(tmp_path, monkeypatch):
    monkeypatch.setattr(choice, "CLAIMS", tmp_path / "claims.csv")


def test_two_students_cannot_share_a_dataset():
    choice.claim(22, "New York City payments", "ana")
    with pytest.raises(ValueError, match="taken by ana"):
        choice.claim(26, "new york city  payments!", "ben")


def test_one_student_may_use_a_choice_in_two_projects():
    choice.claim(22, "Boston", "ana")
    assert "yours" in choice.claim(13, "Boston", "Ana ")


def test_our_examples_cannot_be_claimed():
    for ours in ("WSO", "nclh", "12086", "Miami"):
        with pytest.raises(ValueError, match="worked example"):
            choice.claim(6, ours, "ana")


def test_a_run_needs_a_claim_first():
    with pytest.raises(ValueError, match="claim it first"):
        choice.allowed(13, ["Tampa"])
    choice.claim(13, "Tampa", "ana")
    choice.allowed(13, ["Tampa"])
    choice.allowed(13, [])


def test_a_portfolio_is_claimed_as_a_whole():
    choice.claim(24, "JPM XOM UNH", "ana")
    choice.claim(24, "JPM XOM DE", "ben")
    with pytest.raises(ValueError, match="claim it first"):
        choice.allowed(24, ["JPM", "DE"])


def test_conclusions_follow_the_numbers():
    assert "looks cheap" in verdict(168, 1.0, 272)
    assert "looks expensive" in verdict(168, 0.05, 90)
    assert "no clear mispricing" in verdict(18, 0.43, 16)


def test_no_example_ticker_is_left_inside_a_choosable_project():
    """A fixed ticker here would put our example's numbers in a student's memo."""
    import re

    from smif.data import ROOT

    allowed_lines = ("OLD", "NAMES", "dict.fromkeys", 'for k in ("NCLH"', "WKC")
    code = choice.__file__.rsplit("/", 1)[0]
    assert ROOT
    for n in choice.EXAMPLE:
        with open(f"{code}/projects/p{n:02d}.py") as f:
            lines = f.read().splitlines()
        for line in lines:
            if re.search(r"['\"](NCLH|WSO|HCKT|MTZ|COST|CCL|RCL)['\"]", line):
                assert any(a in line for a in allowed_lines), f"p{n:02d}: {line.strip()}"
