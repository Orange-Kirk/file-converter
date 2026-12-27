"""Tests for the made-up page and its scoring in evals/handwriting.py. The eval itself is run by hand."""

import pytest

from evals.handwriting import check, make_lines

LINES = ["Mar 4", "anchor basket", "-3.08   12.47", "y = 3x + 12", "5x² - 40 = 200"]


def test_a_seed_always_makes_the_same_page():
    assert make_lines(7) == make_lines(7)
    assert make_lines(7) != make_lines(8)


@pytest.mark.parametrize("seed", range(20))
def test_a_perfect_reply_passes_on_any_page(seed):
    lines = make_lines(seed)

    assert not any(check(lines, "\n\n".join(lines)).values())


def test_math_written_as_latex_passes():
    reply = "Mar 4\nanchor basket\n−3.08 12.47\n$y = 3x + 12$\n$5x^2 - 40 = 200$"

    assert not any(check(LINES, reply).values())


@pytest.mark.parametrize(
    ("right", "wrong", "name", "problem"),
    [
        ("basket", "casket", "words", "added casket"),
        ("-3.08", "3.08", "numbers", "missing -3.08"),
        # Every number and word is still there, only the sign is wrong
        ("3x + 12", "3x - 12", "equations", "missing y = 3x + 12"),
    ],
)
def test_a_misread_is_found_by_its_check(right, wrong, name, problem):
    reply = "\n".join(LINES).replace(right, wrong)

    assert problem in check(LINES, reply)[name]
