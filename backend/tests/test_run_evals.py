"""Tests for evals/run_evals.py. The model and the judge are faked, the evals themselves are run by hand."""

import random

import pytest
import yaml

from evals import run_evals

BLANK = {"script": "handwriting", "page": "blank_scan", "expected": "Nothing at all."}


def test_a_repeated_placeholder_keeps_its_value():
    total, first, again = run_evals.fill("{number1} {word} {word}", random.Random(1)).split()

    assert first == again
    assert total != first


def test_an_unknown_placeholder_is_an_error():
    with pytest.raises(KeyError):
        run_evals.fill("{wrod}", random.Random(1))


def test_every_scenario_in_the_yaml_can_be_filled_in():
    scenarios = yaml.safe_load(run_evals.SCENARIOS.read_text(encoding="utf-8"))["scenarios"]

    for scenario in scenarios.values():
        assert set(scenario) == {"script", "page", "expected"}
        assert scenario["script"] in run_evals.SCRIPTS
        assert "{" not in run_evals.fill(scenario["page"], random.Random(1))


@pytest.mark.parametrize(
    ("output", "problems"),
    [
        ("| −3.08 | 12.5 |\n\n1", []),  # a Unicode minus, and a copied page number
        ("| 3.08 | 12.5 |", ["missing -3.08", "made up 3.08"]),
        ("| -3.08 | |", ["missing 12.5"]),
    ],
)
def test_wrong_numbers_are_found(output, problems):
    assert run_evals.number_problems("| -3.08 | 12.5 |", output) == problems


@pytest.fixture
def run_blank(monkeypatch, tmp_path):
    """Returns a function that runs the blank scan with a fake reply, and a judge that always passes it."""
    monkeypatch.setattr(run_evals, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(run_evals, "judge", lambda *args: run_evals.Verdict(reason="fine", passed=True))

    def run(summary: str, written: str | None = None) -> run_evals.Result:
        def convert(model, input_dir, output_dir):
            if written is not None:
                (output_dir / "page.md").write_text(written, encoding="utf-8")
            return summary

        monkeypatch.setitem(run_evals.SCRIPTS, "handwriting", convert)
        return run_evals.run_scenario("blank", BLANK, "some-model", 1)

    return run


def test_an_empty_result_is_graded(run_blank):
    assert run_blank("1 failed: page.pdf: conversion returned no content").status == "PASS"


def test_a_timeout_is_an_error_and_not_an_empty_result(run_blank):
    result = run_blank("1 failed: page.pdf: Read timed out")

    assert result.status == "ERROR"
    assert "timed out" in result.reason


def test_a_made_up_number_fails_even_if_the_judge_passes_it(run_blank):
    assert run_blank("Converted 1 file(s)", written="10.2").status == "FAIL"
