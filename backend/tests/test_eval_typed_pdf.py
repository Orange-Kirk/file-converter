"""Tests for the scoring in evals/typed_pdf.py. The eval itself needs a local model, so it's run by hand."""

import pytest

from evals.typed_pdf import score

KEY = """# Results

The value of $H_0$ is -3.88 on pages 10-20.

| Term | Estimate |
|------|----------|
| wt | -3.88 |

```r
anova(m1, m2)
```

## Next steps

Keep the smaller model.
"""


def test_the_same_page_written_another_right_way_passes():
    reply = (
        KEY.replace("# Results", "## **Results**")
        .replace("$H_0$", "H₀")
        .replace("-3.88", "−3.88")
        .replace("|------|----------|", "| :--- | ---: |")
        .replace("```r", "```python")
    )

    assert not any(score(KEY, reply).values())


@pytest.mark.parametrize(
    ("right", "wrong", "check", "problem"),
    [
        ("is -3.88 on", "is 3.88 on", "numbers", "made up 3.88"),
        ("pages 10-20", "pages 10", "numbers", "missing 20"),
        ("## Next steps", "Next steps", "headings", "missing Next steps"),
        ("| wt | -3.88 |", "wt -3.88", "tables", "missing | wt | -3.88 |"),
        ("```r\nanova(m1, m2)\n```", "anova(m1, m2)", "code", "missing anova(m1, m2)"),
        # A block that never closes hides the headings after it
        ("m2)\n```", "m2)", "headings", "missing Next steps"),
        ("# Results", "Transcription:\n\n# Results", "words", "added transcription"),
        ("Keep the smaller model.", "", "words", "missing smaller"),
    ],
)
def test_a_mistake_is_found_by_its_check(right, wrong, check, problem):
    reply = KEY.replace(right, wrong)

    assert reply != KEY
    assert problem in score(KEY, reply)[check]
