"""Convert converter_check.pdf with a local model and check the result against converter_check.md.

Run by hand after a prompt or model change: uv run python backend/evals/typed_pdf.py [model]
"""

import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the converters import each other flat

from batch_convert import BACKEND_DIR, OUTPUT_DIR
from llm_pdf_md import _convert_pdf_local, _prompt_for_local_model

PDF = BACKEND_DIR / "test_files" / "converter_check.pdf"
ANSWER_KEY = PDF.with_suffix(".md")

_HEADING = re.compile(r"^#{1,6}\s+(.+)")
_NUMBER = re.compile(r"(?:(?<![\w)}])-)?\d+(?:\.\d+)?")  # the minus in 10-20 is a dash, not a sign
_LATEX_COMMAND = re.compile(r"\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?|\\[A-Za-z]+")
_WORD = re.compile(r"[a-z]{3,}")


def _normalize(text: str) -> str:
    """Give characters with two spellings one of them: `H₀` is `H0`, a Unicode minus is `-`."""
    return unicodedata.normalize("NFKC", text).replace("−", "-")


def _plain(text: str) -> str:
    """Drop spacing and markup, so `$H_0$`, `H₀` and `**H0**` compare equal."""
    return re.sub(r"[\s$\\{}_^*`]", "", _normalize(text)).lower()


def _split_code(markdown: str) -> tuple[list[str], list[str]]:
    """Return (lines outside code blocks, lines inside). A block left open takes in everything
    after it, the same as when the Markdown is viewed."""
    prose, code, in_code = [], [], False
    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif line.strip():
            (code if in_code else prose).append(line)
    return prose, code


def _table_row(line: str) -> tuple[str, ...]:
    return tuple(_plain(cell) for cell in line.strip().strip("|").split("|"))


def _count_words(lines: list[str]) -> Counter[str]:
    return Counter(_WORD.findall(_LATEX_COMMAND.sub(" ", _normalize("\n".join(lines))).lower()))


def score(expected: str, actual: str) -> dict[str, list[str]]:
    """Compare a model's Markdown with the answer key.

    Returns the problems each check found, an empty list is a pass.
    """
    key_prose, key_code = _split_code(expected)
    prose, code = _split_code(actual)

    key_numbers = Counter(_NUMBER.findall(_normalize(expected)))
    numbers = Counter(_NUMBER.findall(_normalize(actual)))
    # Only decimals can count as made up, a model that copies the page numbers did nothing wrong
    made_up = [n for n in (numbers - key_numbers).elements() if "." in n]

    headings = {_plain(m[1]) for line in prose if (m := _HEADING.match(line))}
    key_headings = [m[1] for line in key_prose if (m := _HEADING.match(line))]

    rows = {_table_row(line) for line in prose if "|" in line}
    # A row with a LaTeX command in it is left out, there are too many right ways to write one
    key_rows = [
        line for line in key_prose
        if line.startswith("|") and "\\" not in line and not set(line) <= set("|-: ")
    ]

    code_lines = {"".join(line.split()) for line in code}
    key_words, words = _count_words(key_prose + key_code), _count_words(prose + code)

    return {
        "numbers": [f"missing {n}" for n in (key_numbers - numbers).elements()]
        + [f"made up {n}" for n in made_up],
        "headings": [f"missing {h}" for h in key_headings if _plain(h) not in headings],
        "tables": [f"missing {row}" for row in key_rows if _table_row(row) not in rows],
        "code": [f"missing {line}" for line in key_code if "".join(line.split()) not in code_lines],
        "words": [f"missing {w}" for w in (key_words - words).elements()]
        + [f"added {w}" for w in (words - key_words).elements()],
    }


def report(results: dict[str, list[str]]) -> None:
    """Print every check with its problems, then exit, with 1 if any failed."""
    for check, problems in results.items():
        print(f"FAIL {check} ({len(problems)})" if problems else f"PASS {check}")
        for problem in problems:
            print(f"  {problem}")
    sys.exit(1 if any(results.values()) else 0)


def main() -> None:
    if not (PDF.exists() and ANSWER_KEY.exists()):
        sys.exit(f"{PDF.name} and {ANSWER_KEY.name} have to be in {PDF.parent}, they aren't in the repo")
    model = sys.argv[1] if len(sys.argv) > 1 else _prompt_for_local_model()

    try:
        markdown, skipped, _ = _convert_pdf_local(PDF, model)
    except requests.exceptions.RequestException as e:
        sys.exit(f"{model} converted nothing: {e}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = OUTPUT_DIR / f"{PDF.stem} {re.sub(r'[/:]', '_', model)}.md"
    saved.write_text(markdown, encoding="utf-8")

    print(f"Output saved to {saved}")
    pages = {"pages": [f"failed page {n}" for n in skipped]}
    report(pages | score(ANSWER_KEY.read_text(encoding="utf-8"), markdown))


if __name__ == "__main__":
    main()
