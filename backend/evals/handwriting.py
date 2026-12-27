"""Check a local model's reading of a random made-up page in a handwriting font.

Run by hand after a prompt or model change: uv run python backend/evals/handwriting.py [model] [seed]
The same seed makes the same page, so two models can be given the same one.
"""

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the converters import each other flat

from batch_convert import OUTPUT_DIR
from evals.blank_pages import DPI, _lined_paper
from evals.typed_pdf import _plain, report, score
from llm_md import convert_handwriting_to_markdown_local
from llm_pdf_md import _prompt_for_local_model

# shortcut: a font is neater than real writing, so scores run high. Use a real scan once there is one to share.
FONT = "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf"  # comes with macOS

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
WORDS = (
    "anchor basket candle desert engine forest garden hammer island jacket kettle ladder marble "
    "napkin orange pencil quarter ribbon saddle tunnel umbrella velvet window yellow zipper bridge "
    "copper dinner eleven flower guitar harbor insect jungle kitchen lemon mirror number oyster "
    "planet rabbit silver ticket useful village winter answer butter circle danger"
).split()
WORD_LINES = 5
WORDS_PER_LINE = 5


def make_lines(seed: int) -> list[str]:
    """Return the text of a made-up page: a date, unrelated words, decimals, then equations.

    The words make no sense together on purpose, so a model can't guess one from the rest.
    """
    rng = random.Random(seed)
    words = rng.sample(WORDS, WORD_LINES * WORDS_PER_LINE)
    return [
        f"{rng.choice(MONTHS)} {rng.randint(1, 28)}",
        *(" ".join(words[i:i + WORDS_PER_LINE]) for i in range(0, len(words), WORDS_PER_LINE)),
        "   ".join(f"{rng.uniform(-99, 99):.2f}" for _ in range(3)),
        f"y = {rng.randint(2, 9)}x + {rng.randint(10, 99)}",
        f"{rng.randint(2, 9)}x² - {rng.randint(10, 99)} = {rng.randint(100, 999)}",
        f"f({rng.randint(2, 9)}) = {rng.uniform(1, 99):.1f}",
    ]


def _draw_page(lines: list[str], seed: int) -> Image.Image:
    """Write the lines on lined paper, each word a little off in size and height."""
    rng = random.Random(seed)
    page = _lined_paper()
    draw = ImageDraw.Draw(page)
    for row, line in enumerate(lines):
        x = 260
        for word in line.split():
            font = ImageFont.truetype(FONT, rng.randint(56, 68))
            y = 340 + row * 140 + rng.randint(-6, 6)  # every second ruled line
            draw.text((x, y), word, fill=(50, 50, 60), font=font, anchor="ls")
            x += draw.textlength(word, font=font) + rng.randint(22, 40)
    return page


def check(lines: list[str], reply: str) -> dict[str, list[str]]:
    """Compare a reply with the page's text. An empty list is a pass."""
    problems = score("\n".join(lines), reply)
    return {
        "numbers": problems["numbers"],
        "words": problems["words"],
        "equations": [
            f"missing {line}" for line in lines if "=" in line and _plain(line) not in _plain(reply)
        ],
    }


def main() -> None:
    if not Path(FONT).exists():
        sys.exit(f"This needs the Bradley Hand font that comes with macOS, not found at {FONT}")
    model = sys.argv[1] if len(sys.argv) > 1 else _prompt_for_local_model()
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else random.randrange(10_000)

    lines = make_lines(seed)
    folder = OUTPUT_DIR / "eval_handwriting"
    folder.mkdir(parents=True, exist_ok=True)
    written = folder / "page.md"
    written.unlink(missing_ok=True)  # or a failed run would be scored on the last one's
    _draw_page(lines, seed).save(folder / "page.pdf", resolution=DPI)

    result = convert_handwriting_to_markdown_local(model, folder, folder)
    if not written.exists():
        sys.exit(result)
    print(f"Seed {seed}, page and output saved to {folder}")
    report(check(lines, written.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
