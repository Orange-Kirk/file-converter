"""Check that a local model leaves the Markdown empty for a page with nothing on it.

Run by hand after a prompt or model change: uv run python backend/evals/blank_pages.py [model]
"""

import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the converters import each other flat

from llm_md import convert_handwriting_to_markdown_local
from llm_pdf_md import _prompt_for_local_model, convert_pdf_to_markdown_local

DPI = 200
SIZE = (1700, 2200)  # Letter at that DPI
MAX_SHOWN_CHARS = 200


def _noisy_scan() -> Image.Image:
    """An empty sheet as a scanner sees it: off-white with speckle and a shadow down one edge."""
    image = Image.effect_noise(SIZE, 6).point(lambda v: min(255, v + 112)).convert("RGB")
    ImageDraw.Draw(image).rectangle((0, 0, 14, SIZE[1]), fill=(205, 205, 205))
    return image


def _lined_paper() -> Image.Image:
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    for y in range(200, SIZE[1], 70):
        draw.line((0, y, SIZE[0], y), fill=(170, 195, 230), width=2)
    draw.line((220, 0, 220, SIZE[1]), fill=(230, 150, 150), width=3)
    return image


# A plain white page isn't here, the converters skip it without asking the model. The PDF option
# doesn't get lined paper, it's for typed pages and a bad page there can run for a full minute.
CASES = [
    ("handwriting option, noisy scan", convert_handwriting_to_markdown_local, _noisy_scan),
    ("handwriting option, lined paper", convert_handwriting_to_markdown_local, _lined_paper),
    ("PDF option, noisy scan", convert_pdf_to_markdown_local, _noisy_scan),
]


def run(model: str) -> dict[str, str]:
    """Convert every page. Returns each case with what went wrong, an empty string is a pass."""
    problems = {}
    for name, convert, draw_page in CASES:
        with tempfile.TemporaryDirectory() as folder:
            draw_page().save(Path(folder) / "page.pdf", resolution=DPI)
            result = convert(model, folder, folder)
            written = Path(folder) / "page.md"
            if written.exists():
                text = " ".join(written.read_text(encoding="utf-8").split())
                problems[name] = f"wrote {len(text)} characters: {text[:MAX_SHOWN_CHARS]}"
            else:
                # A timeout leaves no file either, only this message means the page came back empty
                problems[name] = "" if "conversion returned no content" in result else result
    return problems


def main() -> None:
    problems = run(sys.argv[1] if len(sys.argv) > 1 else _prompt_for_local_model())
    for name, problem in problems.items():
        print(f"FAIL {name}\n  {problem}" if problem else f"PASS {name}")
    sys.exit(1 if any(problems.values()) else 0)


if __name__ == "__main__":
    main()
