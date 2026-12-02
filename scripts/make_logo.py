"""Build the start-screen logos: the Henkel logo above the assistant's name.

Chainlit shows `public/logo_light.png` / `public/logo_dark.png` at the top of
the empty chat screen, at a fixed width (widened to 300 px in
`public/custom.css`). A logo alone doesn't say what the app is, so these
images add the name below it, in dark text for the light theme and white text
for the dark theme. Stacking them keeps the image narrow, so both stay large
at that width (side by side, the name would shrink to a few pixels).

    uv run python -m scripts.make_logo

The source logo is `assets/henkel_logo.png`. The text font is Segoe UI Bold
(Windows); pass another TrueType font with --font on other systems.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SOURCE_LOGO = Path("assets/henkel_logo.png")
OUTPUT_DIR = Path("public")
NAME = "iPhone Guide Assistant"
DEFAULT_FONT = Path("C:/Windows/Fonts/segoeuib.ttf")

LOGO_HEIGHT = 300  # px, at source resolution; the browser scales it down
FONT_SIZE = 96
GAP = 44  # between the logo and the name
PADDING = 8  # around the whole image, so nothing touches the edge
# Text colour per theme, matching the theme's foreground (public/theme.json).
TEXT_COLOURS = {"light": (23, 23, 23, 255), "dark": (255, 255, 255, 255)}


def build(theme: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    """Henkel logo, centred above the name, on a transparent background."""
    logo = Image.open(SOURCE_LOGO).convert("RGBA")
    logo = logo.crop(logo.getbbox())  # drop the transparent margin
    logo = logo.resize(
        (round(logo.width * LOGO_HEIGHT / logo.height), LOGO_HEIGHT), Image.LANCZOS
    )
    left, top, right, bottom = font.getbbox(NAME)
    text_width, text_height = right - left, bottom - top

    width = max(logo.width, text_width) + 2 * PADDING
    height = LOGO_HEIGHT + GAP + text_height + 2 * PADDING
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    image.alpha_composite(logo, ((width - logo.width) // 2, PADDING))

    text_x = (width - text_width) // 2 - left
    text_y = PADDING + LOGO_HEIGHT + GAP - top
    ImageDraw.Draw(image).text(
        (text_x, text_y), NAME, font=font, fill=TEXT_COLOURS[theme]
    )
    return image


def main(font_path: Path) -> None:
    font = ImageFont.truetype(str(font_path), FONT_SIZE)
    for theme in TEXT_COLOURS:
        path = OUTPUT_DIR / f"logo_{theme}.png"
        image = build(theme, font)
        image.save(path, optimize=True)
        print(f"wrote {path} ({image.width}x{image.height})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    main(parser.parse_args().font)
