"""Build the header logos: the Henkel logo next to the assistant's name.

Chainlit shows `public/logo_light.png` / `public/logo_dark.png` in the header
and on the start screen. A logo alone doesn't say what the app is, so these
images add the name, in dark text for the light theme and white text for the
dark theme. Run once after changing the name or the source logo:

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

HEIGHT = 200  # px; Chainlit scales the image down to the header height
LOGO_HEIGHT = 160
FONT_SIZE = 84
GAP = 40  # between logo, divider and text
DIVIDER = (2, 120)  # width, height
# Text colours per theme, matching the theme's foreground (public/theme.json).
THEMES = {
    "light": {"text": (23, 23, 23, 255), "divider": (212, 212, 212, 255)},
    "dark": {"text": (255, 255, 255, 255), "divider": (82, 82, 82, 255)},
}


def build(theme: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    """Henkel logo | divider | name, on a transparent background."""
    logo = Image.open(SOURCE_LOGO).convert("RGBA")
    logo = logo.crop(logo.getbbox())  # drop the transparent margin
    logo = logo.resize(
        (round(logo.width * LOGO_HEIGHT / logo.height), LOGO_HEIGHT), Image.LANCZOS
    )
    left, top, right, bottom = font.getbbox(NAME)
    text_width, text_height = right - left, bottom - top

    width = logo.width + GAP + DIVIDER[0] + GAP + text_width
    image = Image.new("RGBA", (width, HEIGHT), (0, 0, 0, 0))
    image.alpha_composite(logo, (0, (HEIGHT - LOGO_HEIGHT) // 2))

    draw = ImageDraw.Draw(image)
    divider_x = logo.width + GAP
    divider_y = (HEIGHT - DIVIDER[1]) // 2
    draw.rectangle(
        (divider_x, divider_y, divider_x + DIVIDER[0] - 1, divider_y + DIVIDER[1]),
        fill=THEMES[theme]["divider"],
    )
    text_x = divider_x + DIVIDER[0] + GAP - left
    text_y = (HEIGHT - text_height) // 2 - top
    draw.text((text_x, text_y), NAME, font=font, fill=THEMES[theme]["text"])
    return image


def main(font_path: Path) -> None:
    font = ImageFont.truetype(str(font_path), FONT_SIZE)
    for theme in THEMES:
        path = OUTPUT_DIR / f"logo_{theme}.png"
        image = build(theme, font)
        image.save(path, optimize=True)
        print(f"wrote {path} ({image.width}x{image.height})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT)
    main(parser.parse_args().font)
