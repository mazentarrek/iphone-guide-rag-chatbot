"""Build the test cases shown in the app, from the README.

The README's "What to try (test cases)" section is the single source of the
test cases. This script turns it into:

- `public/test-cases.json`: the data for the "Test cases" side panel in the
  chat (`public/elements/TestCases.jsx`), where each question has an "Ask"
  button that sends it into the chat. The app reads this file because the
  README itself is not part of the Docker image.
- `public/test-cases.html`: the same list as a standalone page, linked from
  the header next to "Readme", with a Copy button per question.

Run it after editing that README section:

    uv run python -m scripts.make_test_cases_page

`tests/test_test_cases_page.py` fails if the page is out of date.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

README = Path("README.md")
OUTPUT = Path("public/test-cases.html")
OUTPUT_DATA = Path("public/test-cases.json")
SECTION_START = "## What to try (test cases)"
SECTION_END = "\n---"

BOLD = re.compile(r"\*\*(.+?)\*\*")
CODE = re.compile(r"`([^`]+)`")
LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
GROUP_TITLE = re.compile(r"^\*\*(.+?)\*\*\s*(.*)$")  # "**Title** (note)"
# Separators inside an "Ask" cell that hold several messages to send.
BLANK_LINE = re.compile(r"\n\s*\n")  # separates Markdown blocks
LINK_TEXT = r"\1"  # replacement keeping only a link's text
MESSAGE_SEPARATORS = re.compile(r"\s+(?:→|/)\s+")


def _section(readme: str) -> str:
    """The README's test-case section, without its heading."""
    start = readme.index(SECTION_START) + len(SECTION_START)
    end = readme.index(SECTION_END, start)
    return readme[start:end].strip()


def _inline(text: str) -> str:
    """Escape for HTML, then render **bold** and `code`. Links keep their
    text only: README anchors don't exist on this page."""
    text = html.escape(LINK.sub(r"\1", text), quote=False)
    text = CODE.sub(r"<code>\1</code>", text)
    return BOLD.sub(r"<strong>\1</strong>", text)


def _copyable(cell: str) -> list[str]:
    """The messages in an "Ask" cell that can be pasted into the chat.

    A cell can hold a sequence ("A → B") or alternatives ("Hello / thanks"),
    one button each. Cells describing input rather than quoting it (they
    contain `code`, such as `?????`) get no button.
    """
    if "`" in cell:
        return []
    return [part.strip() for part in MESSAGE_SEPARATORS.split(cell) if part.strip()]


def _ask_cell(cell: str) -> str:
    messages = _copyable(cell)
    if not messages:
        return _inline(cell)
    chips = []
    for message in messages:
        text = html.escape(message, quote=False)
        value = html.escape(message, quote=True)
        chips.append(
            f'<span class="ask"><span class="text">{text}</span>'
            f'<button type="button" class="copy" data-text="{value}">Copy</button>'
            "</span>"
        )
    return '<span class="then">→</span>'.join(chips) if "→" in cell else "".join(chips)


def _table(lines: list[str]) -> str:
    """A two-column Markdown table ("Ask/Try | Expected") as HTML."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in lines
        if not set(line.replace("|", "").strip()) <= {"-", ":"}  # skip |---|
    ]
    header, body = rows[0], rows[1:]
    is_ask = header[0] == "Ask"
    out = ["<table>", "<thead><tr>"]
    out += [f"<th>{_inline(cell)}</th>" for cell in header]
    out += ["</tr></thead>", "<tbody>"]
    for row in body:
        first = _ask_cell(row[0]) if is_ask else _inline(row[0])
        out.append(f"<tr><td>{first}</td><td>{_inline(row[1])}</td></tr>")
    out += ["</tbody>", "</table>"]
    return "\n".join(out)


def _body(section: str) -> str:
    """Convert the section's blocks (paragraphs, group titles, tables)."""
    parts = []
    for block in re.split(r"\n\s*\n", section):
        lines = [line for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        if lines[0].lstrip().startswith("|"):
            parts.append(_table(lines))
        elif title := GROUP_TITLE.match(" ".join(lines)):
            note = f' <span class="note">{_inline(title[2])}</span>' if title[2] else ""
            parts.append(f"<h2>{_inline(title[1])}{note}</h2>")
        else:
            parts.append(f"<p>{_inline(' '.join(line.strip() for line in lines))}</p>")
    return "\n".join(parts)


def extract_test_cases(readme: str) -> dict:
    """The section as data for the side panel: intro, groups of rows, outro.

    Cell text keeps its light Markdown (**bold**, `code`) for the panel to
    render; links keep their text only. Each row lists the messages that can
    be sent as they are (empty when the cell describes input instead).
    """
    data: dict = {"intro": "", "groups": [], "outro": ""}
    for block in BLANK_LINE.split(_section(readme)):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        text = LINK.sub(LINK_TEXT, " ".join(lines))
        if lines[0].startswith("|"):
            rows = [
                [cell.strip() for cell in line.strip("|").split("|")]
                for line in lines
                if not set(line.replace("|", "").strip()) <= {"-", ":"}
            ]
            is_ask = rows[0][0] == "Ask"  # "Try" rows describe actions
            data["groups"][-1]["rows"] = [
                {
                    "text": LINK.sub(LINK_TEXT, row[0]),
                    "messages": _copyable(row[0]) if is_ask else [],
                    "expected": LINK.sub(LINK_TEXT, row[1]),
                }
                for row in rows[1:]
            ]
        elif title := GROUP_TITLE.match(text):
            data["groups"].append({"title": title[1], "note": title[2], "rows": []})
        elif data["groups"]:
            data["outro"] = text
        else:
            data["intro"] = text
    return data


def build_page(readme: str) -> str:
    """The complete HTML page for the README's test-case section."""
    return PAGE.replace("{{BODY}}", _body(_section(readme)))


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test cases · iPhone Guide Assistant</title>
<!-- Generated from README.md by scripts/make_test_cases_page.py: edit the
     README's "What to try (test cases)" section, then rerun the script. -->
<style>
  :root {
    --bg: #ffffff; --fg: #171717; --muted: #616161; --line: #e0e0e0;
    --soft: #f5f5f5; --accent: #da1220; --accent-soft: #fdecee;
    color-scheme: light dark;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #171717; --fg: #f5f5f5; --muted: #a3a3a3; --line: #333;
            --soft: #212121; --accent: #ff4d57; --accent-soft: #3a1416; }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 15px/1.55 "Inter", "Segoe UI", Arial, sans-serif; }
  main { max-width: 980px; margin: 0 auto; padding: 32px 24px 64px; }
  header { display: flex; align-items: center; gap: 14px;
           border-bottom: 3px solid var(--accent); padding-bottom: 14px; }
  header h1 { margin: 0; font-size: 26px; }
  header p { margin: 2px 0 0; color: var(--muted); }
  h2 { margin: 34px 0 10px; font-size: 18px; }
  h2 .note { font-weight: 400; color: var(--muted); font-size: 15px; }
  p { color: var(--muted); }
  table { width: 100%; border-collapse: collapse; }
  th { text-align: left; font-size: 13px; text-transform: uppercase;
       letter-spacing: .04em; color: var(--muted); padding: 8px 10px;
       border-bottom: 2px solid var(--line); }
  td { padding: 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
  td:first-child { width: 46%; }
  tr:hover td { background: var(--soft); }
  code { background: var(--soft); padding: 1px 5px; border-radius: 4px;
         font-size: 13px; }
  strong { color: var(--fg); }
  .ask { display: inline-flex; align-items: center; gap: 8px; margin: 2px 6px 2px 0;
         padding: 4px 4px 4px 10px; border: 1px solid var(--line);
         border-radius: 8px; background: var(--bg); }
  .then { color: var(--accent); margin: 0 4px 0 -2px; font-weight: 700; }
  .copy { font: inherit; font-size: 12px; cursor: pointer; border: 0;
          border-radius: 6px; padding: 3px 9px; color: var(--accent);
          background: var(--accent-soft); }
  .copy:hover { filter: brightness(.95); }
  .copy.done { color: #fff; background: var(--accent); }
</style>
</head>
<body>
<main>
<header>
  <div>
    <h1>Test cases</h1>
    <p>Things to try in the iPhone Guide Assistant. Copy a question and paste it
    into the chat; keep this tab open while testing.</p>
  </div>
</header>
{{BODY}}
</main>
<script>
  document.addEventListener("click", async (event) => {
    const button = event.target.closest(".copy");
    if (!button) return;
    const text = button.dataset.text;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = Object.assign(document.createElement("textarea"), { value: text });
      document.body.append(area); area.select(); document.execCommand("copy"); area.remove();
    }
    button.textContent = "Copied"; button.classList.add("done");
    setTimeout(() => { button.textContent = "Copy"; button.classList.remove("done"); }, 1500);
  });
</script>
</body>
</html>
"""


def main() -> None:
    readme = README.read_text(encoding="utf-8")
    OUTPUT.write_text(build_page(readme), encoding="utf-8")
    OUTPUT_DATA.write_text(
        json.dumps(extract_test_cases(readme), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUTPUT} and {OUTPUT_DATA}")


if __name__ == "__main__":
    main()
