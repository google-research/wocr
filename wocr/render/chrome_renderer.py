# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Renders a chunk to a single-page PNG via headless Chrome.

Chrome handles bidi, Indic reordering and CJK line-breaking through HarfBuzz
natively, with no per-script patching.  Chrome prints the HTML to PDF and
`pdftoppm` rasterises it, so the pixels depend on the embedded font outlines
and Poppler, not on the screen font-rendering settings of the host.

Two hard gates run on every page, because both failure modes are silent:

  * the PDF must be exactly one page.  The chunk budget is sized so this always
    holds; the assertion is there to catch the case where it does not.
  * no character of the ground truth may be missing from the font.  A .notdef
    renders as a blank or a tofu box while the ground truth still claims the
    character is there -- which is direct supervision for hallucination.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import tempfile
from typing import Sequence
import unicodedata

from wocr.render import fonts
from wocr.render import languages

_CHROME_CANDIDATES = (
    'google-chrome',
    'google-chrome-stable',
    'chromium',
    'chromium-browser',
)


def chrome_binary() -> str:
  """Returns the Chrome executable: `$WOCR_CHROME`, else the first on PATH."""
  env = os.environ.get('WOCR_CHROME')
  if env:
    return env
  for name in _CHROME_CANDIDATES:
    path = shutil.which(name)
    if path:
      return path
  raise RenderError(
      'No Chrome/Chromium executable found; set WOCR_CHROME to its path.'
  )

_PAGE_TEMPLATE = """<!doctype html>
<html lang="{html_lang}" dir="{direction}">
<head>
<meta charset="utf-8">
<style>
  @page {{
    size: {page_w}mm {page_h}mm;
    margin: {margin}mm;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #ffffff; }}
  body {{
    font-family: "{font_family}", {fallback_css}, sans-serif;
    font-size: {size_pt}pt;
    line-height: {line_height};
    color: #000000;
    text-align: justify;
    font-kerning: normal;
    font-variant-ligatures: common-ligatures;
    -webkit-font-smoothing: antialiased;
  }}
  .content-flow {{
    column-count: {num_columns};
    column-gap: 1.8em;
    column-fill: balance;
  }}
  p {{ margin-bottom: 0.55em; orphans: 2; widows: 2; }}
  p:last-child {{ margin-bottom: 0; }}
  h1 {{
    font-size: 1.28em;
    font-weight: 700;
    line-height: 1.22;
    margin-top: 0.45em;
    margin-bottom: 0.3em;
    text-align: start;
    break-after: avoid;
    break-inside: avoid;
  }}
  h2 {{
    font-size: 1.12em;
    font-weight: 700;
    line-height: 1.22;
    margin-top: 0.4em;
    margin-bottom: 0.25em;
    text-align: start;
    break-after: avoid;
    break-inside: avoid;
  }}
  h1:first-child, h2:first-child {{ margin-top: 0; }}
  ul, ol {{
    margin: 0.35em 0 0.55em 0;
    padding-inline-start: 1.45em;
    text-align: start;
  }}
  li {{
    margin-bottom: 0.2em;
    orphans: 2;
    widows: 2;
  }}
  li:last-child {{ margin-bottom: 0; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 0.5em 0 0.65em 0;
    font-size: 0.9em;
    line-height: 1.2;
    break-inside: avoid;
    table-layout: fixed;
    word-wrap: break-word;
    overflow-wrap: break-word;
  }}
  th, td {{
    padding: 0.25em 0.35em;
    text-align: center;
    vertical-align: middle;
  }}
  th {{ font-weight: 700; }}
  table.grid th, table.grid td {{
    border: 0.75pt solid #000000;
  }}
  table.booktabs {{
    border-top: 1.2pt solid #000000;
    border-bottom: 1.2pt solid #000000;
  }}
  table.booktabs thead th {{
    border-bottom: 0.75pt solid #000000;
  }}
</style>
</head>
<body>
<div class="content-flow">
{body_html}
</div>
</body>
</html>
"""


class RenderError(RuntimeError):
  """A page failed one of the hard gates."""


class PageOverflowError(RenderError):
  """The chunk did not fit on a single page."""


class MissingGlyphError(RenderError):
  """The font cannot render a character that appears in the ground truth."""


def build_html(
    paragraphs: Sequence[str],
    lang: languages.LangSpec,
    layout: dict | None = None,
    blocks_html: Sequence[str] | None = None,
) -> str:
  """Builds the page HTML for one chunk in one language."""
  if blocks_html is not None:
    body = '\n'.join(b for b in blocks_html if b.strip())
  else:
    body = '\n'.join(
        f'<p>{html.escape(p)}</p>' for p in paragraphs if p.strip()
    )

  page_w = layout['page_w_mm'] if layout else languages.PAGE_W_MM
  page_h = layout['page_h_mm'] if layout else languages.PAGE_H_MM
  margin = layout['margin_mm'] if layout else languages.MARGIN_MM
  size_pt = layout['body_size_pt'] if layout else languages.BODY_SIZE_PT
  line_height = layout['line_height'] if layout else languages.LINE_HEIGHT
  num_columns = layout['num_columns'] if layout else 1

  return _PAGE_TEMPLATE.format(
      html_lang=lang.code.replace('_', '-'),
      direction=lang.direction,
      page_w=page_w,
      page_h=page_h,
      margin=margin,
      font_family=lang.font_family,
      fallback_css=languages.FALLBACK_CSS,
      size_pt=size_pt,
      line_height=line_height,
      num_columns=num_columns,
      body_html=body,
  )


def check_glyph_coverage(text: str, lang: languages.LangSpec) -> None:
  """Raises if any character in `text` is absent from the font cascade.

  Checks the language's own family first, then the fallback families that the
  CSS cascade would reach for.  Whitespace, control characters, and zero-width
  format characters (Cf) are exempt -- they are never drawn as visible glyphs.

  Raises:
    MissingGlyphError: Listing the offending characters.
  """
  from fontTools.ttLib import TTFont

  covered: set[int] = set()
  for family in (lang.font_family, *languages.FALLBACK_FAMILIES):
    try:
      font = TTFont(
          fonts.resolve_font_path(family, lang.font_profile),
          fontNumber=0,
          lazy=True,
      )
      covered |= set(font.getBestCmap().keys())
      font.close()
    except Exception:  # pylint: disable=broad-except
      # A family that cannot be opened contributes nothing; if the union ends
      # up missing a character we report it below anyway.
      continue

  missing = {
      ch
      for ch in set(text)
      if not ch.isspace()
      and ord(ch) > 0x20
      and unicodedata.category(ch) != 'Cf'
      and ord(ch) not in covered
  }
  if missing:
    shown = ', '.join(f'U+{ord(c):04X} {c!r}' for c in sorted(missing)[:8])
    raise MissingGlyphError(
        f'{lang.code}/{lang.font_family} cannot render {len(missing)} '
        f'character(s): {shown}'
    )


def _page_count(pdf_path: str) -> int:
  out = subprocess.run(
      ['pdfinfo', pdf_path], capture_output=True, text=True, check=True
  ).stdout
  match = re.search(r'Pages:\s+(\d+)', out)
  if not match:
    raise RenderError(f'pdfinfo reported no page count for {pdf_path}')
  return int(match.group(1))


def render_page(
    paragraphs: Sequence[str],
    lang: languages.LangSpec,
    out_png: str,
    dpi: int = languages.DPI,
    check_glyphs: bool = True,
    layout: dict | None = None,
    blocks_html: Sequence[str] | None = None,
    check_text: str | None = None,
) -> str:
  """Renders one chunk in one language to a single-page PNG.

  Args:
    paragraphs: The chunk's text, one string per WMT24++ segment.
    lang: Which language and typeface to render in.
    out_png: Destination path.  Parent directory is created.
    dpi: Rasterisation resolution.
    check_glyphs: Whether to run the .notdef gate.
    layout: Optional chunk layout dict (`page_w_mm`, `page_h_mm`, `margin_mm`,
      `body_size_pt`, `num_columns`, etc.).
    blocks_html: Optional pre-rendered HTML blocks (`<h1>`, `<ul>`, `<table>`,
      `<p>`).
    check_text: Optional plain text of all rendered blocks for glyph coverage
      checking.

  Returns:
    `out_png`.

  Raises:
    MissingGlyphError: A ground-truth character is not in the font.
    PageOverflowError: The chunk did not fit on one page.
  """
  text = check_text if check_text is not None else '\n\n'.join(paragraphs)
  if check_glyphs:
    check_glyph_coverage(text, lang)

  if layout and 'dpi' in layout:
    dpi = int(layout['dpi'])

  os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)

  # Work in a local temporary directory: Chrome and pdftoppm do many small
  # reads and writes, which are slow on network filesystems.
  with tempfile.TemporaryDirectory(prefix='wmt_render_') as tmp:
    html_path = os.path.join(tmp, 'page.html')
    pdf_path = os.path.join(tmp, 'page.pdf')

    active_layout = dict(layout) if layout else None
    pages = 0
    for attempt in range(4):
      if attempt > 0 and active_layout is not None:
        active_layout['body_size_pt'] = max(
            7.0, round(active_layout['body_size_pt'] - 0.5, 1)
        )
      with open(html_path, 'w', encoding='utf-8') as f:
        f.write(
            build_html(
                paragraphs,
                lang,
                layout=active_layout,
                blocks_html=blocks_html,
            )
        )

      subprocess.run(
          [
              chrome_binary(),
              '--headless',
              '--disable-gpu',
              '--no-sandbox',
              '--no-pdf-header-footer',
              '--disable-dev-shm-usage',
              f'--print-to-pdf={pdf_path}',
              f'file://{html_path}',
          ],
          capture_output=True,
          check=True,
          cwd=tmp,
          timeout=120,
          env=fonts.fontconfig_env(lang.font_profile),
      )

      pages = _page_count(pdf_path)
      if pages == 1 or active_layout is None:
        break

    if pages != 1:
      raise PageOverflowError(
          f'{lang.code}: chunk rendered to {pages} pages, expected 1'
      )

    prefix = os.path.join(tmp, 'page_raster')
    subprocess.run(
        ['pdftoppm', '-png', '-r', str(dpi), '-singlefile', pdf_path, prefix],
        capture_output=True,
        check=True,
        timeout=120,
    )
    # shutil.move, not os.replace: the scratch dir is on tmpfs and the output
    # usually is not, and os.replace cannot cross a device boundary.
    shutil.move(prefix + '.png', out_png)

  return out_png
