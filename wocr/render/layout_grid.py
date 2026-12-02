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

"""Assigns deterministic page geometry and block plans per chunk.

Every language on a given chunk receives the identical page dimensions,
margins, orientation, column count (1 or 2), body point size, and block plan.
Layout variation therefore cancels inside the chunk-paired cross-language
deltas while adding realistic diversity in sheet size, multi-column flow, and
structural elements (headings, lists, tables).
"""

from __future__ import annotations

import collections
import hashlib
import random
from typing import Any, Sequence

from wocr.render import languages
from wocr.render import wmt_blocks

# Sheet sizes (width_mm, height_mm) in portrait orientation.
PAGE_DIMENSIONS: dict[str, tuple[float, float]] = {
    'a4': (210.0, 297.0),
    'letter': (216.0, 279.0),
    'b5': (176.0, 250.0),
    'a5': (148.0, 210.0),
}

LAYOUT_SALT = 'wmt_page_eval/layouts/2026-09'


def _stable_seed(*parts: str) -> int:
  digest = hashlib.sha256(
      (LAYOUT_SALT + '|' + '|'.join(parts)).encode('utf-8')
  ).digest()
  return int.from_bytes(digest[:4], 'big')


def page_capacity_em(
    page_w_mm: float,
    page_h_mm: float,
    margin_mm: float,
    body_size_pt: float,
    line_height: float = languages.LINE_HEIGHT,
    num_columns: int = 1,
) -> float:
  """Returns the single-page text capacity in em for the given geometry."""
  mm_to_pt = 72.0 / 25.4
  col_gap_em = 1.8 if num_columns > 1 else 0.0
  printable_w_pt = max(36.0, (page_w_mm - 2.0 * margin_mm) * mm_to_pt)
  printable_h_pt = max(36.0, (page_h_mm - 2.0 * margin_mm) * mm_to_pt)

  total_w_em = printable_w_pt / body_size_pt
  usable_w_em = max(10.0, total_w_em - col_gap_em * (num_columns - 1))
  lines_per_col = max(1, int(printable_h_pt / (body_size_pt * line_height)))

  # 0.88 accounts for ragged last lines; 2-column layout loses ~6% to column
  # balancing and widows/orphans.
  fill_factor = 0.88 if num_columns == 1 else 0.82
  return usable_w_em * lines_per_col * fill_factor


def _block_overhead_factor(
    plan: wmt_blocks.BlockPlan, num_columns: int
) -> float:
  """Multiplier for how much vertical space a block plan needs vs plain prose."""
  factor = 1.08 if num_columns == 1 else 1.18
  for spec in plan.specs:
    if spec.block_type == 'heading':
      factor += 0.06
    elif spec.block_type == 'list':
      factor += 0.10
    elif spec.block_type == 'table':
      # A table plus its source paragraph takes extra vertical height.
      factor += 0.28 + 0.04 * spec.rows
  return factor


def build_layout_schedule(n_chunks: int) -> list[dict[str, Any]]:
  """Builds a stratified schedule of `(page_size, landscape, num_columns, style)`."""
  # Target mix:
  #   page_size: a4 (50%), letter (20%), b5 (15%), a5 (15%)
  #   style: plain (35%), mixed (65%)
  #   num_columns: 1 col (67%), 2 cols (33%)
  #   landscape: ~12%
  archetypes = [
      # (page_size, landscape, num_columns, style, weight)
      ('a4', False, 1, 'mixed', 18),
      ('a4', False, 1, 'plain', 11),
      ('a4', False, 2, 'mixed', 10),
      ('a4', False, 2, 'plain', 5),
      ('a4', True, 2, 'mixed', 4),
      ('a4', True, 1, 'plain', 2),
      ('letter', False, 1, 'mixed', 8),
      ('letter', False, 1, 'plain', 4),
      ('letter', False, 2, 'mixed', 5),
      ('letter', True, 2, 'mixed', 3),
      ('b5', False, 1, 'mixed', 7),
      ('b5', False, 1, 'plain', 4),
      ('b5', False, 2, 'mixed', 3),
      ('b5', True, 2, 'plain', 1),
      ('a5', False, 1, 'mixed', 8),
      ('a5', False, 1, 'plain', 5),
      ('a5', False, 2, 'mixed', 2),
  ]
  total_w = sum(w for *_, w in archetypes)
  schedule: list[dict[str, Any]] = []
  for page_size, landscape, num_cols, style, w in archetypes:
    count = round(n_chunks * w / total_w)
    for _ in range(count):
      schedule.append({
          'page_size': page_size,
          'landscape': landscape,
          'num_columns': num_cols,
          'style': style,
      })

  while len(schedule) < n_chunks:
    schedule.append({
        'page_size': 'a4',
        'landscape': False,
        'num_columns': 1,
        'style': 'mixed',
    })
  schedule = schedule[:n_chunks]

  random.Random(_stable_seed('layout_schedule', str(n_chunks))).shuffle(
      schedule
  )
  return schedule


def assign_layouts(chunks: Sequence[Any]) -> None:
  """Attaches a deterministic `layout` dict and `block_plan` to each chunk."""
  ordered = sorted(chunks, key=lambda c: c.chunk_id)
  schedule = build_layout_schedule(len(ordered))

  for chunk, entry in zip(ordered, schedule):
    rng = random.Random(_stable_seed('chunk_layout', chunk.chunk_id))
    page_size = entry['page_size']
    landscape = entry['landscape']
    num_columns = entry['num_columns']
    style = entry['style']

    pw, ph = PAGE_DIMENSIONS[page_size]
    if landscape:
      pw, ph = ph, pw

    # Initial point size and margin draw.
    if page_size == 'a5':
      body_pt = rng.choice([8.0, 8.5, 9.0])
      margin_mm = float(rng.randint(10, 14))
    elif page_size == 'b5':
      body_pt = rng.choice([8.5, 9.0, 9.5, 10.0])
      margin_mm = float(rng.randint(12, 16))
    else:
      body_pt = rng.choice([9.0, 9.5, 10.0, 10.5, 11.0])
      margin_mm = float(rng.randint(14, 22))

    block_plan = wmt_blocks.build_block_plan(
        chunk.chunk_id,
        n_segments=len(chunk.segment_ids),
        style=style,
        num_columns=num_columns,
    )

    # Ensure the widest language (ta_IN, 1.64x English advance) plus block
    # overhead stays safely within a single page (< 62% of nominal capacity).
    widest_em = (
        chunk.en_em_advance
        * languages.WIDEST.advance_vs_en
        * _block_overhead_factor(block_plan, num_columns)
    )
    while body_pt > 7.5:
      cap = page_capacity_em(
          pw, ph, margin_mm, body_pt, languages.LINE_HEIGHT, num_columns
      )
      if widest_em <= 0.62 * cap:
        break
      body_pt = round(body_pt - 0.5, 1)
      if margin_mm > 10.0:
        margin_mm = max(10.0, margin_mm - 1.5)

    cap_em = page_capacity_em(
        pw, ph, margin_mm, body_pt, languages.LINE_HEIGHT, num_columns
    )
    chunk.layout = {
        'page_size': page_size,
        'landscape': landscape,
        'page_w_mm': pw,
        'page_h_mm': ph,
        'margin_mm': margin_mm,
        'num_columns': num_columns,
        'body_size_pt': body_pt,
        'line_height': languages.LINE_HEIGHT,
        'dpi': languages.DPI,
        'style': style,
        'page_capacity_em': round(cap_em, 1),
        'block_plan': block_plan.as_dict(),
    }
    chunk.block_plan = block_plan


def summarise(chunks: Sequence[Any]) -> str:
  """Renders a breakdown of page sizes, columns, and block types."""
  by_size = collections.Counter(
      f'{c.layout["page_size"]}{"_land" if c.layout["landscape"] else ""}'
      for c in chunks
  )
  by_cols = collections.Counter(c.layout['num_columns'] for c in chunks)
  by_style = collections.Counter(c.layout['style'] for c in chunks)
  has_block = collections.Counter()
  for c in chunks:
    btypes = set(c.layout['block_plan']['block_types'])
    for bt in btypes:
      has_block[bt] += 1

  lines = ['Layout & block distribution across chunks:']
  lines.append(
      '  page_size: '
      + ', '.join(f'{k}={v}' for k, v in sorted(by_size.items()))
  )
  lines.append(
      '  columns:   '
      + ', '.join(f'{k}col={v}' for k, v in sorted(by_cols.items()))
  )
  lines.append(
      '  style:     '
      + ', '.join(f'{k}={v}' for k, v in sorted(by_style.items()))
  )
  lines.append(
      '  chunks with block type: '
      + ', '.join(f'{k}={v}' for k, v in sorted(has_block.items()))
  )
  return '\n'.join(lines)
