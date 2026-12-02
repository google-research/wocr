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

"""Content-parallel block generators for the WMT24++ page-level OCR eval.

Block generation is split into two steps:

  1. `build_block_plan(chunk_id, n_segments, style, num_columns)` builds a
     language-independent `BlockPlan` keyed purely on `chunk_id`.  Every
     language on `chunk_0042` therefore receives the identical sequence of
     block types, heading levels, list lengths, and table dimensions.
  2. `realize_blocks(paragraphs, lang_code, plan)` populates that plan using
     the target language's WMT24++ segments.  Every list has the exact planned
     item count and every table has the exact planned `(rows, cols)` shape in
     all languages, with zero English fallback tokens (`Col 1`, `data`)
     contaminating non-Latin scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import html
import random
import re
from typing import Any, Sequence

from wocr.render import languages
import regex


def _word_spaced(lang_code: str) -> bool:
  """Whether spaces separate words (see `languages.ScriptSpec.word_spaced`)."""
  return languages.BY_CODE[lang_code].word_spaced


# Thai (เ, แ, โ, ใ, ไ) and Lao (ເ, ແ, ໂ, ໃ, ໄ) leading vowels visually and
# logically attach to the following consonant; never split immediately after
# one.
_THAI_LEADING_VOWELS = frozenset(
    '\u0e40\u0e41\u0e42\u0e43\u0e44\u0ec0\u0ec1\u0ec2\u0ec3\u0ec4'
)

# Sentence and clause delimiters across Latin, Cyrillic, Greek, Arabic, Hebrew,
# Devanagari, Tamil, Thai, CJK, Armenian (։), Ethiopic (። ፤), Burmese (။ ၊)
# and Khmer (។ ៕).
_CLAUSE_SPLIT = re.compile(
    r'(?<=[.!?;:\u061f\u061b\u0964\u0965\u3002\uff01\uff1f\uff1b'
    r'\u0589\u1362\u1364\u104a\u104b\u17d4\u17d5])\s*'
)


def _stable_rng(salt: str, *parts: str) -> random.Random:
  digest = hashlib.sha256(
      (salt + '|' + '|'.join(parts)).encode('utf-8')
  ).digest()
  return random.Random(int.from_bytes(digest[:8], 'big'))


@dataclass(frozen=True)
class BlockSpec:
  """Language-independent specification for a single structural block."""

  block_type: str  # 'paragraph' | 'heading' | 'list' | 'table'
  unit_index: int  # Which logical text unit this block draws from
  # Heading fields
  level: int = 1
  number: str | None = None
  # List fields
  n_items: int = 3
  ordered: bool = False
  # Table fields
  rows: int = 3
  cols: int = 3
  table_style: str = 'grid'  # 'grid' | 'booktabs'
  numeric_cols: tuple[bool, ...] = ()
  table_seed: int = 0


@dataclass(frozen=True)
class BlockPlan:
  """Complete block blueprint for one chunk, shared across all languages."""

  style: str  # 'plain' | 'mixed'
  target_units: int
  numbered_headings: bool
  specs: tuple[BlockSpec, ...]

  def as_dict(self) -> dict[str, Any]:
    return {
        'style': self.style,
        'target_units': self.target_units,
        'numbered_headings': self.numbered_headings,
        'block_types': [s.block_type for s in self.specs],
    }


@dataclass(frozen=True)
class RenderedBlock:
  """A realized block in one language, emitting both HTML and Markdown GT."""

  block_type: str
  html: str
  markdown: str
  plain_text: str


def build_block_plan(
    chunk_id: str,
    n_segments: int,
    style: str,
    num_columns: int,
) -> BlockPlan:
  """Deterministically constructs the block plan for `chunk_id`."""
  rng = _stable_rng('wmt_block_plan/2026-09', chunk_id)
  target_units = max(n_segments, 4 if style == 'mixed' else 3)
  target_units = min(target_units, 7)
  numbered_headings = rng.random() < 0.5

  raw_specs: list[dict[str, Any]] = []

  if style == 'plain':
    heading_units = {0} if rng.random() < 0.7 else set()
    if target_units >= 4 and rng.random() < 0.45:
      heading_units.add(rng.randint(1, target_units - 1))
    for u in range(target_units):
      if u in heading_units:
        raw_specs.append({
            'block_type': 'heading',
            'unit_index': u,
            'level': 1 if u == 0 else rng.choice([1, 2]),
        })
      raw_specs.append({'block_type': 'paragraph', 'unit_index': u})
  else:
    mode = rng.choices(
        ['list_and_table', 'list_only', 'table_only'],
        weights=[35, 33, 32],
        k=1,
    )[0]
    unit_indices = list(range(target_units))
    structured_assignments: dict[int, str] = {}

    if mode == 'list_and_table' and target_units >= 3:
      chosen = rng.sample(unit_indices, 2)
      structured_assignments[chosen[0]] = 'list'
      structured_assignments[chosen[1]] = 'table'
    elif mode in ('list_only', 'list_and_table'):
      structured_assignments[rng.choice(unit_indices)] = 'list'
    else:
      structured_assignments[rng.choice(unit_indices)] = 'table'

    heading_units = (
        {0} if rng.random() < 0.75 else {rng.randint(0, target_units - 1)}
    )
    max_table_cols = 3 if num_columns >= 2 else 4

    for u in range(target_units):
      if u in heading_units:
        raw_specs.append({
            'block_type': 'heading',
            'unit_index': u,
            'level': 1 if u == 0 else rng.choice([1, 2]),
        })
      assigned = structured_assignments.get(u, 'paragraph')
      if assigned == 'list':
        raw_specs.append({
            'block_type': 'list',
            'unit_index': u,
            'n_items': rng.randint(3, 5),
            'ordered': rng.random() < 0.45,
        })
      elif assigned == 'table':
        cols = rng.randint(2, max_table_cols)
        rows = rng.randint(2, 4)
        num_flags = [False] + [rng.random() < 0.55 for _ in range(cols - 1)]
        raw_specs.append({
            'block_type': 'table',
            'unit_index': u,
            'rows': rows,
            'cols': cols,
            'table_style': rng.choice(['grid', 'booktabs']),
            'numeric_cols': tuple(num_flags),
            'table_seed': rng.getrandbits(32),
        })
        raw_specs.append({'block_type': 'paragraph', 'unit_index': u})
      else:
        raw_specs.append({'block_type': 'paragraph', 'unit_index': u})

  major = 0
  minor = 0
  final_specs: list[BlockSpec] = []
  for item in raw_specs:
    num_str = None
    if item['block_type'] == 'heading' and numbered_headings:
      if item['level'] == 1:
        major += 1
        minor = 0
        num_str = str(major)
      else:
        if major == 0:
          major = 1
        minor += 1
        num_str = f'{major}.{minor}'
    final_specs.append(BlockSpec(**item, number=num_str))

  return BlockPlan(
      style=style,
      target_units=target_units,
      numbered_headings=numbered_headings,
      specs=tuple(final_specs),
  )


def _safe_cluster_split(clusters: list[str], idx: int) -> int:
  """Adjusts a split index so it never cuts immediately after a Thai vowel."""
  while 0 < idx < len(clusters) and clusters[idx - 1] in _THAI_LEADING_VOWELS:
    idx += 1
  return idx


def _split_into_k_parts(text: str, k: int, lang_code: str) -> list[str]:
  """Deterministically partitions `text` into `k` non-empty parts in order."""
  text = text.strip()
  if not text:
    return ['—'] * k
  if k <= 1:
    return [text]

  # 1. Try clause/sentence splitting first.
  clauses = [c.strip() for c in _CLAUSE_SPLIT.split(text) if c.strip()]
  if len(clauses) >= k:
    out: list[str] = []
    n = len(clauses)
    for i in range(k):
      lo = (i * n) // k
      hi = ((i + 1) * n) // k
      joiner = ' ' if _word_spaced(lang_code) else ''
      out.append(joiner.join(clauses[lo:hi]).strip())
    if all(out):
      return out

  # 2. Try whitespace words (also works for Thai phrases when space-delimited).
  words = text.split()
  if len(words) >= k * 2 or (_word_spaced(lang_code) and len(words) >= k):
    out = []
    n = len(words)
    for i in range(k):
      lo = (i * n) // k
      hi = ((i + 1) * n) // k
      out.append(' '.join(words[lo:hi]).strip())
    if all(out):
      return out

  # 3. Fallback: partition extended grapheme clusters (\X), respecting Thai
  # leading vowels.
  clusters = regex.findall(r'\X', text)
  if len(clusters) < k:
    return [text] + [clusters[-1] if clusters else '—'] * (k - 1)
  out = []
  n = len(clusters)
  prev = 0
  for i in range(k):
    nxt = n if i == k - 1 else _safe_cluster_split(clusters, ((i + 1) * n) // k)
    nxt = max(prev + 1, min(n, nxt))
    out.append(
        ''.join(clusters[prev:nxt]).strip() or clusters[min(prev, n - 1)]
    )
    prev = nxt
  return out


def _expand_to_units(
    paragraphs: Sequence[str], target_units: int, lang_code: str
) -> list[str]:
  """Expands or merges `paragraphs` into `target_units` non-empty strings."""
  clean = [p.strip() for p in paragraphs if p.strip()]
  if not clean:
    return ['—'] * target_units

  while len(clean) < target_units:
    longest_idx = max(range(len(clean)), key=lambda i: len(clean[i]))
    halves = _split_into_k_parts(clean[longest_idx], 2, lang_code)
    if len(halves) == 2 and halves[0] != halves[1]:
      clean = clean[:longest_idx] + halves + clean[longest_idx + 1 :]
    else:
      break

  if len(clean) > target_units:
    merged: list[str] = []
    n = len(clean)
    joiner = ' ' if _word_spaced(lang_code) else ''
    for i in range(target_units):
      lo = (i * n) // target_units
      hi = ((i + 1) * n) // target_units
      merged.append(joiner.join(clean[lo:hi]).strip())
    clean = merged

  while len(clean) < target_units:
    clean.append(clean[-1])
  return clean


def _split_heading_from_unit(unit_text: str, lang_code: str) -> tuple[str, str]:
  """Splits `unit_text` into `(heading_phrase, remaining_body)`.

  If `unit_text` is already a short title (e.g. a 2-5 word segment in WMT24++),
  `remaining_body` is returned empty so the title is not emitted a second time
  as a duplicate paragraph directly beneath the heading.
  """
  unit_text = unit_text.strip()
  clusters = regex.findall(r'\X', unit_text)
  if not _word_spaced(lang_code):
    if len(clusters) <= 18:
      return unit_text.rstrip('.,;!?。！？।؟:：-— '), ''
    take = _safe_cluster_split(clusters, min(12, max(6, len(clusters) // 5)))
    head = ''.join(clusters[:take]).strip().rstrip('.,;!?。！？।؟:：-— ')
    rest = ''.join(clusters[take:]).strip().lstrip('.,;!?。！？।؟:：-— ')
    return (head or unit_text[:8]), rest
  else:
    words = unit_text.split()
    if len(words) <= 7:
      return unit_text.rstrip('.,;!?。！？।؟:：-— '), ''
    take = min(5, max(3, len(words) // 5))
    head = ' '.join(words[:take]).strip().rstrip('.,;!?。！？।؟:：-— ')
    rest = ' '.join(words[take:]).strip()
    return (head or words[0]), rest


def _extract_table_and_remainder(
    unit_text: str, lang_code: str, needed: int
) -> tuple[list[str], str]:
  """Extracts `needed` short tokens for table cells and returns remaining text."""
  tokens: list[str] = []
  remainder = ''
  if not _word_spaced(lang_code):
    clusters = [
        c
        for c in regex.findall(r'\X', unit_text)
        if not c.isspace() and c not in '.,;!?。！？।؟"“”\'()[]{}'
    ]
    pos = 0
    step = languages.BY_CODE[lang_code].script_spec.cell_clusters
    while pos < len(clusters) and len(tokens) < needed:
      nxt = _safe_cluster_split(clusters, min(len(clusters), pos + step))
      tok = ''.join(clusters[pos:nxt]).strip()
      if tok:
        tokens.append(tok)
      pos = nxt
    if pos < len(clusters):
      remainder = ''.join(clusters[pos:]).strip()
  else:
    words = unit_text.split()
    pos = 0
    while pos < len(words) and len(tokens) < needed:
      cleaned = words[pos].strip('.,;!?।؟"“”\'()[]{}')
      if cleaned:
        tokens.append(cleaned[:18])
      pos += 1
    if pos < len(words):
      remainder = ' '.join(words[pos:]).strip()

  if not tokens:
    tokens = [unit_text[:8].strip() or '—']

  out: list[str] = [tokens[i % len(tokens)] for i in range(needed)]
  return out, remainder


def realize_blocks(
    paragraphs: Sequence[str],
    lang_code: str,
    plan: BlockPlan,
) -> list[RenderedBlock]:
  """Realizes `plan` using `paragraphs` in `lang_code`."""
  units = _expand_to_units(paragraphs, plan.target_units, lang_code)
  rendered: list[RenderedBlock] = []

  # Track per-unit remaining text after a heading or table consumes the prefix
  # of that unit, preventing duplicate headings/paragraphs.
  unit_remainders: dict[int, str] = {i: units[i] for i in range(len(units))}

  for spec in plan.specs:
    u_idx = min(spec.unit_index, len(units) - 1)
    unit = unit_remainders.get(u_idx, '').strip()

    if spec.block_type == 'heading':
      if not unit:
        unit = units[u_idx]
      h_text, rest = _split_heading_from_unit(unit, lang_code)
      unit_remainders[u_idx] = rest
      prefix_num = f'{spec.number} ' if spec.number else ''
      full_heading = f'{prefix_num}{h_text}'
      tag = 'h1' if spec.level == 1 else 'h2'
      md_hashes = '##' if spec.level == 1 else '###'
      rendered.append(
          RenderedBlock(
              block_type='heading',
              html=f'<{tag}>{html.escape(full_heading)}</{tag}>',
              markdown=f'{md_hashes} {full_heading}',
              plain_text=full_heading,
          )
      )

    elif spec.block_type == 'paragraph':
      if not unit:
        # Entire short unit was already emitted as a heading or table.
        continue
      esc = html.escape(unit)
      rendered.append(
          RenderedBlock(
              block_type='paragraph',
              html=f'<p>{esc}</p>',
              markdown=unit,
              plain_text=unit,
          )
      )
      unit_remainders[u_idx] = ''

    elif spec.block_type == 'list':
      if not unit:
        unit = units[u_idx]
      items = _split_into_k_parts(unit, spec.n_items, lang_code)
      tag = 'ol' if spec.ordered else 'ul'
      li_html = '\n'.join(f'  <li>{html.escape(it)}</li>' for it in items)
      html_str = f'<{tag}>\n{li_html}\n</{tag}>'
      md_lines = [
          f'{i + 1}. {it}' if spec.ordered else f'- {it}'
          for i, it in enumerate(items)
      ]
      rendered.append(
          RenderedBlock(
              block_type='list',
              html=html_str,
              markdown='\n'.join(md_lines),
              plain_text='\n'.join(items),
          )
      )
      unit_remainders[u_idx] = ''

    elif spec.block_type == 'table':
      if not unit:
        unit = units[u_idx]
      rng = random.Random(spec.table_seed)
      text_cols = sum(
          0
          if (c_idx < len(spec.numeric_cols) and spec.numeric_cols[c_idx])
          else 1
          for c_idx in range(spec.cols)
      )
      needed_tokens = spec.cols + spec.rows * max(1, text_cols)
      tokens, rest = _extract_table_and_remainder(
          unit, lang_code, needed_tokens
      )
      unit_remainders[u_idx] = rest
      tok_idx = 0

      headers = []
      for _ in range(spec.cols):
        headers.append(tokens[tok_idx % len(tokens)])
        tok_idx += 1

      body_rows: list[list[str]] = []
      for _ in range(spec.rows):
        row_cells: list[str] = []
        for c_idx in range(spec.cols):
          is_num = c_idx < len(spec.numeric_cols) and spec.numeric_cols[c_idx]
          if is_num:
            if rng.random() < 0.55:
              row_cells.append(str(rng.randint(10, 999)))
            else:
              row_cells.append(f'{rng.uniform(1.0, 99.9):.1f}')
          else:
            row_cells.append(tokens[tok_idx % len(tokens)])
            tok_idx += 1
        body_rows.append(row_cells)

      th_html = ''.join(f'<th>{html.escape(h)}</th>' for h in headers)
      trs_html = []
      for r in body_rows:
        tds = ''.join(f'<td>{html.escape(c)}</td>' for c in r)
        trs_html.append(f'<tr>{tds}</tr>')
      chrome_html = (
          f'<table class="{spec.table_style}">\n'
          f'  <thead><tr>{th_html}</tr></thead>\n'
          '  <tbody>\n    '
          + '\n    '.join(trs_html)
          + f'\n  </tbody>\n</table>'
      )

      md_lines = ['<table>', '<thead>', '<tr>']
      for h in headers:
        md_lines.append(f'<th>{h}</th>')
      md_lines.extend(['</tr>', '</thead>', '<tbody>'])
      for r in body_rows:
        md_lines.append('<tr>')
        for c in r:
          md_lines.append(f'<td>{c}</td>')
        md_lines.append('</tr>')
      md_lines.extend(['</tbody>', '</table>'])

      plain_rows = [' '.join(headers)] + [' '.join(r) for r in body_rows]
      rendered.append(
          RenderedBlock(
              block_type='table',
              html=chrome_html,
              markdown='\n'.join(md_lines),
              plain_text='\n'.join(plain_rows),
          )
      )

  return rendered
