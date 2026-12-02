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

"""Packs WMT24++ segments into page-sized chunks.

A chunk is an ordered list of `segment_id`s, defined once on the English side
and reused verbatim for every language.  That is what makes the benchmark
content-matched: chunk 42 is the same passage in every language, so a
cross-language comparison is paired by construction and passage difficulty
differences out.

Chunk size is budgeted in *English em of advance width*, not characters.  The
budget is set so the widest language (Tamil, 1.64x English) still fits in half
a page, which means every language lands on exactly one page and there is never
a page break to account for.  See languages.CHUNK_BUDGET_EM.
"""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass, field
import json
from typing import Any, Iterable, Sequence

from wocr.render import condition_grid
from wocr.render import fonts
from wocr.render import languages
from wocr.render import layout_grid
from wocr.render import stroke_metrics
from wocr.render import text_clean

# Any config works -- the `source` field is identical across all 55 of them,
# which is the property the whole design rests on.
_REFERENCE_CONFIG = 'en-de_DE'

# A single segment longer than this (in English em) cannot share a page with
# anything else.  It is still allowed to form a chunk on its own, up to the
# hard ceiling below.
_SOLO_TOLERANCE = 1.3

# Absolute ceiling: a chunk whose widest-language rendering would exceed a full
# page.  Nothing may pass this, because it would break the one-page invariant.
_HARD_CEILING_EM = languages.PAGE_CAPACITY_EM / languages.WIDEST.advance_vs_en


@dataclass
class Chunk:
  """One page of text, defined language-independently."""

  chunk_id: str
  domain: str
  document_id: str
  segment_ids: list[str]
  en_char_count: int
  en_em_advance: float
  # True for chunks assembled from several one-paragraph `speech` documents.
  # Recorded rather than hidden: those pages are topically incoherent, and the
  # analysis should be able to slice them out.
  packed_across_docs: bool = False
  # Filled in by condition_grid.assign_conditions().
  condition: dict[str, Any] = field(default_factory=dict)
  # Filled in by layout_grid.assign_layouts().
  layout: dict[str, Any] = field(default_factory=dict)

  def as_dict(self) -> dict[str, Any]:
    return asdict(self)


def load_english_segments(measure_em) -> list[dict[str, Any]]:
  """Loads the WMT24++ English source side, filtered and measured.

  Args:
    measure_em: Callable mapping a string to its advance width in em.  Injected
      rather than imported so this module does not need a font at import time,
      and so tests can pass a trivial stand-in.

  Returns:
    Segments in dataset order, each with `segment_id`, `document_id`, `domain`,
    `text`, `char_count` and `em`.
  """
  from datasets import load_dataset  # Imported lazily: slow, and not always needed.

  rows = load_dataset('google/wmt24pp', name=_REFERENCE_CONFIG, split='train')

  out = []
  for row in rows:
    # `canary` is a contamination tripwire, not text; `is_bad_source` marks
    # segments the WMT24++ authors themselves exclude (HTML, URLs, emoji).
    if row['is_bad_source'] or row['domain'] == 'canary':
      continue
    text = text_clean.sanitise(row['source'].strip())
    if not text:
      continue
    out.append({
        'segment_id': row['segment_id'],
        'document_id': row['document_id'],
        'domain': row['domain'],
        'text': text,
        'char_count': len(text),
        'em': measure_em(text),
    })
  return out


def _flush(
    buffer: list[dict[str, Any]],
    chunks: list[Chunk],
    packed_across_docs: bool,
) -> None:
  """Turns the accumulated segments into a Chunk and clears the buffer."""
  if not buffer:
    return
  chunks.append(
      Chunk(
          chunk_id=f'chunk_{len(chunks):04d}',
          domain=buffer[0]['domain'],
          document_id=(
              'multi' if packed_across_docs else buffer[0]['document_id']
          ),
          segment_ids=[s['segment_id'] for s in buffer],
          en_char_count=sum(s['char_count'] for s in buffer),
          en_em_advance=sum(s['em'] for s in buffer),
          packed_across_docs=packed_across_docs,
      )
  )
  buffer.clear()


def build_chunks(
    segments: Sequence[dict[str, Any]],
    budget_em: float = languages.CHUNK_BUDGET_EM,
) -> list[Chunk]:
  """Packs segments into chunks of at most `budget_em` English em.

  Two packing regimes, because WMT24++'s domains have wildly different document
  shapes -- 111 of its 170 documents are single-paragraph `speech` snippets
  averaging 384 characters, versus 5,490 for `literary`.

    * literary / news / social: never cross a document boundary.  A page mixing
      two unrelated news stories is not a document.
    * speech: pack consecutive snippets together.  Left alone each would give a
      page that is ~5% full, which is a different (and much easier) OCR task
      than the rest of the set.  These chunks are tagged `packed_across_docs`.

  Args:
    segments: Output of `load_english_segments`, in dataset order.
    budget_em: Target chunk size in English em.

  Returns:
    Chunks in deterministic order.

  Raises:
    ValueError: If a single segment exceeds the one-page hard ceiling, which
      would break the invariant that every chunk renders to exactly one page in
      every language.
  """
  chunks: list[Chunk] = []

  by_domain: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
  for seg in segments:
    by_domain[seg['domain']].append(seg)

  for domain in sorted(by_domain):
    domain_segments = by_domain[domain]
    pack_across = domain == 'speech'

    buffer: list[dict[str, Any]] = []
    buffer_em = 0.0
    current_doc = None

    for seg in domain_segments:
      if seg['em'] > _HARD_CEILING_EM:
        raise ValueError(
            f'Segment {seg["segment_id"]} is {seg["em"]:.0f} em, over the '
            f'{_HARD_CEILING_EM:.0f} em one-page ceiling. It would have to be '
            'split at sentence boundaries in lockstep across all languages, '
            'which is not implemented.'
        )

      # A document boundary forces a flush unless we are packing across them.
      crosses_doc = (
          not pack_across
          and current_doc is not None
          and seg['document_id'] != current_doc
      )
      overflows = buffer and buffer_em + seg['em'] > budget_em

      if crosses_doc or overflows:
        _flush(
            buffer,
            chunks,
            pack_across and len({s['document_id'] for s in buffer}) > 1,
        )
        buffer_em = 0.0

      buffer.append(seg)
      buffer_em += seg['em']
      current_doc = seg['document_id']

      # A lone oversized segment gets its own chunk rather than dragging the
      # next one over budget.
      if buffer_em > budget_em * _SOLO_TOLERANCE:
        _flush(
            buffer,
            chunks,
            pack_across and len({s['document_id'] for s in buffer}) > 1,
        )
        buffer_em = 0.0

    _flush(
        buffer,
        chunks,
        pack_across and len({s['document_id'] for s in buffer}) > 1,
    )

  # Renumber so ids are contiguous and ordered, independent of domain order.
  for i, chunk in enumerate(chunks):
    chunk.chunk_id = f'chunk_{i:04d}'
  return chunks


def summarise(chunks: Sequence[Chunk]) -> str:
  """Renders a per-domain breakdown, for eyeballing a freshly built manifest."""
  by_domain: dict[str, list[Chunk]] = collections.defaultdict(list)
  for chunk in chunks:
    by_domain[chunk.domain].append(chunk)

  lines = [f'{len(chunks)} chunks', '']
  lines.append(
      f'{"domain":10} {"n":>4} {"med em":>7} {"max em":>7} {"med chars":>9}'
  )
  for domain in sorted(by_domain):
    members = by_domain[domain]
    ems = sorted(c.en_em_advance for c in members)
    chars = sorted(c.en_char_count for c in members)
    lines.append(
        f'{domain:10} {len(members):4} {ems[len(ems) // 2]:7.0f} '
        f'{ems[-1]:7.0f} {chars[len(chars) // 2]:9}'
    )

  worst = max(chunks, key=lambda c: c.en_em_advance)
  widest_em = worst.en_em_advance * languages.WIDEST.advance_vs_en
  lines.append('')
  lines.append(
      f'Largest chunk {worst.chunk_id}: {worst.en_em_advance:.0f} en-em -> '
      f'{widest_em:.0f} em in {languages.WIDEST.code} '
      f'({100 * widest_em / languages.PAGE_CAPACITY_EM:.0f}% of a page)'
  )
  return '\n'.join(lines)


def write_manifest(chunks: Sequence[Chunk], path: str) -> None:
  with open(path, 'w', encoding='utf-8') as f:
    json.dump([c.as_dict() for c in chunks], f, ensure_ascii=False, indent=2)


def read_manifest(path: str) -> list[Chunk]:
  with open(path, 'r', encoding='utf-8') as f:
    return [Chunk(**row) for row in json.load(f)]


def build_manifest() -> list[Chunk]:
  """Rebuilds the chunk manifest from scratch (WMT24++ English side).

  Advance widths are measured in `fonts.MEASURE_FAMILY`, the font the
  released manifest was sized with, so this reproduces `data/chunks.json`.
  """
  segments = load_english_segments(
      stroke_metrics.make_advance_measurer(fonts.MEASURE_FAMILY)
  )
  chunks = build_chunks(segments)
  condition_grid.assign_conditions(chunks)
  layout_grid.assign_layouts(chunks)
  return chunks


if __name__ == '__main__':
  import argparse

  parser = argparse.ArgumentParser(
      description='Rebuild the chunk manifest (data/chunks.json).'
  )
  parser.add_argument('--output', required=True)
  parser.add_argument('--font_dir', default=fonts.default_font_dir())
  parser.add_argument('--install_fonts', action='store_true')
  args = parser.parse_args()
  if args.install_fonts:
    fonts.install_fonts(args.font_dir, {'variable': {fonts.MEASURE_FAMILY}})
  fonts.use_font_dir(args.font_dir)
  built = build_manifest()
  write_manifest(built, args.output)
  print(summarise(built))
  print(f'Wrote {len(built)} chunks to {args.output}')
