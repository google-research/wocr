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

"""Unit tests for the WOCR renderer that need neither Chrome nor fonts."""

import json
import os
import unittest

from wocr.render import build
from wocr.render import chunker
from wocr.render import condition_grid
from wocr.render import fonts
from wocr.render import languages
from wocr.render import text_clean
from wocr.render import wmt_blocks

_DATA = build.DEFAULT_DATA_DIR


class LanguagesTest(unittest.TestCase):

  def test_sixty_three_languages(self):
    self.assertEqual(len(languages.ALL_LANGS), 63)
    self.assertEqual(len(languages.BY_CODE), 63)
    self.assertEqual(languages.WIDEST.code, 'ta_IN')

  def test_every_script_has_fonts_and_a_download_source(self):
    for lang in languages.ALL_LANGS:
      self.assertIn(lang.script, languages.SCRIPTS)
      self.assertTrue(lang.font_families)
      for fam in lang.font_families:
        self.assertTrue(
            fam in fonts.GOOGLE_FONTS or fam in fonts.DEJAVU_FAMILIES, fam
        )

  def test_font_rotation_by_chunk(self):
    en = languages.BY_CODE['en']
    self.assertEqual(en.for_chunk('chunk_0000').font_family, 'IBM Plex Sans')
    self.assertEqual(en.for_chunk('chunk_0001').font_family, 'Source Serif 4')
    self.assertEqual(en.for_chunk('chunk_0005').font_family, 'Fira Sans')
    my = languages.BY_CODE['my_MM']
    self.assertEqual(my.for_chunk('chunk_0007').font_family, 'Padauk')

  def test_translations_shipped_for_translated_languages(self):
    for lang in languages.TRANSLATED_LANGS:
      path = os.path.join(_DATA, 'translations', f'en-{lang.code}.jsonl.gz')
      self.assertTrue(os.path.exists(path), path)


class TextCleanTest(unittest.TestCase):

  def test_strips_emoji_keeps_symbols(self):
    text, n = text_clean.strip_emoji('Great job \U0001F44D\U0001F3FD! (c) \u00ae')
    self.assertEqual(text, 'Great job! (c) \u00ae')
    self.assertEqual(n, 1)

  def test_keeps_indic_zwj(self):
    s = '\u0915\u094d\u200d\u0937'
    self.assertEqual(text_clean.strip_emoji(s), (s, 0))

  def test_minus_sign_mapped(self):
    self.assertEqual(text_clean.sanitise('\u22125'), '-5')


class ChunksTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    self.chunks = chunker.read_manifest(os.path.join(_DATA, 'chunks.json'))

  def test_shipped_manifest(self):
    self.assertEqual(len(self.chunks), 150)
    self.assertEqual(
        [c.chunk_id for c in self.chunks],
        [f'chunk_{i:04d}' for i in range(150)],
    )

  def test_conditions_reproduce(self):
    shipped = {c.chunk_id: dict(c.condition) for c in self.chunks}
    condition_grid.assign_conditions(self.chunks)
    for c in self.chunks:
      self.assertEqual(c.condition, shipped[c.chunk_id])

  def test_block_plans_reproduce(self):
    for c in self.chunks:
      plan = wmt_blocks.build_block_plan(
          c.chunk_id,
          n_segments=len(c.segment_ids),
          style=c.layout['style'],
          num_columns=c.layout['num_columns'],
      )
      self.assertEqual(plan.as_dict(), c.layout['block_plan'])

  def test_verso_is_same_geometry_other_chunk(self):
    dicts = [c.as_dict() for c in self.chunks]
    by_id = {c['chunk_id']: c for c in dicts}
    for cid, verso in build.verso_map(dicts).items():
      a, b = by_id[cid]['layout'], by_id[verso]['layout']
      self.assertEqual(
          (a['page_size'], a['landscape']), (b['page_size'], b['landscape'])
      )

  def test_parse_chunks(self):
    self.assertEqual(build.parse_chunks('0-2,7', 150), [0, 1, 2, 7])
    self.assertEqual(len(build.parse_chunks('', 150)), 150)
    with self.assertRaises(ValueError):
      build.parse_chunks('150', 150)


class BlocksTest(unittest.TestCase):

  def test_realize_is_deterministic_and_parallel(self):
    plan = wmt_blocks.build_block_plan(
        'chunk_0003', n_segments=4, style='mixed', num_columns=1
    )
    paras = [
        'The first paragraph has several words in it. And a second sentence.',
        'Another paragraph follows here; it is also fairly long.',
        'A third one.',
        'The fourth paragraph closes the page with a few more words.',
    ]
    a = wmt_blocks.realize_blocks(paras, 'en', plan)
    b = wmt_blocks.realize_blocks(paras, 'en', plan)
    self.assertEqual(a, b)
    self.assertEqual(
        [x.block_type for x in a if x.block_type != 'paragraph'],
        [s.block_type for s in plan.specs if s.block_type != 'paragraph'],
    )


class StrokeTableTest(unittest.TestCase):

  def test_covers_every_language_and_font(self):
    with open(os.path.join(_DATA, 'stroke_table.json')) as f:
      table = json.load(f)
    for lang in languages.ALL_LANGS:
      self.assertIn(lang.code, table)
      for fam in lang.font_families:
        self.assertIn(f'{lang.code}:{fam}', table)


if __name__ == '__main__':
  unittest.main()
