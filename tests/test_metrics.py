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

"""Tests for wocr.metrics (hand-checked cases)."""

import pytest

from wocr import metrics


def test_latin_single_substitution():
  # 'hello world' vs 'hellp world': 1 edit over 11 clusters.
  assert metrics.grapheme_ned('hellp world', 'hello world') == pytest.approx(
      1 - 1 / 11
  )
  assert metrics.grapheme_cer('hellp world', 'hello world') == pytest.approx(
      1 / 11
  )


def test_identical_and_both_empty():
  assert metrics.grapheme_ned('abc', 'abc') == 1.0
  assert metrics.grapheme_ned('', '') == 1.0
  assert metrics.grapheme_cer('', '') == 0.0
  assert metrics.grapheme_cer('x', '') == 1.0


def test_empty_prediction_scores_zero():
  assert metrics.grapheme_ned('', 'some text') == 0.0
  assert metrics.grapheme_cer('', 'some text') == 1.0
  assert metrics.score_page('', '# Title\n\nBody text.', 'Latn')[
      'grapheme_ned'
  ] == 0.0
  assert metrics.score_page(None, 'Body', 'Latn')['grapheme_ned'] == 0.0


def test_cer_not_clipped():
  # Prediction three times as long as the reference.
  assert metrics.grapheme_cer('abcabcabc', 'abc') == pytest.approx(2.0)


def test_devanagari_conjunct_is_one_cluster_error():
  # क्षि = KA + VIRAMA + SSA + VOWEL SIGN I: four code points, one extended
  # grapheme cluster (Unicode 15.1 conjunct rule GB9c).
  gt = 'क्षित'
  assert metrics.grapheme_clusters(gt) == ['क्षि', 'त']
  # Wrong vowel sign inside the conjunct: one grapheme substitution.
  assert metrics.grapheme_cer('क्षीत', gt) == pytest.approx(1 / 2)
  # Dropping the whole conjunct is one grapheme edit (four code points).
  assert metrics.grapheme_cer('त', gt) == pytest.approx(1 / 2)


def test_thai_stacked_vowel_and_tone_mark():
  # น้ำ = NO NU + MAI THO + SARA AM: three code points, one cluster.
  assert metrics.grapheme_clusters('น้ำ') == ['น้ำ']
  # Dropping the tone mark is one grapheme substitution.
  assert metrics.grapheme_ned('นำ', 'น้ำ') == 0.0
  assert metrics.grapheme_clusters('นำดี') == ['นำ', 'ดี']
  assert metrics.grapheme_ned('นำดี', 'น้ำดี') == pytest.approx(0.5)


def test_hangul_decomposed_jamo_equals_syllable():
  syllable = '한국'
  decomposed = '\u1112\u1161\u11ab\u1100\u116e\u11a8'  # NFD jamo of 한국
  assert metrics.grapheme_clusters(decomposed) == ['한', '국']
  assert metrics.grapheme_ned(decomposed, syllable) == 1.0
  # One wrong syllable out of two.
  assert metrics.grapheme_ned('한극', syllable) == pytest.approx(0.5)


def test_invisible_encoding_folding():
  # Malayalam legacy chillu (NA + VIRAMA + ZWJ) == atomic chillu NN.
  assert metrics.grapheme_ned('\u0d28\u0d4d\u200d', '\u0d7b') == 1.0
  # Devanagari half-form via ZWJ is folded, eyelash-RA is not.
  assert metrics.fold_invisible_encodings('त्\u200dया') == 'त्या'
  assert metrics.fold_invisible_encodings('र्\u200dया') == 'र्\u200dया'


def test_markdown_table_vs_html_reference():
  gt = (
      '## Results\n\n'
      '<table><thead><tr><th>Name</th><th>Score</th></tr></thead>'
      '<tbody><tr><td>Ana</td><td>9</td></tr></tbody></table>\n\n'
      '- first\n- second'
  )
  pred = (
      '```markdown\n# Results\n\n'
      '| Name | Score |\n|---|---|\n| Ana | 9 |\n\n'
      '* first\n* second\n```'
  )
  plain = 'Results\nName Score\nAna 9\nfirst\nsecond'
  assert metrics.strip_structure_to_plain_text(gt) == plain
  assert metrics.strip_structure_to_plain_text(pred) == plain
  assert metrics.score_page(pred, gt, 'Latn')['grapheme_ned'] == 1.0
  # Plain lines with the same cell text also score perfectly.
  assert metrics.score_page(plain, gt, 'Latn')['grapheme_ned'] == 1.0


def test_list_markers_only_stripped_in_runs():
  # A single dated line is content, not a list.
  assert metrics.strip_structure_to_plain_text('19. Januar') == '19. Januar'
  assert (
      metrics.strip_structure_to_plain_text('1. eins\n2. zwei') == 'eins\nzwei'
  )
  assert metrics.strip_structure_to_plain_text('- a\n- b\n-') == 'a\nb'


def test_html_entities_unescaped():
  assert metrics.strip_structure_to_plain_text('A &amp; B') == 'A & B'


def test_script_accuracy():
  assert metrics.script_accuracy('नमस्ते', 'Deva') == 1.0
  assert metrics.script_accuracy('abc', 'Deva') == 0.0
  assert metrics.script_accuracy('漢字かな', 'Jpan') == 1.0
  assert metrics.detect_script('漢字かな') == 'Jpan'
  assert metrics.detect_script('漢字') == 'Hani'
  # Digits and punctuation carry no script evidence.
  assert metrics.script_accuracy('123, नमस्ते!', 'Deva') == 1.0
  # Relative accuracy normalises by the reference's own purity.
  assert metrics.script_accuracy_relative(
      'नमस्ते abc', 'नमस्ते abc', 'Deva'
  ) == pytest.approx(1.0)


def test_ngram_f1_order_tolerant():
  gt = 'alpha beta\ngamma delta'
  swapped = 'gamma delta\nalpha beta'
  assert metrics.grapheme_ngram_f1(gt, gt) == 1.0
  assert metrics.grapheme_ngram_f1(swapped, gt) > 0.9
  assert metrics.grapheme_ned(swapped, gt) < 0.6


def test_pure_python_levenshtein_matches():
  a = metrics.grapheme_clusters('क्षित्रिय नमस्ते')
  b = metrics.grapheme_clusters('क्षत्रिय नमस्कार')
  assert metrics._levenshtein_py(a, b) == metrics._levenshtein(a, b)
  assert metrics._levenshtein_py([], ['x', 'y']) == 2
