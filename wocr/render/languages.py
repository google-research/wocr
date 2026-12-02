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

"""Language and script registry for the WOCR page renderer.

Sixty-three languages: English (the WMT24++ source side), the fifty-five
WMT24++ target languages, and seven languages whose scripts WMT24++ does not
cover (Amharic, Burmese, Sinhala, Khmer, Lao, Armenian, Georgian), whose text is
a machine translation of the WMT24++ English side shipped under
`data/translations/`.

Every script is rendered with one to three openly licensed typefaces
(`fonts.EVAL_FONTS_BY_SCRIPT`), rotated deterministically by chunk index
(`chunk_idx % len(fonts)`), so every language on a given chunk uses the same
rotation slot.

`advance_vs_en` is measured, not guessed: it is the total HarfBuzz-shaped
advance width of that language's text divided by English's, at a fixed point
size.  It is the ratio that matters for page layout.  Character counts are a
poor proxy -- zh_CN is 0.34 by character but 0.70 by advance width, because Han
glyphs are roughly double-width.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import re

from wocr.render import fonts

EVAL_FONTS_BY_SCRIPT: dict[str, tuple[str, ...]] = fonts.EVAL_FONTS_BY_SCRIPT
FALLBACK_FAMILIES: tuple[str, ...] = fonts.FALLBACK_FAMILIES
FALLBACK_CSS: str = ', '.join(f'"{f}"' for f in FALLBACK_FAMILIES)


@dataclass(frozen=True)
class ScriptSpec:
  """Facts about a script that every language written in it shares.

  Attributes:
    name: English script name.
    ranges: Inclusive Unicode ranges of the script's letters.
    stroke_sample: Representative body text for the stroke-width measurement.
      Pangram-ish rather than random: the estimate should reflect typical body
      text.
    word_spaced: Whether spaces separate words.  False for scripts that put
      spaces only between phrases (Thai, Lao, Khmer, Burmese) or not at all
      (Han, Japanese); `wmt_blocks` then splits on grapheme clusters.  Korean
      does space words (eojeol).
    cell_clusters: Grapheme clusters per table cell when not `word_spaced`.
  """

  name: str
  ranges: tuple[tuple[int, int], ...]
  stroke_sample: str
  word_spaced: bool = True
  cell_clusters: int = 4


SCRIPTS: dict[str, ScriptSpec] = {
    'Latn': ScriptSpec(
        'Latin',
        ((0x0041, 0x024F), (0x1E00, 0x1EFF)),
        'The quick brown fox jumps over the lazy dog',
    ),
    'Cyrl': ScriptSpec(
        'Cyrillic',
        ((0x0400, 0x052F),),
        'Съешь ещё этих мягких французских булок',
    ),
    'Grek': ScriptSpec(
        'Greek',
        ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
        'Ξεσκεπάζω την ψυχοφθόρα βδελυγμία',
    ),
    'Arab': ScriptSpec(
        'Arabic',
        ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
        'اللغة العربية من أكثر اللغات انتشارا',
    ),
    'Hebr': ScriptSpec(
        'Hebrew', ((0x0590, 0x05FF),), 'העברית היא שפה שמית הנכתבת מימין'
    ),
    'Deva': ScriptSpec(
        'Devanagari',
        ((0x0900, 0x097F),),
        'हिन्दी भारत की राजभाषा है देवनागरी',
    ),
    'Beng': ScriptSpec(
        'Bengali',
        ((0x0980, 0x09FF),),
        'বাংলা ভাষা দক্ষিণ এশিয়ার একটি প্রধান ভাষা',
    ),
    'Gujr': ScriptSpec(
        'Gujarati', ((0x0A80, 0x0AFF),), 'ગુજરાતી ભારતની એક મુખ્ય ભાષા છે'
    ),
    'Guru': ScriptSpec(
        'Gurmukhi',
        ((0x0A00, 0x0A7F),),
        'ਪੰਜਾਬੀ ਗੁਰਮੁਖੀ ਲਿਪੀ ਵਿੱਚ ਲਿਖੀ ਜਾਂਦੀ ਹੈ',
    ),
    'Knda': ScriptSpec(
        'Kannada',
        ((0x0C80, 0x0CFF),),
        # The stray Bengali cluster is part of the sample the released stroke
        # table (data/stroke_table.json) was measured with; kept so that
        # recomputing it reproduces the released values.
        'ಕನ್ನಡ ಭಾರತದ ಅತ್ಯಂತ প্রাಚೀನ ಭಾಷೆಗಳಲ್ಲಿ ಒಂದು',
    ),
    'Mlym': ScriptSpec(
        'Malayalam', ((0x0D00, 0x0D7F),), 'മലയാളം കേരളത്തിലെ പ്രധാന ഭാഷയാണ്'
    ),
    'Taml': ScriptSpec(
        'Tamil', ((0x0B80, 0x0BFF),), 'தமிழ் ஒரு செம்மொழி ஆகும் இந்தியா'
    ),
    'Telu': ScriptSpec(
        'Telugu',
        ((0x0C00, 0x0C7F),),
        'తెలుగు భారతదేశంలోని ప్రధాన భాషలలో ఒకటి',
    ),
    'Thai': ScriptSpec(
        'Thai',
        ((0x0E00, 0x0E7F),),
        'ภาษาไทยเป็นภาษาราชการของประเทศไทย',
        word_spaced=False,
        cell_clusters=5,
    ),
    'Hang': ScriptSpec(
        'Hangul',
        ((0x1100, 0x11FF), (0xAC00, 0xD7AF)),
        '한국어는 한글로 표기되며 공용어입니다',
    ),
    'Jpan': ScriptSpec(
        'Japanese (kanji and kana)',
        ((0x3040, 0x309F), (0x30A0, 0x30FF), (0x4E00, 0x9FFF), (0x3400, 0x4DBF)),
        '日本語は漢字とかなで書かれます',
        word_spaced=False,
    ),
    'Hani': ScriptSpec(
        'Han',
        ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF)),
        '中文是世界上使用人数最多的语言之一',
        word_spaced=False,
    ),
    # Scripts of the seven machine-translated languages.  Stroke samples are
    # phrases taken from those translations.
    'Ethi': ScriptSpec(
        "Ethiopic (Ge'ez)",
        ((0x1200, 0x139F), (0x2D80, 0x2DDF), (0xAB00, 0xAB2F)),
        'የሲሶ የመሬትና የውሃ ስራዎች የአዲሱ ጋለሪ ኤግዚቢሽን ዋነኛ ትኩረት ሆኑ',
    ),
    'Mymr': ScriptSpec(
        'Myanmar',
        ((0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F)),
        'အမျိုးသမီးများ တန်းတူညီမျှမှုရရှိရေး နောက်ဆုံးအားစိုက်ကြိုးပမ်းမှု',
        word_spaced=False,
        cell_clusters=5,
    ),
    'Sinh': ScriptSpec(
        'Sinhala',
        ((0x0D80, 0x0DFF), (0x111E0, 0x111FF)),
        'ගැටලුව විසඳීම සඳහා පැරණි දෑ අනුවර්තනය කරමින් නව දෑ සඳහා ඉඩ සැලසීම',
    ),
    'Khmr': ScriptSpec(
        'Khmer',
        ((0x1780, 0x17FF), (0x19E0, 0x19FF)),
        'កែសម្រួលរបស់ចាស់ ទទួលយករបស់ថ្មី ដើម្បីដោះស្រាយបញ្ហា',
        word_spaced=False,
        cell_clusters=5,
    ),
    'Laoo': ScriptSpec(
        'Lao',
        ((0x0E80, 0x0EFF),),
        'ບາດກ້າວສູ້ຊົນຄັ້ງສຸດທ້າຍເພື່ອຄວາມສະເໝີພາບຂອງແມ່ຍິງ',
        word_spaced=False,
        cell_clusters=5,
    ),
    'Armn': ScriptSpec(
        'Armenian',
        ((0x0530, 0x058F), (0xFB13, 0xFB17)),
        'Վերջին վճռական քայլը՝ հանուն կանանց իրավահավասարության',
    ),
    'Geor': ScriptSpec(
        'Georgian (Mkhedruli)',
        ((0x10A0, 0x10FF), (0x1C90, 0x1CBF), (0x2D00, 0x2D2F)),
        'ძველის მორგება და ახლის შეთავსება პრობლემის გადასაჭრელად',
    ),
}  # pyformat: disable


@dataclass(frozen=True)
class LangSpec:
  """One language of the benchmark.

  Attributes:
    code: WMT24++ config suffix, e.g. 'ta_IN'.  For English this is 'en', which
      is not a real config -- the English text comes from the `source` field of
      any config.
    script: ISO 15924 code.  Must be a key of `SCRIPTS`.
    font_family: Active font family (defaults to `font_families[0]`;
      `for_chunk(chunk_id)` selects `font_families[k % len(font_families)]`).
    direction: 'ltr' or 'rtl', emitted as the HTML `dir` attribute.
    advance_vs_en: Measured total advance width relative to English.
    font_families: The evaluation font families for this script: three
      (`(sans, serif/traditional, humanist/rounded)`) for the WMT24++ scripts,
      one to three for the scripts of the machine-translated languages, where
      fewer suitable families exist.
    source: Where the target text comes from: 'wmt24pp' (the official
      `google/wmt24pp` config) or 'translation' (a machine translation of the
      WMT24++ English side, shipped in `data/translations/`).
    name: English language name (set for `source == 'translation'`).
    word_spaced_override: If not None, replaces the script's `word_spaced` for
      this language.  Only used to reproduce the released pages (see zh_TW).
  """

  code: str
  script: str
  font_family: str
  direction: str
  advance_vs_en: float
  font_families: tuple[str, ...] = ()
  source: str = 'wmt24pp'
  name: str = ''
  word_spaced_override: bool | None = None

  def __post_init__(self) -> None:
    if not any(self.font_families):
      fams = EVAL_FONTS_BY_SCRIPT[self.script]
      object.__setattr__(self, 'font_families', fams)
      if not self.font_family:
        object.__setattr__(self, 'font_family', fams[0])

  @property
  def script_spec(self) -> ScriptSpec:
    return SCRIPTS[self.script]

  @property
  def font_profile(self) -> str:
    """'variable' or 'static': how variable fonts are installed (see fonts)."""
    return fonts.profile_for_script(self.script)

  @property
  def word_spaced(self) -> bool:
    if self.word_spaced_override is not None:
      return self.word_spaced_override
    return self.script_spec.word_spaced

  def for_chunk(self, chunk_id: str | int) -> LangSpec:
    """Returns a LangSpec whose `font_family` is `font_families[k % n]`."""
    if isinstance(chunk_id, int):
      idx = chunk_id
    else:
      m = re.search(r'(\d+)$', str(chunk_id))
      idx = int(m.group(1)) if m else 0
    chosen = self.font_families[idx % len(self.font_families)]
    if chosen == self.font_family:
      return self
    return replace(self, font_family=chosen)


def _spec(
    code: str,
    script: str,
    direction: str,
    advance_vs_en: float,
    **kwargs: str | bool,
) -> LangSpec:
  fams = EVAL_FONTS_BY_SCRIPT[script]
  return LangSpec(
      code=code,
      script=script,
      font_family=fams[0],
      direction=direction,
      advance_vs_en=advance_vs_en,
      font_families=fams,
      **kwargs,
  )


def _translated(
    code: str, script: str, advance_vs_en: float, name: str
) -> LangSpec:
  return _spec(
      code, script, 'ltr', advance_vs_en, source='translation', name=name
  )


# English plus the 55 WMT24++ target languages.
WMT24PP_LANGS: list[LangSpec] = [
    _spec('en', 'Latn', 'ltr', 1.00),
    # Latin.
    _spec('de_DE', 'Latn', 'ltr', 1.20),
    _spec('fr_FR', 'Latn', 'ltr', 1.15),
    _spec('es_MX', 'Latn', 'ltr', 1.14),
    _spec('vi_VN', 'Latn', 'ltr', 1.11),
    _spec('tr_TR', 'Latn', 'ltr', 1.03),
    _spec('ca_ES', 'Latn', 'ltr', 1.07),
    _spec('cs_CZ', 'Latn', 'ltr', 0.99),
    _spec('da_DK', 'Latn', 'ltr', 1.06),
    _spec('et_EE', 'Latn', 'ltr', 1.03),
    _spec('fi_FI', 'Latn', 'ltr', 1.01),
    _spec('fil_PH', 'Latn', 'ltr', 1.23),
    _spec('fr_CA', 'Latn', 'ltr', 1.18),
    _spec('hr_HR', 'Latn', 'ltr', 1.00),
    _spec('hu_HU', 'Latn', 'ltr', 1.09),
    _spec('id_ID', 'Latn', 'ltr', 1.16),
    _spec('is_IS', 'Latn', 'ltr', 1.14),
    _spec('it_IT', 'Latn', 'ltr', 1.08),
    _spec('lt_LT', 'Latn', 'ltr', 0.99),
    _spec('lv_LV', 'Latn', 'ltr', 0.98),
    _spec('nl_NL', 'Latn', 'ltr', 1.15),
    _spec('no_NO', 'Latn', 'ltr', 0.99),
    _spec('pl_PL', 'Latn', 'ltr', 1.18),
    _spec('pt_BR', 'Latn', 'ltr', 1.11),
    _spec('pt_PT', 'Latn', 'ltr', 1.13),
    _spec('ro_RO', 'Latn', 'ltr', 1.07),
    _spec('sk_SK', 'Latn', 'ltr', 1.04),
    _spec('sl_SI', 'Latn', 'ltr', 1.01),
    _spec('sv_SE', 'Latn', 'ltr', 1.05),
    _spec('sw_KE', 'Latn', 'ltr', 1.14),
    _spec('sw_TZ', 'Latn', 'ltr', 1.10),
    _spec('zu_ZA', 'Latn', 'ltr', 1.15),
    # Cyrillic and Greek.
    _spec('ru_RU', 'Cyrl', 'ltr', 1.15),
    _spec('bg_BG', 'Cyrl', 'ltr', 1.13),
    _spec('sr_RS', 'Cyrl', 'ltr', 1.07),
    _spec('uk_UA', 'Cyrl', 'ltr', 1.14),
    _spec('el_GR', 'Grek', 'ltr', 1.24),
    # Arabic and Hebrew.
    _spec('ar_EG', 'Arab', 'rtl', 0.76),
    _spec('ar_SA', 'Arab', 'rtl', 0.75),
    _spec('fa_IR', 'Arab', 'rtl', 0.86),
    _spec('ur_PK', 'Arab', 'rtl', 0.96),
    _spec('he_IL', 'Hebr', 'rtl', 0.80),
    # Brahmic.
    _spec('hi_IN', 'Deva', 'ltr', 0.88),
    _spec('mr_IN', 'Deva', 'ltr', 0.86),
    _spec('bn_IN', 'Beng', 'ltr', 0.95),
    _spec('gu_IN', 'Gujr', 'ltr', 0.85),
    _spec('pa_IN', 'Guru', 'ltr', 0.88),
    _spec('kn_IN', 'Knda', 'ltr', 1.08),
    _spec('ml_IN', 'Mlym', 'ltr', 1.43),
    _spec('ta_IN', 'Taml', 'ltr', 1.64),
    _spec('te_IN', 'Telu', 'ltr', 0.99),
    _spec('th_TH', 'Thai', 'ltr', 0.82),
    # East Asian.
    _spec('ko_KR', 'Hang', 'ltr', 0.80),
    _spec('ja_JP', 'Jpan', 'ltr', 0.93),
    _spec('zh_CN', 'Hani', 'ltr', 0.70),
    # Known quirk, kept so the released pages reproduce: zh_TW is split as if
    # spaces separated words.  This only matters where a split falls back to
    # whitespace or a joiner is inserted (140 of 150 pages).  Dropping the
    # override changes zh_TW's ground truth.
    _spec('zh_TW', 'Hani', 'ltr', 0.68, word_spaced_override=True),
]

# Seven scripts WMT24++ lacks (one language each).  The text is a machine
# translation of the WMT24++ English side, not a human reference.
# advance_vs_en is the mean over the script's fonts; all are below ta_IN's
# 1.64, so they fit the chunks.  It only feeds the page-fill covariate.
TRANSLATED_LANGS: list[LangSpec] = [
    _translated('am_ET', 'Ethi', 1.04, 'Amharic'),
    _translated('my_MM', 'Mymr', 1.22, 'Burmese'),
    _translated('si_LK', 'Sinh', 1.07, 'Sinhala'),
    _translated('km_KH', 'Khmr', 1.04, 'Khmer'),
    _translated('lo_LA', 'Laoo', 0.99, 'Lao'),
    _translated('hy_AM', 'Armn', 1.51, 'Eastern Armenian'),
    _translated('ka_GE', 'Geor', 1.39, 'Georgian'),
]

ALL_LANGS: list[LangSpec] = WMT24PP_LANGS + TRANSLATED_LANGS
BY_CODE: dict[str, LangSpec] = {lang.code: lang for lang in ALL_LANGS}

# The widest language sets the chunk budget: chunks are sized so that ta_IN
# (1.64x English) fits, and every other language fits by construction.
# Computed over the WMT24++ languages only: the released chunks.json was built
# with this budget, and the translated languages fit those chunks (the renderer
# shrinks the body size by up to 1.5pt on overflow).
WIDEST = max(WMT24PP_LANGS, key=lambda lang: lang.advance_vs_en)

BODY_SIZE_PT = 10.0
LINE_HEIGHT = 1.25
DPI = 150

# A4 with 20mm margins: the defaults when no chunk layout is given.
PAGE_W_MM = 210.0
PAGE_H_MM = 297.0
MARGIN_MM = 20.0

PAGE_CAPACITY_EM = 48.19 * 58 * 0.90
CHUNK_BUDGET_EM = 0.50 * PAGE_CAPACITY_EM / WIDEST.advance_vs_en
