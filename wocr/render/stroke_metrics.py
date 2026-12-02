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

"""Font measurement: advance width for budgeting, stroke width for degradations.

Two separate measurements, for two separate jobs.

`advance_em` answers "how much line-length does this text need", which is what
sizes a chunk.  It shapes text properly (HarfBuzz via PIL's RAQM layout engine)
so Arabic joining, Indic reordering and CJK width are all accounted for.

`stroke_width_px` answers "how thick are this script's strokes on the rendered
page", which is what every spatial degradation is scaled against.  A blur of
sigma=1.5px means something quite different on Thai hairlines than on Han
ideographs, and the whole point of the eval is that a degradation must be
equally severe in every language.
"""

from __future__ import annotations

import functools

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wocr.render import fonts


# Measuring at a large nominal size and dividing keeps quantisation error out
# of the ratio.
_MEASURE_PX = 1000


@functools.lru_cache(maxsize=64)
def _font(family: str, size_px: int, profile: str) -> ImageFont.FreeTypeFont:
  return ImageFont.truetype(
      fonts.resolve_font_path(family, profile),
      size_px,
      layout_engine=ImageFont.Layout.RAQM,
  )


def advance_em(text: str, family: str, profile: str = 'variable') -> float:
  """Returns the shaped advance width of `text`, in em."""
  return _font(family, _MEASURE_PX, profile).getlength(text) / _MEASURE_PX


def make_advance_measurer(family: str, profile: str = 'variable'):
  """Returns a single-argument advance measurer, for injection into chunker."""
  return lambda text: advance_em(text, family, profile)


def stroke_width_px(
    family: str, sample: str, size_px: float, profile: str = 'variable'
) -> float:
  """Estimates median stroke width, in pixels, for a script at a given size.

  Measured on a supersampled render, then scaled back.  Measuring directly at
  the target size does not work: body text at 10pt/150dpi is ~21px, where
  strokes are one or two pixels wide and `cv2.distanceTransform` quantises
  every script to roughly the same value, which would make the per-script
  normalisation a silent no-op.

  Rendering 16x larger gives the distance transform room to resolve real
  differences in stroke weight, and stroke width scales linearly with point
  size so dividing back out is exact.

  Args:
    family: Font family.
    sample: Representative text in the target script.
    size_px: Pixel size the page is actually rendered at, i.e. point size scaled
      by dpi/72.
    profile: Font profile (see `fonts.PROFILES`).

  Returns:
    Median stroke width in pixels at `size_px`.  Returns 1.0 if the sample
    renders no ink.
  """
  import cv2

  supersample = 16
  font = _font(family, max(4, int(round(size_px * supersample))), profile)

  bbox = font.getbbox(sample)
  pad = 8 * supersample
  width = max(8, bbox[2] - bbox[0] + 2 * pad)
  height = max(8, bbox[3] - bbox[1] + 2 * pad)

  image = Image.new('L', (width, height), 255)
  ImageDraw.Draw(image).text(
      (pad - bbox[0], pad - bbox[1]), sample, font=font, fill=0
  )
  arr = np.array(image)

  ink = (arr < 128).astype(np.uint8)
  if ink.sum() == 0:
    return 1.0

  # DIST_MASK_PRECISE: the 3x3 approximation carries several percent error,
  # which matters once we are resolving differences between scripts.
  dist = cv2.distanceTransform(ink, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
  values = dist[dist > 0]
  if values.size == 0:
    return 1.0

  # The upper quartile isolates stroke centres from edge pixels, whose distance
  # is dominated by their proximity to the background.
  ridge = values[values >= np.quantile(values, 0.75)]
  return float(2.0 * np.median(ridge) / supersample)
