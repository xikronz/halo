"""Putting things on a sheet: watercolor pigment, ink, shadows, and opaque pieces (paper strips, metal).

Pigment and ink only darken the sheet, as in wetpaper.py: the sheet's colour is multiplied by what the layer lets
through. Only a painting's pigment is carried over, as the light it lets through, so the painting takes the colour
and grain of the page it is laid on. Where two paintings overlap, leaf.page.compose lets the upper one hide the
lower by the page's `glaze`.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

import wetpaper

PAPER_SEED = 17  # common.PAPER_SEED: the sheet every painting of the rounds is painted on
SEEN = 0.05  # pigment that takes more than this share of the light counts as painted (the crop box, coverage, the mask `placed` returns)


@dataclass
class Painted:
    """One painting cut out of its sheet: what its pigment lets through, cropped to the painted part."""

    through: np.ndarray  # (rows, cols, 3) float32 in 0..1, 1 where the paper is bare
    box: tuple  # (left, top, right, bottom) of the crop on the painted sheet, in painted pixels
    coverage: float  # the painted share of the whole sheet
    clipped: bool  # pigment reaches the edge of the sheet: the thing was cut off there

    @property
    def size(self):
        return self.through.shape[1], self.through.shape[0]


def painted(ops, seed=PAPER_SEED, wetness=0.39, margin=18, scale=None):
    """Paint a program with wetpaper and keep the pigment only. `scale` (3 or more; wetpaper's own is 2, a sheet of
    1024 pixels) paints on a finer sheet, for a painting that will be shown large; wetpaper's sizes are put back
    afterwards."""
    before = (wetpaper.SCALE, wetpaper.PIXELS)
    if scale and scale != wetpaper.SCALE:
        wetpaper.SCALE, wetpaper.PIXELS = scale, wetpaper.SIZE * scale
    try:
        paper = wetpaper.Paper(seed, wetness, None)
        paper.run(wetpaper.validate_program(ops))
        through = np.exp(-(paper.bound + paper.mobile)).astype(np.float32)
    finally:
        wetpaper.SCALE, wetpaper.PIXELS = before
    side = through.shape[0]
    dark = 1.0 - through.min(-1)
    seen = dark > SEEN
    if not seen.any():
        return Painted(np.ones((8, 8, 3), dtype=np.float32), (0, 0, 8, 8), 0.0, False)
    ys, xs = np.nonzero(seen)
    edge = 3 * side // 1024 + 1
    clipped = bool(ys.min() < edge or xs.min() < edge or ys.max() >= side - edge or xs.max() >= side - edge)
    margin = margin * side // 1024
    left, top = max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin)
    right, bottom = min(side, int(xs.max()) + 1 + margin), min(side, int(ys.max()) + 1 + margin)
    crop = through[top:bottom, left:right].copy()
    # the crop's border fades to bare paper, so that a wash that runs past the box leaves no straight seam
    rows, cols = crop.shape[:2]
    fade = max(2, margin // 2)
    ramp_y = np.clip(np.minimum(np.arange(rows), np.arange(rows)[::-1]) / fade, 0.0, 1.0)
    ramp_x = np.clip(np.minimum(np.arange(cols), np.arange(cols)[::-1]) / fade, 0.0, 1.0)
    keep = (ramp_y[:, None] * ramp_x[None, :]).astype(np.float32)[..., None]
    crop = 1.0 - (1.0 - crop) * keep
    return Painted(crop, (left, top, right, bottom), float(seen.mean()), clipped)


def placed(painting, long_side, turn=0.0, flip=False):
    """The painting at the size and angle it has on the page: (what it lets through, where it is painted), both
    arrays of the same rows and columns. `long_side` is the longer side of its crop in page pixels before turning;
    `turn` is in degrees, counter-clockwise."""
    through = painting.through[:, ::-1] if flip else painting.through
    rows, cols = through.shape[:2]
    factor = long_side / max(rows, cols)
    size = (max(2, round(cols * factor)), max(2, round(rows * factor)))
    planes = []
    for c in range(3):
        plane = Image.fromarray(np.ascontiguousarray(through[..., c]), mode="F")
        plane = plane.resize(size, Image.Resampling.LANCZOS if factor < 1 else Image.Resampling.BICUBIC)
        if abs(turn) > 0.05:
            plane = plane.rotate(turn, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=1.0)
        planes.append(np.asarray(plane, dtype=np.float32))
    out = np.clip(np.stack(planes, -1), 0.0, 1.0)
    return out, (1.0 - out.min(-1)) > SEEN


def _window(sheet_shape, shape, left, top):
    """The slices of the sheet and of a piece laid with its corner at (left, top), cut to what is on the sheet."""
    rows, cols = shape[:2]
    y0, x0 = max(0, top), max(0, left)
    y1, x1 = min(sheet_shape[0], top + rows), min(sheet_shape[1], left + cols)
    if y1 <= y0 or x1 <= x0:
        return None, None
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))


def lay(sheet, through, left, top):
    """Glaze pigment over the sheet."""
    on, of = _window(sheet.rgb.shape, through.shape, left, top)
    if on is not None:
        sheet.rgb[on] *= through[of]


def stain(sheet, amount, rgb, left, top):
    """Ink: `amount` (rows, cols) in 0..1 of an ink of colour `rgb`, which only darkens."""
    on, of = _window(sheet.rgb.shape, amount.shape, left, top)
    if on is not None:
        absorbed = 1.0 - np.asarray(rgb, dtype=np.float32) / 255.0
        sheet.rgb[on] *= 1.0 - amount[of][..., None] * absorbed


def shade(sheet, amount, strength, left, top):
    """A cast shadow: `amount` in 0..1, darkening by up to `strength`."""
    on, of = _window(sheet.rgb.shape, amount.shape, left, top)
    if on is not None:
        sheet.rgb[on] *= 1.0 - strength * amount[of][..., None]


def cover(sheet, amount, rgb, left, top):
    """An opaque piece: `rgb` is a colour or (rows, cols, 3), shown where `amount` is 1."""
    on, of = _window(sheet.rgb.shape, amount.shape, left, top)
    if on is None:
        return
    rgb = np.asarray(rgb, dtype=np.float32)
    piece = rgb[of] if rgb.ndim == 3 else rgb
    a = amount[of][..., None]
    sheet.rgb[on] = sheet.rgb[on] * (1.0 - a) + piece * a


def soft(field, sigma):
    return ndimage.gaussian_filter(field, sigma, mode="constant") if sigma > 0.05 else field
