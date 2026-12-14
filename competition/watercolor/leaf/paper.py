"""Paper stocks for a page: the bare sheet's colour, its grain and its tooth, made from a seed (no scan is needed).

A stock is a few numbers. They were set by measuring blank parts of the user's reference pages (2026-12-10): the
mean colour, and how much of the grain is finer than one, two, four and eight pixels.
  speckle    a neutral grey sheet with a strong fine grain, as a photocopy or a risograph leaves (the guava page)
  coldpress  cream watercolor paper whose tooth is lit from the upper left (the dragonfly page, the orange branch)
  rice       warm cream album paper with faint fibres and a slow mottle (the two album leaves)
  kraft      grey-brown board with fibres and dark flecks (the book cover with the cropped fruit)
  white      a white sheet with a light grain (the poster, the collage)
  watercolor the sheet the paintings themselves are painted on (wetpaper.py's tooth, lit as it is there),
             enlarged to the page and tinted warm, as on the user's summer-pears page

`make` returns a Sheet: `rgb` (rows, cols, 3) in 0..255 as floats, and `tooth` (rows, cols) in about -0.5..0.5,
above 0 a peak. The pencil string and the seal read the tooth so that thin ink catches the peaks and misses the
valleys, as the pencil does in wetpaper.py; type and stamps read the grain from the sheet's colour
(leaf.typed.Press._kept). The same stock, size and seed always give the same sheet.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import wetpaper

STOCKS = {
    # 2026-12-13, the user: "why is the paper sooo dark? it should not be this yellow": every stock made light and
    # neutral (the colours measured on the reference pages are in runs/pages/paper.py.before-light); "kraft" is now a
    # pale grey board with its fibres, no longer brown.
    # rgb: the sheet's colour. fine/mid/slow: the grain's strength (in grey levels) at about 1, 4 and 60 pixels.
    # relief: how strongly the tooth is lit. fibres, flecks: how many per million pixels. edge: darkening at the rim.
    "speckle": dict(rgb=(244, 244, 242), fine=6.8, mid=2.2, slow=1.8, relief=1.0, fibres=0, flecks=70, edge=0.04),
    "coldpress": dict(rgb=(249, 248, 245), fine=2.0, mid=1.8, slow=2.0, relief=4.8, fibres=90, flecks=0, edge=0.055),
    "rice": dict(rgb=(250, 249, 245), fine=1.5, mid=1.2, slow=1.8, relief=1.2, fibres=820, flecks=40, edge=0.065),
    "kraft": dict(rgb=(246, 245, 242), fine=3.4, mid=1.8, slow=1.5, relief=1.9, fibres=1500, flecks=340, edge=0.075),
    "white": dict(rgb=(253, 253, 251), fine=1.0, mid=0.8, slow=0.8, relief=1.1, fibres=60, flecks=0, edge=0.02),
    "watercolor": dict(rgb=(252, 252, 249), fine=0.0, mid=0.0, slow=0.0, relief=0.0, fibres=0, flecks=0, edge=0.0),
}


@dataclass
class Sheet:
    rgb: np.ndarray  # (rows, cols, 3) float32, 0..255
    tooth: np.ndarray  # (rows, cols) float32, about -0.5..0.5
    stock: str

    @property
    def size(self):
        return self.rgb.shape[1], self.rgb.shape[0]

    def image(self):
        return Image.fromarray(np.clip(np.round(self.rgb), 0, 255).astype(np.uint8))


def noise(rng, shape, cell):
    """Smooth noise over `shape` (rows, cols) with features about `cell` pixels across, scaled to unit spread."""
    rows, cols = shape
    if cell <= 1.5:
        field = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), max(0.0, cell * 0.45))
    else:
        small = rng.standard_normal((max(2, round(rows / cell) + 2), max(2, round(cols / cell) + 2))).astype(np.float32)
        field = np.asarray(Image.fromarray(small).resize((cols, rows), Image.Resampling.BICUBIC), dtype=np.float32)
    return field / max(float(field.std()), 1e-6)


def _fibres(rng, shape, count):
    """Short curved hairs lying in the sheet, as a field in 0..1 (up to about 0.7 on a hair)."""
    rows, cols = shape
    layer = Image.new("L", (cols, rows), 0)
    draw = ImageDraw.Draw(layer)
    for _ in range(count):
        x, y = rng.uniform(0, cols), rng.uniform(0, rows)
        angle, length, bend = rng.uniform(0, np.pi), rng.uniform(8, 46), rng.normal(0, 0.5)
        points = []
        for step in np.linspace(-0.5, 0.5, 7):
            a = angle + bend * step
            points.append((x + step * length * np.cos(a), y + step * length * np.sin(a)))
        draw.line(points, fill=int(rng.uniform(70, 200)), width=1)
    return ndimage.gaussian_filter(np.asarray(layer, dtype=np.float32) / 255.0, 0.6)


def _flecks(rng, shape, count):
    """Small dark inclusions, as a field in 0..1."""
    rows, cols = shape
    field = np.zeros(shape, dtype=np.float32)
    ys, xs = rng.integers(0, rows, count), rng.integers(0, cols, count)
    field[ys, xs] = rng.uniform(0.4, 1.0, count)
    return np.clip(ndimage.gaussian_filter(field, 0.8) * 6.0, 0.0, 1.0)


def make(stock, width, height, seed=0):
    """The bare sheet, `width` by `height` pixels."""
    spec = STOCKS[stock]
    rng = np.random.default_rng([seed, sorted(STOCKS).index(stock)])
    shape = (height, width)
    if stock == "watercolor":
        side = max(shape)
        field = Image.fromarray(wetpaper.texture_field(seed, None)[0]).resize((side, side), Image.Resampling.BICUBIC)
        tooth = np.asarray(field, dtype=np.float32)[(side - height) // 2 :, (side - width) // 2 :][:height, :width].copy()
        step = max(1, round(2 * side / wetpaper.PIXELS))
        grey = 250.0 * (0.020 * tooth + 0.030 * (tooth - np.roll(tooth, (step, step), axis=(0, 1))))  # wetpaper's own sheet
    else:
        tooth = 0.50 * noise(rng, shape, 3.0) + 0.38 * noise(rng, shape, 7.0) + 0.24 * noise(rng, shape, 19.0)
        tooth = np.clip(tooth * (0.21 / float(tooth.std())), -0.5, 0.5).astype(np.float32)
        grey = spec["fine"] * noise(rng, shape, 1.1) + spec["mid"] * noise(rng, shape, 4.0) + spec["slow"] * noise(rng, shape, 60.0)
        grey += spec["relief"] * (tooth - np.roll(tooth, (2, 2), axis=(0, 1))) / 0.21  # the tooth lit from the upper left
    warm = noise(rng, shape, 140.0)  # a slow drift between a warmer and a cooler sheet
    rgb = np.asarray(spec["rgb"], dtype=np.float32)[None, None, :] + grey[..., None]
    rgb = rgb + spec["slow"] * 0.2 * warm[..., None] * np.array([1.0, 0.2, -1.0], dtype=np.float32)  # was 0.6: less warm drift
    area = width * height / 1e6
    if spec["fibres"]:
        hairs = _fibres(rng, shape, int(spec["fibres"] * area))
        light = rng.random() < 0.5 if stock != "kraft" else False
        rgb = rgb + (6.0 if light else -6.0) * hairs[..., None]  # was +9 / -13: fainter fibres
    if spec["flecks"]:
        rgb = rgb - 20.0 * _flecks(rng, shape, int(spec["flecks"] * area))[..., None] * np.array([1.0, 1.05, 1.15], dtype=np.float32)
    # the rim of a sheet is a little darker: handling, and the light falling off in a photograph of it
    ys, xs = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None], np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    rim = np.clip((xs**2 + ys**2) / 2.0, 0.0, 1.0) ** 1.6 + 0.5 * np.maximum(np.abs(xs), np.abs(ys)) ** 14
    rgb = rgb * (1.0 - 0.4 * spec["edge"] * rim[..., None])  # 0.4: a lighter rim (the user, 2026-12-13: "the paper ... should not be this yellow")
    if rng.random() < 0.35:  # a sheet that was folded once: a soft line across it or down it, lit on one side
        across = rng.random() < 0.6
        d = (np.arange(height if across else width, dtype=np.float32) - rng.uniform(0.3, 0.7) * (height if across else width)) / (0.0035 * width)
        line = 4.5 * (np.exp(-((d - 1.0) ** 2)) - np.exp(-((d + 1.0) ** 2)))
        rgb = rgb + (line[:, None, None] if across else line[None, :, None])
    return Sheet(np.clip(rgb, 0.0, 255.0).astype(np.float32), tooth, stock)
