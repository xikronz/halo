"""Pen layer: thin, dry crayon lines drawn on top of a finished watercolor (the third turn, after the two painting turns).

A pen answer is text, one stroke a line, parsed and never executed:

    pen <pigment> x y x y ...    a smooth line through 2 to 12 points

Coordinates are the paint programs' own (whole numbers 0..511 on the 512-unit sheet, x to the right, y down); the
line is drawn at wetpaper.SCALE, so on the 1024-pixel picture. Pigments are the paint language's 13 and `white`, for
highlights. Every line has the same thin width (WIDTH program units) and a waxy crayon edge: the paper's tooth breaks
its edges, and the hand wobbles it a little. Nothing bleeds or mixes: a pen line covers what is under it. The same
answer on the same painting always gives the same picture. parse() reads every line it is given; the caller caps the
count (the turn asks for at most MAX_STROKES).
"""

import re
import zlib
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from wetpaper import PIGMENTS as PAINT_PIGMENTS
from wetpaper import PIXELS, SCALE, SIZE

PIGMENTS = dict(PAINT_PIGMENTS, white="fbfaf4")
MAX_STROKES = 6
MIN_POINTS, MAX_POINTS = 2, 12
WIDTH = 2.4  # program units, so about 5 pixels on the 1024-pixel picture (the user's hand-drawn lines measure 2.3 to 3.5)
OVER = 2  # lines are drawn at twice the picture's size and averaged down
_PAPER_SEED = 20261214
_LINE = re.compile(r"^\s*pen\s+([a-z]+)((?:\s+-?\d+)+)\s*$")


class PenError(ValueError):
    """A pen line the layer refuses."""


@dataclass(frozen=True)
class Stroke:
    pigment: str
    points: tuple[tuple[int, int], ...]


def parse(text: str) -> list[Stroke]:
    """The strokes of a pen answer. Blank lines are skipped; any other line must be a pen line."""
    strokes = []
    for number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        match = _LINE.match(raw.strip().lower())
        if not match:
            raise PenError(f"line {number}: write pen <pigment> x y x y ...")
        pigment, numbers = match.group(1), [int(v) for v in match.group(2).split()]
        if pigment not in PIGMENTS:
            raise PenError(f"line {number}: no pigment {pigment!r}")
        if len(numbers) % 2:
            raise PenError(f"line {number}: coordinates come in x y pairs")
        points = tuple(zip(numbers[0::2], numbers[1::2]))
        if not MIN_POINTS <= len(points) <= MAX_POINTS:
            raise PenError(f"line {number}: a line has {MIN_POINTS} to {MAX_POINTS} points")
        if any(not (0 <= v < SIZE) for v in numbers):
            raise PenError(f"line {number}: coordinates run from 0 to {SIZE - 1}")
        strokes.append(Stroke(pigment, points))
    return strokes


def write(strokes: list[Stroke]) -> str:
    return "".join(f"pen {s.pigment} " + " ".join(f"{x} {y}" for x, y in s.points) + "\n" for s in strokes)


def path_of(stroke: Stroke) -> np.ndarray:
    """The line's centre in program units before the hand's wobble: a Catmull-Rom curve through its points."""
    points = np.asarray(stroke.points, dtype=np.float64)
    if len(points) == 2:
        n = max(2, int(np.linalg.norm(points[1] - points[0])))
        return points[0] + (points[1] - points[0]) * np.linspace(0, 1, n)[:, None]
    padded = np.concatenate([points[:1], points, points[-1:]])
    out = []
    for i in range(len(padded) - 3):
        p0, p1, p2, p3 = padded[i : i + 4]
        n = max(2, int(np.linalg.norm(p2 - p1)))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3))
    out.append(points[-1:])
    return np.concatenate(out)


def _wave(rng, length, period, n):
    knots = rng.uniform(-1, 1, int(length / period) + 3)
    return np.interp(np.linspace(0, len(knots) - 1.001, n), np.arange(len(knots)), knots)


def _hand(path, rng):
    """A slight wobble across the line and a changing pressure; the ends taper."""
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = float(steps.sum())
    tangent = np.gradient(path, axis=0) if len(path) > 1 else np.ones_like(path)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    path = path + normal * (0.6 * _wave(rng, length, 40.0, len(path)))[:, None]
    radius = 0.5 * WIDTH * (1 + 0.15 * _wave(rng, length, 50.0, len(path)))
    from_end = np.minimum(np.concatenate([[0], np.cumsum(steps)]), np.concatenate([np.cumsum(steps[::-1])[::-1], [0]]))
    return path, radius * (0.65 + 0.35 * np.clip(from_end / 6.0, 0, 1))


_GRAIN = None


def _grain():
    """The paper's tooth for the pen, the same every time: a fine grain for edges and a coarse one for gaps."""
    global _GRAIN
    if _GRAIN is None:
        rng = np.random.default_rng(_PAPER_SEED)
        size = PIXELS * OVER

        def field(blur):
            noise = Image.fromarray((rng.random((size, size)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))
            a = np.asarray(noise, dtype=np.float32)
            return (a - a.mean()) / a.std()

        _GRAIN = field(1.2), field(2.4)
    return _GRAIN


def _cover(stroke: Stroke, index: int) -> tuple[tuple[slice, slice], np.ndarray]:
    """How much one line covers each pixel of its box on the picture, 0 to 1."""
    rng = np.random.default_rng(zlib.crc32(repr((index, stroke)).encode()))
    path, radius = _hand(path_of(stroke), rng)
    k = SCALE * OVER
    margin = 4
    x0, y0 = np.floor(path.min(axis=0) - margin).astype(int)
    x1, y1 = np.ceil(path.max(axis=0) + margin).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, SIZE), min(y1, SIZE)
    mask = Image.new("L", ((x1 - x0) * k, (y1 - y0) * k), 0)
    pen = ImageDraw.Draw(mask)
    for (x, y), r in zip((path - [x0, y0]) * k, radius * k):
        pen.ellipse([x - r, y - r, x + r, y + r], fill=255)
    soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.0 * OVER)), dtype=np.float32) / 255.0
    fine, coarse = (g[y0 * k : y1 * k, x0 * k : x1 * k] for g in _grain())
    ink = soft > 0.5 + 0.25 * np.clip(fine, -1.4, 1.4)
    ink &= ~((coarse > 1.9) & (soft < 0.99))  # the paper shows through a waxy line here and there
    tone = ink * (0.84 + 0.14 * np.clip(0.5 + 0.3 * coarse, 0, 1))
    small = Image.fromarray((tone * 255).astype(np.uint8)).resize(((x1 - x0) * SCALE, (y1 - y0) * SCALE), Image.Resampling.BOX)
    return (slice(y0 * SCALE, y1 * SCALE), slice(x0 * SCALE, x1 * SCALE)), np.asarray(small, dtype=np.float32) / 255.0


def draw(image: Image.Image, strokes: list[Stroke]) -> Image.Image:
    """The painting with the pen lines on top, in order. `image` is the painted picture (PIXELS a side)."""
    picture = np.asarray(image.convert("RGB").resize((PIXELS, PIXELS)) if image.size != (PIXELS, PIXELS) else image.convert("RGB"), dtype=np.float32).copy()
    for index, stroke in enumerate(strokes):
        region, alpha = _cover(stroke, index)
        colour = np.array(tuple(bytes.fromhex(PIGMENTS[stroke.pigment])), dtype=np.float32)
        picture[region] = picture[region] * (1 - alpha[..., None]) + colour * alpha[..., None]
    return Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    import sys

    base = Image.open(sys.argv[1]) if len(sys.argv) > 1 else Image.new("RGB", (PIXELS, PIXELS), (250, 249, 245))
    demo = parse("pen indigo 120 300 160 200 256 160 350 200 390 300\npen white 200 220 230 205 260 200\npen ochre 300 380 330 420\n")
    draw(base, demo).save(sys.argv[2] if len(sys.argv) > 2 else "pen-demo.png")
    print(write(demo), end="")
