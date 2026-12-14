"""A deterministic watercolor renderer with a bounded drawing language.

Programs are written on a 512 by 512 sheet (coordinates 0 to 511); the picture is painted at PIXELS = 1024 a side.
What the paper does:
  bleeding     wet paint spreads into damp paper along the paper's grain: a shape's edge is pushed in and out by a
               noise field and softened, both in proportion to how wet the paper under it is and how wet the brush is
  dark rims    on dry paper pigment gathers at the edge of a wet shape as it dries
  blooms       water laid over paint that is still damp pushes that paint outward into a darker, crinkled front
  mixing       pigments that are still mobile run into each other where the paper is very wet
  granulation  pigment settles in the valleys of the paper's tooth; a pencil only catches its peaks
Shapes are never pointy: a wash rounds every corner of its outline, and a stroke or pencil line is a smooth curve
through its points; a brush stroke swells in the middle and tapers at both ends.
The same program on the same sheet (seed, starting wetness, paper scan) always gives the same picture.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage


SIZE = 512  # the sheet as programs see it
SCALE = 2
PIXELS = SIZE * SCALE  # the sheet as it is painted
SOAK_FROM, SOAK_SPAN = 0.30, 0.55  # paper wetness at which paint starts to run, and the further wetness to run freely
ROUND = 0.34  # how far along each side a wash's corner starts to turn (0.5 would leave no straight side)
MAX_OPS = 48
MAX_EDITS = 12
PIGMENTS = {
    "rose": "d95675", "vermilion": "cf3e30", "coral": "ed8265",
    "ochre": "e9ac3d", "lemon": "eed764", "moss": "7fa346",
    "olive": "527549", "teal": "5a9f9a", "sky": "75b6d6",
    "indigo": "4d639c", "violet": "9b6b9e", "umber": "916a50", "ink": "493d46",
}
DENSITY = {
    name: -np.log(np.maximum(np.array(tuple(bytes.fromhex(rgb)), dtype=np.float32) / 255.0, 0.03))
    for name, rgb in PIGMENTS.items()
}


class ProgramError(ValueError):
    """The submitted drawing program is outside the allowed language."""


def number(value, low, high):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ProgramError(f"Expected a number between {low} and {high}.")
    return value


def points(value, minimum):
    if not isinstance(value, list) or not minimum <= len(value) <= 48:
        raise ProgramError(f"Expected {minimum} to 48 points.")
    for point in value:
        if not isinstance(point, list) or len(point) != 2:
            raise ProgramError("A point is [x, y].")
        for coordinate in point:
            number(coordinate, 0, SIZE - 1)


def oval(value):
    if not isinstance(value, list) or len(value) != 4:
        raise ProgramError("An ellipse is [center_x, center_y, radius_x, radius_y].")
    for index, parameter in enumerate(value):
        number(parameter, 0 if index < 2 else 1, SIZE - 1 if index < 2 else 256)


def pigment(value):
    if not isinstance(value, str) or value not in PIGMENTS:
        raise ProgramError("Choose a pigment from the palette.")


def validate_program(ops):
    if not isinstance(ops, list) or not 1 <= len(ops) <= MAX_OPS:
        raise ProgramError(f"Expected 1 to {MAX_OPS} operations.")
    for op in ops:
        if not isinstance(op, list) or not op or not isinstance(op[0], str):
            raise ProgramError("Each operation is a JSON array beginning with its name.")
        match op:
            case ["wet", shape, amount]:
                oval(shape)
                number(amount, 0.01, 1)
            case ["ellipse", shape, color, load, water]:
                oval(shape)
                pigment(color)
                number(load, 0.01, 1)
                number(water, 0, 1)
            case ["wash", shape, color, load, water]:
                points(shape, 3)
                pigment(color)
                number(load, 0.01, 1)
                number(water, 0, 1)
            case ["stroke", path, width, color, load, water]:
                points(path, 2)
                pigment(color)
                number(width, 1, 48)
                number(load, 0.01, 1)
                number(water, 0, 1)
            case ["pencil", path, width, color, load]:
                points(path, 2)
                pigment(color)
                number(width, 1, 9)
                number(load, 0.01, 1)
            case ["dry", ticks]:
                if type(ticks) is not int:
                    raise ProgramError("Drying takes a whole number of ticks.")
                number(ticks, 1, 8)
            case _:
                raise ProgramError(f"Unknown operation or wrong arguments: {op[0]!r}.")
    return ops


def load_json(text):
    if len(text) > 24_000:
        raise ProgramError("Drawing code is limited to 24,000 characters.")

    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ProgramError("Object keys must be unique.")
        return obj

    try:
        return json.loads(text, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError) as exc:
        raise ProgramError(f"Invalid drawing JSON: {exc}") from exc


def draft(text):
    value = load_json(text)
    if not isinstance(value, dict) or set(value) != {"ops"}:
        raise ProgramError('Submit an object with one "ops" key.')
    return validate_program(value["ops"])


def revise(original, text):
    value = load_json(text)
    if value == {"keep": True} and value.get("keep") is True:
        return validate_program(original)
    if not isinstance(value, dict) or set(value) != {"edits"}:
        raise ProgramError('Use {"keep":true} or an object with one "edits" key.')
    edits = value["edits"]
    if not isinstance(edits, list) or not 1 <= len(edits) <= MAX_EDITS:
        raise ProgramError(f"Expected 1 to {MAX_EDITS} edits.")
    result = list(original)
    for edit in edits:
        match edit:
            case ["append", op]:
                result.append(op)
            case ["replace", index, op] if type(index) is int and 0 <= index < len(result):
                result[index] = op
            case ["delete", index] if type(index) is int and 0 <= index < len(result):
                del result[index]
            case _:
                raise ProgramError("An edit must append, replace, or delete an operation at a valid index.")
    return validate_program(result)


def _noise(rng, cells, size=None):
    """Smooth noise: a small grid of normal draws enlarged with a bicubic filter."""
    size = size or PIXELS
    small = Image.fromarray(rng.standard_normal((cells, cells)).astype(np.float32))
    return np.asarray(small.resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)


def texture_field(seed, paper_scan):
    """The sheet: (tooth in [-0.5, 0.5], above 0 a peak; two fields in about [-1, 1] that push edges; fibre in [0, 1])."""
    rng = np.random.default_rng(seed)
    tooth = 0.20 * _noise(rng, 14) + 0.34 * _noise(rng, 72) + 0.40 * _noise(rng, 230) + 0.30 * _noise(rng, 512)
    tooth += 0.10 * rng.standard_normal((PIXELS, PIXELS), dtype=np.float32)
    tooth *= 0.21 / float(tooth.std())
    if paper_scan is not None:
        with Image.open(paper_scan) as source:
            scan = ImageOps.fit(source.convert("L"), (PIXELS, PIXELS), Image.Resampling.LANCZOS)
        scan_grain = np.asarray(scan, dtype=np.float32) - np.asarray(scan.filter(ImageFilter.GaussianBlur(12 * SCALE)), dtype=np.float32)
        tooth = 0.3 * tooth + np.clip(scan_grain / 32.0, -0.48, 0.48)
    push = []
    for _ in range(2):
        field = 1.0 * _noise(rng, 9) + 0.7 * _noise(rng, 34) + 0.45 * _noise(rng, 120)
        push.append(np.clip(field / float(field.std()), -2.5, 2.5) * 0.5)
    fibre = _noise(rng, 60) + 0.6 * _noise(rng, 200)
    fibre = np.clip(0.5 + 0.28 * fibre / float(fibre.std()), 0.0, 1.0)
    return np.clip(tooth, -0.5, 0.5).astype(np.float32), push, fibre.astype(np.float32)


def rounded(corners, samples=7):
    """A closed outline with every corner of the polygon turned into a curve."""
    p = np.asarray(corners, dtype=np.float64)
    before, after = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
    start, stop = p + ROUND * (before - p), p + ROUND * (after - p)
    t = np.linspace(0.0, 1.0, samples)[None, :, None]
    curve = (1 - t) ** 2 * start[:, None] + 2 * (1 - t) * t * p[:, None] + t**2 * stop[:, None]
    return curve.reshape(-1, 2)


def smooth_path(points, samples=10):
    """A smooth open curve through the points (Catmull-Rom); two points give a straight line."""
    p = np.asarray(points, dtype=np.float64)
    if len(p) == 2:
        return np.linspace(p[0], p[1], samples + 1)
    ends = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
    parts = []
    for i in range(len(p) - 1):
        a, b, c, d = ends[i : i + 4]
        parts.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3))
    return np.vstack(parts + [p[-1][None]])


def footprint(kind, geometry, width=0):
    """(the part of the sheet a step can touch, its shape there as an L image), both in painted pixels."""
    if kind == "ellipse":
        x, y, rx, ry = geometry
        outline = None
        x0, x1, y0, y1 = x - rx, x + rx, y - ry, y + ry
    else:
        outline = rounded(geometry) if kind == "wash" else smooth_path(geometry)
        reach = 0 if kind == "wash" else width
        x0, x1 = outline[:, 0].min() - reach, outline[:, 0].max() + reach
        y0, y1 = outline[:, 1].min() - reach, outline[:, 1].max() + reach
    margin = 26
    left, right = max(0, math.floor(x0 - margin)), min(SIZE, math.ceil(x1 + margin))
    top, bottom = max(0, math.floor(y0 - margin)), min(SIZE, math.ceil(y1 + margin))
    w, h = (right - left) * SCALE, (bottom - top) * SCALE
    over = 2  # the shape is drawn at twice the painted size and averaged down
    k = SCALE * over
    mask = Image.new("L", (w * over, h * over))
    draw = ImageDraw.Draw(mask)
    if kind == "ellipse":
        draw.ellipse((k * (x0 - left), k * (y0 - top), k * (x1 - left), k * (y1 - top)), fill=255)
    elif kind == "wash":
        draw.polygon([(k * (px - left), k * (py - top)) for px, py in outline], fill=255)
    else:
        path = (outline - (left, top)) * k
        steps = np.hypot(*np.diff(path, axis=0).T)
        along = np.concatenate([[0.0], np.cumsum(steps)])
        length = max(float(along[-1]), 1e-6)
        radius = 0.5 * width * k
        count = int(min(4000, max(2, length / max(1.0, 0.3 * radius) + 1)))
        at = np.linspace(0.0, length, count)
        xs, ys = np.interp(at, along, path[:, 0]), np.interp(at, along, path[:, 1])
        # a brush swells and tapers; a pencil keeps its width
        swell = np.ones(count) if kind == "pencil" else 0.55 + 0.45 * np.clip(np.sin(np.pi * at / length), 0.0, 1.0) ** 0.6
        for cx, cy, r in zip(xs, ys, radius * swell):
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    return (slice(top * SCALE, bottom * SCALE), slice(left * SCALE, right * SCALE)), mask.resize((w, h), Image.Resampling.BOX)


def _blur(field, sigma):
    if sigma <= 0.05:
        return field
    if field.ndim == 2:
        return ndimage.gaussian_filter(field, sigma, mode="nearest")
    return np.stack([ndimage.gaussian_filter(field[..., c], sigma, mode="nearest") for c in range(field.shape[-1])], -1)


@dataclass(frozen=True)
class Rendered:
    image: Image.Image
    coverage: float
    paint_operations: int


class Paper:
    def __init__(self, seed, wetness, paper_scan):
        self.tooth, self.push, self.fibre = texture_field(seed, paper_scan)
        self.water = np.clip(wetness * (1 + self.tooth), 0.0, 1.0).astype(np.float32)
        self.mobile = np.zeros((PIXELS, PIXELS, 3), dtype=np.float32)
        self.bound = np.zeros_like(self.mobile)
        self.operations = 0
        self.touched = None  # the box of the sheet any step has reached: (top, bottom, left, right)

    def _reach(self, region):
        rows, cols = region
        box = (rows.start, rows.stop, cols.start, cols.stop)
        if self.touched is None:
            self.touched = box
        else:
            t = self.touched
            self.touched = (min(t[0], box[0]), max(t[1], box[1]), min(t[2], box[2]), max(t[3], box[3]))

    def settle(self, ticks=1, drying=0.986):
        """Time passes: the paper dries a little and mobile pigment sinks into it, deepest in the valleys."""
        self.water *= drying**ticks
        if self.touched is None:
            return
        t = self.touched
        box = (slice(t[0], t[1]), slice(t[2], t[3]))
        rate = np.clip(0.34 - 0.28 * self.water[box] - 0.20 * self.tooth[box], 0.05, 0.65)
        share = 1.0 - (1.0 - rate) ** ticks
        settled = self.mobile[box] * share[..., None]
        self.bound[box] += settled
        self.mobile[box] -= settled

    def _pushed(self, shape, region, amount):
        """The shape with its edge pushed in and out along the paper's grain by up to about `amount` pixels."""
        if amount < 0.3:
            return shape
        rows, cols = np.mgrid[0 : shape.shape[0], 0 : shape.shape[1]].astype(np.float32)
        moved = ndimage.map_coordinates(shape, [rows + amount * self.push[0][region], cols + amount * self.push[1][region]], order=1, mode="constant")
        return moved.astype(np.float32)

    def paint(self, kind, geometry, width, color, load, water_load):
        region, mask = footprint(kind, geometry, width)
        shape = np.asarray(mask, dtype=np.float32) / 255.0
        if not np.any(shape >= 0.5):
            return
        self._reach(region)
        water, tooth = self.water[region], self.tooth[region]
        if kind == "pencil":
            # a dry point rides the peaks of the tooth and skips the valleys
            catch = np.clip(0.50 + 2.3 * tooth - 0.30 * water, 0.03, 1.0)
            self.bound[region] += (shape * load * catch)[..., None] * DENSITY[color]
        else:
            damp = float(np.sum(water * shape) / np.sum(shape))
            soak = min(1.0, max(0.0, (damp - SOAK_FROM) / SOAK_SPAN))  # 0 on merely damp paper, 1 on soaked paper
            wet = soak * (0.35 + 0.65 * water_load)
            edge = self._pushed(shape, region, SCALE * (1.6 + 11.0 * wet + 1.6 * water_load))
            soft = _blur(edge, SCALE * (0.6 + 4.6 * wet))
            run = np.clip((water - SOAK_FROM) / SOAK_SPAN, 0.0, 1.0) * 0.88 * (0.75 + 0.5 * self.fibre[region]) + 0.08 * water_load
            run = np.clip(run, 0.0, 0.95)
            body = (1 - run) * edge + run * soft
            rim = np.clip(edge - _blur(edge, SCALE * 2.4), 0.0, None) * (0.7 + 0.8 * water_load) * (1.0 - soak)
            mass = load * (body + rim) * (1 - 0.50 * tooth)
            added = 0.50 * water_load * edge
            painted = self.mobile[region] + self.bound[region]
            if float(painted.max()) > 0.02 and water_load > 0.05:
                # a bloom: fresh water over paint that is still damp lifts it and carries it to the wet front
                lift = np.clip(1.5 * added * np.clip(4.0 * water * (1.0 - water), 0.0, 1.0), 0.0, 0.55)
                taken = painted * lift[..., None]
                front = self._pushed(shape, region, SCALE * (3.0 + 14.0 * wet))
                front = np.clip(_blur(front, SCALE * 3.5) - 0.82 * front, 0.0, None) * (0.6 + 0.8 * self.fibre[region])
                if float(front.sum()) > 1e-3:
                    part = np.clip(self.mobile[region] / np.maximum(painted, 1e-6), 0.0, 1.0)
                    self.mobile[region] -= taken * part
                    self.bound[region] -= taken * (1 - part)
                    self.mobile[region] += front[..., None] / float(front.sum()) * taken.sum(axis=(0, 1))
            self.mobile[region] += mass[..., None] * DENSITY[color]
            np.minimum(water + added, 1.0, out=water)
            # mixing: mobile pigment runs together where the paper is very wet
            blend = np.clip(1.3 * np.clip((water - SOAK_FROM) / SOAK_SPAN, 0.0, 1.0) ** 2 * (0.6 + 0.8 * self.fibre[region]), 0.0, 0.85)
            if float(blend.max()) > 0.03:
                mobile = self.mobile[region]
                self.mobile[region] = mobile + blend[..., None] * (_blur(mobile, SCALE * (1.5 + 3.5 * wet)) - mobile)
        self.operations += 1
        self.settle()

    def run(self, ops):
        for op in ops:
            match op:
                case ["wet", shape, amount]:
                    region, mask = footprint("ellipse", shape)
                    self._reach(region)
                    damp = np.asarray(mask, dtype=np.float32) / 255.0
                    damp = _blur(self._pushed(damp, region, SCALE * 6.0), SCALE * 4.0)
                    self.water[region] = np.minimum(self.water[region] + 0.7 * amount * damp, 1.0)
                    self.settle()
                case ["dry", ticks]:
                    self.settle(ticks=ticks, drying=0.72)
                case ["ellipse" | "wash" as kind, shape, color, load, water]:
                    self.paint(kind, shape, 0, color, load, water)
                case ["stroke", path, width, color, load, water]:
                    self.paint("stroke", path, width, color, load, water)
                case ["pencil", path, width, color, load]:
                    self.paint("pencil", path, width, color, load, 0.0)

        thickness = self.bound + self.mobile
        paper_rgb = np.array([250.0, 249.0, 244.0], dtype=np.float32)
        relief = self.tooth - np.roll(self.tooth, (2, 2), axis=(0, 1))  # the tooth lit from the upper left
        sheet = (1.0 + 0.020 * self.tooth + 0.030 * relief)[..., None]
        rgb = np.clip(paper_rgb * sheet * np.exp(-thickness), 0, 255)
        visible = np.max(thickness, axis=-1) > 0.095
        return Rendered(Image.fromarray(np.round(rgb).astype(np.uint8)), float(np.mean(visible)), self.operations)


def render(ops, *, seed=0, wetness=0.39, paper_scan: Path | None = None):
    """Replay a program on the same paper and with the same starting moisture. The picture is PIXELS a side."""
    number(wetness, 0, 1)
    return Paper(seed, wetness, paper_scan).run(validate_program(ops))
