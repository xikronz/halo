"""Where things go on a page.

Six kinds of page, each taken from one of the user's reference pages (2026-12-10):
  specimen  two to five different things on a tall sheet, on most pages gathered in a cluster that laps (the guava
            page), on the others spread down the sheet (the dragonfly page); the poem typed in the gaps between them
  stack     one thing three or four times, large, piled along the longer side of the part of the sheet the
            paintings take, each picture turned half round from the one before it (the user's page of pear
            slices, 2026-12-10); a round thing, which a half turn does not change, zigzags along the pile
  album     two to four things gathered in a group on a wide sheet, touching or lapping by a rim, the poem typed
            beside them or in columns in a corner, red seals (the album leaves)
  cover     three or four things cut off by the edges of the sheet, the poem small in the middle, its lines
            stepped (the book cover)
  plate     one thing that fills the sheet, the poem in capitals across it; on slips for one seed in two and
            wherever the paint is too dark for capitals
            (the pear with the lettering over it)
  scatter   one thing many times, tumbled evenly over the sheet, or gathered in one corner with the rest of the
            sheet left empty (the collage of pills; the user: "cluster the cherries ... in the top right corner").
            A thing that does not fill its box (cherries on their stems) keeps clear of the others.
A stack or a scatter may carry a block of flat colour on one end of the sheet, in the thing's own colour made
light, with the paintings on the rest (the user: "have half the page be blue"). A tall stack with its poem spread
uses the same band without the colour: the pile on one end, the poem set in the band next to it.
On a stack and a scatter the poem is printed straight on the sheet (the user, 2026-12-10, likes that better for
one thing painted several times than slips of paper): typed in the gaps, or set to one width with its words
spread apart (the concert poster of the user's references), the type drawn from the seed. Slips are for a plate
and for a poem that finds no room otherwise. The sheet of a page of one thing is tall, square or wide, also
drawn from the seed. Every sheet is cut down to what is on it and a margin, so that no page keeps a wide empty
border (the user: "shrink down the page if there's too much white space").
A page is planned in page units (a sheet starts 1000 units on its short side, KINDS) and differs from seed to
seed: each size, place, angle and choice is drawn from the seed. `plan` draws the page's type (typed lines, slips,
columns ...) once, makes several arrangements of that type and keeps the one that scores best (balanced, nothing
crowded, no great empty field), so a poor draw is thrown away.

Each line of a typed part starts from a drawn offset (a stair, a zigzag, a drift, or a ragged left edge; lines
that would start within about an em of each other are stepped) and then gives way to what is on the page: it
slides off a painting it would touch, and a part that stands beside a painting is pulled toward it until it meets
its outline, so the left or right edge of the poem follows the shape it stands next to (the user, 2026-12-10:
"waterfall/free flowing between lines ... it can move left or right depending on the other objects").

`plan` returns plain numbers and strings (JSON): leaf.page.compose paints it, and a place can be changed by hand.
"""

import math

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from . import ink
from .paper import STOCKS
from .typed import INKS, measure

CELL = 4.0  # page units to a cell of the map of what is taken
KINDS = {
    # sizes: the sheets in page units, one drawn from the seed. cast: "several" different things, or "one" thing painted many times.
    # count: how many paintings the page takes. stocks, modes: what is drawn from when the card does not say.
    # glaze: how far a painting hides the one under it where they overlap (0: both show through).
    "specimen": dict(sizes=((1000, 1333),), cast="several", count=(2, 5), stocks=("watercolor", "speckle", "coldpress"), modes=("typed", "typed", "spread"), glaze=0.35),
    "stack": dict(sizes=((1000, 1400), (1400, 1000)), cast="one", count=(3, 4), stocks=("watercolor", "white", "speckle", "coldpress"), modes=("typed", "spread"), glaze=0.6),
    "album": dict(sizes=((1333, 1000),), cast="several", count=(2, 4), stocks=("rice", "rice", "watercolor"), modes=("typed", "typed", "columns"), glaze=0.75),
    "cover": dict(sizes=((1000, 1400),), cast="several", count=(3, 4), stocks=("kraft", "kraft", "speckle"), modes=("small",), glaze=0.5),
    "plate": dict(sizes=((1000, 1250), (1000, 1000)), cast="one", count=(1, 1), stocks=("watercolor", "speckle", "white", "coldpress"), modes=("caps", "slips"), glaze=0.5),
    "scatter": dict(sizes=((1000, 1333), (1000, 1000), (1333, 1000)), cast="one", count=(6, 8), stocks=("watercolor", "white", "coldpress", "speckle"), modes=("typed", "spread"), glaze=0.75),
}
MODES = ("typed", "slips", "caps", "small", "columns", "spread")
INK_FOR = {"speckle": "graphite", "coldpress": "black", "rice": "sepia", "kraft": "black", "white": "black", "watercolor": "black"}
FULL = 0.5  # a painting that fills less of its box than this (cherries on their stems) never laps another: lapped over each other such paintings tangle
MARKS = ("date", "number", "dots", "legend", "stars", "blots", "seal", "stamp", "tape", "thread")
# mark -> the chance a page carries it when the card names no marks. The date and the seals (1.0), and the
# stitches by this chance, are added to the card's own marks too. A cover never has stitches, even when the
# card asks: its paintings are cut by three or four edges.
USUAL = {
    "specimen": dict(date=1.0, number=0.85, dots=0.85, legend=0.55, stars=0.45, blots=0.4, seal=1.0, stamp=0.0, tape=0.45, thread=0.55),
    "stack": dict(date=1.0, number=0.3, dots=0.35, legend=0.0, stars=0.4, blots=0.2, seal=1.0, stamp=0.3, tape=0.0, thread=0.6),
    "album": dict(date=1.0, number=0.0, dots=0.2, legend=0.0, stars=0.0, blots=0.15, seal=1.0, stamp=0.0, tape=0.35, thread=0.5),
    "cover": dict(date=1.0, number=0.7, dots=0.25, legend=0.0, stars=0.0, blots=0.0, seal=1.0, stamp=0.0, tape=0.3, thread=0.0),
    "plate": dict(date=1.0, number=0.6, dots=0.6, legend=0.0, stars=0.15, blots=0.0, seal=1.0, stamp=0.25, tape=0.35, thread=0.55),
    "scatter": dict(date=1.0, number=0.4, dots=0.5, legend=0.0, stars=0.35, blots=0.25, seal=1.0, stamp=0.3, tape=0.0, thread=0.6),
}
MARGIN = 62.0  # typed poem lines, slips and columns are placed no nearer the sheet's edge than this; capitals, part numerals and small marks (_spot) may come a little nearer


class Shape:
    """A painting's outline, small: for trying places before anything is painted on the page."""

    def __init__(self, piece):
        dark = np.clip((1.0 - piece.through.min(-1)) * 4.0, 0.0, 1.0)
        picture = Image.fromarray((dark * 255).astype(np.uint8))
        factor = 160.0 / max(picture.size)
        self.small = picture.resize((max(2, round(picture.width * factor)), max(2, round(picture.height * factor))), Image.Resampling.BOX)
        self.wide = picture.width / picture.height
        seen = dark > 0.2
        self.rgb = piece.through[seen].mean(0) if seen.any() else np.ones(3)  # the light its paint lets through, by colour
        self.tone = float(self.rgb.mean())
        rows, cols = np.flatnonzero(seen.any(1)), np.flatnonzero(seen.any(0))
        self.fill = float(seen.sum() / ((rows[-1] - rows[0] + 1) * (cols[-1] - cols[0] + 1))) if seen.any() else 0.0  # the painted share of the box round its paint

    def mask(self, long, turn=0.0, flip=False):
        """Where the painting is, in cells, with its longer side `long` page units and turned `turn` degrees."""
        picture = ImageOps.mirror(self.small) if flip else self.small
        factor = (long / CELL) / max(picture.size)
        picture = picture.resize((max(1, round(picture.width * factor)), max(1, round(picture.height * factor))), Image.Resampling.BILINEAR)
        if abs(turn) > 0.05:
            picture = picture.rotate(turn, resample=Image.Resampling.BILINEAR, expand=True)
        return np.asarray(picture) > 50


class Ground:
    """The map of what is taken on the sheet, in cells of CELL page units."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.taken = np.zeros((int(math.ceil(height / CELL)), int(math.ceil(width / CELL))), dtype=bool)
        self._sums = None

    def put(self, mask, cx, cy, grow=0.0):
        """Mark a shape centred on (cx, cy), with `grow` page units of room around it."""
        k = int(round(grow / CELL))
        if k > 0:
            mask = ndimage.binary_dilation(np.pad(mask, k), iterations=k)
        on, of = ink._window(self.taken.shape, mask.shape, int(round(cx / CELL - mask.shape[1] / 2.0)), int(round(cy / CELL - mask.shape[0] / 2.0)))
        if on is not None:
            self.taken[on] |= mask[of]
            self._sums = None

    def box(self, x0, y0, x1, y1, grow=0.0):
        r0, r1 = max(0, int((y0 - grow) // CELL)), min(self.taken.shape[0], int(math.ceil((y1 + grow) / CELL)))
        c0, c1 = max(0, int((x0 - grow) // CELL)), min(self.taken.shape[1], int(math.ceil((x1 + grow) / CELL)))
        if r1 > r0 and c1 > c0:
            self.taken[r0:r1, c0:c1] = True
            self._sums = None

    def free(self, x0, y0, x1, y1):
        """Is the box empty and on the sheet?"""
        if x0 < 0 or y0 < 0 or x1 > self.width or y1 > self.height:
            return False
        if self._sums is None:
            self._sums = np.pad(self.taken.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        r0, r1 = int(y0 // CELL), min(self.taken.shape[0], int(math.ceil(y1 / CELL)))
        c0, c1 = int(x0 // CELL), min(self.taken.shape[1], int(math.ceil(x1 / CELL)))
        s = self._sums
        return int(s[r1, c1] - s[r0, c1] - s[r1, c0] + s[r0, c0]) == 0

    def copy(self):
        other = Ground(self.width, self.height)
        other.taken = self.taken.copy()
        return other


# ---- where the paintings go ----


def _slots(count, pictures, rng):
    """Which picture each of `count` places shows when there are fewer pictures than places: every picture once
    before any twice, and never the same picture in two places running."""
    out = []
    while len(out) < count:
        order = list(rng.permutation(pictures))
        if out and len(order) > 1 and order[0] == out[-1]:
            order.append(order.pop(0))
        out += order
    return [int(i) for i in out[:count]]


def _specimen(shapes, rng, W, H, **how):
    n = len(shapes)
    # the longer side of each painting as a share of the sheet's width (the guava page: 0.49, 0.36, 0.33)
    sizes = {1: [0.58], 2: [0.54, 0.40], 3: [0.50, 0.40, 0.31], 4: [0.46, 0.38, 0.30, 0.20], 5: [0.42, 0.34, 0.28, 0.22, 0.16]}[n]
    rank = list(range(n)) if rng.random() < 0.6 else list(rng.permutation(n))  # the first thing is the largest more often than not
    longs = [0.0] * n
    for size, i in zip(sizes, rank):
        longs[i] = W * size * rng.uniform(0.9, 1.1) * (1.15 if shapes[i].wide < 0.45 or shapes[i].wide > 2.2 else 1.0)
    gathered = rng.random() < 0.7  # gathered in a cluster that laps, as on the guava page, or spread down the sheet
    low = H * (0.64 if gathered else 0.90)
    top = H * (0.20 if gathered else 0.10)
    side = rng.choice([-1.0, 1.0])
    order = list(rng.permutation(n))
    out = [None] * n
    for k, i in enumerate(order):
        y = top + (k + 0.5) / n * (low - top) + rng.normal(0, 0.025 * H)
        x = W / 2 + side * (-1.0) ** k * (rng.uniform(0.05, 0.15) if gathered else rng.uniform(0.09, 0.25)) * W
        out[i] = dict(piece=i, x=float(x), y=float(y), long=float(longs[i]), turn=float(np.clip(rng.normal(0, 5.0), -12, 12)), flip=False)
    return out, (0.20 if gathered else 0.05)


def _stack(shapes, rng, W, H, typed=False, **how):
    """Three or four large pictures of one thing piled along the longer side of the field, each turned half round
    from the one before it and lapping it by a rim (the user's page of pear slices, 2026-12-10). A thing that does
    not fill its box is piled without lapping. A round thing zigzags, the pictures set to either side of the
    pile's line in turn, so that the pile does not read as a string of beads. Beside a typed poem the pile stands to one side."""
    n, down = len(shapes), H >= W
    along, across = (H, W) if down else (W, H)
    slim = max(shapes[0].wide, 1.0 / shapes[0].wide)  # the thing's longer side over its shorter
    lie = 90.0 if (shapes[0].wide < 1.0) == down else 0.0  # its longer side lies across the pile
    lap = rng.uniform(0.05, 0.16) if min(shape.fill for shape in shapes) >= FULL else -0.05
    round_ = 0.8 < float(np.median([shape.wide for shape in shapes])) < 1.25  # the pile, not whichever picture came first
    zig = rng.uniform(0.07, 0.10) if round_ and typed else rng.uniform(0.10, 0.14) if round_ else 0.0  # each way from the pile's line, as shares of `across`
    long = min(across * (rng.uniform(0.44, 0.52) if typed else rng.uniform(0.56, 0.70)) * (0.86 if round_ else 1.0), 0.88 * along * slim / (n * (1.0 - lap)))
    step = math.sqrt(max(0.0, (long / slim * (1.0 - lap)) ** 2 - (2.0 * zig * across) ** 2))  # along a zigzag the centres keep the lapped distance
    side = 0.12 * across + 0.5 * long + zig * across if typed else 0.5 * across
    side = across - side if rng.random() < 0.5 else side
    out = []
    for i in range(n):
        a, c = (along - n * step) / 2.0 + (i + 0.5) * step, side + (-1.0) ** i * across * (zig + rng.uniform(0.01, 0.05) * (0.5 if round_ else 1.0))
        out.append(dict(piece=i, x=float(c if down else a), y=float(a if down else c), long=float(long * rng.uniform(0.95, 1.05)), turn=float(lie + 180.0 * (i % 2) + rng.normal(0, 4.0)), flip=bool(rng.random() < 0.5)))
    return out, 1.0


def _album(shapes, rng, W, H, **how):
    n = len(shapes)
    cx, cy = W * rng.uniform(0.44, 0.60), H * rng.uniform(0.56, 0.66)
    base = H * rng.uniform(0.33, 0.42) * (1.0 if n <= 3 else 0.88)
    reach, phase = base * rng.uniform(0.42, 0.55), rng.uniform(0, 2 * np.pi)
    out = []
    for i in range(n):
        a = phase + 2 * np.pi * i / n + rng.normal(0, 0.25)
        out.append(dict(piece=i, x=float(cx + 1.45 * reach * np.cos(a)), y=float(cy + 0.62 * reach * np.sin(a)), long=float(base * rng.uniform(0.84, 1.1)), turn=float(np.clip(rng.normal(0, 8.0), -18, 18)), flip=False))
    return out, 0.05


def _cover(shapes, rng, W, H, **how):
    """Three or four things, each cut off by one edge of the sheet, with the larger part of its paint on the sheet."""
    n = len(shapes)
    keep = sorted(rng.permutation(4)[:n]) if n < 4 else [0, 1, 2, 3]
    order = list(rng.permutation(n))
    out = [None] * n
    for place, i in zip(keep, order):
        long, turn, flip = W * rng.uniform(0.38, 0.52), rng.uniform(-22, 22), bool(rng.random() < 0.3)
        mask = shapes[i].mask(long, turn, flip)
        rows, cols = np.nonzero(mask)
        if len(rows) == 0:
            rows, cols = np.array([0, mask.shape[0] - 1]), np.array([0, mask.shape[1] - 1])
        # the paint's reach from the painting's centre, in page units
        top, bottom = (rows.min() - (mask.shape[0] - 1) / 2.0) * CELL, (rows.max() - (mask.shape[0] - 1) / 2.0) * CELL
        left, right = (cols.min() - (mask.shape[1] - 1) / 2.0) * CELL, (cols.max() - (mask.shape[1] - 1) / 2.0) * CELL
        on = rng.uniform(0.60, 0.82)  # the share of its height or width that is on the sheet
        if place == 0:  # cut by the top
            x, y = rng.uniform(0.40, 0.72) * W, on * (bottom - top) - bottom
        elif place == 1:  # by the left
            x, y = on * (right - left) - right, rng.uniform(0.27, 0.42) * H
        elif place == 2:  # by the right
            x, y = W - left - on * (right - left), rng.uniform(0.58, 0.72) * H
        else:  # by the bottom
            x, y = rng.uniform(0.28, 0.52) * W, H - top - on * (bottom - top)
        out[i] = dict(piece=i, x=float(x), y=float(y), long=float(long), turn=float(turn), flip=flip)
    return out, 0.02


def _plate(shapes, rng, W, H, **how):
    wide = shapes[0].wide  # the painting fits a box of 0.80 by 0.78 of the sheet
    long = min(0.80 * W, 0.78 * H * wide) if wide >= 1 else min(0.78 * H, 0.80 * W / wide)
    return [dict(piece=0, x=float(W * rng.uniform(0.47, 0.53)), y=float(H * rng.uniform(0.50, 0.54)), long=float(long), turn=float(rng.normal(0, 2.5)), flip=False, fine=True)], 1.0


def _scatter(shapes, rng, W, H, typed=False, gather=False):
    n = len(shapes)
    full = min(shape.fill for shape in shapes) >= FULL  # every picture shown, not only the one in the first place
    base = math.sqrt(W * H / 1.333) * rng.uniform(0.27, 0.34) * min(1.0, (6.5 / n) ** 0.5) * (0.62 if gather else 0.84 if typed or not full else 1.0)
    round_ = 0.8 < shapes[0].wide < 1.25
    points, clear = [], 0
    if gather:  # in one corner of the sheet, the rest left empty
        cx, cy = W * (0.31 if rng.random() < 0.5 else 0.69), H * (0.29 if rng.random() < 0.6 else 0.71)
        points = [(cx + rng.normal(0, 0.45 * base), cy + rng.normal(0, 0.45 * base)) for _ in range(n)]
    elif typed:  # a clearing for the poem: two places side by side that the paintings keep away from
        x, y = W * rng.uniform(0.36, 0.64), H * rng.uniform(0.28, 0.72)
        points, clear = [(x - 0.13 * W, y), (x + 0.13 * W, y)], 2
    for _ in range(n + clear - len(points)):
        tries = np.column_stack([rng.uniform(0.10, 0.90, 40) * W, rng.uniform(0.08, 0.92, 40) * H])
        if points:
            gaps = np.min(np.hypot(tries[:, None, 0] - np.array(points)[None, :, 0], tries[:, None, 1] - np.array(points)[None, :, 1]), axis=1)
            points.append(tuple(tries[int(np.argmax(gaps))]))
        else:
            points.append(tuple(tries[0]))
    out = []
    for i, (x, y) in enumerate(points[clear:]):
        turn = rng.uniform(0, 360) if round_ else rng.uniform(-55, 55)
        out.append(dict(piece=i, x=float(x), y=float(y), long=float(base * rng.uniform(0.88, 1.12)), turn=float(turn), flip=bool(rng.random() < 0.5)))
    return out, (0.16 if full else 0.03)


ARRANGE = {"specimen": _specimen, "stack": _stack, "album": _album, "cover": _cover, "plate": _plate, "scatter": _scatter}


def _corner(mask, place):
    return int(round(place["y"] / CELL - mask.shape[0] / 2.0)), int(round(place["x"] / CELL - mask.shape[1] / 2.0))


def _shared(a, at_a, b, at_b):
    """Cells two shapes share, as a share of the smaller shape."""
    top, left = max(at_a[0], at_b[0]), max(at_a[1], at_b[1])
    bottom, right = min(at_a[0] + a.shape[0], at_b[0] + b.shape[0]), min(at_a[1] + a.shape[1], at_b[1] + b.shape[1])
    if bottom <= top or right <= left:
        return 0.0
    both = a[top - at_a[0] : bottom - at_a[0], left - at_a[1] : right - at_a[1]] & b[top - at_b[0] : bottom - at_b[0], left - at_b[1] : right - at_b[1]]
    return float(both.sum()) / max(1.0, float(min(a.sum(), b.sum())))


def _settle_paintings(places, masks, allow, rng, W, H, inside=True):
    """Move paintings that lap over each other by more than `allow` apart, and keep them on the sheet."""
    for _ in range(60):
        moved = False
        for i in range(len(places)):
            for j in range(i + 1, len(places)):
                if _shared(masks[i], _corner(masks[i], places[i]), masks[j], _corner(masks[j], places[j])) > allow:
                    dx, dy = places[j]["x"] - places[i]["x"], places[j]["y"] - places[i]["y"]
                    far = math.hypot(dx, dy)
                    if far < 1.0:
                        angle = rng.uniform(0, 2 * np.pi)
                        dx, dy, far = math.cos(angle), math.sin(angle), 1.0
                    for place, sign in ((places[i], -1.0), (places[j], 1.0)):
                        place["x"] += sign * 9.0 * dx / far
                        place["y"] += sign * 9.0 * dy / far
                    moved = True
        if inside:
            for place, mask in zip(places, masks):
                half_w, half_h = mask.shape[1] * CELL / 2.0, mask.shape[0] * CELL / 2.0
                place["x"] = float(min(max(place["x"], 0.045 * W + half_w), W - 0.045 * W - half_w)) if 2 * half_w < 0.9 * W else W / 2
                place["y"] = float(min(max(place["y"], 0.05 * H + half_h), H - 0.05 * H - half_h)) if 2 * half_h < 0.9 * H else H / 2
        if not moved:
            break
    return places


# ---- where the poem goes ----


def _offsets(widths, size, rng, style):
    """Where each line of a part would start if nothing were in its way, in page units from the part's place."""
    n, widest = len(widths), max(widths)
    if style == "stairs":
        step = rng.uniform(1.3, 2.8) * size * rng.choice([-1.0, 1.0])
        offsets = [i * step for i in range(n)]
    elif style == "drift":  # each line centred on an axis that wanders
        walk = np.cumsum(rng.normal(0, 1.2 * size, n))
        offsets = [float(walk[i] + (widest - widths[i]) / 2.0) for i in range(n)]
    elif style == "zigzag":
        swing = rng.uniform(1.8, 3.4) * size * rng.choice([-1.0, 1.0])
        offsets = [swing * (i % 2) + rng.normal(0, 0.5 * size) for i in range(n)]
    else:  # "ragged": the right ends near one line, the left ends where they fall
        offsets = [widest - w + rng.normal(0, 0.6 * size) for w in widths]
    if n > 1 and max(abs(b - a) for a, b in zip(offsets, offsets[1:])) < 1.2 * size:  # lines of one length would stand flush: step them
        step = rng.uniform(1.3, 2.8) * size * rng.choice([-1.0, 1.0])
        offsets = [o + i * step for i, o in enumerate(offsets)]
    low = min(offsets)
    return [float(o - low + rng.normal(0, 0.18 * size)) for o in offsets]


def _flow(ground, widths, size, lead, x, y, offsets, pull, gap):
    """Set a part's lines from (x, y) downward: each starts from its offset, slides off whatever it would touch,
    and with `pull` ("left" or "right") moves toward the thing on that side until it meets it. Returns the left
    end and baseline of every line, or None when a line finds no room."""
    up, down = 0.80 * size, 0.28 * size
    out, before = [], None
    for i, width in enumerate(widths):
        base = y + i * lead
        box = lambda at: (at - gap, base - up - 0.25 * gap, at + width + gap, base + down + 0.25 * gap)  # noqa: E731
        want, at = x + offsets[i], None
        for k in range(0, int(4.5 * size / CELL) + 1):  # the nearest free place, looking both ways
            for step in ((0,) if k == 0 else (k, -k)):
                if ground.free(*box(want + step * CELL)) and MARGIN <= want + step * CELL and want + step * CELL + width <= ground.width - MARGIN:
                    at = want + step * CELL
                    break
            if at is not None:
                break
        if at is None:
            return None
        if pull:
            sign, moved = (-1.0 if pull == "left" else 1.0), at
            for k in range(1, int(3.4 * size / CELL) + 1):
                nxt = at + sign * k * CELL
                if nxt < MARGIN or nxt + width > ground.width - MARGIN:
                    break
                if not ground.free(*box(nxt)):
                    moved = at + sign * (k - 1) * CELL  # met the outline: stay one step short of it
                    break
            else:
                moved = at  # nothing there within reach: stay
            at = moved
        if before is not None and abs(at - before) > 5.0 * size:  # two lines of one part stay within sight of each other
            at = before + math.copysign(5.0 * size, at - before)
            if not ground.free(*box(at)):
                return None
        out.append((float(at), float(base)))
        before = at
    return out


def _part_box(lines, widths, size):
    return (min(x for x, _ in lines), min(y for _, y in lines) - 0.8 * size, max(x + w for (x, _), w in zip(lines, widths)), max(y for _, y in lines) + 0.28 * size)


def _place_part(ground, things, widths, size, lead, rng, zone=None, after=None):
    """Find the place of one typed part. `things`: how far every cell is from the nearest painting (page units).
    `zone`: (x, y) the part's middle is drawn to. `after`: the box of the part before it, which this one follows
    in reading order. Returns (lines, box, cost) of the best place found, or None."""
    W, H = ground.width, ground.height
    block_h = (len(widths) - 1) * lead + 1.1 * size
    best = None
    styles = ["stairs", "zigzag", "stairs", "zigzag", "drift", "ragged"]
    for _ in range(2):
        style = styles[int(rng.integers(0, len(styles)))]
        offsets = _offsets(widths, size, rng, style)
        reach = max(o + w for o, w in zip(offsets, widths))
        xs = np.arange(MARGIN, W - MARGIN - reach, 8 * CELL)
        ys = np.arange(MARGIN + size, H - MARGIN - block_h + size, 8 * CELL)
        if not len(xs) or not len(ys):
            continue
        for x in xs:
            for y in ys:
                pull = (None, "left", "right")[int(rng.integers(0, 3))]
                lines = _flow(ground, widths, size, lead, float(x + rng.uniform(-14, 14)), float(y + rng.uniform(-14, 14)), offsets, pull, gap=0.55 * size)
                if lines is None:
                    continue
                box = _part_box(lines, widths, size)
                cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
                rim = [(box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3]), (cx, box[1]), (cx, box[3]), (box[0], cy), (box[2], cy)]
                near = min(float(things[min(things.shape[0] - 1, int(py // CELL)), min(things.shape[1] - 1, int(px // CELL))]) for px, py in rim)
                cost = abs(near - 1.6 * size) / size * 0.55  # best at 1.6 sizes from the nearest painting
                cost += 0.9 * max(0.0, (MARGIN * 1.5 - min(box[0], box[1], W - box[2], H - box[3])) / MARGIN)
                if zone is not None:
                    cost += 2.2 * math.hypot(cx - zone[0], cy - zone[1]) / W
                if after is not None:  # the next part reads after this one: lower, or to its right at about the same height
                    if cy < after[1] + 0.3 * size or (cx < (after[0] + after[2]) / 2.0 and box[1] < after[3] + 0.6 * size):  # a part to the left of the one before it starts a clear line lower
                        cost += 3.0
                    gap = max(after[0] - box[2], box[0] - after[2], after[1] - box[3], box[1] - after[3])
                    cost += 0.5 * abs(gap - 4.0 * size) / (6.0 * size)
                cost += rng.uniform(0, 0.35)
                if best is None or cost < best[2]:
                    best = (lines, box, cost)
    return best


def _typed(kind, ground, things, parts, rng, W, H, size, role, zone=None):
    """The poem typed in the gaps: each part where it finds room. Returns (text entries, the boxes of the parts,
    cost, the map of what is taken with the parts marked) or None when a part finds no room."""
    lead = size * rng.uniform(1.12, 1.34)
    ground = ground.copy()
    zones = [None] * len(parts)
    if kind == "specimen" and len(parts) == 2 and rng.random() < 0.5:
        left_first = rng.random() < 0.7
        zones = [(W * (0.28 if left_first else 0.70), H * rng.uniform(0.60, 0.74)), (W * (0.70 if left_first else 0.30), H * rng.uniform(0.76, 0.88))]
    elif kind == "album":
        corner = (W * (0.16 if rng.random() < 0.5 else 0.84), H * 0.22)
        zones = [corner] + [None] * (len(parts) - 1)
    if zone is not None:  # the card says where the poem starts
        zones = [(W * zone[0], H * zone[1])] + [None] * (len(parts) - 1)
    entries, boxes, cost, before = [], [], 0.0, None
    for part, zone in zip(parts, zones):
        widths = [measure(role, line, size) for line in part]
        found = _place_part(ground, things, widths, size, lead, rng, zone, before)
        if found is None:
            return None
        lines, box, part_cost = found
        fade_line = int(rng.integers(0, len(part))) if rng.random() < 0.55 else -1  # one line of a part may start or end faint
        for i, ((x, y), text) in enumerate(zip(lines, part)):
            entry = dict(text=text, x=x, y=y, turn=float(rng.normal(0, 0.35)))
            if i == fade_line:
                entry["fade"] = ["left" if rng.random() < 0.6 else "right", float(rng.uniform(0.25, 0.5))]
            entries.append(entry)
        ground.box(*box, grow=0.9 * size)
        boxes.append(box)
        cost += part_cost
        before = box
    return entries, boxes, cost, ground


def _slips(parts, rng, W, H, size, role, anchor):
    """The poem on slips of paper, one line a slip, laid over the paintings around `anchor`: each slip a little
    to one side of the one above it and not quite level. A slip turns about its middle, a long one by less, and
    the slips lie far enough apart that none is cut by the next."""
    lines = [line for part in parts for line in part]
    lead = size * rng.uniform(1.70, 1.90)
    widths = [measure(role, line, size) for line in lines]
    swing, side = rng.uniform(0.03, 0.09) * W, rng.choice([-1.0, 1.0])
    extra = 0.7 * lead if len(parts) > 1 else 0.0  # a wider step between the two parts
    total = (len(lines) - 1) * lead + extra * (len(parts) - 1)
    y = min(max(anchor[1] - total / 2.0, MARGIN + size), H - MARGIN - total - size)
    entries, boxes, at = [], [], 0
    for p, part in enumerate(parts):
        for _ in part:
            width = widths[at]
            x = anchor[0] - width / 2.0 + side * (-1.0) ** at * swing * rng.uniform(0.5, 1.2)
            x = min(max(x, MARGIN), W - MARGIN - width)
            turn = float(np.clip(rng.normal(0, 1.2), -2.4, 2.4)) * min(1.0, 7.0 * size / max(width, 1.0))  # a long slip turns less, so that its far end stays clear of the slips over and under it
            # marks.slip turns a slip about the left end of its baseline: that end is moved so that the middle stays at y
            entries.append(dict(text=lines[at], x=float(x), y=float(y + 0.5 * width * math.sin(math.radians(turn))), turn=turn, seed=int(rng.integers(0, 1_000_000))))
            boxes.append((x - 0.6 * size, y - 1.2 * size, x + width + 0.6 * size, y + 0.7 * size))
            y += lead
            at += 1
        y += extra
    return entries, boxes


def _spread(parts, left, top, wide, size, lead, role, upper=False):
    """Every line set to the width `wide` by opening the gaps between its words, one entry a word (the concert
    poster of the user's references, 2026-12-10: "have words be strided across the page"). A line of one word
    starts at the left; in capitals it stands in the middle. Returns (entries, the box of each line)."""
    entries, boxes, y = [], [], top + 0.8 * size
    for part in parts:
        for line in part:
            words = (line.upper() if upper else line).split()
            used = sum(measure(role, word, size) for word in words)
            gap = (wide - used) / max(1, len(words) - 1)
            x = left + (wide - used) / 2.0 if upper and len(words) == 1 else left
            for word in words:
                entries.append(dict(text=word, x=float(x), y=float(y), turn=0.0))
                x += measure(role, word, size) + gap
            boxes.append((left, y - 0.8 * size, left + wide, y + 0.28 * size))
            y += lead
        y += 0.8 * lead
    return entries, boxes


def _columns(ground, parts, rng, W, H, size, role):
    """The poem in columns read downward, the first line the rightmost column, as on an album leaf: in whichever
    upper corner is free. Returns (entries, boxes) or None."""
    lines = [line for part in parts for line in part]
    widths = [measure(role, line, size) for line in lines]
    pitch = size * rng.uniform(1.5, 1.8)
    starts, n = set(), 0
    for part in parts[:-1]:
        n += len(part)
        starts.add(n)  # a line that begins a later part
    gap = pitch * rng.uniform(0.8, 1.2)  # between the parts, on top of the pitch
    across = [i * pitch + gap * sum(1 for start in starts if start <= i) for i in range(len(lines))]
    block = across[-1] + size
    first = bool(rng.random() < 0.5)
    for right in (first, not first):
        for _ in range(30):
            x_right = (W - MARGIN - rng.uniform(0, 0.08) * W) if right else (MARGIN + block + rng.uniform(0, 0.08) * W)
            top = MARGIN + rng.uniform(0.0, 0.10) * H
            entries, boxes, ok = [], [], True
            for i, (line, width) in enumerate(zip(lines, widths)):
                x = x_right - across[i] - 0.75 * size
                y = top + rng.uniform(0.0, 1.6) * size * (i % 2) + i * rng.uniform(0.0, 0.5) * size
                box = (x - 0.3 * size, y, x + 0.8 * size, y + width)
                if not ground.free(box[0] - 0.4 * size, box[1] - 0.4 * size, box[2] + 0.4 * size, box[3] + 0.4 * size) or box[3] > H - MARGIN:
                    ok = False
                    break
                entries.append(dict(text=line, x=float(x), y=float(y), turn=-90.0))
                boxes.append(box)
            if ok:
                return entries, boxes
    return None


# ---- the small things ----


def _spot(ground, width, height, rng, near=None, reach=None, room=14.0, below=None):
    """A free place for something `width` by `height`: its top left corner, the free place closest to `near`
    among draws spread about `reach` around it, or a drawn one when `near` is None. `below`: the place lies wholly
    above this height. None when there is none."""
    W, H = ground.width, ground.height
    best = None
    for _ in range(260):
        if near is None:
            x, y = rng.uniform(MARGIN, W - MARGIN - width), rng.uniform(MARGIN, H - MARGIN - height)
        else:
            far = reach or 0.3 * W
            x, y = near[0] - width / 2 + rng.normal(0, far / 2.0), near[1] - height / 2 + rng.normal(0, far / 2.0)
        if x < MARGIN * 0.7 or y < MARGIN * 0.7 or x + width > W - MARGIN * 0.7 or y + height > H - MARGIN * 0.7:
            continue
        if below is not None and y + height > below:
            continue
        if not ground.free(x - room, y - room, x + width + room, y + height + room):
            continue
        cost = 0.0 if near is None else math.hypot(x + width / 2 - near[0], y + height / 2 - near[1])
        if best is None or cost < best[0]:
            best = (cost, float(x), float(y))
            if near is None:
                break
    return None if best is None else (best[1], best[2])


def _marks(kind, wanted, ground, places, masks, boxes, rng, W, H, text_size, ink_name, date, number, names, mode, colour=None):
    """The small things of a page, each where it finds room. `wanted`: the marks to try for. `colour`: the
    block of colour's (top, bottom), or None. Returns (mark entries, text entries for the typed ones)."""
    marks, typed_out = [], []
    ground = ground.copy()
    tops = sorted(((place["y"] - mask.shape[0] * CELL / 2.0, place["x"]) for place, mask in zip(places, masks)))
    top = min([tops[0][0]] + [box[1] for box in boxes])  # where the paintings and the poem begin and end; small marks are placed next to this span, so that the sheet can be cut close
    foot = max([place["y"] + mask.shape[0] * CELL / 2.0 for place, mask in zip(places, masks)] + [box[3] for box in boxes])

    def typed(text, x, y, size, role="typewriter", ink_=None, wear=None, track=0.0, turn=0.0):
        typed_out.append(dict(role=role, ink=ink_ or ink_name, wear=wear, size=float(size), track=track, lines=[dict(text=text, x=float(x), y=float(y), turn=float(turn))]))
        ground.box(x, y - 0.8 * size, x + measure(role, text, size, track), y + 0.3 * size, grow=0.5 * size)

    if "date" in wanted and date:
        size = text_size * rng.uniform(0.80, 0.95)
        width = measure("typewriter", date, size)
        band = 0.18 * H  # the date stays at the top of the sheet (the user, 2026-12-10: "a date at the top")
        corners = [(W - MARGIN - width / 2.0 - rng.uniform(0, 0.05) * W, MARGIN + rng.uniform(0.4, 1.6) * size), (MARGIN + width / 2.0 + rng.uniform(0, 0.05) * W, MARGIN + rng.uniform(0.4, 1.6) * size)]
        if rng.random() < 0.4:
            corners.reverse()
        nears = []
        if kind == "specimen" and tops:  # over the painting that reaches highest on the right half, as the number over the pear
            right = [t for t in tops if t[1] > W * 0.45] or tops
            over = (right[0][1] + rng.uniform(-0.04, 0.08) * W, max(MARGIN + size, right[0][0] - rng.uniform(1.6, 3.2) * size))
            if over[1] + size < band:
                nears.append(over)
        above = top - 0.4 * size  # first over everything else, so that the date does not share a row with the poem
        for near, below in [(near, above) for near in nears + corners if above > near[1] + 1.1 * size] + [(near, band) for near in nears + corners + [(W / 2.0, MARGIN + size)]]:
            spot = _spot(ground, width, 1.1 * size, rng, near=near, reach=0.16 * W, below=below)
            if spot:
                typed(date, spot[0], spot[1] + 0.85 * size, size, wear=0.5)
                typed_out[-1]["date"] = True
                break
    if "number" in wanted or "dots" in wanted:
        # the studs over the plate number: in the middle gap of a specimen or album page, just over or under what is on the others
        label = f"{number}." if number is not None and "number" in wanted else None
        size = text_size * rng.uniform(2.3, 3.0)
        width = measure("sans", label, size) if label else 0.0
        radius = text_size * rng.uniform(0.34, 0.46)
        pattern = ("triangle", "triangle", "row", "pair", "column", "one")[int(rng.integers(0, 6))] if "dots" in wanted else None
        dots_h = {None: 0.0, "triangle": 6.1, "row": 2.2, "pair": 2.2, "column": 9.8, "one": 2.2}[pattern] * radius  # marks.dots sets studs 3.9 radii apart
        dots_w = {None: 0.0, "triangle": 6.7, "row": 9.8, "pair": 5.8, "column": 2.2, "one": 2.2}[pattern] * radius
        beside = pattern is not None and label is not None and rng.random() < 0.25  # studs to the left of the number instead of over it
        block_w = (dots_w + 0.5 * size + width) if beside else max(width, dots_w)
        block_h = max(0.8 * size, dots_h) if beside else (0.8 * size if label else 0.0) + dots_h + (0.35 * size if pattern and label else 0.0)
        near = (W * rng.uniform(0.38, 0.62), H * rng.uniform(0.45, 0.68)) if kind in ("specimen", "album") else (W * rng.uniform(0.12, 0.88), top - block_h if rng.random() < 0.5 else foot + block_h)
        rows = ground.copy()
        for box in boxes if label else ():  # the number kept out of the poem's rows, where it would read as a part's numeral
            rows.box(0.0, box[1] - 0.6 * size, W, box[3] + 0.6 * size)
        spot = _spot(rows, block_w, block_h, rng, near=near, reach=0.34 * W)
        if spot:
            x, y = spot
            finish = ("black", "black", "black", "steel", "brass", "copper")[int(rng.integers(0, 6))]
            if pattern and beside:
                marks.append(dict(kind="dots", x=x + dots_w / 2.0, y=y + block_h / 2.0, radius=float(radius), pattern=pattern, finish=finish))
            elif pattern:
                marks.append(dict(kind="dots", x=x + block_w / 2.0, y=y + dots_h / 2.0, radius=float(radius), pattern=pattern, finish=finish))
            if label:
                at_x = x + (dots_w + 0.5 * size if beside else (block_w - width) / 2.0)
                typed_out.append(dict(role="sans", ink="black", wear=0.16, size=float(size), track=0.0, lines=[dict(text=label, x=float(at_x), y=float(y + block_h - 0.05 * size), turn=0.0)]))
            ground.box(x, y, x + block_w, y + block_h, grow=0.6 * text_size)
    if "legend" in wanted and names:
        # a column of initials with colons, as the "a : n :" of the guava page: the things on the page by their first letters
        size = text_size * rng.uniform(1.25, 1.5)
        letters = [name.strip()[0].lower() for name in names if name.strip()]
        letters = (letters * 4)[: int(rng.integers(3, 5))] if letters else []
        step, lead = rng.uniform(1.4, 2.4) * size, rng.uniform(1.5, 2.0) * size
        width, height = measure("typewriter", "a   :", size) + step, lead * len(letters)
        spot = _spot(ground, width, height, rng, near=(W * rng.uniform(0.2, 0.5), H * rng.uniform(0.72, 0.9)), reach=0.5 * W) if letters else None
        if spot:
            for i, letter in enumerate(letters):
                x = spot[0] + (step if i % 2 == 0 else 0.0)
                typed(f"{letter}  :", x + measure("typewriter", "m", size) - measure("typewriter", letter, size), spot[1] + 0.85 * size + i * lead, size, ink_="black" if ink_name == "graphite" else ink_name, wear=0.4, track=0.12)
    if "seal" in wanted:
        side = text_size * rng.uniform(2.0, 2.8)
        if boxes and kind in ("album", "specimen") and mode in ("typed", "columns"):
            last = boxes[-1]
            near = ((last[0] + last[2]) / 2.0 + rng.uniform(-1, 1) * text_size, last[3] + side * 0.9) if mode == "columns" else (last[2] - rng.uniform(0, 2) * text_size, last[3] + side * 0.9)
        else:
            near = (W * (0.14 if rng.random() < 0.5 else 0.86), foot - 1.25 * side)
        paper = ground.copy()
        if colour:  # on the paper, where the carved letters show white: near the middle of the paper's part
            paper.box(0.0, colour[0], W, colour[1])
            near = (near[0], (colour[1] + H) / 2.0 if colour[0] <= 0.0 else colour[0] / 2.0)
        spot = _spot(paper, side, 2.5 * side, rng, near=near, reach=0.22 * W) or _spot(paper, side, 2.5 * side, rng) or _spot(ground, side, 2.5 * side, rng)  # without a block, paper is the ground
        if spot:  # the red seal with its letters cut out, and under it its partner the other way round: "2" over "小" in red inside a red frame
            for word, wide, tall, down in (("INK/LING", side, 1.0, 0.0), ("2/小", 0.74 * side, 1.7, 1.22 * side)):
                marks.append(dict(kind="seal", x=float(spot[0] + (side - wide) / 2.0), y=float(spot[1] + down), side=float(wide), tall=tall, text=word, carved=tall == 1.0, turn=float(np.clip(rng.normal(0, 2.5), -3.0, 3.0)), seed=int(rng.integers(0, 1_000_000))))
            ground.box(spot[0], spot[1], spot[0] + side, spot[1] + 2.5 * side, grow=0.5 * text_size)
    if "stamp" in wanted and date:
        height = W * rng.uniform(0.15, 0.2)
        width = height * rng.uniform(1.5, 1.75)
        reach = max(width, height)
        spot = _spot(ground, reach, reach, rng, near=(W * (0.80 if rng.random() < 0.7 else 0.2), foot - reach / 2.0), reach=0.3 * W, room=4.0)
        if spot:
            upper = names[0] if names else "inkling"
            upper = upper if len(upper) <= 10 else (upper.split() or ["inkling"])[-1][:14]  # a long name gives its last word, the thing's own ("pair of cherries": "cherries"); marks.stamp makes the letters smaller past ten
            marks.append(dict(kind="stamp", x=spot[0] + reach / 2, y=spot[1] + reach / 2, width=float(width), height=float(height), upper=upper, lower=date if "date" not in wanted or rng.random() < 0.5 else (f"no. {number}" if number is not None else date), turn=float(rng.uniform(-32, 24)), ink=("moss", "indigo", "vermilion", "black")[int(rng.integers(0, 4))], seed=int(rng.integers(0, 1_000_000))))
            ground.box(spot[0], spot[1], spot[0] + reach, spot[1] + reach)
    if "tape" in wanted:  # a strip of paper tape over the top of a painting or two, as if it held them to the sheet
        for i in rng.permutation(len(places))[: int(rng.integers(1, 3))]:
            row = int(np.flatnonzero(masks[i].any(1))[0])  # the highest painted row, and the middle of what is painted in it
            at = (float(np.flatnonzero(masks[i][row]).mean()) - masks[i].shape[1] / 2.0, row - masks[i].shape[0] / 2.0)
            if not (0.0 < places[i]["x"] + at[0] * CELL < W and 0.0 < places[i]["y"] + at[1] * CELL < H):  # that top is cut off by the edge (a cover)
                continue
            marks.append(dict(kind="tape", x=float(places[i]["x"] + at[0] * CELL), y=float(places[i]["y"] + at[1] * CELL + 0.01 * W), length=float(W * rng.uniform(0.075, 0.115)), turn=float(rng.uniform(-38, 38)), tint=int(rng.integers(0, 4)), seed=int(rng.integers(0, 1_000_000))))
    if "blots" in wanted:
        colours = ("olive", "teal", "indigo", "umber", "moss", "violet")
        pigment = colours[int(rng.integers(0, len(colours)))]
        start = _spot(ground, 0.2 * W, 0.06 * W, rng, room=6.0)
        if start:
            x, y = start[0] + 0.03 * W, start[1] + 0.03 * W
            for i in range(int(rng.integers(2, 4))):
                radius = W * rng.uniform(0.012, 0.03)
                marks.append(dict(kind="blot", x=float(x), y=float(y + rng.normal(0, 0.01) * W), radius=float(radius), pigment=pigment, heart=bool(rng.random() < 0.6), seed=int(rng.integers(0, 1_000_000))))
                x += radius + W * rng.uniform(0.03, 0.06)
            ground.box(start[0], start[1], start[0] + 0.2 * W, start[1] + 0.06 * W)
    if "stars" in wanted:
        star_ink = ("indigo", "indigo", "black", "vermilion", "moss")[int(rng.integers(0, 5))]
        for i in range(int(rng.integers(2, 6))):
            size = W * rng.uniform(0.018, 0.034)
            anchor = None
            if boxes and rng.random() < 0.6:  # by a corner of the poem, as on the dragonfly page
                box = boxes[int(rng.integers(0, len(boxes)))]
                anchor = (box[0] if rng.random() < 0.5 else box[2], box[1] if rng.random() < 0.5 else box[3])
            spot = _spot(ground, size, size, rng, near=anchor, reach=0.12 * W, room=8.0)
            if spot:
                marks.append(dict(kind="star", x=spot[0] + size / 2, y=spot[1] + size / 2, size=float(size), star="outline" if rng.random() < 0.25 else "asterisk", ink=star_ink, seed=int(rng.integers(0, 1_000_000))))
                ground.box(spot[0], spot[1], spot[0] + size, spot[1] + size, grow=6.0)
    return marks, typed_out


# ---- a whole page ----


def _one(kind, pieces, shapes, parts, rng, card, date, number, names):
    """One arrangement of a page and its cost, or None when the poem found no room in it."""
    spec = KINDS[kind]
    W, H = card["size"]
    low, high = spec["count"]
    if spec["cast"] == "one":
        count = int(rng.integers(low, high + 1))
        show = _slots(count, min(len(pieces), count), rng)  # a stack shows the best `count` pictures; a scatter repeats every picture
    else:
        show = list(range(min(len(pieces), high)))
    mode = card.get("type") if card.get("type") in spec["modes"] + ("slips",) * (spec["cast"] == "one") else spec["modes"][int(rng.integers(0, len(spec["modes"])))]
    rows = sum(len(part) for part in parts) + 0.8 * (len(parts) - 1)  # the lines of the poem and the gaps between its parts
    band, deep = None, 0.0  # a band `deep` on one end of the sheet for the poem, the paintings on the rest
    coloured = kind in ("stack", "scatter") and mode != "slips" and card["look"] < 0.3 and not (card.get("asked") and mode == "typed")  # slips: the last resort of plan
    if coloured or (kind == "stack" and mode == "spread" and H > W):  # a block of colour; a tall stack spread keeps the band, uncoloured
        mode, deep, over = "spread", H * rng.uniform(0.36, 0.46), bool(rng.random() < 0.7)
        deep = min(0.6 * H, max(deep, (rows - 1.0) * 57.0 + 33.0 + 3.1 * MARGIN))  # deep enough for the poem at its largest
        show = [i for i in show if i < 3][:3] if kind == "stack" else show  # the best three pictures fill the shorter field
    gather = kind == "scatter" and not deep and card["look"] > 0.7
    field = H - deep
    places, allow = ARRANGE[kind]([shapes[i] for i in show], rng, W, field, typed=mode in ("typed", "spread") and not deep, gather=gather)
    for place, i in zip(places, show):
        place["piece"] = i
    masks = [shapes[p["piece"]].mask(p["long"], p["turn"], p["flip"]) for p in places]
    apart = [ndimage.binary_dilation(np.pad(mask, 5), iterations=5) for mask in masks] if kind == "scatter" and allow < 0.1 else masks  # a thing that does not fill its box keeps 20 units of room round it
    if allow < 1.0 and kind != "cover":
        places = _settle_paintings(places, apart, allow, rng, W, field)
    if deep:  # cut the field to the paintings; with the band at the foot, leave 1.9 MARGIN over them for the date
        tops = [place["y"] - mask.shape[0] * CELL / 2.0 for place, mask in zip(places, masks)]
        up = max(0.0, min(tops) - (0.8 if over else 1.9) * MARGIN)
        H = min(field, max(2.0 * place["y"] - top for place, top in zip(places, tops)) - up + (1.2 if over else 0.8) * MARGIN) + deep
        band = (0.0, deep) if over else (H - deep, H)
        for place in places:
            place["y"] += (deep if over else 0.0) - up
    if apart is not masks:  # where room is kept (cherries): reject an arrangement where two paintings come within one cell
        near = [ndimage.binary_dilation(np.pad(mask, 1)) for mask in masks]  # paint and one cell round it, against rounding
        if any(_shared(near[i], _corner(near[i], places[i]), near[j], _corner(near[j], places[j])) > 0.0 for i in range(len(places)) for j in range(i + 1, len(places))):
            return None
    ground = Ground(W, H)
    for place, mask in zip(places, masks):
        ground.put(mask, place["x"], place["y"])
    painted = ground.taken.copy()
    things = ndimage.distance_transform_edt(~painted) * CELL if painted.any() else np.full(painted.shape, 0.5 * W)
    stock = card["paper"] if card.get("paper") in STOCKS else spec["stocks"][int(rng.integers(0, len(spec["stocks"])))]
    ink_name = card["ink"] if card.get("ink") in INKS else INK_FOR[stock]
    wear = float(card["wear"]) if card.get("wear") is not None else float(rng.uniform(0.62, 0.90))
    text, boxes, cost = [], [], 0.0
    after = ground
    middle = (float(np.mean([p["x"] for p in places])), float(np.mean([p["y"] for p in places])))
    if mode == "caps" and shapes[places[0]["piece"]].tone < 0.60:
        mode = "slips"  # capitals straight on dark paint cannot be read: they go on slips
    if mode == "typed":
        size = rng.uniform(26.0, 31.0) if spec["cast"] == "one" else rng.uniform(22.5, 26.0) if kind != "album" else rng.uniform(21.0, 24.0)  # larger where one thing leaves the poem a clearing
        found = _typed(kind, ground, things, parts, rng, W, H, size, "typewriter", card.get("zone") or ([middle[0] / W, middle[1] / H] if gather else None))  # on a gathered page, by the cluster
        if found is None:
            return None
        entries, boxes, cost, after = found
        text.append(dict(mode="typed", role="typewriter", ink=ink_name, wear=wear, size=float(size), track=0.0, lines=entries))
        if len(parts) > 1 and kind in ("specimen", "album", "stack", "scatter"):  # the parts numbered, each number over its part
            numerals = []
            for n, box in enumerate(boxes):
                tries = [(box[0] + rng.uniform(0.4, 3.2) * size, box[1] - rng.uniform(0.9, 1.6) * size) for _ in range(14)]
                tries += [(box[0] - rng.uniform(2.2, 3.0) * size, box[1] + rng.uniform(0.6, 1.2) * size) for _ in range(6)]
                for x, y in tries:  # over the part's first line; failing that, to its left (to the right it reads as the line's last word)
                    if x > MARGIN and x + 1.6 * size < W - 0.7 * MARGIN and y - 0.8 * size > 0.7 * MARGIN and after.free(x - 4, y - 0.8 * size, x + 1.6 * size, y + 0.2 * size):
                        numerals.append(dict(mode="typed", role="typewriter", ink=ink_name, wear=min(wear, 0.5), size=float(size * 0.92), track=0.0, lines=[dict(text=f"{n + 1}.", x=float(x), y=float(y), turn=0.0)]))
                        after.box(x, y - 0.8 * size, x + 1.6 * size, y + 0.2 * size, grow=6.0)
                        break
            if len(numerals) == len(boxes):  # every part numbered, or none
                text += numerals
            else:
                cost += 0.8  # an arrangement with room for every numeral scores better
    elif mode == "slips":
        size = rng.uniform(27.0, 33.0)
        role = "serif" if rng.random() < 0.5 else "typewriter"
        size = min(size, (W - 2 * MARGIN) / max(measure(role, line, 1.0) for part in parts for line in part))  # the longest line fits between the margins
        anchor = (middle[0] + rng.uniform(-0.05, 0.05) * W, H * rng.uniform(0.42, 0.60)) if kind != "plate" else (places[0]["x"], places[0]["y"] + rng.uniform(-0.06, 0.10) * H)
        if card.get("zone"):  # the card says where the poem lies: halfway there from the middle of the paintings
            anchor = ((anchor[0] + W * card["zone"][0]) / 2.0, (anchor[1] + H * card["zone"][1]) / 2.0)
        entries, boxes = _slips(parts, rng, W, H, size, role, anchor)
        text.append(dict(mode="slips", role=role, ink="black", wear=min(wear, 0.42) if role == "typewriter" else 0.18, size=float(size), track=0.0, lift=float(rng.uniform(0.9, 1.7)), lines=entries))
        after = ground.copy()
        for box in boxes:
            after.box(*box, grow=8.0)
    elif mode == "spread":
        longest = max(measure("typewriter", line, 1.0) for part in parts for line in part)
        entries = None
        for wide in (min(w, 38.0 * longest) for w in (W * rng.uniform(0.56, 0.72), 0.5 * W, 0.42 * W)):  # the longest line opened by a quarter at most
            size = min(30.0, wide / (1.2 * longest))
            lead = size * rng.uniform(1.5, 1.9)
            tall = (rows - 1) * lead + 1.1 * size
            if band:
                spot = (W * rng.uniform(0.08, 0.92) - wide * rng.uniform(0.0, 1.0), band[0] + (band[1] - band[0] - tall) * rng.uniform(0.4, 0.7))
                spot = spot if coloured else (spot[0], band[1] - tall - 1.2 * MARGIN if over else band[0] + 1.2 * MARGIN)  # without the colour, next to the pile: _trim cuts the rest of the band away
                spot = (min(max(spot[0], 1.2 * MARGIN), W - 1.2 * MARGIN - wide), spot[1]) if tall < band[1] - band[0] - 3.0 * MARGIN else None
            else:
                spot = _spot(ground, wide, tall, rng, room=0.7 * size, near=middle if gather else None, reach=0.3 * W)
            if spot and size >= 23.0:
                entries, boxes = _spread(parts, spot[0], spot[1], wide, size, lead, "typewriter")
                break
        if entries is None:
            return None
        text.append(dict(mode="typed", role="typewriter", ink=ink_name, wear=wear, size=float(size), track=0.0, lines=entries))
        after = ground.copy()
        for box in boxes:
            after.box(*box, grow=0.6 * size)
    elif mode == "caps":
        lines = [line.upper() for part in parts for line in part]
        wide = W * rng.uniform(0.74, 0.84)
        size = min(44.0, max(21.0, wide / max(measure("mono-bold", line, 1.0) for line in lines)))
        lead = size * rng.uniform(1.22, 1.36)
        top = places[0]["y"] - (len(lines) - 1) * lead / 2.0 + rng.uniform(-0.04, 0.04) * H - 0.8 * size
        entries, boxes = _spread([lines], (W - wide) / 2.0 + rng.uniform(-0.02, 0.02) * W, top, wide, size, lead, "mono-bold", upper=True)
        text.append(dict(mode="typed", role="mono-bold", ink="black", wear=min(wear, 0.34), size=float(size), track=0.0, lines=entries))
        after = ground.copy()
        for box in boxes:
            after.box(*box, grow=8.0)
    elif mode == "small":
        size = rng.uniform(22.0, 25.0)
        lines = [line for part in parts for line in part]
        lead = size * rng.uniform(1.45, 1.7)
        widths = [measure("serif", line, size) for line in lines]
        found = None
        steps = _offsets(widths, size, rng, ("stairs", "zigzag", "drift")[int(rng.integers(0, 3))])  # each line from its own offset, as in a typed part
        reach = max(o + w for o, w in zip(steps, widths))
        for _ in range(200):
            x, y = W * rng.uniform(0.14, 0.5), H * rng.uniform(0.36, 0.60)
            fits = all(ground.free(x + o - size, y + i * lead - size, x + o + w + size, y + i * lead + 0.4 * size) for i, (o, w) in enumerate(zip(steps, widths)))
            if fits and x + reach < W - MARGIN:
                found = (x, y)
                break
        if found is None:
            return None
        x, y = found
        entries = [dict(text=line, x=float(x + o), y=float(y + i * lead), turn=0.0) for i, (line, o) in enumerate(zip(lines, steps))]
        boxes = [(x, y - size, x + reach, y + (len(lines) - 1) * lead + 0.3 * size)]
        text.append(dict(mode="typed", role="serif", ink="black", wear=0.14, size=float(size), track=0.01, lines=entries))
        after = ground.copy()
        after.box(*boxes[0], grow=size)
    else:  # columns
        size = rng.uniform(21.0, 24.0)
        found = _columns(ground, parts, rng, W, H, size, "typewriter")
        if found is None:
            return None
        entries, boxes = found
        text.append(dict(mode="typed", role="typewriter", ink=ink_name, wear=wear, size=float(size), track=0.0, lines=entries))
        after = ground.copy()
        for box in boxes:
            after.box(*box, grow=0.6 * size)
        boxes = [(min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))]
    usual = USUAL[kind]
    if card.get("marks") is not None:
        wanted = [m for m in card["marks"] if m in MARKS]
        wanted += [m for m in MARKS if m not in wanted and (usual.get(m, 0) >= 1.0 or (m == "thread" and rng.random() < usual[m]))]  # the date, the seals and often the stitches, whatever the card names
    else:
        wanted = [m for m in MARKS if rng.random() < usual.get(m, 0.0)]
    wanted = [m for m in wanted if not (kind == "cover" and m == "thread")]  # a cover runs to the edges: no stitches, whatever the card names
    if any(group["lines"][0]["text"] == "1." for group in text[1:]):  # numbered parts: a page number beside them would read as one of theirs
        wanted = [m for m in wanted if m != "number"]
    size_for_marks = text[0]["size"] if mode != "caps" else 24.0
    block_band = band if coloured else None  # the block of colour's (top, bottom); an uncoloured band is only room for the poem
    if block_band:  # the strip along the block's edge is kept for the stitches
        edge = block_band[1] if block_band[0] == 0.0 else block_band[0]
        after.box(0.0, edge - 24.0, W, edge + 24.0)
    marks, more = _marks(kind, wanted, after, places, masks, boxes, rng, W, H, min(size_for_marks, 26.0), ink_name, date, number, names, mode, block_band)
    cost += 5.0 if date and "date" in wanted and not any(entry.get("date") for entry in more) else 0.0  # a page without its date
    cost += 5.0 if "seal" in wanted and not any(mark["kind"] == "seal" for mark in marks) else 0.0  # or without its seals
    for entry in more[:1] if more and more[0].get("date") else ():  # a date in a row of the poem reads as one of its lines
        at = entry["lines"][0]["y"]
        cost += 2.0 if any(abs(line["y"] - at) < group["size"] for group in text if abs(group["lines"][0].get("turn", 0.0)) < 45.0 for line in group["lines"]) else 0.0
    for entry in more:
        entry["wear"] = wear if entry["wear"] is None else entry["wear"]
        text.append(dict(mode="typed", **entry))
    # how good the arrangement is: lower is better
    area = float(painted.mean())
    weight_x = weight_y = total = 0.0
    for place, mask in zip(places, masks):
        w = float(mask.sum())
        weight_x, weight_y, total = weight_x + w * place["x"], weight_y + w * place["y"], total + w
    for box in boxes:
        w = 0.5 * (box[2] - box[0]) * (box[3] - box[1]) / CELL**2
        weight_x, weight_y, total = weight_x + w * (box[0] + box[2]) / 2, weight_y + w * (box[1] + box[3]) / 2, total + w
    off = math.hypot(weight_x / max(total, 1) - W / 2, weight_y / max(total, 1) - H / 2) / W
    cost += 4.0 * max(0.0, off - 0.05) if not (band or gather) else 0.0  # a band or a cluster is placed off the middle; the balance cost would punish it
    filled = after.taken
    empty = float(ndimage.distance_transform_edt(~np.pad(filled, 1, constant_values=True)).max() * CELL) / W if not filled.all() else 0.0  # the sheet's edge bounds an empty field too
    cost += 3.0 * max(0.0, empty - 0.27) if not gather else 0.0  # a great empty field somewhere, unless the page is made of one
    lapped = 0.0
    if allow < 1.0:
        for i in range(len(places)):
            for j in range(i + 1, len(places)):
                lapped = max(lapped, _shared(apart[i], _corner(apart[i], places[i]), apart[j], _corner(apart[j], places[j])))
        cost += 20.0 * max(0.0, lapped - allow) if apart is not masks else 3.0 * max(0.0, lapped - allow - 0.05)  # an arrangement that did not settle clear is a poor draw
    W, H, down = (W, H, 0.0) if gather else _trim(places, masks, text, marks, W, H, block_band)  # a gathered page keeps its empty side
    block = None
    if block_band:
        hue = shapes[0].rgb / shapes[0].rgb.max()  # the thing's own colour, made light
        block = dict(top=float(band[0] + down), bottom=float(band[1] + down), rgb=[float(0.97 * (1.0 - 0.55 * (1.0 - c))) for c in hue])
    if "thread" in wanted:  # a row of stitches along the edge of the block of colour, or in a margin clear of paint and type
        d, a, b = MARGIN * rng.uniform(0.4, 0.6), rng.uniform(0.04, 0.3), rng.uniform(0.7, 0.96)
        side, thread_ink, seed_ = int(rng.integers(0, 4)), ("graphite", "vermilion", "indigo")[int(rng.integers(0, 3))], int(rng.integers(0, 1_000_000))
        held = Ground(W, H)
        for place, mask in zip(places, masks):
            held.put(mask, place["x"], place["y"])
        for group in text:
            for line in group["lines"]:
                long = measure(group["role"], line["text"], group["size"], group.get("track", 0.0))
                held.box(line["x"], line["y"] - 0.8 * group["size"], line["x"] + long, line["y"] + 0.3 * group["size"]) if abs(line.get("turn", 0.0)) <= 45.0 else held.box(line["x"], line["y"], line["x"] + group["size"], line["y"] + long)
        if block:
            rows = [((W * a, block["bottom"] - 14.0 if block["top"] == 0.0 else block["top"] + 14.0), (W * (b - a), 0.0))]
        else:
            rows = [((d if s else W - d, H * a), (0.0, H * (b - a))) if s < 2 else ((W * a, d if s == 2 else H - d), (W * (b - a), 0.0)) for s in ((side + k) % 4 for k in range(4))]
        for start, end in rows:
            x0, x1, y0, y1 = sorted((start[0], start[0] + end[0])) + sorted((start[1], start[1] + end[1]))
            if held.free(max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(W, x1 + 8.0), min(H, y1 + 8.0)):
                marks.append(dict(kind="thread", x=float(start[0]), y=float(start[1]), points=[[0.0, 0.0], [float(end[0]), float(end[1])]], stitch=True, ink=thread_ink, seed=seed_))
                break
    page = dict(kind=kind, size=[float(W), float(H)], paper=stock, glaze=spec["glaze"], block=block, paintings=places, text=text, marks=marks, score=dict(cost=round(cost, 3), off_centre=round(off, 3), empty=round(empty, 3), painted=round(area, 3), lapped=round(lapped, 3), mode=mode))
    return page, cost


def _trim(places, masks, text, marks, W, H, keep=None):
    """Cut the sheet down to what is on it and a margin, and move everything with the cut (the user, 2026-12-10:
    "shrink down the page if there's too much white space"). When the content starts low enough, the date is left
    out of the measure and moved to a line over the content; so it is too when it shares a row with the poem, and
    the sheet grows upward to make room. Otherwise the date is measured with the rest. `keep`: (top, bottom) that stays whole from edge to
    edge: the block of colour. Returns the sheet's new width and height and how far down everything moved."""
    date = next((group for group in text if group.get("date")), None)
    xs, ys = ([0.0, W], list(keep)) if keep else ([], [])
    for place, mask in zip(places, masks):
        xs += [place["x"] - mask.shape[1] * CELL / 2.0, place["x"] + mask.shape[1] * CELL / 2.0]
        ys += [place["y"] - mask.shape[0] * CELL / 2.0, place["y"] + mask.shape[0] * CELL / 2.0]
    for mark in marks:
        reach = mark.get("radius", 0.0) * 3.0 + mark.get("size", 0.0) / 2.0 + max(mark.get("width", 0.0), mark.get("height", 0.0)) / 2.0
        xs += [mark["x"] - reach, mark["x"] + reach + mark.get("side", 0.0)]
        ys += [mark["y"] - reach, mark["y"] + reach + mark.get("side", 0.0) * mark.get("tall", 1.0)]
    pad, lift = 1.3 * MARGIN, False
    level = date and (lambda line, group: line["y"] - 0.8 * group["size"] < date["lines"][0]["y"] + 0.28 * date["size"] and line["y"] + 0.28 * group["size"] > date["lines"][0]["y"] - 0.8 * date["size"])
    row = date and not keep and any(level(line, group) for group in text if group is not date and group["role"] != "sans" for line in group["lines"])  # the date in a row of the poem: the sheet grows to give it a line of its own
    for group in sorted(text, key=lambda group: group is date):  # the date last: by then it is known whether it has room over the rest
        lift = group is date and ((row and min(ys) > 0.0) or min(ys) > pad + 1.3 * group["size"])
        for line in group["lines"] if not lift else ():
            long = measure(group["role"], line["text"], group["size"], group.get("track", 0.0))
            down = abs(line.get("turn", 0.0)) > 45.0
            xs += [line["x"], line["x"] + (group["size"] if down else long)]
            ys += [line["y"] - (0.0 if down else 0.8 * group["size"]), line["y"] + (long if down else 0.28 * group["size"])]
    x0, y0, x1, y1 = max(0.0, min(xs) - pad), (min(ys) - pad - 1.3 * date["size"]) if lift else max(0.0, min(ys) - pad), min(W, max(xs) + pad), min(H, max(ys) + pad)
    for place in places:
        place["x"], place["y"] = float(place["x"] - x0), float(place["y"] - y0)
    for group in text:
        for line in group["lines"]:
            line["x"], line["y"] = float(line["x"] - x0), float(line["y"] - y0)
    for mark in marks:
        mark["x"], mark["y"] = float(mark["x"] - x0), float(mark["y"] - y0)
    if lift:
        line = date["lines"][0]
        line["x"] = float(min(max(line["x"], MARGIN), x1 - x0 - MARGIN - measure(date["role"], line["text"], date["size"])))
        line["y"] = float(0.8 * MARGIN + 0.8 * date["size"])
    return x1 - x0, y1 - y0, -y0


def plan(kind, pieces, parts, seed=0, card=None, date=None, number=None, names=None, tries=10):
    """A page of `kind` with the paintings `pieces` (leaf.ink.Painted: for a page of several things one each, for
    a page of one thing its several pictures, the best first) and the poem `parts` (a list of parts, each a list
    of the lines as they are printed). `card`: what the model chose, any of paper, type, ink, wear, marks (a list
    of MARKS), zone (where the poem starts, as shares of the sheet's width and height; typed lines and slips
    follow it, columns, the cover's block and capitals do not read it); what it leaves out is drawn. An ink this
    module does not know gives way to the stock's own. The type is the card's or, when the card names none of the
    kind's, drawn once from the seed; every arrangement tried is of that type, and only when none of them has
    room for the poem are the kind's other types tried, then on a page of one thing slips. A stack or a scatter
    that draws a block of colour sets the poem spread over it unless the card asked for typed lines; a tall
    stack spread sets it the same way, without the colour.
    score["mode"] is the type the page came out in. The date and the pair of seals are on every page, whatever
    marks the card names. `date` and `number` are printed where the page carries them; `names` are the things
    painted, for the legend and the stamp.
    Returns the page as plain data: kind, size, paper, glaze, block (None or its top, bottom and colour),
    paintings, text, marks, score, seed."""
    card = dict(card or {})
    shapes = [Shape(piece) for piece in pieces]
    modes = KINDS[kind]["modes"]
    draw = np.random.default_rng([int(seed), 499])  # drawn once for the page: its type, the shape of its sheet, and its look
    drawn = modes[int(draw.integers(0, len(modes)))]
    card["asked"] = card.get("type") in modes
    if card.get("type") not in modes:  # costs compare arrangements of one type: typed parts add the cost of their places, slips and columns add none
        card["type"] = drawn
    sizes = KINDS[kind]["sizes"]
    card["size"] = sizes[int(draw.integers(0, len(sizes)))]
    card["look"] = float(draw.random())  # under 0.3 a block of colour on a stack or a scatter, over 0.7 a scatter gathered in a corner
    best = None
    for wanted in (card["type"], None) + (("slips",) if KINDS[kind]["cast"] == "one" else ()):  # when the type asked for finds no room, any type of the kind; then, of one thing, slips, which need none
        card["type"] = wanted
        for attempt in range(tries * 3):
            rng = np.random.default_rng([int(seed), 500 + attempt])
            made = _one(kind, pieces, shapes, parts, rng, card, date, number, names)
            if made is None:
                continue
            page, cost = made
            if best is None or cost < best[1]:
                best = (page, cost, attempt)
            if attempt + 1 >= tries and best is not None:
                break
        if best is not None:
            break
    if best is None:
        raise ValueError(f"no arrangement of a {kind} page had room for the poem")
    page = best[0]
    page["seed"] = int(seed)
    page["score"]["attempt"] = best[2]
    return page
