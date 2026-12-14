"""The small things laid on a page beside the paintings and the poem: metal dots, slips of paper with a line of
print, pen stars, water blots, a red seal, an oval rubber stamp, strips of paper tape, a pencil string or a row
of stitches.

Light comes from the upper left on every page, so each raised thing (a dot, a slip) casts its shadow to the lower
right (the user, 2026-12-10: "a white back highlight with shadow on the right bottom ... to simulate that the text
has been cut out from paper and sticked on the page").
All sizes and places are in page pixels. The same seed gives the same mark.
"""

import numpy as np
from PIL import Image, ImageDraw

from . import ink
from .paper import noise
from .typed import INKS, SS, Press, load

METALS = {  # finish -> (colour of the metal, how bright its glint is)
    "black": ((26, 26, 29), 0.55),  # a black enamel stud: the three dots of the guava page
    "steel": ((150, 153, 160), 0.95),
    "brass": ((186, 148, 76), 0.9),
    "copper": ((176, 108, 78), 0.85),
}
LIGHT = np.array([-0.46, -0.58, 0.67])  # toward the light: upper left, out of the page


def dot(sheet, x, y, radius, finish="black"):
    """A round metal stud of `radius` at (x, y): a low dome lit from the upper left, with its shadow."""
    colour, glint = METALS[finish]
    r = radius * SS
    n = int(np.ceil(2 * radius + 1.4 * radius + 10))  # the piece in page pixels, with room for the shadow to end inside it
    side = n * SS
    c = side / 2.0
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
    dx, dy = (xx - c + 0.5) / r, (yy - c + 0.5) / r
    d = np.sqrt(dx * dx + dy * dy)
    disc = np.clip((1.0 - d) * r + 0.5, 0.0, 1.0)  # an anti-aliased disc
    height = np.sqrt(np.clip(1.0 - d * d, 0.0, 1.0))
    normal = np.stack([dx * 0.8, dy * 0.8, np.maximum(height, 0.25)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    lit = np.clip(normal @ LIGHT, 0.0, 1.0)
    half = LIGHT + np.array([0.0, 0.0, 1.0])
    shine = np.clip(normal @ (half / np.linalg.norm(half)), 0.0, 1.0) ** 38
    rim = np.clip((d - 0.78) / 0.22, 0.0, 1.0)
    rgb = np.asarray(colour, dtype=np.float32)[None, None, :] * (0.50 + 0.62 * lit - 0.30 * rim)[..., None]
    rgb = np.clip(rgb + 255.0 * glint * shine[..., None] + 26.0 * glint * (lit**3)[..., None], 0.0, 255.0)
    alpha = disc.reshape(n, SS, n, SS).mean(axis=(1, 3))
    face = (rgb * disc[..., None]).reshape(n, SS, n, SS, 3).mean(axis=(1, 3)) / np.maximum(alpha, 1e-3)[..., None]
    left, top = int(round(x - n / 2)), int(round(y - n / 2))
    shadow = ink.soft(np.roll(alpha, (max(1, round(0.24 * radius)), max(1, round(0.19 * radius))), axis=(0, 1)), max(0.6, 0.13 * radius))
    ink.shade(sheet, np.clip(shadow - 0.02, 0.0, 1.0), 0.42, left, top)
    ink.cover(sheet, alpha, face, left, top)
    return (x - radius, y - radius, x + radius, y + radius)


def dots(sheet, x, y, radius, pattern="triangle", finish="black", gap=1.9):
    """A few studs around (x, y): "triangle" (one over two), "row", "column", "pair" or "one"."""
    step = radius * (2.0 + gap)
    places = {
        "triangle": [(0.0, -0.52), (-0.6, 0.52), (0.6, 0.52)],
        "row": [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)],
        "column": [(0.0, -1.0), (0.0, 0.0), (0.0, 1.0)],
        "pair": [(-0.5, 0.0), (0.5, 0.0)],
        "one": [(0.0, 0.0)],
    }[pattern]
    boxes = [dot(sheet, x + px * step, y + py * step, radius, finish) for px, py in places]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def slip(sheet, press, text, x, y, size, turn=0.0, seed=0, rgb=(251, 250, 245), pad=(0.55, 0.40), lift=1.0, track=0.0):
    """A line of print on its own slip of paper, cut out and stuck on the page. (x, y) is the left end of the
    line's baseline, `turn` its angle. The slip is cut a little out of square, lies `lift` high (1: a sheet of
    paper's thickness, more for a slip that curls) and casts a shadow to the lower right; its upper left edge
    catches the light. `press` prints the line on it. Returns the slip's box on the page."""
    rng = np.random.default_rng([seed, 90])
    length = press.width(text, size, track)
    up, down = 0.74 * size + pad[1] * size, 0.24 * size + pad[1] * size
    corners = np.array([[-pad[0] * size, -up], [length + pad[0] * size, -up], [length + pad[0] * size, down], [-pad[0] * size, down]])
    corners += rng.normal(0, 1, (4, 2)) * np.array([0.10, 0.045]) * size  # scissors do not cut square
    a = np.radians(turn)
    # a point (along the baseline, down from it) on the page, whose y runs down
    corners = corners @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) + np.array([x, y])
    reach = 0.5 * size * lift + 6
    left, top = int(np.floor(corners[:, 0].min() - reach)), int(np.floor(corners[:, 1].min() - reach))
    right, bottom = int(np.ceil(corners[:, 0].max() + reach)), int(np.ceil(corners[:, 1].max() + reach))
    cols, rows = right - left, bottom - top
    layer = Image.new("L", (cols * SS, rows * SS), 0)
    ImageDraw.Draw(layer).polygon([((px - left) * SS, (py - top) * SS) for px, py in corners], fill=255)
    paper = np.asarray(layer.resize((cols, rows), Image.Resampling.BOX), dtype=np.float32) / 255.0
    paper = np.clip(paper + 0.10 * noise(rng, (rows, cols), 2.0) * (paper > 0.02) * (paper < 0.98), 0.0, 1.0)  # a slightly ragged cut
    # two shadows: a soft one as far as the slip is lifted, a tight dark one where it touches the page
    far = ink.soft(np.roll(paper, (round(0.13 * size * lift), round(0.11 * size * lift)), axis=(0, 1)), 0.10 * size * lift)
    near = ink.soft(np.roll(paper, (max(1, round(0.035 * size)), max(1, round(0.03 * size))), axis=(0, 1)), 0.03 * size)
    ink.shade(sheet, np.clip(far * (1.0 - paper), 0.0, 1.0), 0.30, left, top)
    ink.shade(sheet, np.clip(near * (1.0 - paper), 0.0, 1.0), 0.34, left, top)
    k = max(1, round(0.035 * size))
    lit = paper * (1.0 - np.roll(paper, (k, k), axis=(0, 1)))  # the upper left edge
    dark = paper * (1.0 - np.roll(paper, (-k, -k), axis=(0, 1)))  # the lower right edge
    grain = 1.6 * noise(rng, (rows, cols), 1.2) + 1.2 * noise(rng, (rows, cols), 30.0)
    face = np.asarray(rgb, dtype=np.float32)[None, None, :] + (grain + 5.0 * lit - 15.0 * dark)[..., None]
    ink.cover(sheet, paper, np.clip(face, 0.0, 255.0), left, top)
    press.line(text, x, y, size, turn=turn, track=track)
    return (corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max())


def star(sheet, x, y, size, kind="asterisk", ink_name="indigo", seed=0):
    """A small star drawn with a pen: "asterisk" (five or six strokes through a point) or "outline" (a five-pointed
    star with a dot in it). `size` is its width."""
    rng = np.random.default_rng([seed, 91])
    half = size / 2.0
    box = int(np.ceil(size + 8))
    left, top = int(round(x - box / 2)), int(round(y - box / 2))
    layer = Image.new("L", (box * SS, box * SS), 0)
    draw = ImageDraw.Draw(layer)
    c = box * SS / 2.0
    width = max(2, round(0.085 * size * SS))
    if kind == "outline":
        spin = rng.uniform(0, 2 * np.pi)
        points = []
        for i in range(10):
            reach = half * (1.0 if i % 2 == 0 else 0.46) * rng.uniform(0.9, 1.08) * SS
            points.append((c + reach * np.cos(spin + i * np.pi / 5), c + reach * np.sin(spin + i * np.pi / 5)))
        draw.line(points + points[:2], fill=255, width=width, joint="curve")
        dot_r = 0.09 * size * SS
        draw.ellipse((c - dot_r, c - dot_r, c + dot_r, c + dot_r), fill=255)
    else:
        arms = int(rng.integers(5, 7))
        spin = rng.uniform(0, np.pi)
        for i in range(arms):
            a = spin + i * np.pi / arms + rng.normal(0, 0.10)
            reach, back = half * rng.uniform(0.78, 1.0) * SS, half * rng.uniform(0.7, 1.0) * SS
            off = rng.normal(0, 0.04 * size * SS, 2)
            draw.line([(c + off[0] - back * np.cos(a), c + off[1] - back * np.sin(a)), (c + off[0] + reach * np.cos(a), c + off[1] + reach * np.sin(a))], fill=255, width=width)
    shape = np.asarray(layer, dtype=np.float32) / 255.0
    rows = cols = box * SS
    body = ink.soft(shape, 0.02 * size * SS + 0.6) + 0.10 * noise(rng, (rows, cols), 1.5 * SS) * (shape > 0)
    amount = np.clip((body - 0.34) / 0.14, 0.0, 1.0) * (0.78 + 0.22 * np.clip(noise(rng, (rows, cols), 5.0 * SS), -1, 1))
    amount = amount.reshape(box, SS, box, SS).mean(axis=(1, 3))
    ink.stain(sheet, np.clip(amount, 0.0, 1.0), INKS[ink_name], left, top)
    return (x - half, y - half, x + half, y + half)


def blot(sheet, x, y, radius, pigment="olive", seed=0, heart=True):
    """A drop of watery paint left to dry: a pale disc with a darker rim, and with `heart` a darker middle.
    Painted by wetpaper like the paintings."""
    rng = np.random.default_rng([seed, 92])
    r = int(rng.integers(64, 84))
    ops = [["ellipse", [256, 256, r, int(r * rng.uniform(0.9, 1.0))], pigment, float(rng.uniform(0.16, 0.26)), float(rng.uniform(0.55, 0.85))], ["dry", 3]]
    if heart:
        ops += [["ellipse", [256 + int(rng.integers(-8, 9)), 256 + int(rng.integers(-8, 9)), r // 3, r // 3], "ink" if rng.random() < 0.5 else pigment, float(rng.uniform(0.22, 0.4)), 0.7]]
    piece = ink.painted(ops, seed=int(rng.integers(1, 10_000)))
    through, _ = ink.placed(piece, 2.0 * radius * max(piece.size) / (2.0 * r * 2.0))
    ink.lay(sheet, through, int(round(x - through.shape[1] / 2)), int(round(y - through.shape[0] / 2)))
    return (x - radius, y - radius, x + radius, y + radius)


def tape(sheet, x, y, length, turn=0.0, tint=0, seed=0):
    """A strip of paper tape stuck down with its middle at (x, y): half see-through, torn ragged at its two ends,
    with a thin shadow along its lower right edge."""
    rng = np.random.default_rng([seed, 95])
    reach = int(0.6 * length) + 4
    ys, xs = np.mgrid[-reach:reach, -reach:reach].astype(np.float32)
    a = np.radians(turn)
    along, across = xs * np.cos(a) + ys * np.sin(a), ys * np.cos(a) - xs * np.sin(a)
    strip = (np.abs(along) < length / 2.0 + 0.035 * length * noise(rng, along.shape, 2.5)) & (np.abs(across) < 0.17 * length)
    strip = ink.soft(strip.astype(np.float32), 0.6)
    left, top = int(round(x)) - reach, int(round(y)) - reach
    ink.shade(sheet, np.clip(np.roll(strip, (2, 2), axis=(0, 1)) - strip, 0.0, 1.0), 0.22, left, top)
    rgb = ((228, 206, 158), (204, 216, 198), (226, 198, 192), (238, 234, 222))[tint % 4]  # kraft, sage, rose, white
    ink.cover(sheet, 0.74 * strip, np.asarray(rgb, dtype=np.float32) + 3.0 * noise(rng, along.shape, 1.4)[..., None], left, top)


def thread(sheet, points, width, ink_name="graphite", stitch=False, seed=0):
    """A thin line through `points`, rounded at its bends: a pencil string, or with `stitch` a row of stitches.
    The pencil string catches the paper's peaks and misses its valleys."""
    rng = np.random.default_rng([seed, 96])
    pts = np.asarray(points, dtype=np.float32)
    t = np.linspace(0, len(pts) - 1, 40 * len(pts))
    line = np.column_stack([np.convolve(np.pad(np.interp(t, np.arange(len(pts)), pts[:, k]), 20, mode="edge"), np.ones(41) / 41.0, mode="valid") for k in (0, 1)])
    line += rng.normal(0, 0.25 * width, line.shape)  # a hand's wobble
    left, top = int(line[:, 0].min()) - 4, int(line[:, 1].min()) - 4
    cols, rows = int(line[:, 0].max()) - left + 8, int(line[:, 1].max()) - top + 8
    layer = Image.new("L", (cols, rows), 0)
    draw = ImageDraw.Draw(layer)
    step = max(2, int(round(9 * width / max(1e-6, float(np.hypot(*np.diff(line, axis=0).T).mean())))))  # points to a stitch
    for i in range(0, len(line) - 1, 2 * step if stitch else len(line)):
        draw.line([(px - left, py - top) for px, py in line[i : i + step + 1 if stitch else None]], fill=255, width=max(1, int(round(width * (1.6 if stitch else 1.0)))))
    amount = ink.soft(np.asarray(layer, dtype=np.float32) / 255.0, 0.5)
    on, of = ink._window(sheet.rgb.shape, amount.shape, left, top)
    if on is not None:
        amount[of] *= np.clip(0.62 + 1.5 * sheet.tooth[on], 0.15, 1.0) if not stitch else 1.0
        ink.stain(sheet, (0.85 if stitch else 0.6) * amount, INKS[ink_name], left, top)


def seal(sheet, x, y, side, text, seed=0, carved=True, ink_name="vermilion", turn=0.0, tall=1.0):
    """A red seal with its top left corner at (x, y), `side` wide and `tall` times that high: the rows of letters
    a "/" in `text` gives ("INK/LING", "2/小"). `carved`: the letters are cut into the stone and stay paper-white
    in a red field; else red letters in a red frame. 小 is drawn here in three strokes, so no machine needs a
    Chinese face for it. The print is uneven and misses the paper's valleys, as a seal pressed by hand does."""
    rng = np.random.default_rng([seed, 93])
    rows_of = [row for row in ([c for c in row.upper() if c.isalnum()] for row in text.split("/")) if row][:3] or [["?"]]
    n, m = int(np.ceil(side)), int(np.ceil(side * tall))
    layer = Image.new("L", (n * SS, m * SS), 0)
    draw = ImageDraw.Draw(layer)
    across, down, edge = n * SS, m * SS, max(2, round(0.07 * side * SS))
    draw.rounded_rectangle((1, 1, across - 2, down - 2), radius=round(0.10 * side * SS), fill=255)
    if not carved:
        draw.rounded_rectangle((edge, edge, across - 1 - edge, down - 1 - edge), radius=round(0.06 * side * SS), fill=0)
    cell_h, tone = (down - 3 * edge) / len(rows_of), 0 if carved else 255
    font = load("seal", max(6, int(min(cell_h * 0.86, (across - 3 * edge) / max(len(row) for row in rows_of) * 1.05))))
    for r, row in enumerate(rows_of):
        cell_w = (across - 3 * edge) / len(row)
        for c, char in enumerate(row):
            cx, cy = 1.5 * edge + (c + 0.5) * cell_w, 1.5 * edge + (r + 0.5) * cell_h
            if char != "小":
                draw.text((cx, cy), char, fill=tone, font=font, anchor="mm")
                continue
            h = min(cell_h, 1.3 * cell_w) * 0.86
            for stroke in (((0.0, -0.5), (0.0, 0.42), (-0.17, 0.30)), ((-0.25, -0.16), (-0.40, 0.20)), ((0.25, -0.16), (0.40, 0.20))):
                points = [(cx + a * h, cy + b * h) for a, b in stroke]
                draw.line(points, fill=tone, width=round(0.19 * h), joint="curve")
                for px, py in points[:2]:
                    draw.ellipse((px - 0.095 * h, py - 0.095 * h, px + 0.095 * h, py + 0.095 * h), fill=tone)
    if abs(turn) > 0.1:
        layer = layer.rotate(turn, resample=Image.Resampling.BICUBIC, expand=False)
    shape = np.asarray(layer, dtype=np.float32) / 255.0
    body = ink.soft(shape, 0.004 * side * SS + 0.4)
    body = body + 0.07 * noise(rng, shape.shape, 2.0 * SS) + 0.09 * noise(rng, shape.shape, 14.0 * SS)
    printed = np.clip((body - 0.48) / 0.12, 0.0, 1.0)
    left, top = int(round(x)), int(round(y))
    ys = np.clip(np.arange(top, top + m), 0, sheet.rgb.shape[0] - 1)
    xs = np.clip(np.arange(left, left + n), 0, sheet.rgb.shape[1] - 1)
    tooth = np.repeat(np.repeat(sheet.tooth[np.ix_(ys, xs)], SS, axis=0), SS, axis=1)
    amount = printed * np.clip(0.84 + 0.14 * noise(rng, shape.shape, 20.0 * SS) + 1.5 * np.minimum(tooth, 0.1), 0.2, 1.0)
    amount = amount.reshape(m, SS, n, SS).mean(axis=(1, 3))
    ink.stain(sheet, np.clip(amount, 0.0, 1.0), INKS[ink_name], left, top)
    return (x, y, x + side, y + side * tall)


def stamp(sheet, x, y, width, height, upper, lower, turn=-24.0, ink_name="moss", seed=0, wear=0.55):
    """An oval rubber stamp centred on (x, y): two rings, `upper` lettered round the top and `lower` round the
    bottom, each spread over the oval its letters stand on. The letters are made smaller when a word would take
    more than 1.8 radians of the oval, where its ends would crowd on the oval's sides. Turned as a stamp put down
    by hand is."""
    press = Press(sheet, "typewriter-bold", ink_name, wear=wear, seed=seed)
    a = np.radians(turn)
    rx, ry = width / 2.0, height / 2.0
    insets = (0.24 * height, 0.14 * height)  # how far inside the outer ring the upper and the lower letters stand
    size = 0.16 * height
    for text, inset in zip((upper, lower), insets):
        if text:
            size = min(size, size * 1.8 * max(1.0, rx - inset) / (1.1 * press.width(text.upper(), size)))

    def at(angle, inset):
        """A point on the oval inset by `inset`, and the direction of the oval there, on the page."""
        px, py = (rx - inset) * np.cos(angle), (ry - inset) * np.sin(angle)
        tx, ty = -(rx - inset) * np.sin(angle), (ry - inset) * np.cos(angle)
        return (x + px * np.cos(a) + py * np.sin(a), y - px * np.sin(a) + py * np.cos(a)), np.degrees(np.arctan2(-(-tx * np.sin(a) + ty * np.cos(a)), tx * np.cos(a) + ty * np.sin(a)))

    strikes = []
    for text, middle, sign in ((upper.upper(), -np.pi / 2, 1.0), (lower.upper(), np.pi / 2, -1.0)):
        if not text:
            continue
        inset = insets[0] if sign > 0 else insets[1]
        total, along = press.width(text, size), 0.0
        span = min(2.2, 1.1 * total / max(1.0, rx - inset))  # the angle the word takes on the inset oval its letters stand on
        for char in text:
            w = press.advance(char, size)
            angle = middle + sign * span * ((along + 0.5 * w) / total - 0.5)  # each letter by its own width: the face need not be monospaced
            along += w
            (px, py), heading = at(angle, inset)
            heading = heading if sign > 0 else heading + 180.0
            h = np.radians(heading)
            strikes.append((char, px - 0.5 * w * np.cos(h), py + 0.5 * w * np.sin(h), heading, 1.0))

    def rings(draw, to_canvas):
        for inset, thick in ((0.0, 0.035), (0.085 * height, 0.014)):
            points = [to_canvas(*at(t, inset)[0]) for t in np.linspace(0, 2 * np.pi, 160)]
            draw.line(points + points[:2], fill=255, width=max(2, round(thick * height * SS)), joint="curve")

    reach = max(rx, ry)
    rings.box = (x - reach, y - reach, x + reach, y + reach)
    press.strikes(strikes, size, shapes=rings)
    return rings.box
