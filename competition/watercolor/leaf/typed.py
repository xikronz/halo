"""Type on a page: finding a font, and printing with it the way a worn typewriter does.

The typewriter's face is American Typewriter and the wear is the user's own (ink.apply_ink and compose.py of
their watercolor-poetry pages, 2026-12-10):
  ribbon       the ink is pressed on unevenly, in patches about a letter across
  tooth        the grain of what is under the print (paper or paint) shows through as small gaps
  flecks       here and there a speck of a letter is missing
Round that, from the user's reference pages:
  typebars     every letter of a machine sits a little off in its own way (all the e's high, all the t's leaning)
               and each strike adds a little more: letters do not stand on one line
  strikes      a letter can land lighter than its neighbours, a line can start or end faint, and now and then a
               letter is struck twice, a hair apart
`wear` runs from 0 (a fresh ribbon, every letter whole) to 1; the user's page was printed at 0.84.

A Press prints lines one at a time onto a sheet (leaf.paper.Sheet): `line(text, x, y, size)` puts the left end of
the baseline at (x, y) in page pixels. Glyphs are drawn at SS times the page's pixels and averaged down; the wear
is laid on at the page's pixels (Press._kept). The same seed gives the same print.

Fonts are looked for by role ("typewriter", "serif", "sans" ...): first a file named after the role in the
watercolor folder's fonts/ (fonts/typewriter.ttf), then the fonts a Mac has (American Typewriter first), then the usual ones of a Linux box
(Nimbus Mono, Liberation, DejaVu, also the copies matplotlib carries), last Pillow's built-in face.
"""

import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import ink
from .paper import noise

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SS = 3
_MAC, _SUP = "/System/Library/Fonts/", "/System/Library/Fonts/Supplemental/"
# role -> candidates in order: (file, style name inside a collection or None). A bare file name is looked up in the
# Linux font folders.
CANDIDATES = {
    "typewriter": [(_SUP + "AmericanTypewriter.ttc", "Regular"), (_MAC + "Courier.ttc", "Regular"), (_SUP + "Courier New.ttf", None), ("NimbusMonoPS-Regular.otf", None), ("LiberationMono-Regular.ttf", None), ("FreeMono.ttf", None), ("DejaVuSansMono.ttf", None)],
    "typewriter-bold": [(_SUP + "AmericanTypewriter.ttc", "Bold"), (_MAC + "Courier.ttc", "Bold"), (_SUP + "Courier New Bold.ttf", None), ("NimbusMonoPS-Bold.otf", None), ("LiberationMono-Bold.ttf", None), ("FreeMonoBold.ttf", None), ("DejaVuSansMono-Bold.ttf", None)],
    "slab": [(_SUP + "AmericanTypewriter.ttc", "Regular"), (_SUP + "Rockwell.ttc", "Regular"), ("DejaVuSerif.ttf", None), ("LiberationSerif-Regular.ttf", None)],
    "mono": [(_SUP + "PTMono.ttc", "Regular"), (_MAC + "Menlo.ttc", "Regular"), ("DejaVuSansMono.ttf", None), ("LiberationMono-Regular.ttf", None)],
    "mono-bold": [(_SUP + "PTMono.ttc", "Bold"), (_MAC + "Menlo.ttc", "Bold"), ("DejaVuSansMono-Bold.ttf", None), ("LiberationMono-Bold.ttf", None)],
    "serif": [(_SUP + "Baskerville.ttc", "Regular"), (_SUP + "Georgia.ttf", None), ("LiberationSerif-Regular.ttf", None), ("DejaVuSerif.ttf", None)],
    "serif-italic": [(_SUP + "Baskerville.ttc", "Italic"), (_SUP + "Georgia Italic.ttf", None), ("LiberationSerif-Italic.ttf", None), ("DejaVuSerif-Italic.ttf", None)],
    "sans": [(_SUP + "Futura.ttc", "Medium"), (_MAC + "Avenir.ttc", "Book"), (_MAC + "Helvetica.ttc", "Regular"), ("LiberationSans-Regular.ttf", None), ("DejaVuSans.ttf", None)],
    "seal": [(_SUP + "Futura.ttc", "Bold"), (_SUP + "AmericanTypewriter.ttc", "Bold"), (_SUP + "Rockwell.ttc", "Bold"), ("DejaVuSans-Bold.ttf", None), ("LiberationSans-Bold.ttf", None)],
    "sans-light": [(_MAC + "Avenir.ttc", "Light"), (_MAC + "HelveticaNeue.ttc", "Light"), (_MAC + "Helvetica.ttc", "Light"), ("DejaVuSans-ExtraLight.ttf", None), ("LiberationSans-Regular.ttf", None), ("DejaVuSans.ttf", None)],
}
FALLBACK = {"seal": "typewriter-bold", "typewriter-bold": "typewriter", "slab": "typewriter", "mono": "typewriter", "mono-bold": "typewriter-bold", "serif-italic": "serif", "sans-light": "sans"}
INKS = {
    "graphite": (92, 90, 92),  # a tired ribbon: the grey of the guava page's poem
    "black": (46, 40, 35),  # the warm black of the user's summer-pears page
    "sepia": (88, 64, 48),
    "indigo": (46, 54, 124),
    "moss": (64, 112, 58),
    "vermilion": (198, 52, 38),
}
_found, _linux = {}, None


def _linux_fonts():
    """File name -> path for every font in the usual Linux folders and in matplotlib's own."""
    global _linux
    if _linux is None:
        _linux = {}
        roots = ["/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"), os.path.expanduser("~/.local/share/fonts")]
        try:
            from importlib.util import find_spec

            spec = find_spec("matplotlib")
            if spec and spec.origin:
                roots.append(os.path.join(os.path.dirname(spec.origin), "mpl-data", "fonts", "ttf"))
        except (ImportError, ValueError):
            pass
        for root in roots:
            for path in glob.glob(os.path.join(root, "**", "*.[ot]t[fc]"), recursive=True):
                _linux.setdefault(os.path.basename(path), path)
    return _linux


def _index(path, style):
    """The number of the face in a collection whose style is `style`."""
    if style is None or not path.endswith(".ttc"):
        return 0
    for i in range(32):
        try:
            if ImageFont.truetype(path, 12, index=i).getname()[1] == style:
                return i
        except OSError:
            break
    return 0


def find(role):
    """(path or None, face number) of the font for a role; None is Pillow's built-in face."""
    if role in _found:
        return _found[role]
    for ext in ("ttf", "otf", "ttc"):
        own = os.path.join(HERE, "fonts", f"{role}.{ext}")
        if os.path.exists(own):
            _found[role] = (own, 0)
            return _found[role]
    for name, style in CANDIDATES.get(role, []):
        path = name if os.path.isabs(name) else _linux_fonts().get(name)
        if path and os.path.exists(path):
            _found[role] = (path, _index(path, style))
            return _found[role]
    _found[role] = find(FALLBACK[role]) if role in FALLBACK else (None, 0)
    return _found[role]


def load(role, pixels):
    path, index = find(role)
    if path is None:
        return ImageFont.load_default(size=pixels)
    return ImageFont.truetype(path, pixels, index=index)


_rulers = {}


def measure(role, text, size, track=0.0):
    """The width `text` takes at font size `size` (in whatever unit `size` is in), with `track` ems of extra space
    between letters."""
    if role not in _rulers:
        _rulers[role] = load(role, 200)
    return sum(_rulers[role].getlength(c) for c in text) / 200.0 * size + track * size * max(0, len(text) - 1)


class Press:
    """One machine: a face, an ink, how worn its print is. Prints onto `sheet`."""

    def __init__(self, sheet, role="typewriter", ink_name="graphite", wear=0.6, seed=0):
        self.sheet, self.role, self.wear, self.seed = sheet, role, float(wear), int(seed)
        self.rgb = INKS[ink_name] if isinstance(ink_name, str) else tuple(ink_name)
        rows, cols = sheet.rgb.shape[:2]
        self.fine = min(rows, cols) / 900.0  # page pixels to a pixel of the page the wear was set on (900 pixels on its short side)
        # the ribbon's pressure over the page, in 0..1: features about a letter across
        self.pressure = np.clip(0.5 + 0.25 * noise(np.random.default_rng([self.seed, 78]), (rows, cols), 18.0 * self.fine), 0.0, 1.0)
        self.rng = np.random.default_rng([self.seed, 79])
        self._fonts, self._bias = {}, {}

    def font(self, size):
        pixels = max(4, round(size * SS))
        if pixels not in self._fonts:
            self._fonts[pixels] = load(self.role, pixels)
        return self._fonts[pixels]

    def advance(self, char, size):
        return self.font(size).getlength(char) / SS

    def width(self, text, size, track=0.0):
        return sum(self.advance(c, size) for c in text) + track * size * max(0, len(text) - 1)

    def bias(self, char):
        """How this machine's typebar for `char` sits: (dx, dy in ems, turn in degrees, pressure offset)."""
        if char not in self._bias:
            r = np.random.default_rng([self.seed, 80, ord(char)])
            w = 0.35 + 0.65 * self.wear
            self._bias[char] = (r.normal(0, 0.016) * w, r.normal(0, 0.030) * w, r.normal(0, 0.7) * w, r.normal(0, 0.06) * w)
        return self._bias[char]

    def line(self, text, x, y, size, turn=0.0, track=0.0, press=1.0, fade=None, strength=1.0):
        """Print `text` with the left end of its baseline at (x, y) page pixels, `size` its font size in page
        pixels, `turn` the baseline's angle in degrees (counter-clockwise), `track` extra space between letters
        in ems. `fade` = ("left" | "right", depth 0..1): the line is struck more lightly toward that end.
        Returns the box the print takes on the page: (left, top, right, bottom)."""
        length = self.width(text, size, track)
        if not text.strip() or length <= 0:
            return (x, y, x, y)
        cos, sin = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        strikes, along = [], 0.0
        for char in text:
            step = self.advance(char, size) + track * size
            if not char.isspace():
                force = press
                if fade:
                    share = along / max(length, 1e-6)
                    force *= 1.0 - fade[1] * ((1.0 - share) if fade[0] == "left" else share) ** 1.4
                strikes.append((char, x + along * cos, y - along * sin, turn, force))
            along += step
        return self.strikes(strikes, size, strength)

    def strikes(self, strikes, size, strength=1.0, shapes=None):
        """Print letters each at its own place: `strikes` are (char, x, y, turn, press) with (x, y) the left end
        of the letter's baseline in page pixels. `shapes(draw, to_canvas)` may draw more into the same print (the
        rings of a stamp): `draw` is an ImageDraw on the fine canvas, `to_canvas(x, y)` turns page pixels into its
        coordinates. Returns the print's box on the page."""
        font, wear = self.font(size), self.wear
        xs, ys = [s[1] for s in strikes], [s[2] for s in strikes]
        pad = size * 1.2
        box = getattr(shapes, "box", None)
        if box:
            xs, ys = xs + [box[0], box[2]], ys + [box[1], box[3]]
        left, right = int(np.floor(min(xs) - pad)), int(np.ceil(max(xs) + pad))
        top, bottom = int(np.floor(min(ys) - pad)), int(np.ceil(max(ys) + pad))
        rows, cols = (bottom - top) * SS, (right - left) * SS
        shape = np.zeros((rows, cols), dtype=np.float32)
        struck = np.zeros((rows, cols), dtype=np.float32)  # the pressure of the strike that owns each pixel
        base = 0.86
        for char, x, y, turn, press in strikes:
            dx, dy, lean, heavy = self.bias(char)
            jitter = self.rng.normal(0, 1, 4)
            at_x = x + (dx + 0.010 * (0.4 + wear) * jitter[0]) * size
            at_y = y + (dy + 0.012 * (0.4 + wear) * jitter[1]) * size
            angle = turn + lean + 0.30 * (0.4 + wear) * jitter[2]
            force = base * press + heavy + (0.02 + 0.05 * wear) * jitter[3]
            hits = [(at_x, at_y, angle, force)]
            if self.rng.random() < 0.05 * wear:  # struck twice, a hair apart
                hits.append((at_x + self.rng.uniform(0.04, 0.08) * size, at_y + self.rng.normal(0, 0.015) * size, angle, force * 0.38))
            for gx, gy, ga, gf in hits:
                self._strike(shape, struck, font, char, (gx - left) * SS, (gy - top) * SS, ga, gf)
        if shapes is not None:
            layer = Image.new("L", (cols, rows), 0)
            shapes(ImageDraw.Draw(layer), lambda px, py: ((px - left) * SS, (py - top) * SS))
            drawn = np.asarray(layer, dtype=np.float32) / 255.0
            np.maximum(shape, drawn, out=shape)
            struck[:] = np.where(drawn > 0.04, base * getattr(shapes, "press", 1.0), struck)
        amount = (shape * np.clip(struck / base, 0.3, 1.0)).reshape(rows // SS, SS, cols // SS, SS).mean(axis=(1, 3))  # a light strike leaves less
        amount *= self._kept(amount.shape, left, top) * strength
        ink.stain(self.sheet, amount, self.rgb, left, top)
        return (min(xs) - 0.1 * size, min(ys) - 0.8 * size, max(xs) + 0.7 * size, max(ys) + 0.3 * size)

    def _strike(self, shape, struck, font, char, ox, oy, angle, force):
        """Draw one glyph with its origin (left end of its baseline) at (ox, oy) on the fine canvas."""
        l, t, r, b = font.getbbox(char, anchor="ls")
        if r <= l or b <= t:
            return
        m = 3
        glyph = Image.new("L", (int(r - l) + 2 * m, int(b - t) + 2 * m), 0)
        ImageDraw.Draw(glyph).text((m - l, m - t), char, fill=255, font=font, anchor="ls")
        origin = np.array([m - l, m - t], dtype=np.float64)
        if abs(angle) > 0.12:
            centre = np.array(glyph.size, dtype=np.float64) / 2.0
            glyph = glyph.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            a = np.radians(angle)
            turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])  # y runs down
            origin = turn @ (origin - centre) + np.array(glyph.size, dtype=np.float64) / 2.0
        g = np.asarray(glyph, dtype=np.float32) / 255.0
        x0, y0 = int(round(ox - origin[0])), int(round(oy - origin[1]))
        on, of = ink._window(shape.shape, g.shape, x0, y0)
        if on is None:
            return
        np.maximum(shape[on], g[of], out=shape[on])
        struck[on] = np.where(g[of] > 0.04, np.maximum(force, struck[on]), struck[on])  # a second, lighter strike does not thin the first

    def _kept(self, shape, left, top):
        """How much of a strike's ink stays on the paper, for the page pixels of a print `shape` (rows, cols) with
        its corner at (left, top). The user's ink.apply_ink (watercolor-poetry, 2026-12-10): the ribbon presses
        unevenly, the paper's grain shows through as small gaps, and here and there a fleck of a letter is missing."""
        wear, sheet = self.wear, self.sheet.rgb
        rng = np.random.default_rng([self.seed, 81, left & 0xFFFF, top & 0xFFFF])
        ys, xs = np.clip(np.arange(top, top + shape[0]), 0, sheet.shape[0] - 1), np.clip(np.arange(left, left + shape[1]), 0, sheet.shape[1] - 1)
        light = sheet[np.ix_(ys, xs)].mean(-1)  # what is on the page under the print: paper, or paint
        tooth = np.clip((light - ink.soft(light, 1.4 * self.fine)) / 16.0 + 0.5, 0.0, 1.0)
        slack = 1.0 - self.pressure[np.ix_(ys, xs)]
        kept = 1.0 - wear * (0.04 + 0.33 * slack + 0.12 * tooth + 0.12 * rng.random(shape, dtype=np.float32))
        kept[rng.random(shape, dtype=np.float32) < wear * (0.012 + 0.050 * slack + 0.020 * tooth)] *= 1.0 - 0.94 * wear
        return kept
