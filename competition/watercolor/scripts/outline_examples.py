"""CPU: write a short painting program that follows a reference picture region by region (for the prompt's examples).

    python scripts/outline_examples.py          writes runs/view/examples-outlined.json and prompt-examples-new.png

For each reference a few colour regions are cut out of the picture itself by simple rules (the whole motif, its
leaves, its dark parts, its seeds ...). Each region becomes one step, in paint order from light to dark: its outline
as corner points in order around the shape (trace_refs.outline), or an oval or a brush line when that fits
(trace_refs.shape_of), in the pigment and load that best explain what is still missing there once the steps before
it are painted. So the shapes are the reference's own, not drawn from memory.
"""

import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
import common  # noqa: E402
import trace_refs  # noqa: E402
import wclang  # noqa: E402
import wetpaper  # noqa: E402
from trace_refs import DENSITIES, NAMES, NORMS, density_of, fit  # noqa: E402

PAPER = np.array(common.PAPER, dtype=np.float32)
WET = float(os.environ.get("WC_EX_WET", 0.6))  # how much the strawberry is dampened before its seeds
DOT_LOAD = float(os.environ.get("WC_EX_DOT", 0.5))
TWICE = os.environ.get("WC_EX_TWICE", "1") == "1"
SEEDS = int(os.environ.get("WC_EX_SEEDS", 7))


def clean(mask, grow=1):
    return ndimage.binary_closing(ndimage.binary_opening(mask, iterations=grow), iterations=2)


def parts(mask, keep, smallest=40):
    """The `keep` largest connected parts of a mask, largest first."""
    labels, count = ndimage.label(mask)
    sizes = ndimage.sum(mask, labels, index=np.arange(1, count + 1))
    return [labels == i + 1 for i in np.argsort(sizes)[::-1][:keep] if sizes[i] >= smallest]


def fan(green, body, most=6):
    """The leaves of a calyx as separate masks: seen from the point where the green joins the fruit, the green reaches
    far where a leaf points and stops short between two leaves, so the directions of least reach are the borders."""
    ys, xs = np.nonzero(green)
    near = ndimage.binary_dilation(body, iterations=8)[ys, xs]
    cy, cx = (ys[near].mean(), xs[near].mean()) if near.any() else (ys.max(), xs.mean())
    angle = np.degrees(np.arctan2(ys - cy, xs - cx)) % 360
    reach = np.hypot(ys - cy, xs - cx)
    bins = (angle // 6).astype(int)
    profile = np.array([reach[bins == i].max() if (bins == i).any() else 0.0 for i in range(60)])
    smooth = ndimage.uniform_filter1d(profile, 3, mode="wrap")
    borders = [i for i in range(60) if smooth[i] <= smooth[i - 1] and smooth[i] < smooth[(i + 1) % 60] and smooth[i] < 0.75 * smooth.max()]
    if len(borders) < 2:
        return [green]
    out = []
    for a, b in zip(borders, borders[1:] + [borders[0] + 60]):
        inside = ((bins - a) % 60) < (b - a)
        leaf = np.zeros_like(green)
        leaf[ys[inside], xs[inside]] = True
        leaf = ndimage.binary_opening(leaf, iterations=1)
        if leaf.sum() >= 120:
            ly, lx = np.nonzero(leaf)
            nearest = int(np.hypot(ly - cy, lx - cx).argmin())  # joined to the stem end: a bridge from the leaf's nearest point
            for s in np.linspace(0, 1, 60):
                leaf[int(round(cy + s * (ly[nearest] - cy))), int(round(cx + s * (lx[nearest] - cx)))] = True
            out.append(ndimage.binary_closing(ndimage.binary_dilation(leaf, iterations=3), iterations=2))
    return sorted(out, key=lambda m: -m.sum())[:most]


def regions(name, rgb):
    """[(mask, kind, corner points allowed, water)] in paint order. kind: "base" (the outline or an oval, in the
    motif's lighter tone so that the darker parts can go over it), "outline", "shape" (outline, oval or line as
    fits), "rim" (a brush line just inside the outline, as wide as the band)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    bright = rgb.mean(-1)
    motif = clean(np.abs(rgb - PAPER).max(-1) > 20)
    if "strawberry" in name:
        green = clean(motif & (g > r - 4) & (g > b + 28), 1)
        body = clean(motif & ~ndimage.binary_dilation(green, iterations=1) & (r > g + 30))
        dark = ndimage.binary_closing(clean(body & (bright < np.percentile(bright[body], 40)), 2), iterations=12) & body  # one smooth shaded side, not its ragged edge
        leaves = fan(green, body)
        pale = ndimage.binary_erosion(body, iterations=6) & (bright > ndimage.gaussian_filter(bright, 7) + 22)  # the seeds: small pale marks on the red
        labels, count = ndimage.label(pale)
        spots = sorted(((ndimage.sum(pale, labels, i + 1), ndimage.center_of_mass(pale, labels, i + 1)) for i in range(count)), reverse=True)
        seeds = []
        for size, (sy, sx) in spots:
            if 3 <= size <= 90 and all(np.hypot(sy - y, sx - x) > 20 for y, x in seeds) and len(seeds) < 9:
                seeds.append((sy, sx))
        by, bx = np.nonzero(body)
        damp = [(None, "wet", [int(bx.mean()), int(by.mean()), int((bx.max() - bx.min()) / 2), int((by.max() - by.min()) / 2)], WET)]
        touch = [(None, "dot", [int(round(sx)), int(round(sy)), 5, 7], 1.0) for sy, sx in seeds[:SEEDS]]
        dots = damp + touch + ([(None, "pause", 1, 0.0)] + touch if TWICE else [])  # a second touch, once the first has sunk in a little, clears the spot further
        return [(body, "base", 14, 0.25)] + [(m, "outline", 10, 0.15) for m in parts(dark, 1, 800)] + [(m, "outline", 8, 0.12) for m in leaves] + dots
    if "blueberry" in name:
        dark = clean(motif & (bright < np.percentile(bright[motif], 22)), 2)
        middle = clean(motif & (bright < np.percentile(bright[motif], 55)), 2)
        ys, xs = np.nonzero(motif)
        crown = min(parts(dark, 6, 300), key=lambda m: np.hypot(np.nonzero(m)[1].mean() - xs.mean(), np.nonzero(m)[0].mean() - ys.mean()))
        around = ~ndimage.binary_dilation(crown, iterations=6)
        edge = middle & ~ndimage.binary_erosion(motif, iterations=45)  # the darker band along the berry's edge
        return [(motif, "base", 10, 0.3), (motif, "rim", 10, 0.3, edge)] + [(m, "outline", 8, 0.15) for m in parts(dark & around, 2, 500)] + [(ndimage.binary_dilation(crown, iterations=4), "outline", 12, 0.12), (ndimage.binary_erosion(crown, iterations=8), "outline", 8, 0.1)]
    if "apple" in name:
        green = ndimage.binary_closing(clean(motif & (g > r + 4) & (bright < 190), 1), iterations=6)
        seeds = clean(motif & (bright < 168) & ~ndimage.binary_dilation(green, iterations=3) & ndimage.binary_erosion(motif, iterations=25), 1)
        flesh = clean(ndimage.binary_erosion(motif, iterations=3) & (r - g < 34) & (bright > 175) & ~green, 3)
        fruit = motif & ~ndimage.binary_dilation(green, iterations=2)
        gy, gx = np.nonzero(green)
        column = int(round(gx[gy > np.percentile(gy, 70)].mean()))  # where the stem meets the fruit
        rows = np.nonzero(flesh[:, column - 6 : column + 7].any(1))[0]
        stem = [[int(round(gx[(gy >= a) & (gy <= b)].mean())), int(round((a + b) / 2))] for a, b in zip(np.linspace(gy.min(), gy.max(), 4)[:-1], np.linspace(gy.min(), gy.max(), 4)[1:]) if ((gy >= a) & (gy <= b)).any()] + [[column, int(rows.min()) + 10]]
        core = [[column - 14 + int(bright[y, column - 14 : column + 15].argmin()), int(y)] for y in np.linspace(rows.min() + 14, rows.max() - 4, 4).astype(int)]
        return ([(m, "base", 16, 0.3) for m in parts(flesh, 2, 2000)] + [(fruit, "rim", 18, 0.35, fruit & ~ndimage.binary_dilation(flesh, iterations=2))] + [(m, "shape", 5, 0.1) for m in parts(seeds, 2, 25)]
                + [(green, "line", stem, 0.1, int(np.clip(2 * ndimage.distance_transform_edt(green).max(), 4, 14))), (None, "line", core, 0.1, 3)])
    raise KeyError(name)


def follow(name, picture):
    image = Image.open(picture).convert("RGB")
    rgb = np.asarray(image).astype(np.float32)
    want = density_of(image)
    ops, dried = [], False
    for mask, kind, points, water, *given in regions(name, rgb):
        if kind == "wet":
            ops.append(["wet", points, water])
            continue
        if kind == "pause":
            ops.append(["dry", points])
            continue
        if kind == "dot":
            ops.append(["ellipse", points, "lemon", DOT_LOAD, water])
            continue
        if kind == "line":  # a brush line through given points (a stem, a seam): `points` is the path, given[0] its width
            path = points
            if mask is None:
                mask = np.zeros(want.shape[:2], bool)
                for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
                    for s in np.linspace(0, 1, 40):
                        mask[int(y0 + s * (y1 - y0)), int(x0 + s * (x1 - x0))] = True
                mask = ndimage.binary_dilation(mask, iterations=1)
        if mask.sum() < 30:
            continue
        got = density_of(wetpaper.render(ops, seed=common.PAPER_SEED).image) if ops else np.zeros_like(want)
        band = mask
        if kind == "rim":  # the band the brush line should fill: given, or what is not painted yet
            band = given[0] if given else mask & (got.sum(-1) < 0.05)
        missing = np.clip((want - got)[band], 0, None)
        missing = np.percentile(missing, 30, axis=0) if kind == "base" else missing.mean(0)
        loads = np.clip(missing @ DENSITIES.T / NORMS, 0.05, 1.0)  # each pigment's best load, then the pigment that leaves least
        k = int(np.argmin(((missing[None, :] - loads[:, None] * DENSITIES) ** 2).sum(1)))
        load = float(loads[k])
        trace_refs.MAX_POINTS = points
        if kind == "line":
            step = ["stroke", path, given[0], NAMES[k], round(float(np.clip(load, 0.3, 1.0)), 2), water]
        elif kind == "rim":
            thick = 2.0 * float(np.percentile(ndimage.distance_transform_edt(band)[band], 97))
            line = trace_refs.outline(ndimage.binary_erosion(mask, iterations=max(1, int(thick / 2))))
            step = ["stroke", line + [line[0]], int(np.clip(thick, 8, 48)), NAMES[k], round(load, 2), water]
        else:
            shape = trace_refs.shape_of(mask) if kind in ("shape", "base") else ("wash", trace_refs.outline(mask))
            if shape is None or shape[1] is None:
                continue
            step = ["ellipse", shape[1], NAMES[k], round(load, 2), water] if shape[0] == "ellipse" else ["stroke", shape[1], shape[2], NAMES[k], round(load, 2), water] if shape[0] == "stroke" else ["wash", shape[1], NAMES[k], round(load, 2), water]
        if water <= 0.15 and not dried and ops:
            ops.append(["dry", 4])
            dried = True
        ops.append(step)
    ops = wetpaper.validate_program(ops)
    painted = wetpaper.render(ops, seed=common.PAPER_SEED).image
    return ops, painted, round(fit(want, density_of(painted)), 3)


if __name__ == "__main__":
    import copy_select

    refs = {ref["name"]: ref for ref in common.references()}
    names = sys.argv[1:] or ["apple-cut-in-half", "29-strawberry-05", "21-blueberry-09"]
    out, cells, pictures = {}, [], {}
    for name in names:
        ops, painted, overlap = follow(name, refs[name]["picture"])
        out[name] = ops
        pictures[name] = (name, painted.convert("RGB").resize((512, 512)))
        cells += [(Image.open(refs[name]["picture"]), name, "reference"), (painted, f"{len(ops)} steps, {len(wclang.write(ops).split())} numbers and words", f"overlap {overlap:.2f}")]
        print(name, "steps", len(ops), "overlap", overlap)
        print(wclang.write(ops))
    look, _ = copy_select.look_of(pictures, {n: Image.open(r["picture"]).convert("RGB") for n, r in refs.items()})
    print({n: round(v, 3) for n, v in look.items()})
    copy_select.sheet(cells, os.path.join(common.RUNS, "view", "prompt-examples-new.png"), columns=6, cell=300)
    json.dump(out, open(os.path.join(common.RUNS, "view", "examples-outlined.json"), "w"))
