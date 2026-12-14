"""CPU: turn each reference picture into a painting program for wetpaper.py, and render it.

    python scripts/trace_refs.py refs refs_traced [name filter]        (from the watercolor folder)

Watercolor layers add up in optical density (wetpaper sums pigment density and shows paper * exp(-density)), so the
picture is fitted greedily in density: at every step the program so far is rendered, the density still missing is
split by the pigment that explains it best, and the connected patch whose uniform glaze removes most of the missing
density becomes the next step (an oval, a brush stroke for a thin patch, else a wash through a simplified outline).
Large soft washes come first; one `dry` goes in before the small details.
Writes for every reference <out>/<folder>/<name>.json ({"thing", "ops", "fit", ...}), .png (the render) and
<out>/sheet-<folder>.png (reference beside its tracing), plus <out>/summary.json.
"""

import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import contourpy
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)
import common  # noqa: E402
import wclang  # noqa: E402
import wetpaper  # noqa: E402

SIZE = wetpaper.SIZE
PAPER = np.array(common.PAPER, dtype=np.float32)
LONG_SIDE = 340  # the motif's longer side on the 512 sheet
MAX_PAINT = int(os.environ.get("WC_TRACE_STEPS", 26))  # painting steps a tracing may use
MAX_POINTS = int(os.environ.get("WC_TRACE_POINTS", 12))  # corner points of a wash
NAMES = list(wetpaper.DENSITY)
DENSITIES = np.stack([wetpaper.DENSITY[n] for n in NAMES])  # 13 x 3
NORMS = (DENSITIES * DENSITIES).sum(1)


def thing_of(stem):
    """The file name as the thing it shows: '17-blueberry-05' -> 'blueberry', '19-orange-left' -> 'orange'."""
    words = [w for w in stem.split("-") if not re.fullmatch(r"\d+", w)]
    while words and words[-1] in ("left", "right", "center"):
        words.pop()
    return " ".join(words)


def load_reference(path):
    """(density wanted, H x W x 3, on the 512 sheet; the motif placed on paper as an RGB picture)."""
    rgba = np.asarray(Image.open(path).convert("RGBA")).astype(np.float32)
    rgb, alpha = rgba[..., :3], rgba[..., 3] / 255.0
    if alpha.min() < 0.98:
        ground = PAPER
        flat = rgb * alpha[..., None] + ground * (1 - alpha[..., None])
        mask = alpha > 0.15
    else:  # an opaque scan: its own border colour is the paper
        border = np.concatenate([rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3), rgb[:, :4].reshape(-1, 3), rgb[:, -4:].reshape(-1, 3)])
        ground = np.median(border, axis=0)
        flat = rgb
        mask = np.abs(rgb - ground).max(-1) > 22
        mask = ndimage.binary_fill_holes(ndimage.binary_dilation(ndimage.binary_opening(mask, iterations=1), iterations=3))
        flat = np.where(mask[..., None], flat, ground)
    if not mask.any():
        raise ValueError("no motif found")
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    # the picture as light let through (1 = bare paper), relative to its own ground
    through = np.clip(flat[y0:y1, x0:x1] / np.maximum(ground, 1.0), 0.03, 1.0)
    scale = LONG_SIDE / max(y1 - y0, x1 - x0)
    w, h = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    small = np.stack([np.asarray(Image.fromarray(through[..., c]).resize((w, h), Image.Resampling.LANCZOS)) for c in range(3)], -1)
    sheet = np.ones((SIZE, SIZE, 3), dtype=np.float32)
    top, left = (SIZE - h) // 2, (SIZE - w) // 2
    sheet[top : top + h, left : left + w] = np.clip(small, 0.03, 1.0)
    want = -np.log(sheet)
    want = np.stack([ndimage.gaussian_filter(want[..., c], 1.2) for c in range(3)], -1)
    want[want < 0.012] = 0.0
    picture = Image.fromarray(np.round(np.clip(PAPER * np.exp(-want), 0, 255)).astype(np.uint8))
    return want.astype(np.float32), picture


def density_of(image):
    if image.size != (SIZE, SIZE):
        image = image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    rgb = np.asarray(image.convert("RGB")).astype(np.float32)
    return -np.log(np.clip(rgb / PAPER, 0.03, 1.0))


def fit(want, got):
    """1 = the same pigment in the same places (overlap of the two density pictures after a 4-pixel blur)."""
    a = np.stack([ndimage.gaussian_filter(want[..., c], 4) for c in range(3)], -1)
    b = np.stack([ndimage.gaussian_filter(got[..., c], 4) for c in range(3)], -1)
    b = np.where(b < 0.035, 0.0, b)  # the paper's own grain
    return float(1 - np.abs(a - b).sum() / max(1e-6, (a + b).sum()))


def outline(mask):
    """The patch's outer outline as corner points, simplified by dropping the least significant corner in turn."""
    soft = ndimage.gaussian_filter(mask.astype(np.float32), 1.5)
    lines = contourpy.contour_generator(z=soft).lines(0.5)
    if not lines:
        return None

    def area(line):
        x, y = line[:, 0], line[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))

    line = max(lines, key=area)
    points = line[:-1] if np.allclose(line[0], line[-1]) else line
    if len(points) > 160:
        points = points[np.linspace(0, len(points) - 1, 160).astype(int)]
    points = [tuple(p) for p in points]
    floor = 0.004 * area(np.array(points))
    while len(points) > 3:
        p = np.array(points)
        before, after = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
        corner = 0.5 * np.abs((p[:, 0] - before[:, 0]) * (after[:, 1] - before[:, 1]) - (after[:, 0] - before[:, 0]) * (p[:, 1] - before[:, 1]))
        i = int(corner.argmin())
        if len(points) <= MAX_POINTS and corner[i] > floor:
            break
        del points[i]
    # a wash rounds its corners: move each corner outward so that the rounded outline still passes through it
    on = np.array(points)
    between = 0.5 * (np.roll(on, 1, axis=0) + np.roll(on, -1, axis=0))
    half = 0.5 * wetpaper.ROUND
    out = (on - half * between) / (1 - half)
    return [[int(np.clip(round(x), 0, SIZE - 1)), int(np.clip(round(y), 0, SIZE - 1))] for x, y in out]


def shape_of(mask):
    """The cheapest step shape that covers the patch: ("ellipse", [cx, cy, rx, ry]) | ("stroke", path, width) | ("wash", points)."""
    ys, xs = np.nonzero(mask)
    area = len(ys)
    cx, cy, rx, ry = xs.mean(), ys.mean(), 2 * xs.std() + 0.5, 2 * ys.std() + 0.5
    yy, xx = np.mgrid[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    inside = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
    part = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if (inside & part).sum() / max(1, (inside | part).sum()) >= 0.84:
        return ("ellipse", [int(round(cx)), int(round(cy)), int(np.clip(round(rx), 1, 256)), int(np.clip(round(ry), 1, 256))])
    half = float(ndimage.distance_transform_edt(part).max())
    if 2 * half < 15 and area / (2 * half) > 4.5 * 2 * half:  # thin and long: a brush line along its main direction
        points = np.stack([xs, ys], 1).astype(np.float32)
        centre = points.mean(0)
        _, _, axes = np.linalg.svd(points - centre, full_matrices=False)
        along = (points - centre) @ axes[0]
        edges = np.linspace(along.min(), along.max() + 1e-3, 6)
        path = [points[(along >= a) & (along < b)].mean(0) for a, b in zip(edges[:-1], edges[1:]) if ((along >= a) & (along < b)).any()]
        if len(path) >= 2:
            return ("stroke", [[int(np.clip(round(x), 0, SIZE - 1)), int(np.clip(round(y), 0, SIZE - 1))] for x, y in path], int(np.clip(round(1.8 * half), 2, 48)))
    points = outline(mask)
    return ("wash", points) if points and len(points) >= 3 else None


def candidates(missing, skip):
    """Patches of the missing density, best first: (gain, pigment index, mask, load). Per pigment a broad patch (a
    light wash under everything it can explain) and a core (where it is strongest)."""
    projected = np.einsum("hwc,kc->khw", missing, DENSITIES)
    load = np.clip(projected / NORMS[:, None, None], 0, None)  # 13 x H x W
    gain = load * load * NORMS[:, None, None]
    top = gain.max(0)
    found = []
    for k in range(len(NAMES)):
        mine = (gain[k] >= 0.6 * top) & (load[k] > 0.03) & ~skip[k]
        if mine.sum() < 30:
            continue
        strong = float(np.percentile(load[k][mine], 90))
        for share, quantile in ((0.2, 35), (0.5, 50)):
            core = ndimage.binary_closing(ndimage.binary_opening(mine & (load[k] > max(0.03, share * strong))), iterations=2)
            labels, count = ndimage.label(core)
            if not count:
                continue
            totals = ndimage.sum(gain[k], labels, index=np.arange(1, count + 1))
            for i in np.argsort(totals)[::-1][:2]:
                patch = labels == i + 1
                if patch.sum() < 24:
                    continue
                level = float(np.clip(0.9 * np.percentile(load[k][patch], quantile), 0.03, 1.0))
                found.append((float((2 * level * projected[k][patch] - level * level * NORMS[k]).sum()), k, patch, level))
    return sorted(found, key=lambda c: -c[0])


def trace(path):
    want, picture = load_reference(path)
    energy0 = float((want * want).sum())
    ops, got = [], np.zeros_like(want)
    skip = np.zeros((len(NAMES), SIZE, SIZE), dtype=bool)
    largest, dried, paint_steps = 0, False, 0
    while paint_steps < MAX_PAINT:
        missing = want - got
        chosen = None
        for gain, k, patch, level in candidates(missing, skip):
            if gain < 0.003 * energy0:
                break
            shape = shape_of(patch)
            if shape is None:
                skip[k] |= patch
                continue
            chosen = (gain, k, patch, level, shape)
            break
        if chosen is None:
            break
        gain, k, patch, level, shape = chosen
        area = int(patch.sum())
        new = []
        if not dried and paint_steps >= 2 and area < 0.15 * largest:
            new.append(["dry", 5])
        water = 0.12 if (dried or new) else 0.3
        level = round(level, 2)
        if shape[0] == "ellipse":
            new.append(["ellipse", shape[1], NAMES[k], level, water])
        elif shape[0] == "stroke":
            new.append(["stroke", shape[1], shape[2], NAMES[k], level, water])
        else:
            new.append(["wash", shape[1], NAMES[k], level, water])
        try:
            tried = density_of(wetpaper.render(ops + new, seed=common.PAPER_SEED).image)
        except wetpaper.ProgramError:
            skip[k] |= patch
            continue
        before, after = float(((want - got) ** 2).sum()), float(((want - tried) ** 2).sum())
        if before - after < 0.15 * gain:  # the glaze did not land as planned: leave this patch to other pigments
            skip[k] |= patch
            continue
        ops, got = ops + new, tried
        dried = dried or len(new) == 2
        largest, paint_steps = max(largest, area), paint_steps + 1
    if not ops:
        raise ValueError("nothing traced")
    painting = wetpaper.render(ops, seed=common.PAPER_SEED)
    return {"ops": ops, "fit": round(fit(want, density_of(painting.image)), 3), "coverage": round(painting.coverage, 4), "paint_steps": painting.paint_operations}, picture, painting.image


def work(job):
    source, out = job
    stem = os.path.splitext(os.path.basename(source))[0]
    folder = os.path.basename(os.path.dirname(source))
    try:
        result, picture, image = trace(source)
    except Exception as error:  # one unreadable reference must not stop the rest
        return {"name": stem, "folder": folder, "error": f"{type(error).__name__}: {error}"}
    os.makedirs(os.path.join(out, folder), exist_ok=True)
    result.update(name=stem, folder=folder, thing=thing_of(stem), lines=wclang.write(result["ops"]))
    image.save(os.path.join(out, folder, stem + ".png"))
    picture.save(os.path.join(out, folder, stem + ".ref.png"))
    json.dump(result, open(os.path.join(out, folder, stem + ".json"), "w"), indent=1)
    return {k: v for k, v in result.items() if k not in ("ops", "lines")} | {"steps": len(result["ops"])}


def sheets(out, results):
    for folder in sorted({r["folder"] for r in results}):
        mine = [r for r in results if r["folder"] == folder and "error" not in r]
        cell, columns = 150, 5
        sheet = Image.new("RGB", (columns * 2 * cell, ((len(mine) + columns - 1) // columns) * (cell + 14)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(mine):
            x, y = (i % columns) * 2 * cell, (i // columns) * (cell + 14)
            for j, suffix in enumerate((".ref.png", ".png")):
                sheet.paste(Image.open(os.path.join(out, folder, r["name"] + suffix)).resize((cell - 2, cell - 2)), (x + j * cell, y))
            draw.text((x + 2, y + cell), f"{r['name'][:22]} fit {r['fit']} {r['steps']}st", fill="black")
        sheet.save(os.path.join(out, f"sheet-{folder}.png"))


def main():
    refs, out = sys.argv[1], sys.argv[2]
    only = sys.argv[3] if len(sys.argv) > 3 else ""
    jobs = sorted((os.path.join(root, f), out) for root, _, files in os.walk(refs) for f in files if f.endswith(".png") and only in f)
    with ProcessPoolExecutor(max_workers=min(24, len(jobs))) as pool:
        results = list(pool.map(work, jobs))
    json.dump(results, open(os.path.join(out, "summary.json"), "w"), indent=1)
    sheets(out, results)
    good = [r for r in results if "error" not in r]
    print(len(good), "of", len(results), "traced; errors:", [(r["name"], r["error"]) for r in results if "error" in r])
    print("fit: mean", round(float(np.mean([r["fit"] for r in good])), 3), "min", min(r["fit"] for r in good), "| steps: mean", round(float(np.mean([r["steps"] for r in good])), 1))


if __name__ == "__main__":
    main()
