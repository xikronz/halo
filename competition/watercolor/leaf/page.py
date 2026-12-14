"""Painting a planned page (leaf.layout.plan): the sheet, the paintings, the poem, the small things.

    picture = leaf.page.compose(page, programs)

`page` is the plan as plain data, in page units; `programs` are the painting programs its paintings point into
(wetpaper operations), painted here once each and laid on as pigment. `px` is how many pixels a page unit takes
(1.5: a sheet 1000 units wide is 1500 pixels).

The order things go on in: the block of colour, paintings, water blots, stitches and tape, typed lines, seals
and stamps, slips of paper, studs, pen stars. Ink and water blots only darken what is under them. A painting laid over another hides it where its own
paint is dense, by the plan's `glaze` (0: both show through). A slip and a stud cover what is under them.
The same plan and programs always give the same picture.
"""

import numpy as np

from . import ink, marks, paper, typed


def pieces_of(programs, seed=ink.PAPER_SEED):
    """Every program painted once: the pieces a plan is made from and composed with."""
    return [ink.painted(ops, seed=seed) for ops in programs]


def compose(page, programs, px=1.5, pieces=None):
    W, H = page["size"]
    seed = int(page.get("seed", 0))
    sheet = paper.make(page["paper"], int(round(W * px)), int(round(H * px)), seed=seed)
    pieces = pieces or pieces_of(programs)
    # the block of colour, then the paintings: what all of them together let through
    through = np.ones_like(sheet.rgb)
    if page.get("block"):
        through[int(round(page["block"]["top"] * px)) : int(round(page["block"]["bottom"] * px))] = np.asarray(page["block"]["rgb"]) * paper.STOCKS["watercolor"]["rgb"] / np.asarray(paper.STOCKS[page["paper"]]["rgb"])  # the same colour on any paper (over 1 where the paper is darker than watercolor in a channel; Sheet.image clips)
    glaze = float(page.get("glaze", 0.5))
    for place in page["paintings"]:
        piece = pieces[place["piece"]]
        if place.get("fine") and place["long"] * px > 1.25 * max(piece.size):  # shown larger than it was painted: paint it finer
            piece = ink.painted(programs[place["piece"]], scale=4)
        layer, _ = ink.placed(piece, place["long"] * px, place["turn"], place.get("flip", False))
        left, top = int(round(place["x"] * px - layer.shape[1] / 2.0)), int(round(place["y"] * px - layer.shape[0] / 2.0))
        on, of = ink._window(through.shape, layer.shape, left, top)
        if on is None:
            continue
        hides = np.clip((1.0 - layer[of].min(-1)) * 1.5, 0.0, 1.0)[..., None]  # where this painting is dense it covers what is under it
        through[on] = layer[of] * through[on] ** (1.0 - glaze * hides)
    sheet.rgb *= through
    for mark in page["marks"]:
        if mark["kind"] == "blot":
            marks.blot(sheet, mark["x"] * px, mark["y"] * px, mark["radius"] * px, mark["pigment"], seed=mark["seed"], heart=mark.get("heart", True))
        elif mark["kind"] == "thread":
            marks.thread(sheet, [((mark["x"] + a) * px, (mark["y"] + b) * px) for a, b in mark["points"]], 1.1 * px, mark.get("ink", "graphite"), stitch=mark.get("stitch", False), seed=mark["seed"])
        elif mark["kind"] == "tape":
            marks.tape(sheet, mark["x"] * px, mark["y"] * px, mark["length"] * px, mark.get("turn", 0.0), mark.get("tint", 0), seed=mark["seed"])
    slips = []
    for n, group in enumerate(page["text"]):
        press = typed.Press(sheet, group["role"], group["ink"], wear=group["wear"], seed=seed * 131 + n)
        if group["mode"] == "slips":
            slips.append((group, press))
            continue
        for line in group["lines"]:
            press.line(line["text"], line["x"] * px, line["y"] * px, group["size"] * px, turn=line.get("turn", 0.0), track=group.get("track", 0.0), fade=tuple(line["fade"]) if line.get("fade") else None)
    for mark in page["marks"]:
        if mark["kind"] == "seal":
            marks.seal(sheet, mark["x"] * px, mark["y"] * px, mark["side"] * px, mark["text"], seed=mark["seed"], carved=mark.get("carved", True), turn=mark.get("turn", 0.0), tall=mark.get("tall", 1.0))
        elif mark["kind"] == "stamp":
            marks.stamp(sheet, mark["x"] * px, mark["y"] * px, mark["width"] * px, mark["height"] * px, mark["upper"], mark["lower"], turn=mark.get("turn", -20.0), ink_name=mark.get("ink", "moss"), seed=mark["seed"])
    for group, press in slips:
        for line in group["lines"]:
            marks.slip(sheet, press, line["text"], line["x"] * px, line["y"] * px, group["size"] * px, turn=line.get("turn", 0.0), seed=line.get("seed", 0), lift=group.get("lift", 1.0), track=group.get("track", 0.0))
    for mark in page["marks"]:
        if mark["kind"] == "dots":
            marks.dots(sheet, mark["x"] * px, mark["y"] * px, mark["radius"] * px, mark["pattern"], mark.get("finish", "black"))
        elif mark["kind"] == "star":
            marks.star(sheet, mark["x"] * px, mark["y"] * px, mark["size"] * px, mark.get("star", "asterisk"), mark.get("ink", "indigo"), seed=mark["seed"])
    return sheet.image()
