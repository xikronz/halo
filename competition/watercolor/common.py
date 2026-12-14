"""What the watercolor base test and later rounds share: the two ways of writing a painting program, the things asked
for, how a request is put together and how a reply is read.

Ways of writing a painting program:
  json    the recipe's own form and prompts (recipe.DRAFT_RULE / REVIEW_RULE), six steps, about 31 tokens a step
  lines   wclang: the same six steps, one a line in whole numbers, about 17 tokens a step
  paint   wcpaint: watercolor only (the lines form without the pencil), one turn; what the rounds train from
          2026-12-07 on, until the model paints recognisable things reliably
json and lines have two turns, as in the recipe: a draft, then a review that sees the draft's picture and answers
keep or a few edits.
The draft program is given back as text in the user's message (never as an assistant message: Halo's image training
trains every assistant message in a row).
"""

import json
import os
import re

import recipe
import wclang
import wcpaint
import wetpaper

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))  # the Halo repo root: this folder is <repo>/competition/watercolor
RUNS = os.environ.get("WC_RUNS") or os.path.join(REPO, "out", "watercolor")  # every run folder (was <this folder>/runs on the box); out/ is in .gitignore
# The model: the Hub id at the revision every result was made with (from the Hugging Face cache when it holds it).
# WC_MODEL may name another id or a local folder; WC_MODEL_REVISION another revision.
MODEL = os.environ.get("WC_MODEL") or "thinkingmachines/Inkling-2-Small"
MODEL_REVISION = os.environ.get("WC_MODEL_REVISION") or ("885d78bfca61a7e9a498e33cfa7ad35850533b8c" if MODEL == "thinkingmachines/Inkling-2-Small" else None)


def processor():
    """The model's processor (tokenizer and picture processor), as the box loaded it from the snapshot folder."""
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(MODEL, revision=MODEL_REVISION)


FILLER = ". "  # one token a repeat at the start of the system message (crayon-pen/scripts/filler_test.py)
PAPER_SEED = 17  # recipe.py's default: every picture of a run is painted on the same sheet
PAPER = (250, 249, 244)

LINES_MATERIAL = (
    "You paint on a 512 by 512 sheet of damp cold-pressed watercolor paper by writing a painting program. Each line is "
    "one step: a command, then whole numbers. Coordinates run from 0 to 511, x to the right and y down. Load (how much "
    "pigment) and water run from 0 to 100.\n"
    "wet cx cy rx ry amount  dampen an oval of the paper\n"
    "ellipse pigment load water cx cy rx ry  a filled oval\n"
    "wash pigment load water x y x y ...  a filled shape through three or more corner points; its corners come out rounded\n"
    "stroke pigment width load water x y x y ...  a smooth brush line through the points, width 1 to 48, fuller in the middle\n"
    "pencil pigment width load x y x y ...  a dry colored-pencil line through the points, width 1 to 9 (no water number)\n"
    "dry ticks  let the paper dry for 1 to 8 ticks\n"
    f"Pigments: {', '.join(wetpaper.PIGMENTS)}.\n"
    "Watercolor flows into wet paper. Drying helps later marks stay crisp. Use flat, recognizable silhouettes, simple "
    "proportions, translucent washes, and a few characteristic details. Use pencil sparingly where the subject calls "
    f"for a dry accent. Leave some paper visible. Keep the total at {wetpaper.MAX_OPS} steps or fewer.\n"
)
BALLOON = [  # every command once, so each one's order of numbers is shown
    ["wet", [256, 190, 110, 130], 0.3],
    ["ellipse", [256, 190, 95, 115], "vermilion", 0.7, 0.5],
    ["wash", [[244, 300], [268, 300], [274, 322], [238, 322]], "vermilion", 0.8, 0.2],
    ["dry", 4],
    ["stroke", [[256, 322], [246, 370], [266, 425], [252, 475]], 3, "umber", 0.7, 0.1],
    ["pencil", [[205, 150], [222, 122], [246, 106]], 2, "rose", 0.6],
]
LINES_DRAFT = LINES_MATERIAL + "Reply with the program and nothing else.\nExample, a red balloon on a string:\n" + wclang.write(BALLOON) + "\n"
LINES_REVIEW = LINES_MATERIAL + (
    "You are shown the picture your first try painted. Keep its strongest parts. If it already meets the request, "
    "reply with the single word keep. Otherwise reply with 1 to "
    f"{wetpaper.MAX_EDITS} edit lines and nothing else, using the step numbers of your first try:\n"
    "append <step>\nreplace <number> <step>\ndelete <number>\n"
    "Use the fewest edits that improve the painting.\n"
)
LINES_LOOK = "This is the picture your first try painted."

PAINT_MATERIAL = (
    "You paint on a 512 by 512 sheet of damp cold-pressed watercolor paper by writing a painting program. Each line is "
    "one step: a command, then whole numbers. Coordinates run from 0 to 511, x to the right and y down. Load (how much "
    "pigment) and water run from 0 to 100.\n"
    "wet cx cy rx ry amount  dampen an oval of the paper\n"
    "ellipse pigment load water cx cy rx ry  a filled oval\n"
    "wash pigment load water x y x y ...  a filled shape through three or more corner points; its corners come out rounded\n"
    "stroke pigment width load water x y x y ...  a smooth brush line through the points, width 1 to 48, fuller in the middle\n"
    "dry ticks  let the paper dry for 1 to 8 ticks\n"
    f"Pigments: {', '.join(wetpaper.PIGMENTS)}.\n"
    "Every ellipse, wash and stroke gives its load and its water before its points. Build each part as a wash, a flat "
    "shape through its corner points: with little water (10 to 25) its edge stays where you put it, with more it "
    "spreads into a soft blot. Drying helps later marks stay crisp. Use flat, recognizable silhouettes, simple proportions, translucent washes, "
    f"and a few characteristic details. Leave some paper visible. Keep the total at {wetpaper.MAX_OPS} steps or fewer.\n"
)
# The example until 2026-12-07 was BALLOON without its pencil line: a wetted oval, then a watery ellipse. The model
# painted every picture that way (7 to 8 watery ovals on wetted paper: soft blots), where the script's tracings of the
# references, which fit them at 0.86, are flat shapes with little water and no wetting step. This one is built so.
PAINT_BALLOON = [
    ["wash", [[351, 190], [323, 271], [256, 305], [189, 271], [161, 190], [189, 109], [256, 75], [323, 109]], "vermilion", 0.7, 0.15],
    ["wash", [[244, 300], [268, 300], [274, 322], [238, 322]], "vermilion", 0.8, 0.12],
    ["dry", 4],
    ["wash", [[300, 215], [318, 250], [290, 285], [262, 296], [285, 262]], "rose", 0.4, 0.12],
    ["stroke", [[256, 322], [246, 370], [266, 425], [252, 475]], 3, "umber", 0.7, 0.1],
]
PAINT_EXAMPLE = "Example, a red balloon on a string:\n" + wclang.write(PAINT_BALLOON) + "\n"
PAINT_DRAFT = PAINT_MATERIAL + "Reply with the program and nothing else.\n" + PAINT_EXAMPLE

# Stage 1 of the curriculum (2026-12-07): the model is shown a reference painting and paints it again, then sees
# its own picture beside the reference and may edit its program.
COPY_DRAFT = (
    PAINT_MATERIAL
    + "You are shown a watercolor painting. Paint it again on your sheet as closely as you can: the same shapes in "
    "the same places, at the same sizes, in the nearest pigments. Use at most 24 steps: the large shapes first, then "
    "the details that matter most.\nReply with the program and nothing else.\n" + PAINT_EXAMPLE
)
# The described prompt (the user, 2026-12-08): the request says in words what the picture shows, with the view for the
# things that have several references ("a bird's-eye view of a single blueberry"), so that the same words can stand
# alone in stage 2; and four examples instead of one. The three new programs are built from references
# (apple-cut-in-half, 29-strawberry-05, 21-blueberry-09) by scripts/outline_examples.py: each step is the real outline
# of one colour region of the picture, in the pigment that fits it (my freehand versions did not look like the
# references, the user, 2026-12-08). Rendered in runs/view/prompt-examples.png.
PAINT_APPLE = [
    ["wash", [[337, 162], [350, 221], [383, 237], [380, 314], [318, 379], [301, 350], [251, 371], [242, 353], [156, 363], [123, 329], [123, 221], [156, 177], [187, 162], [202, 207], [258, 217], [303, 156]], "ochre", 0.19, 0.3],
    ["stroke", [[347, 162], [366, 173], [402, 232], [407, 282], [372, 362], [352, 378], [275, 380], [228, 357], [203, 375], [127, 361], [114, 324], [106, 281], [111, 227], [123, 192], [173, 161], [223, 183], [235, 218], [293, 156], [347, 162]], 34, "vermilion", 0.25, 0.35],
    ["dry", 4],
    ["ellipse", [204, 276, 14, 12], "ink", 0.32, 0.1],
    ["wash", [[302, 245], [307, 269], [290, 276], [284, 259], [285, 252]], "ink", 0.32, 0.1],
    ["stroke", [[234, 129], [237, 154], [238, 180], [237, 182]], 14, "olive", 0.46, 0.1],
    ["stroke", [[240, 186], [246, 244], [251, 302], [238, 360]], 3, "indigo", 0.3, 0.1],
]
PAINT_STRAWBERRY = [
    ["wash", [[291, 180], [318, 161], [348, 178], [380, 244], [366, 346], [367, 406], [344, 425], [323, 431], [203, 338], [180, 314], [162, 244], [172, 219], [200, 216], [237, 156]], "vermilion", 0.66, 0.25],
    ["dry", 4],
    ["wash", [[326, 192], [364, 266], [347, 319], [358, 350], [329, 410], [286, 376], [196, 303], [288, 241], [236, 227], [252, 203]], "rose", 0.73, 0.15],
    ["wash", [[285, 105], [293, 127], [342, 111], [352, 123], [343, 146], [287, 182], [253, 169], [238, 182]], "moss", 0.51, 0.12],
    ["wash", [[170, 125], [184, 127], [211, 140], [253, 182], [233, 168], [208, 186], [194, 189], [145, 144]], "moss", 0.36, 0.12],
    ["wash", [[171, 191], [192, 211], [172, 222], [148, 263], [141, 269], [129, 263], [132, 241], [142, 225]], "moss", 0.35, 0.12],
    ["wash", [[279, 86], [286, 115], [245, 186], [246, 161], [233, 166], [232, 153], [238, 126], [277, 82]], "moss", 0.3, 0.12],
    ["wet", [282, 283, 105, 131], 0.6],
    ["ellipse", [222, 302, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [284, 290, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [329, 389, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [222, 326, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [251, 335, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [250, 289, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [352, 276, 5, 7], "lemon", 1.0, 1.0],
    ["dry", 1],
    ["ellipse", [222, 302, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [284, 290, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [329, 389, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [222, 326, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [251, 335, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [250, 289, 5, 7], "lemon", 1.0, 1.0],
    ["ellipse", [352, 276, 5, 7], "lemon", 1.0, 1.0],
]
PAINT_BLUEBERRY = [
    ["ellipse", [258, 259, 170, 171], "sky", 0.79, 0.3],
    ["stroke", [[321, 106], [414, 226], [409, 317], [348, 397], [211, 409], [165, 389], [104, 310], [116, 183], [163, 134], [233, 101], [321, 106]], 36, "indigo", 0.75, 0.3],
    ["dry", 4],
    ["wash", [[134, 153], [125, 186], [141, 205], [107, 281], [94, 312], [87, 271], [94, 215], [104, 189]], "ink", 0.6, 0.15],
    ["wash", [[163, 389], [183, 393], [188, 384], [202, 387], [225, 420], [220, 422], [174, 406], [139, 374]], "ink", 0.39, 0.15],
    ["wash", [[262, 183], [258, 204], [302, 243], [297, 331], [237, 336], [220, 360], [203, 352], [193, 307], [160, 295], [176, 260], [165, 233], [233, 180]], "ink", 1.0, 0.12],
    ["wash", [[197, 250], [261, 251], [238, 294], [294, 297], [213, 352], [171, 290], [179, 236], [241, 186]], "indigo", 0.7, 0.1],
]
PAINT_EXAMPLES = "".join(
    f"Example, {title}:\n{wclang.write(ops)}\n"
    for title, ops in (
        ("a red balloon on a string", PAINT_BALLOON),
        ("an apple cut in half, its two halves side by side", PAINT_APPLE),
        ("a single strawberry standing upright, its leaves on top and its tip pointing down to the right", PAINT_STRAWBERRY),
        ("a bird's-eye view of a single blueberry, its dark crown in the middle and a dark rim around a pale ring", PAINT_BLUEBERRY),
    )
)
DARKENS = "Pigment only darkens the paper: paint the light parts first and put the darker shapes over or around them, because a pale wash over a dark one does not show. For pale dots on a dark wash, dampen it again with wet and touch each spot with very wet paint (water 100), which lifts the paint under it. "
COPY_DRAFT_DESCRIBED = (
    PAINT_MATERIAL.replace("Use flat, recognizable silhouettes", DARKENS + "Use flat, recognizable silhouettes")
    + "You are shown a watercolor painting and told what it shows. Paint it again on your sheet as closely as you can: "
    "the same shapes in the same places, at the same sizes, in the nearest pigments. Use up to 26 steps: the large "
    "shapes first, then the small shapes and fine details.\nReply with the program and nothing else.\n" + PAINT_EXAMPLES
)
# What a reference shows when its thing has several references: the view, in words. Written by looking at
# runs/view/shared-label-references.png (2026-12-08); the user is shown the list.
VIEWS = {
    "19-orange-left": "a whole round orange seen from the front, pale yellow-orange, with a small highlight at the upper left",
    "20-orange-center": "a whole round orange seen from the front, deep red-orange, with a small highlight near the top",
    "21-orange-right": "a whole round orange seen from the front, light orange with a darker ragged edge",
    "orange": "an orange fruit seen from the side, with a crown of green leaves on top",
    "27-pink-slipper-left": "a pink slipper seen from above, its orange toe at the top and a dark purple opening below",
    "28-pink-slipper-right": "a pink slipper seen from above, its orange toe at the top and a crimson opening below",
    "29-cherries": "a pair of small red cherries hanging low on long green stems that meet at the top",
    "01-cherries": "a pair of bright red cherries on thin pale stems that meet at the top, the left cherry higher than the right",
    "11-passion-fruit-left": "a passion fruit cut in half and seen straight on, a dark purple rind around pale flesh full of seeds",
    "12-passion-fruit-right": "a passion fruit cut in half and tilted, a pink rind that is thicker at the lower right",
    "13-blueberry-01": "a bird's-eye view of a single blueberry, light blue, its large dark crown just above the middle",
    "14-blueberry-02": "a side view of a single blueberry, its crown a flat dark rim on top and its lower half dark blue",
    "15-blueberry-03": "a view from above of a single blueberry, dark blue, its crown above the middle toward the top right",
    "16-blueberry-04": "a view from above of a single blueberry, its crown above the middle and a pale band across the upper left",
    "17-blueberry-05": "a side view of a single blueberry, light blue with a pale upper half, its crown a flat dark rim on top",
    "18-blueberry-06": "a side view of a single blueberry, its crown at the top right",
    "19-blueberry-07": "a single light blue blueberry lying on its side, its dark crown facing right",
    "20-blueberry-08": "a bird's-eye view of a single blueberry, its crown up and to the left of the middle",
    "21-blueberry-09": "a bird's-eye view of a single blueberry, its dark crown in the middle and a dark rim around a pale ring",
    "22-blueberry-10": "a bird's-eye view of a single blueberry, light blue, its crown to the right of the middle",
    "23-blueberry-11": "a side view of a single blueberry, its crown flat on top, a white highlight under it and a dark lower half",
    "24-blueberry-12": "a side view of a single blueberry, dark blue, its crown at the top a little to the right",
    "25-strawberry-01": "a single strawberry lying on its side, its tip pointing left and its leaves at the right, in a pale pink wash",
    "26-strawberry-02": "a single strawberry standing upright, its leaves spread wide on top and its tip pointing down to the right",
    "27-strawberry-03": "a single strawberry tilted, its leaves at the top right and its tip pointing down to the left",
    "28-strawberry-04": "a single strawberry, its leaves on top leaning right and its rounded tip pointing down to the left",
    "29-strawberry-05": "a single strawberry standing upright, its leaves on top and its tip pointing down to the right",
    "30-strawberry-06": "a single pale strawberry, its leaves at the top right and its tip pointing down to the left",
    "31-strawberry-07": "a single strawberry with a broad body, its leaves at the upper right and its tip pointing down to the left",
    "32-strawberry-08": "a single strawberry seen from its stem end, the leaves a green star at the left and the tip pointing down to the right",
    "33-strawberry-09": "a single pinkish strawberry standing upright, its leaves on top and its tip pointing straight down",
    "34-strawberry-10": "a single strawberry with a broad body, its leaves at the top left and its tip pointing down to the right",
    "35-strawberry-11": "a single narrow dark red strawberry, its leaves at the top left and its tip pointing down to the right",
    "36-strawberry-12": "a single strawberry lying on its side, its tip pointing left and large dark leaves at the right",
    "37-strawberry-13": "a single deep red strawberry, its leaves at the top right and its tip pointing down to the left",
    "38-strawberry-14": "a single strawberry lying on its side as a flat wedge, its tip pointing left and its leaves at the right",
    "39-strawberry-15": "a single wide strawberry, its leaves at the top left and its tip pointing down to the right, in a pale wash",
    "40-strawberry-16": "a single strawberry upside down, its leaves at the lower left and its body rising to the upper right",
    "41-strawberry-leaf-right": "a single pale green strawberry leaf, broad, pointing down to the left",
    "42-strawberry-leaf-left": "a single pale green strawberry leaf, narrow, pointing straight down",
}


def caption(ref):
    """What a reference shows, in the words the request uses: its view when its thing has several references."""
    thing = ref["thing"]
    words = VIEWS.get(ref["name"]) or (thing if thing.split()[-1] in PLURAL else a(thing))
    if os.environ.get("WC_MIRROR") == "1":  # the picture is flipped: so are the words left and right
        import re

        words = re.sub(r"\b(left|right)\b", lambda m: "right" if m.group(1) == "left" else "left", words)
    return words


COPY_ASK = "Paint this again."
# The second look at a painting made from a request (no reference picture): stage 1's refine turn in the same words,
# with the request in place of the painting to copy. The edit lines are the ones stage 1 trained.
PAINT_REVIEW = PAINT_MATERIAL + (
    "You are painting a watercolor from a request. You are shown the picture your first try painted. Compare it with "
    "the request and bring it closer: shapes, places, sizes, pigments, parts that are missing. If yours already shows "
    "the request well, reply with the single word keep. Otherwise change only what is most wrong: reply with 1 to 6 "
    "edit lines and nothing else, using the step numbers of your first try:\nappend <step>\nreplace <number> <step>\ndelete <number>\n"
)
COPY_REFINE = PAINT_MATERIAL + (
    "You are copying a watercolor painting. You are shown the painting to copy, then the picture your first try "
    "painted. Compare them and bring yours closer: shapes, places, sizes, pigments. If yours already matches, reply "
    "with the single word keep. Otherwise change only what is most wrong: reply with 1 to 6 edit lines and nothing "
    "else, using the step numbers of your first try:\nappend <step>\nreplace <number> <step>\ndelete <number>\n"
)
# The second look in its rewrite form (the user, 2026-12-10: "dont make it up to 6 lines, if the model has made
# degenerative code it needs to be able to rewrite the entire painting if needed"). Every try is shown back, also one
# the renderer could not paint (over a blank sheet), with what the renderer reported about it; the answer is keep or
# one whole new program, read as a first try is. WC_SECOND_LOOK=rewrite (scripts/round_sample.py).
PAINT_REWRITE = PAINT_MATERIAL + (
    "You are painting a watercolor from a request. You are shown your first try: its program, what the renderer "
    "reported about it, and the picture it painted. Compare the picture with the request. If it already shows the "
    "request well, reply with the single word keep. Otherwise paint it again from scratch: reply with one complete "
    "new program and nothing else, in the same form as a first try, with all its steps and not only the ones you "
    "change, and fix what was wrong: a shape far too large or misplaced, a missing part, a line the renderer could not "
    "read.\n"
)
# "with all its steps and not only the ones you change" (2026-12-10, review): the answer is read as a whole program, so
# a reply of only the changed steps, the edit form's habit ("change only what is most wrong"), would replace the
# painting with those few steps.
REWRITE_SHOWN = 900  # characters shown of a first try the renderer could not read (97% of the refused tries stored by 2026-12-10 are shorter)
REWRITE_NOTES = 6  # different repairs of the renderer listed in a rewrite request


def _plain(text):
    """Text that holds the model's own words (a reply the renderer could not read, a step name it quotes) made safe to
    put into a request: characters outside plain ASCII, and < | >, become ?. Such a reply can hold anything (4 of the
    175 stored by 2026-12-10 have one of < | >), and the name of one of the model's own tokens must not be spelled
    in a request."""
    return "".join(c if " " <= c <= "~" and c not in "<|>" else " " if c.isspace() else "?" for c in text)


def _as_written(reply):
    """A reply the renderer could not read as the rewrite request shows it: its own lines (no empty ones), whole lines
    while they fit in REWRITE_SHOWN characters (a first line longer than that is cut there), and a last line that says
    so when anything was left out."""
    lines = [_plain(line.rstrip()) for line in reply.strip().splitlines() if line.strip()]
    kept = []
    for line in lines:
        if sum(len(x) + 1 for x in kept) + len(line) > REWRITE_SHOWN:
            break
        kept.append(line)
    if lines and not kept:
        kept = [lines[0][:REWRITE_SHOWN]]
    if len(kept) < len(lines) or (kept and kept[0] != lines[0]):
        kept.append("(cut here: the rest is not shown)")
    return "\n".join(kept) or "(nothing)"


def _renderer_notes(first):
    """What the renderer reported about a first try (its record), in the lines the rewrite request shows."""
    if not first.get("ops"):
        why = _plain(first.get("why") or "") or ("the reply ran out of room before the program ended." if first.get("verdict") == "cut_off" else "it is not a painting program.")
        return f"The renderer could not paint this: {why}"
    parts = [_plain(part) for part in (first.get("why") or "").split("; ") if part]
    if not parts:
        return "The renderer read every line as written."
    lines = [part + (f" ({parts.count(part)} times)" if parts.count(part) > 1 else "") for part in dict.fromkeys(parts)]  # "-1 brought into 1..256" seven times over is one line
    if len(lines) > REWRITE_NOTES:
        lines = lines[:REWRITE_NOTES] + [f"and {len(lines) - REWRITE_NOTES} more"]
    # "as it was read" (2026-12-10, review): the program above is the canonical one, so a note's 281 is already 256 there
    # and a line left out is not there at all.
    return "The renderer read it after these repairs (the program above is shown as it was read):\n" + "\n".join(lines)


def rewrite_text(thing, first):
    """The words of a rewrite request: the request, the first try (its record: "reply", "verdict", "why", "ops") as a
    program, what the renderer reported about it, and the line the picture follows. A try the renderer read is shown
    in its canonical writing (the repairs made), one it could not read as the model wrote it."""
    program = wcpaint.write(first["ops"]) if first.get("ops") else _as_written(first.get("reply") or "")
    return f"{ask(thing)}\nYour first try:\n{program}\n{_renderer_notes(first)}\nThe picture your first try painted:"


def copy_conversation(first=None, filler=0, caption=None):
    """The messages of a copy request (one picture: the reference), or with `first` (the first try's operations) of
    a refine request (two pictures: the reference, then the first try's own). With `caption` (common.caption(ref))
    the request says what the picture shows and the copy prompt carries four examples."""
    pad = FILLER * filler
    if first is None:
        if caption is None:
            return [{"role": "system", "content": pad + COPY_DRAFT}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": COPY_ASK}]}]
        ask = f"This is a watercolor painting of {caption}. Paint it again, following the reference picture."
        return [{"role": "system", "content": pad + COPY_DRAFT_DESCRIBED}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ask}]}]
    shows = "The painting to copy:" if caption is None else f"The painting to copy, a watercolor painting of {caption}:"
    return [
        {"role": "system", "content": pad + (COPY_REFINE if caption is None else COPY_REFINE.replace("Use flat, recognizable silhouettes", DARKENS + "Use flat, recognizable silhouettes"))},
        {"role": "user", "content": [
            {"type": "text", "text": f"Your first try:\n{wclang.write(first, numbered=True)}\n{shows}"},
            {"type": "image"},
            {"type": "text", "text": "The picture your first try painted:"},
            {"type": "image"},
        ]},
    ]  # fmt: skip


def copy_request(proc, first=None, filler=0, caption=None):
    from halo.data.vlm_render import render_vlm_text

    return render_vlm_text(proc, copy_conversation(first, filler, caption), reasoning_effort="none") + "<|message_model|><|content_text|>"


def copy_messages(answer, first=None, caption=None):
    """A stage 1 row to train on."""
    return copy_conversation(first, caption=caption) + [{"role": "assistant", "content": answer}]


LETTERED = ("magazine", "california", "diary")  # references that carry lettering: left out
PLURAL = ("cherries", "figs", "blackberries", "grapes")  # labels asked for without "a"


def ask_label(label):
    """Stage 2's request for a label of the reference set: no picture, only its name."""
    return f"Paint {label}." if label.split()[-1] in PLURAL else f"Paint {a(label)}."


def label_groups(described=False):
    """What stage 2 asks for: label -> its references (16 strawberries share one label), or with `described` one
    entry per reference, name -> [reference], asked for in the words stage 1 used beside its picture."""
    groups = {}
    for ref in references():
        groups.setdefault(ref["name"] if described else ref["thing"], []).append(ref)
    return groups


PAINT_DRAFT_DESCRIBED = PAINT_MATERIAL.replace("Use flat, recognizable silhouettes", DARKENS + "Use flat, recognizable silhouettes") + "Reply with the program and nothing else.\n" + PAINT_EXAMPLES


def ask_described(name):
    """Stage 2's request for one reference by its description: stage 1's sentence without the picture."""
    ref = next(ref for ref in references() if ref["name"] == name)
    return f"Paint a watercolor painting of {caption(ref)}."


def label_messages(label, filler=0, described=False):
    """A stage 2 request as plain text messages (what Halo's offline GRPO reads; it renders exactly as request())."""
    if described:
        return [{"role": "system", "content": FILLER * filler + PAINT_DRAFT_DESCRIBED}, {"role": "user", "content": ask_described(label)}]
    return [{"role": "system", "content": FILLER * filler + PAINT_DRAFT}, {"role": "user", "content": ask_label(label)}]


def label_request(proc, label, filler=0, described=False):
    from halo.data.vlm_render import render_vlm_text

    system, user = label_messages(label, filler, described)
    messages = [system, {"role": "user", "content": [{"type": "text", "text": user["content"]}]}]
    return render_vlm_text(proc, messages, reasoning_effort="none") + "<|message_model|><|content_text|>"


def references():
    """The reference paintings of stage 1: name, thing, the picture on paper (512), and the 520 sheet the model is shown."""
    import glob

    out = []
    for path in sorted(glob.glob(os.path.join(HERE, "refs_v2_14_8", "*", "*.ref.png"))):
        name = os.path.basename(path)[: -len(".ref.png")]
        if any(word in name for word in LETTERED):
            continue
        traced = json.load(open(path[: -len(".ref.png")] + ".json"))
        out.append(dict(name=name, thing=traced["thing"], picture=path, shown=os.path.join(HERE, "refs_shown", name + ".png"), traced=traced["ops"], traced_fit=traced["fit"]))
    if os.environ.get("WC_MIRROR") == "1":  # the memorization test (scripts/make_mirror_refs.py): every picture flipped left to right
        for ref in out:
            ref.update(picture=os.path.join(HERE, "refs_mirror", ref["name"] + ".ref.png"), shown=os.path.join(HERE, "refs_mirror_shown", ref["name"] + ".png"))
    return out

# Things in the spirit of the reference sheets (fruit, candles and cups, everyday objects, small animals).
THINGS = """strawberry, blueberry, pair of cherries, pear, banana, mango, orange, slice of watermelon, bunch of grapes,
peach, apple, lemon, candle, birthday cake, teacup, mug, wine glass, jam jar, light bulb, potted plant, tulip,
four-leaf clover, butterfly, frog, dog, rabbit, goldfish, sock, striped beanie, spoon, fork, book, alarm clock,
crescent moon, ribbon bow, balloon, house, tree, mushroom, cactus, umbrella, kite, sailboat, snail, bird, cat, fig,
slipper""".replace("\n", " ").split(", ")
# Asked once each, greedily, only to be looked at: a mixed-media request (the recipe's own) and a pattern.
EXTRA = [
    "Paint three yellow pears with olive stems and a few colored-pencil marks.",
    "Paint a pattern of six cherries in two rows of three.",
]
SAMPLED = ["strawberry", "teacup"]


def a(thing):
    return f"{'an' if thing[0].lower() in 'aeiou' else 'a'} {thing}"


_VIEWS = None


def view_of(thing):
    """With WC_VIEWS=1 (the user, 2026-12-09): the fuller words a named thing is asked for with, its view, whether
    the whole body or the head, where it stands or hangs, its colour (things_views.json, scripts/make_things_views.py).
    A thing with several texts uses the one numbered WC_VIEW_ROUND modulo their count. None without the setting."""
    global _VIEWS
    if os.environ.get("WC_VIEWS") != "1":
        return None
    if _VIEWS is None:
        _VIEWS = json.load(open(os.path.join(HERE, "things_views.json")))
    texts = _VIEWS.get(thing)
    return texts[int(os.environ.get("WC_VIEW_ROUND") or 0) % len(texts)] if texts else None


def ask(thing):
    """The user's request: a thing of THINGS, or a request already written out (EXTRA, or a row's own "ask")."""
    if thing.startswith("Paint "):
        return thing
    view = view_of(thing)
    if view and os.environ.get("WC_STAGE2_FORM") == "1":  # the words stage 2 was trained on (ask_described)
        return f"Paint a watercolor painting of {view}."
    return f"Paint {view}." if view else f"Paint {a(thing)}."


def conversation(way, thing, first=None, filler=0, rewrite=None):
    """The messages of a draft request, or with `first` (the draft's operations) of a review request. The review's
    picture is the one image placeholder. With `rewrite` (the "paint" way, 2026-12-10: the first try's record, see
    rewrite_text) the second look in its rewrite form, whether or not the first try painted anything."""
    pad = FILLER * filler
    if way == "json":
        if first is None:
            return [{"role": "system", "content": pad + recipe.DRAFT_RULE}, {"role": "user", "content": [{"type": "text", "text": ask(thing)}]}]
        text = f"Drawing request:\n{ask(thing)}\n\nCurrent drawing program:\n{recipe.compact({'ops': first})}"
        return [{"role": "system", "content": pad + recipe.REVIEW_RULE}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    if way == "paint":
        if rewrite is not None:  # the second look, rewrite form (the user, 2026-12-10): the request, the first try, the renderer's notes, the picture
            # A rewrite paints the whole picture again, so its material has the sentence that pigment only darkens
            # whenever the first try's prompt has it (WC_LIGHT_FIRST=1 or WC_STAGE2_FORM=1, below; 2026-12-10, review).
            system = PAINT_REWRITE.replace("Use flat, recognizable silhouettes", DARKENS + "Use flat, recognizable silhouettes") if "1" in (os.environ.get("WC_LIGHT_FIRST"), os.environ.get("WC_STAGE2_FORM")) else PAINT_REWRITE
            return [{"role": "system", "content": pad + system}, {"role": "user", "content": [{"type": "text", "text": rewrite_text(thing, rewrite)}, {"type": "image"}]}]
        if first is not None:  # the second look (the user, 2026-12-09): the request, the first try and the picture it painted
            text = f"{ask(thing)}\nYour first try:\n{wclang.write(first, numbered=True)}\nThe picture your first try painted:"
            return [{"role": "system", "content": pad + PAINT_REVIEW}, {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image"}]}]
        # WC_STAGE2_FORM=1 (the user, 2026-12-09: test stage 2 the way it was trained, not with a bare name): stage 2's
        # own system prompt (four examples) and, with WC_VIEWS=1, its sentence "Paint a watercolor painting of ...".
        # WC_LIGHT_FIRST=1 (2026-12-09, after round 5's dark washes): the short prompt with the sentence stage 2's
        # prompt has, that pigment only darkens, so the light parts are painted first and the dark ones around them.
        system = PAINT_DRAFT_DESCRIBED if os.environ.get("WC_STAGE2_FORM") == "1" else PAINT_DRAFT.replace("Use flat, recognizable silhouettes", DARKENS + "Use flat, recognizable silhouettes") if os.environ.get("WC_LIGHT_FIRST") == "1" else PAINT_DRAFT
        return [{"role": "system", "content": pad + system}, {"role": "user", "content": [{"type": "text", "text": ask(thing)}]}]
    if first is None:
        return [{"role": "system", "content": pad + LINES_DRAFT}, {"role": "user", "content": [{"type": "text", "text": ask(thing)}]}]
    text = f"{ask(thing)}\nYour first try:\n{wclang.write(first, numbered=True)}"
    return [
        {"role": "system", "content": pad + LINES_REVIEW},
        {"role": "user", "content": [{"type": "text", "text": text}, {"type": "image"}, {"type": "text", "text": LINES_LOOK}]},
    ]


def request(proc, way, thing, first=None, filler=0, rewrite=None):
    """The text the model continues."""
    from halo.data.vlm_render import render_vlm_text

    return render_vlm_text(proc, conversation(way, thing, first, filler, rewrite), reasoning_effort="none") + "<|message_model|><|content_text|>"


def shown(picture):
    """The 512 picture on a 520 sheet of the paper's colour: 13 by 13 of the model's 40-pixel patches, no resampling."""
    from PIL import Image

    picture = picture.convert("RGB")
    if picture.size != (512, 512):  # the renderer paints larger than the model looks
        picture = picture.resize((512, 512), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (520, 520), PAPER)
    sheet.paste(picture, (4, 4))
    return sheet


def paint(ops):
    return wetpaper.render(ops, seed=PAPER_SEED)


def blank():
    """The sheet with nothing painted on it: the picture a rewrite request shows for a first try the renderer could
    not paint (2026-12-10). A program of one drying step: the renderer takes no empty program."""
    return paint([["dry", 1]])


def _json_body(reply):
    """The reply's outermost JSON object, for the lenient reading (a fenced block, or words around the object)."""
    found = re.search(r"\{.*\}", reply, re.S)
    return found.group(0) if found else reply


CUT_KEEP = 30  # steps kept of a copy that ran out of room


def judge(way, reply, ended, first=None, salvage=False, rewrite=None):
    """What the renderer makes of a reply: {"verdict": "ok" | "ok_lenient" | "keep" | "cut_off" | "refused",
    "why": the refusal, "ops": operations or None, "painting": wetpaper.Rendered or None}. A draft when `first` is
    None, else a review of the draft `first`. "ok_lenient" (json only): accepted after dropping text around the object.
    With `rewrite` (the "paint" way, 2026-12-10: the first try's record) the reply answers a rewrite request: the word
    keep ("keep": the first try's operations stay; "refused" when that try painted nothing), or a whole program read
    exactly as a first try is ("ok", "ok_lenient" with the new operations; "refused" or "cut_off" with none, and the
    first try stays the painting). A program that is the first try's own again is a "keep". "answer" is then `keep`
    or the new program in its canonical writing."""
    out = {"verdict": "refused", "why": None, "ops": None, "painting": None, "answer": None}
    if not ended and not (salvage and way == "paint"):
        return {**out, "verdict": "cut_off"}
    if rewrite is not None:
        before = rewrite.get("ops")
        if wclang.body(reply).strip().lower().strip(".`") != "keep":  # the same reading of the word as the edit form's (wcpaint.revise)
            new = judge(way, reply, ended, salvage=salvage)
            if new["ops"] is None or new["ops"] != before:
                return new
        elif not before:
            return {**out, "why": "keep, but the first try painted nothing"}
        return {"verdict": "keep", "why": None, "ops": before, "painting": rewrite.get("painting") or paint(before), "answer": "keep"}
    if way == "paint":  # "ok": every line read as written; "ok_lenient": painted after the repairs listed in `why`
        cut = []
        if not ended:  # stage 1 only (`salvage`): the reply ran out of room; its whole lines are still a painting
            whole = [line for line in wclang.body(reply).splitlines() if line.strip()][:-1]
            reply, cut = "\n".join(whole[:CUT_KEEP] if first is None else whole), ["ran out of room: last line left out"]
        try:
            if first is None:
                ops, repairs = wcpaint.read(reply)
                answer, kept = wcpaint.write(ops), False
            else:
                ops, repairs, kept = wcpaint.revise(first, reply)
                answer = "keep" if kept else wcpaint.write_edits(first, reply)
        except wetpaper.ProgramError as error:
            return {**out, "why": str(error)}
        repairs = cut + repairs
        verdict = "keep" if kept or ops == first else "ok_lenient" if repairs else "ok"
        return {"verdict": verdict, "why": "; ".join(repairs) or None, "ops": ops, "painting": paint(ops), "answer": answer}
    readings = [("ok", reply.strip())] + ([("ok_lenient", _json_body(reply))] if way == "json" else [])
    for verdict, text in readings:
        try:
            if first is None:
                ops = wetpaper.draft(text) if way == "json" else wclang.parse(text)
            else:
                ops = wetpaper.revise(first, text) if way == "json" else wclang.revise(first, text)
                if ops == first:
                    verdict = "keep"
            return {"verdict": verdict, "why": None, "ops": ops, "painting": paint(ops), "answer": _answer(way, text, ops, first, verdict)}
        except wetpaper.ProgramError as error:
            out["why"] = out["why"] or str(error)
    return out


def _answer(way, text, ops, first, verdict):
    """The accepted reply as it is trained on: the program in its canonical writing, `keep`, or the edits as written."""
    if first is None:
        return tokens_of(way, ops)
    if verdict == "keep":
        return recipe.compact({"keep": True}) if way == "json" else "keep"
    if way == "json":
        return recipe.compact(json.loads(text))
    return "\n".join(line.strip() for line in wclang.body(text).splitlines() if line.strip())


def tokens_of(way, ops):
    """The program as the model would have written it."""
    return recipe.compact({"ops": ops}) if way == "json" else wclang.write(ops)


def as_json(ops):
    return json.dumps(ops, separators=(",", ":"))


# ---- rounds: the things asked for, the training conversation ----

# QuickDraw labels the model is not asked to paint: shapes and scribbles, scenes, parts of the body, weapons and the like.
NOT_ASKED = set(
    """animal migration,camouflage,circle,hexagon,line,octagon,square,squiggle,triangle,zigzag,stitches,The Eiffel Tower,
The Great Wall of China,The Mona Lisa,yoga,hurricane,tornado,ocean,beach,garden,pond,pool,river,rain,grass,arm,ear,elbow,
eye,finger,foot,knee,leg,mouth,nose,toe,beard,goatee,moustache,brain,skull,rifle,cannon,sword,knife,axe,syringe,lighter,
matches,jail,underwear,bandage,stethoscope,hospital,power outlet,spreadsheet,passport,map,calendar,postcard""".replace("\n", "").split(",")
)
# Painted once a round, greedily, only to be looked at: requests in the spirit of the reference sheets.
STYLE_REQUESTS = [
    "Paint three yellow pears with olive stems and a few colored-pencil marks.",
    "Paint a pattern of six cherries in two rows of three.",
    "Paint a blue teacup on a green saucer.",
    "Paint a pink layer cake with one candle.",
    "Paint a strawberry with a leafy green top.",
    "Paint a small brown dog wearing red boots.",
    "Paint a striped candle in a dark holder.",
    "Paint a potted plant in a terracotta pot.",
]


# The one-turn rounds' test, part one: things of the kind the reference sheets show (fruit, flowers, cups and candles,
# small animals, everyday objects). They are never sampled for training; the tracings of the references that show
# them are trained on, so this part asks "did it learn the references' subjects", not "does it generalise".
TEST_MOTIFS = """strawberry, blueberry, mango, pear, orange, pair of cherries, fig, peach, lemon, slice of watermelon,
bunch of grapes, tulip, four-leaf clover, potted plant, candle, teacup, birthday cake, light bulb, frog, rabbit,
goldfish, dog, slipper, spoon""".replace("\n", " ").split(", ")
TEST_NEW = 16  # part two: the first 16 held-out QuickDraw things (no reference shows them, none is sampled)
# Labels that count as the thing asked for when the recogniser reads a painting (the same thing by another name).
ALSO = {
    "slice of watermelon": ["watermelon"], "bunch of grapes": ["grapes"], "tulip": ["flower"], "potted plant": ["house plant"],
    "teacup": ["cup", "coffee cup", "mug"], "birthday cake": ["cake"], "goldfish": ["fish"], "slipper": ["shoe", "flip flops"],
    "bear": ["teddy-bear"],
}  # fmt: skip


def quickdraw_labels():
    return [x.strip() for x in open(os.path.join(HERE, "labels/quickdraw_categories.txt")) if x.strip()]


def all_labels():
    """The recogniser's choices: the QuickDraw labels and the test's motif things."""
    labels = quickdraw_labels()
    return labels + [x for x in TEST_MOTIFS if x not in labels]


def things():
    """(things to train on, things held out for evaluation): a fixed split of the QuickDraw labels, one thing in six
    held out. The test's motif things are in neither."""
    import hashlib

    asked = [x for x in quickdraw_labels() if x not in NOT_ASKED and x not in TEST_MOTIFS]
    held = [x for x in asked if int(hashlib.sha256(x.encode()).hexdigest(), 16) % 6 == 0]
    return [x for x in asked if x not in held], held


def test_things():
    """The one-turn rounds' test: (motif things, new things). WC_TEST_SET=fresh (2026-12-10): the user's votes on
    those 40 things are trained on from stage 3's round 2, so the test is the other 34 held-out QuickDraw things, which
    no round samples and no page has shown for a vote: (no motif things, those 34)."""
    if os.environ.get("WC_TEST_SET") == "fresh":
        return [], things()[1][TEST_NEW:]
    return list(TEST_MOTIFS), things()[1][:TEST_NEW]


def round_things(number, count):
    """The things of sampling round `number`: `count` of the training things, a different draw each round."""
    import random

    return random.Random(1000 + number).sample(things()[0], count)


def training_messages(way, thing, answer, first=None, rewrite=None):
    """A row to train on: the request (a draft's, or with `first` a review's, or with `rewrite` a rewrite request's)
    and the answer the model should give."""
    return conversation(way, thing, first, rewrite=rewrite) + [{"role": "assistant", "content": answer}]


def mirrored(ops):
    """The same painting flipped left to right."""
    out = []
    for op in ops:
        op = json.loads(json.dumps(op))
        if op[0] in ("wet", "ellipse"):
            op[1][0] = wetpaper.SIZE - 1 - op[1][0]
        elif op[0] in ("wash", "stroke", "pencil"):
            op[1] = [[wetpaper.SIZE - 1 - x, y] for x, y in op[1]]
        out.append(op)
    return out
