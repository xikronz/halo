"""The scoring page of a stage 3 round (2026-12-09): every painting of the round's training things, for the user's votes.

    python scripts/things_page.py <round folder> [sample|eval]      (CPU, from the watercolor folder; reads rollouts.rank*.jsonl)

Writes <round folder>/rate/: index.json and 320-pixel JPEGs, in the layout scripts/rate_server.py serves (one row a
thing: a tile with its name, then its paintings in the order they were sampled; a refused program leaves a gap).
Votes go to <round folder>/human.json as {thing: {k: -4..4}}; scripts/round_select.py reads them.
"""
import glob
import json
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402

if __name__ == "__main__":
    folder = sys.argv[1]
    phase = sys.argv[2] if len(sys.argv) > 2 else "sample"  # "eval": the text test's paintings (the user scores those too, 2026-12-09)
    out = os.path.join(folder, "rate")
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "rollouts.rank*.jsonl"))) for line in open(path)]
    rows = [r for r in rows if r["phase"] == phase]
    things = sorted({r["thing"] for r in rows})
    slug = lambda thing: re.sub(r"[^A-Za-z0-9]+", "-", thing).strip("-")  # noqa: E731
    assert len({slug(t) for t in things}) == len(things)
    try:
        font = ImageFont.load_default(size=30)
    except TypeError:
        font = ImageFont.load_default()
    index, painted = [], 0
    for thing in things:
        tile = Image.new("RGB", (320, 320), (250, 249, 244))
        draw = ImageDraw.Draw(tile)
        words, lines = thing.split(), [""]
        for word in words:
            lines[-1] = (lines[-1] + " " + word).strip() if draw.textlength((lines[-1] + " " + word).strip(), font=font) < 290 else lines[-1]
            if not lines[-1].endswith(word):
                lines.append(word)
        for i, line in enumerate(lines):
            draw.text(((320 - draw.textlength(line, font=font)) / 2, 160 - 20 * len(lines) + 40 * i), line, fill=(29, 29, 27), font=font)
        tile.save(os.path.join(out, f"ref__{slug(thing)}.jpg"), quality=88)
        drawings = []
        for r in sorted((r for r in rows if r["thing"] == thing), key=lambda r: r["k"]):
            name, entry = None, {"k": r["k"]}
            second = r.get("second")
            edited = bool(second and second.get("verdict") in ("ok", "ok_lenient") and second.get("ops"))
            # The painting as it stands after the second look: in its rewrite form (2026-12-10) also one whose first
            # try painted nothing. Without a rewrite a try has a painting exactly when its first try painted.
            if edited or r["first"].get("ops"):
                name = f"{slug(thing)}__{r['k']}.jpg"
                common.paint(second["ops"] if edited else r["first"]["ops"]).image.convert("RGB").resize((320, 320), Image.LANCZOS).save(os.path.join(out, name), quality=88)
                painted += 1
                if edited:
                    entry["label"] = "painted again after a second look" if second.get("form") == "rewrite" else "edited after a second look"
            drawings.append({**entry, "file": name})
        asked = next((r.get("ask") for r in rows if r["thing"] == thing and r.get("ask")), None)  # the fuller request, when the round used one
        index.append({"ref": thing, "thing": thing, "caption": asked[len("Paint ") :].rstrip(".") if asked else thing, "reference": f"ref__{slug(thing)}.jpg", "drawings": drawings})
    json.dump(index, open(os.path.join(out, "index.json"), "w"))
    print(json.dumps({"things": len(things), "paintings": len(rows), "to_score": painted}))
