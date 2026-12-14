"""A round of the restarted stage 3 (runs/stage3b), CPU parts.

    python scripts/s3b_round.py request <round folder>            the judge's request file of the round's fresh tries
    python scripts/s3b_round.py report <round folder>             what the round's tries looked like (JSON, one line)

`request` writes <round>/judge/request.json in the form scripts/judge_pref.py --request reads: one entry a thing with
the words it was asked with and every try that painted something (id "<thing>\\t<k>", its picture as the sampler
saved it). `report` reads the round's tries and, when it is there, the judge's result (<round>/judge/result.json, the
user's scale) and counts: tries, tries that painted, programs written without a repair, tries with a stray word among
the numbers, tries whose opening 8 words another try of the same thing shares (sameness: 3-6% for stage 2 step 8,
36-48% for the round 2 adapter that lost its variety), the judge's mean score and its shares at -4, below 0 and at +1
or more, and the share of things that hold a try at -4 or with no painting.
"""
import collections
import glob
import json
import os
import re
import sys

WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
KNOWN = {"wet", "ellipse", "wash", "stroke", "dry", "pencil", "keep"}


def tries_of(folder, phase="sample"):
    rows = [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "rollouts.rank*.jsonl"))) for line in open(path)]
    return [r for r in rows if r["phase"] == phase]


def stray(reply, pigments):
    """A word that is no command and no pigment somewhere in the program."""
    return any(word.lower() not in KNOWN and word.lower() not in pigments for word in WORD.findall(reply or ""))


if __name__ == "__main__":
    what, folder = sys.argv[1], sys.argv[2]
    rows = tries_of(folder)
    if what == "request":
        from PIL import Image

        # The judge was tuned and checked on the voting page's tiles (scripts/things_page.py: the painting at 320
        # pixels, JPEG quality 88), so it is shown the same kind of tile here: the sampler's picture without its
        # 4-pixel paper border, at 320 pixels.
        tiles = os.path.join(folder, "judge", "tiles")
        os.makedirs(tiles, exist_ok=True)
        by_thing, asked = collections.defaultdict(list), {}
        for r in rows:
            asked[r["thing"]] = r["ask"]
            if r.get("picture") and os.path.exists(r["picture"]):
                tile = os.path.join(tiles, os.path.splitext(os.path.basename(r["picture"]))[0] + ".jpg")
                if not os.path.exists(tile):
                    image = Image.open(r["picture"]).convert("RGB")
                    if image.size == (520, 520):
                        image = image.crop((4, 4, 516, 516))
                    image.resize((320, 320), Image.LANCZOS).save(tile + ".new.jpg", quality=88)
                    os.replace(tile + ".new.jpg", tile)
                by_thing[r["thing"]].append({"id": f"{r['thing']}\t{r['k']}", "picture": tile})
        json.dump({"references": [{"ref": thing, "prompt": asked[thing], "attempts": attempts} for thing, attempts in sorted(by_thing.items())]}, open(os.path.join(folder, "judge", "request.json"), "w"))
        print(json.dumps({"things": len(by_thing), "tries_with_a_picture": sum(len(a) for a in by_thing.values()), "tries": len(rows)}))
    elif what == "report":
        pigments = {op[2].lower() for r in rows for op in (r["first"].get("ops") or []) if len(op) > 2 and isinstance(op[2], str)} | {"lemon", "ochre", "umber", "vermilion", "rose", "coral", "violet", "indigo", "sky", "teal", "moss", "olive", "ink"}
        result = os.path.join(folder, "judge", "result.json")
        ratings = json.load(open(result))["ratings"] if os.path.exists(result) else {}
        by_thing = collections.defaultdict(list)
        for r in rows:
            by_thing[r["thing"]].append(r)
        same = total = 0
        for group in by_thing.values():
            opens = [" ".join((r["first"].get("reply") or "").split()[:8]) for r in group]
            counts = collections.Counter(opens)
            same += sum(1 for o in opens if o and counts[o] > 1)
            total += len(opens)
        scores = [ratings[f"{r['thing']}\t{r['k']}"] for r in rows if f"{r['thing']}\t{r['k']}" in ratings]
        bad_things = sum(1 for thing, group in by_thing.items() if any((not r["first"].get("ops")) or ratings.get(f"{thing}\t{r['k']}", 0) <= -4 for r in group))
        share = lambda n, d: round(n / d, 4) if d else None  # noqa: E731
        print(json.dumps({
            "tries": len(rows), "things": len(by_thing), "painted": share(sum(bool(r["first"].get("ops")) for r in rows), len(rows)),
            "written_without_a_repair": share(sum(r["first"]["verdict"] == "ok" for r in rows), len(rows)),
            "stray_word": share(sum(stray(r["first"].get("reply"), pigments) for r in rows), len(rows)),
            "same_opening_as_a_sibling": share(same, total), "mean_tokens": round(sum(r["first"]["tokens"] for r in rows) / max(1, len(rows)), 1),
            "judged": len(scores), "judge_mean": round(sum(scores) / len(scores), 4) if scores else None,
            "judge_at_minus_4": share(sum(s <= -4 for s in scores), len(scores)), "judge_below_0": share(sum(s < 0 for s in scores), len(scores)),
            "judge_1_or_more": share(sum(s >= 1 for s in scores), len(scores)), "things_with_a_minus_4_or_no_painting": share(bad_things, len(by_thing)),
        }))
    else:
        raise SystemExit("request or report")
