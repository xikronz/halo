"""The reward for one painting: is it the thing that was asked for, painted at a good size, with paper left over?

    reward = gate * seen * size

gate   1 when the renderer accepts the program, the reply ended by itself, at least one painting step put pigment
       down and the painted share of the sheet is inside recipe.py's band (0.012 to 0.75); else 0.
seen   a frozen image-text model (SigLIP2 base) picks among the QuickDraw labels and the test's motif things
       ("a watercolor painting of a ..."); `seen` is the probability it gives the thing asked for (with the labels
       common.ALSO lists as the same thing: a tulip read as "flower" counts), as the geometric mean over the picture
       and its mirror image. A painted thing survives the mirror, painted letters do not, so writing the word does
       not pay. `read` is 1 when its first choice is the thing or one of those labels.
size   the box around the pigment as a share of the sheet, full marks from 20%: (share / 0.20) ** 0.5, at most 1.

Reported with every painting but not in the reward: `near`, the mean cosine to the three nearest traced reference
paintings in the same model's picture features (REFERENCES), and the counts of steps, pigments and tokens.
Nothing here looks at which turn painted the picture: the same function scores a draft and a reviewed painting.
"""

import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

import common
import wetpaper

HERE = os.path.dirname(os.path.abspath(__file__))
RECOGNISER = "google/siglip2-base-patch16-224"
BAND = (0.012, 0.75)
FULL_SIZE = 0.20
REFERENCES = "refs_v2_14_8"  # the traced reference paintings (scripts/trace_refs.py)


def box_fraction(image):
    """The box around everything that is not bare paper, as a share of the sheet."""
    rgb = np.asarray(image.convert("RGB")).astype(np.int16)
    painted = (np.abs(rgb - np.array(common.PAPER, dtype=np.int16)).max(-1) > 22)
    if not painted.any():
        return 0.0
    ys, xs = np.nonzero(painted)
    return float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)) / painted.size


class Scorer:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.labels = common.all_labels()
        self.model = AutoModel.from_pretrained(RECOGNISER).eval().to(self.device)
        self.proc = AutoProcessor.from_pretrained(RECOGNISER)
        with torch.no_grad():
            text = self.proc(text=[f"a watercolor painting of {common.a(x)}" for x in self.labels], padding="max_length", max_length=64, return_tensors="pt").to(self.device)
            self.text = self._unit(self.model.get_text_features(**text))
        traced = [Image.open(p) for p in sorted(glob.glob(os.path.join(HERE, REFERENCES, "*", "*.png"))) if not p.endswith(".ref.png")]
        self.references = self.features(traced + [ImageOps.mirror(p) for p in traced]) if traced else None

    @staticmethod
    def _unit(features):
        return torch.nn.functional.normalize(getattr(features, "pooler_output", features), dim=-1).float()

    def knows(self, thing):
        return thing in self.labels

    def features(self, pictures):
        out = []
        with torch.no_grad():
            for start in range(0, len(pictures), 64):
                batch = self.proc(images=[p.convert("RGB") for p in pictures[start : start + 64]], return_tensors="pt").to(self.device)
                out.append(self._unit(self.model.get_image_features(**batch)))
        return torch.cat(out) if out else torch.zeros(0, self.text.shape[1], device=self.device)

    def score(self, paintings):
        """Each painting: {"thing", "ops" (operations) or None, "ended"}. Returns one dict of parts and the reward each."""

        def painted(p):
            try:
                return common.paint(p["ops"]) if p.get("ops") else None
            except wetpaper.ProgramError:
                return None

        with ThreadPoolExecutor(8) as pool:
            rendered = list(pool.map(painted, paintings))
        index = [i for i, r in enumerate(rendered) if r is not None]
        out = [{"reward": 0.0, "gate": 0} for _ in paintings]
        if not index:
            return out
        pictures = [rendered[i].image for i in index]
        straight, mirror = self.features(pictures), self.features([ImageOps.mirror(p) for p in pictures])
        p_straight, p_mirror = (100 * straight @ self.text.T).softmax(-1), (100 * mirror @ self.text.T).softmax(-1)
        near = (straight @ self.references.T).topk(3, dim=-1).values.mean(-1) if self.references is not None else None
        for row, i in enumerate(index):
            ops, r = paintings[i]["ops"], rendered[i]
            names = [paintings[i]["thing"]] + [x for x in common.ALSO.get(paintings[i]["thing"], []) if x in self.labels]
            thing = [self.labels.index(x) for x in names]
            seen = float((p_straight[row, thing].sum() * p_mirror[row, thing].sum()).sqrt())
            top = self.labels[int(p_straight[row].argmax())]
            box = box_fraction(r.image)
            gate = int(bool(paintings[i].get("ended", True)) and r.paint_operations > 0 and BAND[0] <= r.coverage <= BAND[1])
            size = min(1.0, (box / FULL_SIZE) ** 0.5)
            pigments = {x for op in ops if op[0] not in ("wet", "dry") for x in op if isinstance(x, str) and x in wetpaper.PIGMENTS}
            out[i] = {
                "reward": round(gate * seen * size, 4), "gate": gate, "seen": round(seen, 4), "top": top, "read": int(top in names),
                "size": round(size, 3), "box_fraction": round(box, 4), "coverage": round(r.coverage, 4), "steps": len(ops),
                "paint_steps": r.paint_operations, "pigments": len(pigments), "near": round(float(near[row]), 4) if near is not None else None,
            }  # fmt: skip
        return out


if __name__ == "__main__":  # the traced references under their own reward: python reward.py
    scorer = Scorer()
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, REFERENCES, "*", "*.json")))]
    known = [r for r in rows if scorer.knows(r["thing"])]
    scores = scorer.score([dict(thing=r["thing"], ops=r["ops"], ended=True) for r in known])
    for r, s in sorted(zip(known, scores), key=lambda pair: -pair[1]["reward"]):
        print(f"{r['name'][:34]:34} {r['thing'][:18]:18} R {s['reward']:.3f} seen {s['seen']:.3f} top {s['top'][:14]:14} size {s['size']:.2f} near {s['near']}")
    print(len(known), "of", len(rows), "reference things are QuickDraw labels; mean reward", round(sum(s["reward"] for s in scores) / max(1, len(scores)), 3))
