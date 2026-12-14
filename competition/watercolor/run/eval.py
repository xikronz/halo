"""Helpers of run/eval.sh.

    python competition/watercolor/run/eval.py warmup <folder>
        A six-row dataset for the sampler's warm-up forward pass (scripts/round_sample.py runs one evaluation pass of
        Halo's SFT trainer before it generates). The rows are text-only paint requests from common.training_messages,
        answered with common.PAINT_BALLOON; nothing is trained on them. Same features as the box's warm-up set:
        prompt (the conversation as JSON text), images (empty), reasoning_effort ("none").

    python competition/watercolor/run/eval.py report <run folder> <adapter or none> <seed> <rewrite: 0 or 1>
        One JSON line from <run folder>/summary.json (scripts/round_select.py): the 34 held-out things.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402
from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value  # noqa: E402


def warmup(out):
    answer = common.tokens_of("paint", common.PAINT_BALLOON)
    things = common.things()[0][:6]  # training things; the held-out test things are not used here
    rows = [{"prompt": json.dumps(common.training_messages("paint", f"Paint {common.a(thing)}.", answer), ensure_ascii=False), "images": [], "reasoning_effort": "none"} for thing in things]
    features = Features({"prompt": Value("string"), "images": Sequence(Image()), "reasoning_effort": Value("string")})
    part = lambda: Dataset.from_dict({key: [row[key] for row in rows] for key in features}, features=features)  # noqa: E731
    DatasetDict(train=part(), test=part()).save_to_disk(out)
    print(f"warm-up dataset: {len(rows)} rows -> {out}")


KEYS = ("paintings", "drafts_accepted", "drafts_as_written", "drafts_cut_off", "read_as_the_thing_of_all", "draft_read_as_the_thing", "draft_reward", "draft_seen", "draft_size", "draft_steps", "draft_tokens")
REWRITE_KEYS = ("final_reward", "final_read_as_the_thing_of_all", "finals_painted", "review_shown", "review_keep", "review_painted_again", "review_painted_after_nothing", "review_refused", "review_better", "review_worse")


def report(folder, adapter, seed, rewrite):
    summary = json.load(open(os.path.join(folder, "summary.json")))
    part = summary["test_new"]  # with WC_TEST_SET=fresh every test thing is in this part (test_motifs is empty)
    out = {"test": "34 held-out QuickDraw things x 8 tries (WC_TEST_SET=fresh)", "model": common.MODEL, "revision": common.MODEL_REVISION, "adapter": adapter, "seed": int(seed), "second_look": "rewrite" if rewrite == "1" else None}
    out.update({key: part.get(key) for key in KEYS})
    if rewrite == "1":
        out.update({key: part.get(key) for key in REWRITE_KEYS})
    out["folder"] = folder
    print(json.dumps(out))


if __name__ == "__main__":
    if sys.argv[1] == "warmup":
        warmup(sys.argv[2])
    elif sys.argv[1] == "report":
        report(*sys.argv[2:6])
    else:
        sys.exit(__doc__)
