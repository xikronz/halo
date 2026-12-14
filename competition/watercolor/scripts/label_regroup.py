"""Write a stage 2 step's GRPO groups again from its scored paintings (no sampling, no judge): scripts/label_score.py's
groups with the cleanliness part in their rewards (Dec 9), for a step that was scored before that part existed.

    WC_CAPTIONS=1 python scripts/label_regroup.py <step folder> <step number>     (CPU)

Keeps the groups it replaces as grpo.without-clean-part.jsonl. Prints how many rewards changed.
"""
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import label_score  # noqa: E402

if __name__ == "__main__":
    folder, step = sys.argv[1], int(sys.argv[2])
    rollouts = [json.loads(line) for line in open(os.path.join(folder, "scored.jsonl"))]
    rows = label_score.grpo_rows(rollouts)
    random.Random(11000 + step).shuffle(rows)
    path, kept = os.path.join(folder, "grpo.jsonl"), os.path.join(folder, "grpo.without-clean-part.jsonl")
    before = [json.loads(line) for line in open(path)]
    if not os.path.exists(kept):
        shutil.copy(path, kept)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    old = {json.dumps(row["prompt"]): row for row in before}
    same_groups = all(json.dumps(row["prompt"]) in old and old[json.dumps(row["prompt"])]["completions"] == row["completions"] for row in rows) and len(rows) == len(before)
    changed = sum(a != b for row in rows for a, b in zip(row["rewards"], old[json.dumps(row["prompt"])]["rewards"])) if same_groups else None
    print(json.dumps({"groups": len(rows), "same_requests_and_replies_as_before": same_groups, "rewards_changed": changed, "clean_part": label_score.CLEAN, "order_as_before": [json.dumps(r["prompt"]) for r in rows] == [json.dumps(r["prompt"]) for r in before]}))
