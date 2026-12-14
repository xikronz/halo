"""The replies offline GRPO trains on, from the user's scores of scored stage 1 steps and of older steps.

    python scripts/grpo_rows.py <out folder> <step> [<step> ...]     (in the container, CPU; after copy_select.py)

Every drawing the user could score is one reply: the copy request with the reference picture, the reply, and the
user's score as its reward: -4 to 4 as they clicked it (runs/s1-<nn>/human.json; -1..1 plus -4 and +4 for the
extremes, which so weigh four times a -1 or +1). A copy of a scored step they left unscored counts as 0, a copy the
renderer refused as -1. A reply is what the gradient acts on, so its text follows its sign:
  scored above 0     the clean program of the drawing the user saw (a stray line the renderer left out is not lifted)
  scored 0 or below  the reply as the model wrote it when the user saw the first try, stray tokens and all; the
                     edited program when they saw the edit; always as written for a refused copy
Votes on older steps (runs/old-votes: the scoring page that shows several old steps side by side, sources.json
naming their folders) are added when that folder holds scores, unless WC_OLD_VOTES=0: only drawings the user scored,
and the old steps' refused copies as -1. Their request is today's copy request, not the wording of their step.
Each reply is its own group: Halo's offline loss weighs a row 1/group_size, and replies come 6, 3 or fewer a
reference here, so one-reply groups weigh every reply alike (the advantage is the reward itself, grpo_picture.py).
Writes <out>/dataset (train and test: prompt, completions, rewards), <out>/images.json (caption -> the picture shown,
read by scripts/grpo_picture.py) and <out>/rows.json (counts, and the balance of the weights).
"""
import collections
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
import common  # noqa: E402
import wcpaint  # noqa: E402
from pref_pairs import parts  # noqa: E402

RUNS = common.RUNS
LIMIT = 4.0
BALANCE_CAP = 4.0


def votes_of(folder):
    """{(reference, k): score} as the user clicked them, or {} without a file."""
    path = os.path.join(folder, "human.json")
    if not os.path.exists(path):
        return {}
    return {(name, int(k)): max(-LIMIT, min(LIMIT, float(value))) for name, per in json.load(open(path)).get("scores", {}).items() for k, value in per.items() if value is not None}


def replies_of(folder, source, votes, offset=0, unscored=0.0):
    """One entry a copy of the folder's scored.jsonl. `unscored`: the reward of a drawing without a vote, or None to
    leave such drawings out (older steps: only what the user scored)."""
    out = []
    for line in open(os.path.join(folder, "scored.jsonl")):
        r = json.loads(line)
        first = r["first"]
        if r["best_ops"] is None:
            text, reward, kind = first["reply"], -1.0, "refused"
        else:
            reward = votes.get((r["ref"], r["k"] + offset), unscored)
            if reward is None:
                continue
            saw_first = r["best_ops"] == first.get("ops")
            text = wcpaint.write(r["best_ops"]) if reward > 0 or not saw_first else first["reply"]
            kind = "clean program" if reward > 0 else ("as written" if saw_first else "edited program")
        if text.strip():  # an empty reply has no tokens to act on
            out.append(dict(ref=r["ref"], source=source, reply=text, reward=float(reward), kind=kind))
    return out


if __name__ == "__main__":
    out, steps = sys.argv[1], [int(x) for x in sys.argv[2:]]
    refs = {ref["name"]: ref for ref in common.references()}
    replies = []
    for step in steps:
        folder = os.path.join(RUNS, f"s1-{step:02d}")
        replies += replies_of(folder, f"step {step}", votes_of(folder))
    old = os.path.join(RUNS, "old-votes")
    # Once a training has used them, runs/old-votes/votes.trained keeps them out of the next (WC_OLD_VOTES=force: again).
    wanted = os.environ.get("WC_OLD_VOTES", "1")
    old_votes = votes_of(old) if wanted == "force" or (wanted == "1" and not os.path.exists(os.path.join(old, "votes.trained"))) else {}
    if old_votes:
        for source in json.load(open(os.path.join(old, "sources.json"))):
            replies += replies_of(os.path.join(RUNS, source["folder"]), source["label"], old_votes, offset=source["offset"], unscored=None)
    # The balance of the votes. With rewards as advantages, the tokens good and bad programs share (the language's own
    # commands and layout) are pushed by the sum of all rewards: far below zero, the update lowers every program's
    # likelihood, the liked ones' syntax included, and the model writes more at random. So when the downvotes
    # outweigh the upvotes, every upvote is scaled until the two sides weigh the same (at most BALANCE_CAP times);
    # a downvote keeps the strength the user gave it. WC_BALANCE=0 leaves the votes as they are.
    up, down = sum(r["reward"] for r in replies if r["reward"] > 0), -sum(r["reward"] for r in replies if r["reward"] < 0)
    scale = min(BALANCE_CAP, down / up) if os.environ.get("WC_BALANCE", "1") == "1" and up > 0 and down > up else 1.0
    # WC_UP_SCALE=<factor> sets the factor outright (e.g. 0.25: the update is led by the downvotes and lifts a liked
    # program only a little; scaling the upvotes up made the model recite its liked programs, round 17 of Dec 9).
    if os.environ.get("WC_UP_SCALE"):
        scale = float(os.environ["WC_UP_SCALE"])
    for r in replies:
        r["vote"] = r["reward"]
        if r["reward"] > 0:
            r["reward"] = round(r["reward"] * scale, 4)
    random.Random(6000 + sum(steps)).shuffle(replies)
    rows = [{
        "prompt": parts(common.copy_conversation(caption=common.caption(refs[r["ref"]]))),
        "completions": [[{"role": "assistant", "content": r["reply"]}]],
        "rewards": [r["reward"]],
    } for r in replies]  # fmt: skip
    import datasets.arrow_writer as writer
    from datasets import Dataset, DatasetDict, Features, Sequence, Value

    writer.embed_table_storage = lambda table, *args, **kwargs: table
    features = Features({
        "prompt": [{"role": Value("string"), "content": [{"type": Value("string"), "text": Value("string")}]}],
        "completions": [[{"role": Value("string"), "content": Value("string")}]], "rewards": Sequence(Value("float32")),
    })  # fmt: skip
    as_set = lambda items: Dataset.from_dict({key: [item[key] for item in items] for key in features}, features=features)  # noqa: E731
    os.makedirs(out, exist_ok=True)
    shutil.rmtree(os.path.join(out, "dataset"), ignore_errors=True)
    DatasetDict(train=as_set(rows), test=as_set(rows[:: max(1, len(rows) // 8)][:8])).save_to_disk(os.path.join(out, "dataset"))
    json.dump({common.caption(ref): ref["shown"] for ref in refs.values()}, open(os.path.join(out, "images.json"), "w"), indent=0)
    rewards = [r["reward"] for r in replies]
    report = {
        "steps": steps, "replies": len(replies), "by_source": dict(collections.Counter(r["source"] for r in replies)),
        "by_vote": dict(sorted(collections.Counter(r["vote"] for r in replies).items())), "by_kind": dict(collections.Counter(r["kind"] for r in replies)),
        "votes_weight_up": round(up, 1), "votes_weight_down": round(down, 1), "upvotes_scaled_by": round(scale, 3),
        "weight_up": round(sum(x for x in rewards if x > 0), 1), "weight_down": round(-sum(x for x in rewards if x < 0), 1), "sum_of_rewards": round(sum(rewards), 1),
        "by_source_votes": {source: {"up": round(sum(r["vote"] for r in replies if r["source"] == source and r["vote"] > 0), 1), "down": round(-sum(r["vote"] for r in replies if r["source"] == source and r["vote"] < 0), 1)} for source in dict.fromkeys(r["source"] for r in replies)},
        "old_votes": len(old_votes), "dataset": os.path.join(out, "dataset"),
    }  # fmt: skip
    json.dump(report, open(os.path.join(out, "rows.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))
