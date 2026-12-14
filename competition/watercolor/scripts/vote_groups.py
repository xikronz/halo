"""GRPO groups out of the user's votes on a stage 3 round (2026-12-09: "we need to penalize against negative scores
or scores below 0, it is not enough to just not train on them").

    python scripts/vote_groups.py <round folder>      (CPU; reads rollouts.rank*.jsonl and human.json)

One group a thing the user scored (any vote other than 0): the request as the round asked it, every try as the model
wrote it, and as rewards the votes (-4..4, an unscored try 0), less a cleanliness part (0.25 for a program that
needed a small repair, 0.5 for one with a line left out) and -2 for a reply that was no painting. Halo's offline GRPO
(recipes/stage2.yaml: advantages are z-scores inside the group, the bounded "dapo" loss with its floor on
negative-advantage tokens) then lifts the tries the user liked and pushes down the ones they disliked, each against
the other tries of the same thing. This is the form the stage 2 chain trains in, not the unbounded penalty that broke
the language on Dec 9. Writes <round folder>/grpo.jsonl and prints what it holds.
"""
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
import common  # noqa: E402
import round_select  # noqa: E402

def groups_of(folder, phase):
    """(groups, tries, rewards above 0, rewards below 0) of one scored folder's votes."""
    votes = round_select.load_votes(folder) or {}
    rows = [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "rollouts.rank*.jsonl"))) for line in open(path)]
    by_thing = collections.defaultdict(list)
    for r in rows:
        if r["phase"] == phase:
            by_thing[r["thing"]].append(r)

    def reward(r):
        first = r["first"]
        if not first.get("ops"):
            return -2.0
        clean = 1.0 if first["verdict"] == "ok" else (0.0 if "left out: " in (first.get("why") or "") else 0.5)
        return float(votes.get((r["thing"], r["k"]), 0.0)) - 0.5 * (1.0 - clean)

    groups, tries, above, below = [], 0, 0, 0
    for thing in sorted(by_thing):
        # A try the second look edited is left out: the user saw and scored the edited painting, not this first reply.
        # Rewrite form (2026-12-10): a try whose first reply painted nothing and whose rewrite painted stays in at -2
        # (reward()), as it would in a one-turn folder; its vote is the rewrite's, so it does not make a group voted.
        # In the other forms only a try that painted has a second look, so nothing changes there.
        again = lambda r: bool(r.get("second") and r["second"].get("verdict") in ("ok", "ok_lenient"))  # noqa: E731
        group = [r for r in sorted(by_thing[thing], key=lambda r: r["k"]) if r["first"]["reply"].strip() and not (r["first"].get("ops") and again(r))]
        if len(group) < 2 or not any(votes.get((thing, r["k"])) for r in group if r["first"].get("ops") or not again(r)):
            continue
        asked = group[0].get("ask") or f"Paint {common.a(thing)}."
        rewards = [reward(r) for r in group]
        if max(rewards) == min(rewards):
            continue
        groups.append({"prompt": [{"role": "system", "content": common.conversation("paint", asked)[0]["content"] if group[0].get("system") is None else group[0]["system"]}, {"role": "user", "content": asked}], "completions": [[{"role": "assistant", "content": r["first"]["reply"]}] for r in group], "rewards": rewards, "reasoning_effort": "none"})
        tries += len(group); above += sum(x > 0 for x in rewards); below += sum(x < 0 for x in rewards)
    return groups, tries, above, below


if __name__ == "__main__":
    folder = sys.argv[1]
    # The round's own votes, and those on the folders of WC_EXTRA_VOTED (2026-12-10: the two test pages the user scored).
    parts = [groups_of(folder, sys.argv[2] if len(sys.argv) > 2 else "sample")] + [groups_of(other, phase) for other, phase in round_select.extra_voted()]
    groups = [row for part in parts for row in part[0]]
    with open(os.path.join(folder, "grpo.jsonl"), "w") as f:
        for row in groups:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"groups": len(groups), "tries": sum(p[1] for p in parts), "rewards_above_0": sum(p[2] for p in parts), "rewards_below_0": sum(p[3] for p in parts), "lowest_reward": min((min(row["rewards"]) for row in groups), default=None), "highest_reward": max((max(row["rewards"]) for row in groups), default=None)}))
