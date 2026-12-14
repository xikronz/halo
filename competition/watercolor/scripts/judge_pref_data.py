"""The paintings the user scored from written requests, as groups for tuning a judge on the user's own votes
(the user, 2026-12-10: "i don't want to vote anymore, can we prompt tune the LLM judge so its more aligned with my
preferences ... give it some in context examples of my scores as well from the full spectrum of votes i gave").

    python3 scripts/judge_pref_data.py        (host python, no numpy)

Reads the three voted text sources (runs/exp-s3/p4: 72 training things, bare names; runs/exp-test/grpo8-1 and
grpo8-views-1: the 40 test things, bare names and fuller requests): the picture of each try as the scoring page showed
it (<folder>/rate/<file>.jpg), the request it was painted from and the user's vote (runs/diag/votes/votes_flat.jsonl,
made from the human.json files; a try without a vote or that was refused is left out).
Writes runs/judge-pref/groups.jsonl, one line a group: {"id", "source", "thing", "request", "split", "tries":
[{"id", "k", "picture", "vote"}]}. The split is by THING, so that no thing is in two parts: "examples" (16 things: the
only ones a judge prompt may show with their scores), "dev" (48 things: prompts are tuned on these), "test" (48
things: looked at once, at the end, for the honest number).
"""
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402  (the run folders: common.RUNS)
OUT = os.path.join(common.RUNS, "judge-pref")
SOURCES = {"exp-s3/p4": os.path.join(common.RUNS, "exp-s3/p4"), "exp-test/grpo8-1": os.path.join(common.RUNS, "exp-test/grpo8-1"), "exp-test/grpo8-views-1": os.path.join(common.RUNS, "exp-test/grpo8-views-1")}
PARTS = {"test-page": (6, 17, 17), "training": (10, 31, 31)}  # things in examples / dev / test

if __name__ == "__main__":
    a = lambda thing: f"{'an' if thing[0].lower() in 'aeiou' else 'a'} {thing}"  # noqa: E731
    flat = collections.defaultdict(dict)
    for line in open(os.path.join(common.RUNS, "diag", "votes", "votes_flat.jsonl")):
        row = json.loads(line)
        if row["kind"] == "text":
            flat[(row["source"], row["group"])][row["k"]] = row
    groups = []
    for source, folder in SOURCES.items():
        for entry in json.load(open(os.path.join(HERE, folder, "rate", "index.json"))):
            thing, votes = entry["thing"], flat.get((source, entry["thing"]), {})
            asks = {row.get("ask") for row in votes.values() if row.get("ask")}
            request = asks.pop() if len(asks) == 1 else f"Paint {a(thing)}."
            tries = []
            for drawing in entry["drawings"]:
                row, path = votes.get(drawing["k"]), os.path.join(HERE, folder, "rate", drawing.get("file") or "none")  # a refused try has no picture
                if row and row["vote"] is not None and row["shown"] != "refused" and os.path.exists(path):
                    tries.append({"id": f"{source}|{thing}|{drawing['k']}", "k": drawing["k"], "picture": path, "vote": float(row["vote"])})
            if len(tries) >= 2:
                groups.append({"id": f"{source}|{thing}", "source": source, "thing": thing, "request": request, "tries": tries})
    kinds = {"test-page": sorted({g["thing"] for g in groups if g["source"] != "exp-s3/p4"}), "training": sorted({g["thing"] for g in groups if g["source"] == "exp-s3/p4"})}
    both = set(kinds["test-page"]) & set(kinds["training"])
    if both:
        raise SystemExit(f"things in both kinds of source: {sorted(both)}")
    split, rng = {}, random.Random(20261210)
    for kind, things in kinds.items():
        rng.shuffle(things)
        n_examples, n_dev, n_test = PARTS[kind]
        if n_examples + n_dev + n_test != len(things):
            raise SystemExit(f"{kind}: {len(things)} things, the parts hold {n_examples + n_dev + n_test}")
        for i, thing in enumerate(things):
            split[thing] = "examples" if i < n_examples else "dev" if i < n_examples + n_dev else "test"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "groups.jsonl"), "w") as f:
        for g in groups:
            f.write(json.dumps({**g, "split": split[g["thing"]]}, ensure_ascii=False) + "\n")
    json.dump(split, open(os.path.join(OUT, "split.json"), "w"), indent=1, sort_keys=True)
    report = {}
    for part in ("examples", "dev", "test"):
        mine = [g for g in groups if split[g["thing"]] == part]
        votes = collections.Counter(t["vote"] for g in mine for t in g["tries"])
        report[part] = {"things": len({g["thing"] for g in mine}), "groups": len(mine), "tries": sum(len(g["tries"]) for g in mine), "votes": {str(v): votes[v] for v in sorted(votes)}}
    print(json.dumps(report, indent=1))
