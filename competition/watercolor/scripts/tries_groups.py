"""The tries of a painted folder as groups in offline GRPO's form, for scripts/score_tries.py (2026-12-10).

    python3 scripts/tries_groups.py <folder> <phase> <out.jsonl>      (host python, no numpy)

One group a thing: the request as it was asked (the row's own system prompt and user turn), every try's first reply
that is not empty, and as "rewards" the user's vote where <folder>/human.json has one, else the judge's rating
(<folder>/judge-eval.json), else 0. A "meta" entry names the folder, the thing and each try's k, vote and rating.
"""
import collections
import glob
import json
import os
import sys

folder, phase, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "rollouts.rank*.jsonl"))) for line in open(path)]
votes = json.load(open(os.path.join(folder, "human.json")))["scores"] if os.path.exists(os.path.join(folder, "human.json")) else {}
judged = json.load(open(os.path.join(folder, "judge-eval.json")))["ratings"] if os.path.exists(os.path.join(folder, "judge-eval.json")) else {}
by_thing = collections.defaultdict(list)
for r in rows:
    # A try a rewrite-form second look painted again (2026-12-10) is left out: its vote and rating are the rewrite's.
    if (r.get("second") or {}).get("form") == "rewrite" and r["second"].get("verdict") in ("ok", "ok_lenient"):
        continue
    if r["phase"] == phase and (r["first"].get("reply") or "").strip():
        by_thing[r["thing"]].append(r)
groups = 0
with open(out, "w") as f:
    for thing in sorted(by_thing):
        group = sorted(by_thing[thing], key=lambda r: r["k"])
        if group[0].get("system") is None or not group[0].get("ask"):
            raise SystemExit(f"{folder}: {thing} has no stored system prompt or request")
        vote = [float(votes.get(thing, {}).get(str(r["k"]), 0.0)) if thing in votes else None for r in group]
        rating = [judged.get(f"{thing}\t{r['k']}") for r in group]
        rewards = [v if v is not None else (j if j is not None else 0.0) for v, j in zip(vote, rating)]
        f.write(json.dumps({"prompt": [{"role": "system", "content": group[0]["system"]}, {"role": "user", "content": group[0]["ask"]}], "completions": [[{"role": "assistant", "content": r["first"]["reply"]}] for r in group], "rewards": rewards, "reasoning_effort": "none", "meta": {"folder": os.path.relpath(folder), "phase": phase, "thing": thing, "k": [r["k"] for r in group], "vote": vote, "judge": rating, "verdict": [r["first"]["verdict"] for r in group]}}, ensure_ascii=False) + "\n")
        groups += 1
print(json.dumps({"folder": folder, "phase": phase, "groups": groups, "tries": sum(len(g) for g in by_thing.values()), "voted": bool(votes), "judged": bool(judged)}))
