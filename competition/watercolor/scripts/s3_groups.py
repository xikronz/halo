"""Groups for a round of the restarted stage 3 (runs/stage3b, from the end of stage 2; the user, 2026-12-10: a vote is
the reward of a try inside its group of 8, not a count of copies to imitate; later rounds take a judge tuned on the
user's votes in place of new votes).

    python scripts/s3_groups.py <out folder> <mode> <source> [<source> ...]      (CPU, in the container: datasets)
      mode    signed | pull | centered: how a try's reward becomes its advantage (below)
      source  <painted folder>:<phase>:<rewards>[:<prompt>]
              rewards  votes (the folder's human.json) or a file with "ratings": {"<thing>\\t<k>": score} on the
                       user's scale (scripts/judge_pref.py --request ... writes one)
              prompt   stored (default: each row's own system prompt), plain or light (rows of older folders store
                       none: the short prompt without or with the light-first sentence, as the tries were sampled)

One group = the tries of one request by one adapter. A try's reward: its vote or judge score (none: 0), less 0.25 for a
program the renderer repaired and 0.5 for one with a line left out; -4 for a reply that painted nothing.
The advantage of a try, c = (reward - mean reward of its group) / 4:
  signed    c, but never against the reward's own sign: a try with a reward below 0 gets min(c, 0), above 0 max(c, 0),
            at 0 nothing. (A plain group-mean baseline lifts disliked tries in groups that hold a -4: 44 of 640 on the
            two voted pages, runs/diag.)
  pull      max(c, 0) for a try with a reward above 0, else 0: nothing is pushed.
  centered  c as it is.
Then the pushes are scaled down, never up, so that their token-weighted sum does not exceed the pulls' (the user
scores -4 four times as often as +4; a net push is what broke the language on Dec 9).
A try with an advantage above 0 is trained on in its canonical writing (first.answer: a repaired slip is not taught),
the others as written. Writes <out>/dataset (train: every group; test: two of them, never trained on a split-off
part), <out>/groups.jsonl (the rows with "meta") and <out>/groups-raw.jsonl (rewards as they were, for
scripts/score_tries.py), and prints what it holds. The advantages are written as "rewards": train with
WC_RAW_ADVANTAGE=1 (scripts/grpo_picture.py), so that Halo takes them as they are.
"""
import collections
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
import common  # noqa: E402


def system_of(row, asked, prompt):
    if row.get("system") is not None and prompt == "stored":
        return row["system"]
    if prompt not in ("plain", "light"):
        raise SystemExit(f"{row['thing']}: the row stores no system prompt; say plain or light in the source")
    kept = {name: os.environ.pop(name, None) for name in ("WC_LIGHT_FIRST", "WC_STAGE2_FORM")}
    try:
        if prompt == "light":
            os.environ["WC_LIGHT_FIRST"] = "1"
        return common.conversation("paint", asked)[0]["content"]
    finally:
        os.environ.pop("WC_LIGHT_FIRST", None)
        os.environ.update({name: value for name, value in kept.items() if value is not None})


def groups_of(folder, phase, rewards, prompt):
    rows = [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "rollouts.rank*.jsonl"))) for line in open(path)]
    if rewards == "votes":
        votes = json.load(open(os.path.join(folder, "human.json")))["scores"]
        score = lambda r: float(votes.get(r["thing"], {}).get(str(r["k"]), 0.0))  # noqa: E731
    else:
        ratings = json.load(open(rewards))["ratings"]
        score = lambda r: float(ratings.get(f"{r['thing']}\t{r['k']}", 0.0))  # noqa: E731
    by_thing = collections.defaultdict(list)
    for r in rows:
        if r["phase"] == phase and (r["first"].get("reply") or "").strip():
            if r.get("second") and r["second"].get("verdict") in ("ok", "ok_lenient"):
                raise SystemExit(f"{folder}: {r['thing']} {r['k']} was changed in a second turn; this builder takes one-turn folders")
            by_thing[r["thing"]].append(r)
    out, left_out = [], []
    for thing in sorted(by_thing):
        group = sorted(by_thing[thing], key=lambda r: r["k"])
        if len(group) < 2:
            left_out.append(thing + " (fewer than 2 tries)")
            continue
        if rewards != "votes" and not any(f"{thing}\t{r['k']}" in ratings for r in group if r["first"].get("ops")):
            # The judge's call for this thing failed, or nothing of it painted: without a score a group could only
            # push its refused and repaired tries against neutral siblings. No reward, no training.
            left_out.append(thing + " (no score)")
            continue
        asked = group[0].get("ask") or f"Paint {common.a(thing)}."
        given, reward = [score(r) for r in group], []
        for r, value in zip(group, given):
            first = r["first"]
            if not first.get("ops"):
                reward.append(-4.0)
            else:
                clean = 1.0 if first["verdict"] == "ok" else (0.0 if "left out: " in (first.get("why") or "") else 0.5)
                reward.append(value - 0.5 * (1.0 - clean))
        unscored = 0 if rewards == "votes" else sum(1 for r in group if r["first"].get("ops") and f"{thing}\t{r['k']}" not in ratings)
        out.append({"system": system_of(group[0], asked, prompt), "asked": asked, "tries": group, "reward": reward, "unscored": unscored, "meta": {"folder": os.path.relpath(folder, HERE), "phase": phase, "thing": thing, "k": [r["k"] for r in group], "given": given, "reward": reward, "verdict": [r["first"]["verdict"] for r in group], "tokens": [r["first"]["tokens"] for r in group]}})
    return out, left_out


def advantages(reward, mode):
    mean = sum(reward) / len(reward)
    out = []
    for value in reward:
        c = (value - mean) / 4.0
        if mode == "signed":
            c = min(c, 0.0) if value < 0 else max(c, 0.0) if value > 0 else 0.0
        elif mode == "pull":
            c = max(c, 0.0) if value > 0 else 0.0
        elif mode != "centered":
            raise SystemExit(f"mode {mode!r}: signed, pull or centered")
        out.append(c)
    return out


if __name__ == "__main__":
    out, mode, sources = sys.argv[1], sys.argv[2], sys.argv[3:]
    groups, left_out = [], []
    for source in sources:
        folder, phase, rewards, *rest = source.split(":")
        folder = folder if os.path.isabs(folder) else os.path.join(HERE, folder)
        made, dropped = groups_of(folder, phase, rewards if rewards == "votes" or os.path.isabs(rewards) else os.path.join(HERE, rewards), rest[0] if rest else "stored")
        groups += made
        left_out += dropped
    for g in groups:
        g["advantage"] = advantages(g["reward"], mode)
        # A try that ran out of room is closed by the trainer with an end the model never wrote: it counts in its
        # group's mean and is not pushed (the push would also lower "stop here" after a runaway program).
        g["advantage"] = [0.0 if not r["first"].get("ended", True) else a for a, r in zip(g["advantage"], g["tries"])]
    pull = sum(a * r["first"]["tokens"] for g in groups for a, r in zip(g["advantage"], g["tries"]) if a > 0)
    push = -sum(a * r["first"]["tokens"] for g in groups for a, r in zip(g["advantage"], g["tries"]) if a < 0)
    scale = min(1.0, pull / push) if push > 0 else 1.0
    rows = []
    for g in groups:
        g["advantage"] = [round(a * scale if a < 0 else a, 5) for a in g["advantage"]]
        prompt = [{"role": "system", "content": g["system"]}, {"role": "user", "content": g["asked"]}]
        written = [(r["first"].get("answer") or r["first"]["reply"]) if a > 0 and r["first"].get("ops") else r["first"]["reply"] for a, r in zip(g["advantage"], g["tries"])]
        rows.append({"prompt": prompt, "completions": [[{"role": "assistant", "content": text}] for text in written], "rewards": g["advantage"], "reasoning_effort": "none", "meta": {**g["meta"], "advantage": g["advantage"]}})
    if not rows:
        raise SystemExit("no groups")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "groups.jsonl"), "w") as f, open(os.path.join(out, "groups-raw.jsonl"), "w") as raw:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            raw.write(json.dumps({**row, "rewards": row["meta"]["reward"]}, ensure_ascii=False) + "\n")
    from datasets import Dataset, DatasetDict, Features, Sequence, Value

    features = Features({"prompt": [{"role": Value("string"), "content": Value("string")}], "completions": [[{"role": Value("string"), "content": Value("string")}]], "rewards": Sequence(Value("float32")), "reasoning_effort": Value("string")})
    as_set = lambda items: Dataset.from_dict({key: [item[key] for item in items] for key in features}, features=features)  # noqa: E731
    shutil.rmtree(os.path.join(out, "dataset"), ignore_errors=True)
    DatasetDict(train=as_set(rows), test=as_set(rows[:2])).save_to_disk(os.path.join(out, "dataset"))
    flat = [a for row in rows for a in row["rewards"]]
    raw_rewards = [value for row in rows for value in row["meta"]["reward"]]
    against = sum(1 for a, value in zip(flat, raw_rewards) if (a > 0 and value < 0) or (a < 0 and value > 0))
    print(json.dumps({"mode": mode, "groups": len(rows), "tries": len(flat), "pulled": sum(a > 0 for a in flat), "pushed": sum(a < 0 for a in flat), "left_alone": sum(a == 0 for a in flat), "against_the_sign_of_the_reward": against, "pull_token_mass": round(pull, 1), "push_token_mass_before_scaling": round(push, 1), "pushes_scaled_by": round(scale, 3), "largest_pull": max(flat), "largest_push": min(flat), "painted_nothing": sum(not r["first"].get("ops") for g in groups for r in g["tries"]), "tries_without_a_score_counted_as_0": sum(g["unscored"] for g in groups), "things_left_out": left_out, "sources": sources}))
