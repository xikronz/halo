"""Stage 2 scoring: how closely does each label-only painting match a reference of its label, and the rows Halo's
offline GRPO trains on.

    python scripts/label_score.py <step>      (from the watercolor folder; reads runs/s2-<nn>/rollouts.rank*.jsonl)

reward  of a painting: its fit (trace_refs.fit, 0 to 1) to the closest reference picture of the label it was asked
        for. A reply the renderer refuses, or one that ran out of room, gets 0. The model saw no picture.
One GRPO group a label: the request exactly as it was sampled (with its filler), every reply as written, the rewards.
Writes runs/s2-<nn>/: scored.jsonl, grpo.jsonl, summary.json, sheet-labels.png (closest reference | best painting |
a middling painting). If the step painted the text test, its numbers are added to the summary.
"""

import collections
import glob
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
import common  # noqa: E402
import round_select  # noqa: E402
from copy_select import mean, sheet  # noqa: E402
from trace_refs import density_of, fit  # noqa: E402

STAGE = int(os.environ.get("WC_STAGE", 2))
# With WC_CAPTIONS=1 every reference is asked for by its own description and a painting's reward is stage 1's score
# against that one reference (copy_select.score: overlap and look, and with WC_JUDGE naming a judge whose key file is there half the
# judge's rating), so sixteen strawberries are sixteen targets and not one.
DESCRIBED = os.environ.get("WC_CAPTIONS") == "1"
# The user's reward has a cleanliness part (Dec 8: 40% judge, 30% measured, 20% their votes, 10% clean). Stage 2 has no
# votes, and until Dec 9 its GRPO groups had no cleanliness part either: after four updates the model began to write
# strokes without their load and water (28 of 333 paintings at step 5; the reader fills them in), which cost nothing.
# From step 5's update on a group's rewards carry it: 0.1 of 0.8 = 0.125 of the reward, lost in half by a program that
# needed a small repair and in full by one with a line left out. The reported reward (scored.jsonl, summary) is unchanged.
CLEAN = float(os.environ.get("WC_CLEAN", 0.125))


def trained_reward(r):
    """The reward a painting has inside its GRPO group: its reward less the cleanliness part it lost."""
    if not r.get("ops"):
        return float(r["reward"])
    clean = 1.0 if r["verdict"] == "ok" else (0.0 if "left out: " in (r.get("why") or "") else 0.5)  # copy_select.clean_of
    return round(float(r["reward"]) - CLEAN * (1.0 - clean), 4)


def grpo_rows(rollouts):
    """One GRPO group a label, as Halo's offline GRPO reads them."""
    by_label = collections.defaultdict(list)
    for r in rollouts:
        by_label[r["label"]].append(r)
    rows = []
    for label, group in by_label.items():
        group = [r for r in group if r["reply"].strip()]
        if len(group) >= 2:
            rows.append({
                "prompt": common.label_messages(label, filler=group[0]["filler"], described=DESCRIBED),
                "completions": [[{"role": "assistant", "content": r["reply"]}] for r in group],
                "rewards": [trained_reward(r) for r in group], "reasoning_effort": "none",
            })  # fmt: skip
    return rows


def main(step):
    folder = os.path.join(common.RUNS, f"s{STAGE}-{step:02d}")  # WC_RUNS: an experiment's own runs root
    rng = random.Random(11000 + step)
    groups = common.label_groups(DESCRIBED)
    want = {ref["name"]: density_of(Image.open(ref["picture"])) for refs in groups.values() for ref in refs}
    rollouts = [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "rollouts.rank*.jsonl"))) for line in open(path)]

    def one(r):
        verdict = common.judge("paint", r["reply"], r["ended"])
        if verdict["painting"] is None:
            return dict(verdict=verdict["verdict"], why=verdict["why"], ops=None, reward=0.0, closest=None)
        got = density_of(verdict["painting"].image)
        fits = {ref["name"]: fit(want[ref["name"]], got) for ref in groups[r["label"]]}
        closest = max(fits, key=fits.get)
        return dict(verdict=verdict["verdict"], why=verdict["why"], ops=verdict["ops"], reward=round(fits[closest], 4), closest=closest)

    with ThreadPoolExecutor(8) as pool:
        for r, scored in zip(rollouts, pool.map(one, rollouts)):
            r.update(scored)
    judge_report = {}
    if DESCRIBED:
        import copy_select

        refs = {name: group[0] for name, group in groups.items()}
        judging = copy_select.ready_judge(os.environ.get("WC_JUDGE") or None) is not None  # WC_JUDGE names the judge, as the plan does
        asked = [dict(ref=r["label"], first=dict(ops=r["ops"], verdict=r["verdict"]), second=None) for r in rollouts]
        # The judge rates a painting twice (the user, 2026-12-09): on its own as a painting of the request, and
        # against the reference the model was not shown; "judge" is their mean (WC_JUDGE_PROMPT=0: the reference alone, as until step 10).
        prompts = {name: common.ask_described(name) for name in refs} if os.environ.get("WC_JUDGE_PROMPT", "1") == "1" else None
        _, _, judge_report = copy_select.score(asked, refs, look=True, judge_folder=os.path.join(folder, "judge") if judging else None, prompts=prompts)
        judge_report.pop("parts_by_key", None)
        for r, scored in zip(rollouts, asked):
            parts = scored.get("first_judge_parts") or {}
            r.update(reward=scored["first_fit"] or 0.0, overlap=scored["first_overlap"], look=scored["first_look"], judge=scored["first_judge"], judge_request=parts.get("request"), judge_reference=parts.get("reference"))
    with open(os.path.join(folder, "scored.jsonl"), "w") as f:
        for r in rollouts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_label = collections.defaultdict(list)
    for r in rollouts:
        by_label[r["label"]].append(r)
    rows = grpo_rows(rollouts)
    rng.shuffle(rows)
    with open(os.path.join(folder, "grpo.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    painted = [r for r in rollouts if r["ops"]]
    best = {label: max(group, key=lambda r: r["reward"]) for label, group in by_label.items()}
    spread = [max(r["reward"] for r in group) - min(r["reward"] for r in group) for group in by_label.values()]
    summary = {
        "stage": STAGE, "step": step, "labels": len(by_label), "paintings": len(rollouts), "painted": len(painted),
        "as_written": sum(r["verdict"] == "ok" for r in rollouts), "ran_out_of_room": sum(not r["ended"] for r in rollouts),
        "refusals": dict(collections.Counter((r["why"] or r["verdict"])[:50] for r in rollouts if not r["ops"]).most_common(5)),
        "reward_mean": mean(r["reward"] for r in rollouts), "reward_of_painted": mean(r["reward"] for r in painted),
        "reward_best_of_a_label": mean(r["reward"] for r in best.values()), "reward_spread_in_a_group": mean(spread),
        "steps_a_painting": mean(len(r["ops"]) for r in painted), "tokens_a_painting": mean(r["tokens"] for r in painted),
        "grpo_groups": len(rows), "grpo_completions": sum(len(row["rewards"]) for row in rows), "grpo_clean_part": CLEAN,
        "described_request": DESCRIBED, "overlap_of_painted": mean(r.get("overlap") for r in painted), "look_of_painted": mean(r.get("look") for r in painted), "judge_of_painted": mean(r.get("judge") for r in painted),
        "judge_request_of_painted": mean(r["judge_request"] for r in painted if r.get("judge_request") is not None) if any(r.get("judge_request") is not None for r in painted) else None,
        "judge_reference_of_painted": mean(r["judge_reference"] for r in painted if r.get("judge_reference") is not None) if any(r.get("judge_reference") is not None for r in painted) else None,
        "judge": judge_report.get("model", "off"), "judge_calls": judge_report.get("calls"), "judge_cost_usd": copy_select.judge_cost(judge_report) if DESCRIBED else None,
        "lowest_labels": {label: r["reward"] for label, r in sorted(best.items(), key=lambda item: item[1]["reward"])[:8]},
    }  # fmt: skip
    tested = [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "test.rank*.jsonl"))) for line in open(path)]
    if tested:
        import reward

        round_select.score_all(tested, reward.Scorer())
        motifs, new = common.test_things()
        summary["test_motifs"] = round_select.describe([r for r in tested if r["thing"] in motifs])
        summary["test_new"] = round_select.describe([r for r in tested if r["thing"] in new])
        with open(os.path.join(folder, "test-scored.jsonl"), "w") as f:
            for r in tested:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for part, things in (("motifs", motifs), ("new", new)):
            cells = [(r["first"]["ops"], r["thing"], f"R {r['final']:.2f} {r['first']['verdict']}") for r in sorted((r for r in tested if r["thing"] in things), key=lambda r: (things.index(r["thing"]), r["k"]))]
            round_select.sheet(cells, os.path.join(folder, f"sheet-test-{part}.png"), columns=8)
    json.dump(summary, open(os.path.join(folder, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    pictures = {ref["name"]: ref["picture"] for refs in groups.values() for ref in refs}
    cells = []
    for label in sorted(by_label):
        ranked = sorted(by_label[label], key=lambda r: -r["reward"])
        top, middle = ranked[0], ranked[len(ranked) // 2]
        cells.append((Image.open(pictures[top["closest"] or groups[label][0]["name"]]), label, "reference"))
        cells.append((common.paint(top["ops"]).image if top["ops"] else None, "best painting", f"fit {top['reward']:.2f}"))
        cells.append((common.paint(middle["ops"]).image if middle["ops"] else None, "a middling one", f"fit {middle['reward']:.2f}"))
    sheet(cells, os.path.join(folder, "sheet-labels.png"))


if __name__ == "__main__":
    main(int(sys.argv[1]))
