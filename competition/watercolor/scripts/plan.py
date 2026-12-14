"""The plan of stage 1: runs/stage1-plan.json holds one plan or a list of plans, and the plan in force at a step is
the last one whose "start" is at or before it. A plan:

  start            the first step it applies to
  from_untrained   that step samples and trains from the untrained model (default true) and begins with an empty
                   archive and refine pool
  tracings         the script tracings compete for the best recreation (default true; never with look or judge)
  paint_steps      [[step, N], ...]: tracings cut to their first N paint steps from that step on
  look             half of a copy's measured score is how alike it and the reference look (SigLIP2)
  judge            half of a copy's final score is a model's rating: "gpt-6-sol", or "opus" / true (needs its key file)
  captions         the described request with four examples (common.caption)
  long_length      [[step, N], ...]: max_length of the long training recipe from that step on (default 2048); rows
                   up to N - 86 estimated tokens go into dataset-long
  copy_steps       [[step, N], ...]: steps (tokens) of a copy call from that step on, in place of the rule below. A
                   paint step is about 21 tokens, so 448 held about 21 paint steps and 576 holds about 27 (the user,
                   Dec 8: relax the limit on strokes, pictures lack detail)
  copies           [[step, K], ...]: copies painted of each reference from that step on (default 3). The user, Dec 8:
                   6 a reference from the redone step 16, each scored by them
  refine_copies    [[step, R], ...]: how many of a reference's copies get the look-and-refine turn (default: all)
  reward           [[step, {"judge": w, "measured": w, "human": w, "clean": w}], ...]: the weights of a copy's score
                   from that step on, in place of half judge, half measured (scripts/copy_select.py). "human" is the
                   user's own score of each drawing (-1..1, runs/s1-<nn>/human.json), "clean" whether the program
                   was accepted as written (no stray tokens, no repaired numbers)
  long_batch       [[step, B], ...]: rows a card of the long recipe from that step on (default 4; accumulation is
                   8 / B, so an optimizer step stays 16 rows). 2 for rows longer than 2,474 tokens
  long_epochs      [[step, N], ...]: epochs of the long training recipe from that step on (default 2). Steps 7 to 9
                   of the second run trained 2 epochs a step (about 24 optimizer steps) and a copy looked no closer
                   to its reference afterwards (per reference, look -0.001 +- 0.004): the loss on the kept copies
                   fell by only about 4% an epoch

    python scripts/plan.py <step>     prints the settings jobs/stage1_inner.sh needs for that step, as shell words
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402  (the run folders: common.RUNS)
RUNS = common.RUNS
PLAN = os.path.join(RUNS, "stage1-plan.json")
CUT_STEPS = {4: 320, 6: 384, 9: 480}  # steps of a copy call after tracings cut to N paint steps


def plan_at(step, path=None):
    """The plan in force at this step as a dict with every field filled in, or {} when there is none."""
    try:
        plans = json.load(open(path or PLAN))
        plans = plans if isinstance(plans, list) else [plans]
        mine = [plan for plan in plans if plan["start"] <= step]
        if not mine:
            return {}
        plan = max(mine, key=lambda plan: plan["start"])
        cuts = [paint for first, paint in sorted(plan.get("paint_steps", [])) if first <= step]
        lengths = [length for first, length in sorted(plan.get("long_length", [])) if first <= step]
        epochs = [count for first, count in sorted(plan.get("long_epochs", [])) if first <= step]
        room = [count for first, count in sorted(plan.get("copy_steps", [])) if first <= step]
        batch = [count for first, count in sorted(plan.get("long_batch", [])) if first <= step]
        copies = [count for first, count in sorted(plan.get("copies", [])) if first <= step]
        refined = [count for first, count in sorted(plan.get("refine_copies", [])) if first <= step]
        reward = [weights for first, weights in sorted(plan.get("reward", []), key=lambda pair: pair[0]) if first <= step]
        top_p = [value for first, value in sorted(plan.get("top_p", [])) if first <= step]
        return {
            "start": plan["start"],
            "from_untrained": bool(plan.get("from_untrained", True)),
            "paint_steps": cuts[-1] if cuts else None,
            "tracings": bool(plan.get("tracings", True)),
            "look": bool(plan.get("look", False)),
            "judge": plan.get("judge", False),
            "captions": bool(plan.get("captions", False)),
            "long_length": lengths[-1] if lengths else 2048,
            "long_epochs": int(epochs[-1]) if epochs else 2,
            "copy_steps": int(room[-1]) if room else None,
            "long_batch": int(batch[-1]) if batch else 4,
            "copies": int(copies[-1]) if copies else 3,
            "refine_copies": int(refined[-1]) if refined else None,
            "reward": dict(reward[-1]) if reward else None,
            # Share of the probability a sampled token is drawn from (nucleus sampling). 1.0 = the whole vocabulary, as
            # every step up to 17: most stray tokens of those steps are random words from its far tail (Dec 9).
            "top_p": float(top_p[-1]) if top_p else 1.0,
        }
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return {}


def settings(step):
    """What the inner script needs: the step that begins again from the untrained model (0 = not this plan's
    business), the steps of a copy call, whether requests are described, and the request tokens of a first try's call.
    A copy call is sized by what the model was trained on before this step: cut tracings make short copies, and the
    described request gets 448 steps. Memory follows the request tokens of a call (rows x request length, about 0.9
    GiB per 1,000 over the 195 GiB a card already holds), not the tokens generated: step 7 of the second run made 4
    calls of 42 described requests (55,000 request tokens) and peaked at 245 GiB of 267.7, the size that failed by
    allocator luck on Dec 7. So a first try stays at 41,000 for every request: 6 calls of 28 described requests."""
    now, before = plan_at(step), plan_at(step - 1)
    start = now["start"] if now and now["from_untrained"] else 0
    captions = bool(now.get("captions"))
    steps = now.get("copy_steps") or CUT_STEPS.get(before.get("paint_steps"), described_steps(step) if captions else 576)
    batch = now.get("long_batch", 4)
    return {"START": start, "WC_STEPS": steps, "WC_CAPTIONS": int(captions), "FIRST_BUDGET": 41000, "LONG_LENGTH": now.get("long_length", 2048), "LONG_EPOCHS": now.get("long_epochs", 2), "LONG_BATCH": batch, "LONG_ACCUM": max(1, 8 // batch), "WC_K": now.get("copies", 3), "WC_REFINE_K": now.get("refine_copies") or now.get("copies", 3), "WC_TOP_P": now.get("top_p", 1.0)}


def described_steps(step):
    """Steps of a copy call under the described request: 448, or 384 once the step before showed short copies (its
    accepted copies average at most 250 tokens and at most one in twenty ran out of room). The first rule (300 tokens,
    one in eight) was too eager: step 11 of the second run got 384 steps after step 10's 41 cut-offs at 448 and lost
    101 of its 333 copies to the cut-off."""
    try:
        last = json.load(open(os.path.join(RUNS, f"s1-{step - 1:02d}", "summary.json")))
        if last.get("described_request") and last["tokens_a_copy"] <= 250 and last["copies_ran_out_of_room"] <= last["copies"] / 20:
            return 384
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return 448


if __name__ == "__main__":
    print(" ".join(f"{key}={value}" for key, value in settings(int(sys.argv[1])).items()))
