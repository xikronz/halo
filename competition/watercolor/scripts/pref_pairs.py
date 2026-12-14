"""Preference pairs from the user's scores of a stage 1 step's drawings, for Halo's SMPO (the user, 2026-12-09:
"all 6 sample's scores are important ... aggresively penalize code/responses where i gave a -1 and aggresively lift
drawings with +1").

    python scripts/pref_pairs.py <step> [--check]      (in the container, CPU; after scripts/copy_select.py <step>)

SMPO trains on (prompt, chosen, rejected): it raises the chosen answer's likelihood (cross-entropy on it) and
pushes the rejected answer's below it by a margin. Offline GRPO cannot be used here: it refuses a prompt that
holds a picture, and the copy request shows the reference.

A pair is two copies of the same reference under the same copy request (the reference picture and its description):
  chosen    a copy the user scored +0.5 or +1, as a clean program (the steps the renderer painted, written out again)
  rejected  a copy of that reference the user scored at least 1.0 lower and at most 0, as the model wrote it (stray
            tokens and all) when the user saw its first try, or the edited program when they saw the edit; a copy
            the renderer refused (no drawing to score) counts as -1 and is always as written
Every such pair is kept, up to PAIRS a rejected copy (those with the widest gap in score first). A copy the user
did not score counts as 0. Writes runs/s1-<nn>/pairs/ (a dataset folder: prompt, chosen, rejected, images) and
pairs.json (the counts). --check also renders one pair as Halo's SMPO will and compares its prompt with the
request the model was sampled with.
"""

import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
import common  # noqa: E402
import wcpaint  # noqa: E402

RUNS = common.RUNS
GAP = 1.0  # the least difference in the user's score between the two sides of a pair
PAIRS = int(os.environ.get("WC_PAIRS", 3))  # the most pairs one rejected copy is in
TEST = 16


def parts(messages):
    """Every message's content as a list of parts: one shape for the dataset's columns (a string beside a list is
    not). Halo renders a string as one text part where the template needs it, and the same text otherwise."""
    return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}] if isinstance(m["content"], str) else [{"type": p["type"], "text": p.get("text")} for p in m["content"]]} for m in messages]


def build(step):
    folder = os.path.join(RUNS, f"s1-{step:02d}")
    refs = {ref["name"]: ref for ref in common.references()}
    by_ref = collections.defaultdict(list)
    for line in open(os.path.join(folder, "scored.jsonl")):
        r = json.loads(line)
        by_ref[r["ref"]].append(r)
    rng = random.Random(7000 + step)
    pairs, used = [], collections.Counter()
    for name, group in sorted(by_ref.items()):
        items = []
        for r in group:
            first = r["first"]
            if r["best_ops"] is None:  # refused: nothing was painted, so nothing was shown to the user
                items.append(dict(k=r["k"], score=-1.0, liked=None, disliked=first["reply"], kind="refused"))
                continue
            score = r["human"] if r.get("human") is not None else 0.0
            saw_first = r["best_ops"] == first.get("ops")
            written = first["reply"] if saw_first else wcpaint.write(r["best_ops"])
            items.append(dict(k=r["k"], score=score, liked=wcpaint.write(r["best_ops"]), disliked=written, kind="first try as written" if saw_first else "edited"))
        for bad in items:
            if bad["score"] > 0 or not bad["disliked"].strip():
                continue
            good = [item for item in items if item["liked"] and item["score"] >= 0.5 and item["score"] - bad["score"] >= GAP]
            rng.shuffle(good)
            for item in sorted(good, key=lambda item: -(item["score"] - bad["score"]))[:PAIRS]:
                pairs.append(dict(ref=name, chosen_k=item["k"], rejected_k=bad["k"], chosen_score=item["score"], rejected_score=bad["score"], rejected_kind=bad["kind"], chosen=item["liked"], rejected=bad["disliked"]))
                used[(name, item["k"])] += 1
    rng.shuffle(pairs)
    return folder, refs, pairs, used


def rows_of(pairs, refs):
    out = []
    for pair in pairs:
        ref = refs[pair["ref"]]
        out.append({
            "prompt": parts(common.copy_conversation(caption=common.caption(ref))),
            "chosen": [{"role": "assistant", "content": pair["chosen"]}],
            "rejected": [{"role": "assistant", "content": pair["rejected"]}],
            "images": [ref["shown"]],
        })  # fmt: skip
    return out


def write(folder, rows):
    import datasets.arrow_writer as writer
    from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value

    writer.embed_table_storage = lambda table, *args, **kwargs: table  # keep picture paths, not picture bytes
    message = [{"role": Value("string"), "content": Value("string")}]
    features = Features({
        "prompt": [{"role": Value("string"), "content": [{"type": Value("string"), "text": Value("string")}]}],
        "chosen": message, "rejected": message, "images": Sequence(Image()),
    })  # fmt: skip
    as_set = lambda items: Dataset.from_dict({key: [item[key] for item in items] for key in features}, features=features)  # noqa: E731
    out = os.path.join(folder, "pairs")
    import shutil

    shutil.rmtree(out, ignore_errors=True)
    DatasetDict(train=as_set(rows), test=as_set(rows[:: max(1, len(rows) // TEST)][:TEST])).save_to_disk(out)
    return out


def check(rows, refs, pairs):
    """One pair through Halo's own row function: is the prompt the text the model was sampled with?"""
    from datasets import load_from_disk
    from transformers import AutoProcessor

    from halo.data.pipeline.preferences import tokenize_vlm_preference_row
    from round_sample import REL

    proc = common.processor()
    tok = proc.tokenizer
    stored = load_from_disk(os.path.join(RUNS, f"s1-{int(sys.argv[1]):02d}", "pairs"))["train"]
    row = stored[0]
    made = tokenize_vlm_preference_row(dict(row), proc, max_prompt_length=None, max_completion_length=704, truncation_mode="keep_start")
    sampled = common.copy_request(proc, caption=common.caption(refs[pairs[0]["ref"]]))
    chosen, rejected = tok.decode(made["chosen_input_ids"]), tok.decode(made["rejected_input_ids"])
    print("prompt as SMPO renders it == the request the model was sampled with:", made["prompt_text"] == sampled, "| prompt overlap", made.get("prompt_overlap"))
    if made["prompt_text"] != sampled:
        i = next((i for i, (a, b) in enumerate(zip(made["prompt_text"], sampled)) if a != b), min(len(made["prompt_text"]), len(sampled)))
        print("  lengths", len(made["prompt_text"]), len(sampled), "first difference at", i)
        print("  SMPO   :", repr(made["prompt_text"][max(0, i - 80) : i + 120]))
        print("  sampled:", repr(sampled[max(0, i - 80) : i + 120]))
        print("  SMPO ends  :", repr(made["prompt_text"][-120:]))
        print("  sampled ends:", repr(sampled[-120:]))
    print("chosen tokens", len(made["chosen_input_ids"]), "starts", repr(chosen[:70]), "ends", repr(chosen[-40:]))
    print("chosen text == the clean program + its end:", chosen.startswith(pairs[0]["chosen"][:200]), "| rejected starts as written:", rejected.startswith(pairs[0]["rejected"][:200]))
    print("rejected tokens", len(made["rejected_input_ids"]), "ends", repr(rejected[-40:]))
    lengths = sorted(len(tok(p["rejected"], add_special_tokens=False)["input_ids"]) for p in pairs)
    print("rejected lengths in tokens: median", lengths[len(lengths) // 2], "max", lengths[-1], "| images", len(made["images"]), "| prompt tokens (text only)", len(tok(made["prompt_text"], add_special_tokens=False)["input_ids"]))


if __name__ == "__main__":
    step = int(sys.argv[1])
    folder, refs, pairs, used = build(step)
    rows = rows_of(pairs, refs)
    out = write(folder, rows)
    report = {
        "step": step, "pairs": len(pairs), "references_with_a_pair": len({p["ref"] for p in pairs}),
        "chosen_copies": len(used), "chosen_by_score": dict(sorted(collections.Counter(p["chosen_score"] for p in pairs).items())),
        "rejected_copies": len({(p["ref"], p["rejected_k"]) for p in pairs}), "rejected_by_score": dict(sorted(collections.Counter(p["rejected_score"] for p in pairs).items())),
        "rejected_by_kind": dict(collections.Counter(p["rejected_kind"] for p in pairs)), "most_pairs_of_one_chosen_copy": max(used.values(), default=0),
        "gap": GAP, "pairs_a_rejected_copy": PAIRS, "dataset": out,
    }  # fmt: skip
    json.dump(report, open(os.path.join(folder, "pairs.json"), "w"), indent=1)
    print(json.dumps(report, indent=1))
    if "--check" in sys.argv[2:]:
        check(rows, refs, pairs)
