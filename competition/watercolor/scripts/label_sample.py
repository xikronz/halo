"""Stage 2 sampling, on 2 GPUs (expert parallelism 2): the model is asked for every label of the reference set by name
only (no picture) and paints it WC_G times (default 6): one GRPO group a label.

Runs through Halo's trainer like copy_sample.py, with WC_OUT=<step folder>, WC_STEP=<n>, WC_ADAPTER=<checkpoint the
step starts from>, and WC_TEST=1 to also paint the text test into test.rank<r>.jsonl.
WC_DRY=1 python label_sample.py: CPU only, prints the call plan.

Every request of a step is made the same number of tokens with filler at the start of the system message (the count
a label gets is saved with its replies), so nothing is padded here or when Halo's offline GRPO scores the replies.
Results: rollouts.rank<r>.jsonl, one line a painting: label, k, filler, the reply as written, tokens, ended.
"""

import gc
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)
sys.path.append(os.path.join(HERE, "scripts"))
import common  # noqa: E402
from copy_sample import TEST_STEPS, test_plan  # noqa: E402
from round_sample import END, NEVER, PAD, REL, chunks, count, equalise  # noqa: E402

G = int(os.environ.get("WC_G", 6))
STEPS = int(os.environ.get("WC_STEPS", 640))
BUDGET = int(os.environ.get("WC_BUDGET", 55000))
SEED = 20261209
# Nucleus sampling, as scripts/copy_sample.py: 1.0 draws from the whole vocabulary (stage 2 steps 1 and 2).
TOP_P = float(os.environ.get("WC_TOP_P") or 1.0)
DESCRIBED = os.environ.get("WC_CAPTIONS") == "1"  # one request per reference, in stage 1's words (common.ask_described)


def labels():
    return sorted(common.label_groups(DESCRIBED))


def fillers(tok, proc):
    """label -> (filler count, request text): every request the same number of tokens. The same on both ranks."""
    names = labels()
    texts = equalise(tok, lambda label, n: common.label_request(proc, label, filler=n, described=DESCRIBED), names)
    lengths = {label: count(tok, common.label_request(proc, label, described=DESCRIBED)) for label in names}
    target = count(tok, texts[0])
    return {label: (target - lengths[label], text) for label, text in zip(names, texts)}, target


def plan(rank):
    return [(label, k) for label in labels()[rank::2] for k in range(G)]


def dry():
    from transformers import AutoProcessor

    proc = common.processor()
    tok = proc.tokenizer
    table, target = fillers(tok, proc)
    rows = max(len(plan(0)), len(plan(1)))
    print(len(labels()), "labels,", G, "paintings each; rank rows", len(plan(0)), len(plan(1)), "| request", target, "tokens ->", -(-rows * target // BUDGET), "calls of", STEPS, "steps")
    print("filler counts", sorted({n for n, _ in table.values()}), "| every request", {count(tok, text) for _, text in table.values()}, "tokens")
    for label in labels()[:4] + labels()[-2:]:
        print(" ", common.label_messages(label, described=DESCRIBED)[1]["content"])
    one = labels()[0]
    check = common.label_messages(one, filler=table[one][0], described=DESCRIBED)
    print("GRPO messages match the request:", table[one][1].startswith("<") and check[0]["content"].startswith(common.FILLER * table[one][0]))


def run_model(trainer, model):
    import torch

    from halo.callbacks.generate_examples import _gradient_checkpointing_disabled
    from halo.models.introspection.unwrapping import unwrap_framework_wrappers
    from halo.runtime.collectives import barrier

    rank = int(os.environ.get("RANK", 0))
    step = int(os.environ["WC_STEP"])
    out = os.environ["WC_OUT"]
    started = time.time()

    def log(*parts):
        print(f"WC rank{rank} +{time.time() - started:6.0f}s", *parts, flush=True)

    log("sampling at temperature 1.0, top_p", TOP_P)
    adapter = os.environ.get("WC_ADAPTER")
    if adapter:
        from halo.checkpoint.parallel.adapters import restore_adapters

        restored = restore_adapters(adapter, trainer.model, is_cp_mode=False)
        if restored is None:
            raise RuntimeError(f"WC_ADAPTER: no adapter found at {adapter}")
        log("adapter restored from", restored)
    m = unwrap_framework_wrappers(model)
    m.eval()
    proc = trainer.processing_class
    tok = getattr(proc, "tokenizer", proc)
    end, never, pad = (tok.convert_tokens_to_ids(x) for x in (END, NEVER, PAD))
    calls = 0

    def generate(texts, steps):
        nonlocal calls
        calls += 1
        enc = proc(text=texts, return_tensors="pt", add_special_tokens=False)
        assert bool(enc["attention_mask"].all()), "requests of different lengths in one call"
        enc = {k: v.to(m.device) for k, v in enc.items()}
        gc.collect()  # stage 1 step 4 ran out of memory on its fifth call with 22 GiB cached in pieces too small to use
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated() / 2**30
        torch.manual_seed(SEED + 100000 * step + 1000 * rank + calls)
        begun = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = m.generate(**enc, max_new_tokens=steps, eos_token_id=never, pad_token_id=pad, do_sample=True, temperature=1.0, top_p=TOP_P, top_k=None)
        new = ids[:, enc["input_ids"].shape[1] :].tolist()
        seconds = time.time() - begun
        log(f"call {calls}: {len(new)} replies, request {enc['input_ids'].shape[1]} tokens, {len(new[0])} steps, {seconds:.0f} s, {seconds / max(1, len(new[0])):.3f} s a step, memory {before:.0f} GiB before, peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
        del ids, enc
        replies = []
        for row in new:
            ended = end in row
            row = row[: row.index(end)] if ended else row
            replies.append(dict(reply=tok.decode(row, skip_special_tokens=True), tokens=len(row), ended=ended))
        return replies

    table, target = fillers(tok, proc)
    rows = plan(rank)
    n = -(-max(len(plan(0)), len(plan(1))) * target // BUDGET)
    barrier()
    with _gradient_checkpointing_disabled(m), torch.no_grad():
        log(f"stage 2 step {step}: {len(rows)} paintings of {len(rows) // G} labels in {n} calls of {STEPS} steps")
        with open(os.path.join(out, f"rollouts.rank{rank}.jsonl"), "w") as f:
            for part in chunks(rows, n):
                for (label, k), reply in zip(part, generate([table[label][1] for label, _ in part], STEPS)):
                    f.write(json.dumps(dict(label=label, k=k, rank=rank, filler=table[label][0], **reply), ensure_ascii=False) + "\n")
        if os.environ.get("WC_TEST") == "1":
            keys = ("reply", "tokens", "ended", "verdict", "why", "ops", "answer")
            tested = test_plan(rank)
            texts = equalise(tok, lambda row, filler: common.request(proc, "paint", row[0], filler=filler), tested)
            with open(os.path.join(out, f"test.rank{rank}.jsonl"), "w") as f:
                for (thing, k), reply in zip(tested, generate(texts, TEST_STEPS)):
                    first = {**reply, **common.judge("paint", reply["reply"], reply["ended"])}
                    f.write(json.dumps(dict(phase="eval", way="paint", thing=thing, k=k, rank=rank, first={x: first[x] for x in keys}, second=None, picture=None), ensure_ascii=False) + "\n")
            log("text test painted")
    log("done")
    barrier()


def main():
    from transformers import TrainerCallback

    sys.path.insert(0, os.getcwd())
    import scripts.training.sft as sft

    class Sample(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            rows = self.trainer.eval_dataset
            self.trainer.evaluate(eval_dataset=rows.select(range(min(8, len(rows)))), metric_key_prefix="warm")
            run_model(self.trainer, model)
            control.should_training_stop = True
            return control

    run_trainer = sft.run_trainer

    def run(trainer, context, **kwargs):
        trainer.add_callback(Sample(trainer))
        trainer._run_epoch = lambda **_: None  # no training step
        return run_trainer(trainer, context, **kwargs)

    sft.run_trainer = run
    sft.with_distributed_teardown(sft.main)()


if __name__ == "__main__":
    dry() if os.environ.get("WC_DRY") else main()
