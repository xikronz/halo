"""Stage 1 sampling, on 2 GPUs (expert parallelism 2): the model is shown each reference painting and paints it again
WC_K times (default 3); every copy the renderer accepts is shown back beside the reference and the model may edit it.

Runs through Halo's trainer like round_sample.py:
  python -m torch.distributed.run --nproc_per_node=2 ... copy_sample.py <an Inkling 2 Small SFT config> \
      --output_dir=<scratch> --eval_on_start=false --save_strategy=no
  with WC_OUT=<step folder>, WC_STEP=<n>, WC_ADAPTER=<checkpoint of the step before> from step 2 on, and WC_TEST=1 to
  also paint the text test (common.test_things(), 4 of each, no picture shown) into test.rank<r>.jsonl.
No training step runs. WC_DRY=1 python copy_sample.py: CPU only, prints the call plan.

Every copy request is the same text with a different picture, so a call needs no filler; refine requests differ by
the first try's length and are made equal with filler. Every generate call runs a fixed number of steps on both
ranks with early stopping off; the number of calls is worked out from the plan alone, so it is the same on both.
A reply that runs out of room is not thrown away (step 1 lost 39% of copies and half the refine replies that way):
its whole lines are painted, at most common.CUT_KEEP steps of a copy and the first 12 edits of a refine reply.
Results: rollouts.rank<r>.jsonl, one line per copy: the reference's name, the copy, the refine reply.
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
import wcpaint  # noqa: E402
from round_sample import ARENA, END, NEVER, PAD, PICTURE_TOKENS, REL, chunks, count, equalise  # noqa: E402

K = int(os.environ.get("WC_K", 3))
REFINE_K = int(os.environ.get("WC_REFINE_K") or K)  # only copies k < REFINE_K get the refine turn (the plan's refine_copies: 6 copies a reference from the redone step 16, 3 of them refined)
STEPS = int(os.environ.get("WC_STEPS", 576))  # the tracer's own copies take at most 556 tokens
REFINE_STEPS = int(os.environ.get("WC_REFINE_STEPS", 320))
TEST_STEPS, TEST_K = 640, 4
BUDGET = int(os.environ.get("WC_BUDGET", 55000))  # request tokens in one call, over all its rows
SEED = 20261208
# Nucleus sampling: a token is drawn from the most likely tokens that together hold this share of the probability.
# 1.0 (every step up to 17) draws from the whole vocabulary, so about one token in 2,000 was a random word from the
# far tail, which derailed 12% of round 16's copies (Dec 9: 222 of 303 first stray tokens sit among the numbers
# and are words of any language). The plan's top_p sets it (jobs/stage1_inner.sh).
TOP_P = float(os.environ.get("WC_TOP_P") or 1.0)
CAPTIONS = os.environ.get("WC_CAPTIONS") == "1"  # the described request with four examples (common.caption); jobs/stage1_inner.sh sets it from the plan
REFINE_CAP = 44000  # request tokens a refine call may reach (a card holds about 195 GiB + 0.9 GiB per 1,000; 54,000 did not fit)


def typical():
    """The first try the refine plan assumes: the script tracing three quarters of the way up by written length."""
    traced = sorted((ref["traced"] for ref in common.references()), key=lambda ops: len(wcpaint.write(ops)))
    return traced[len(traced) * 3 // 4]


TYPICAL = typical()


def cap(ref):
    return common.caption(ref) if CAPTIONS else None


def shard(refs):
    """WC_SHARD=<i>/<n> (2026-12-10: the references of one sampling round split over several 2-GPU jobs, so that 4 or
    more GPUs paint it side by side): every n-th reference from the i-th on. Without it, all of them."""
    part = os.environ.get("WC_SHARD")
    if not part:
        return refs
    i, n = (int(x) for x in part.split("/"))
    if not 0 <= i < n:
        raise SystemExit(f"WC_SHARD={part}: <i>/<n> with 0 <= i < n")
    return refs[i::n]


def plan(rank):
    """(reference, k) for this rank's copies."""
    return [(ref, k) for ref in shard(common.references())[rank::2] for k in range(K)]


def test_plan(rank):
    return [(thing, k) for thing in sum(common.test_things(), [])[rank::2] for k in range(TEST_K)]


def calls_for(tok, proc):
    """(copy calls, refine calls) a rank makes: from the larger rank's plan, so both ranks agree."""
    rows = max(len(plan(0)), len(plan(1)))
    shown_again = max(sum(k < REFINE_K for _, k in plan(rank)) for rank in (0, 1))  # the copies that get the refine turn
    longest = max((cap(ref) for ref in common.references()), key=len) if CAPTIONS else None  # every request of a call is padded to its longest
    copy_length = count(tok, common.copy_request(proc, caption=longest)) + PICTURE_TOKENS
    refine_length = count(tok, common.copy_request(proc, first=TYPICAL, caption=longest)) + 2 * PICTURE_TOKENS
    return -(-rows * copy_length // BUDGET), max(1, -(-shown_again * refine_length // BUDGET)), copy_length, refine_length


def balanced(rows, sizes, n):
    """`rows` (ordered by size) in n consecutive parts, the largest len(part) * its longest request as small as can
    be: a call costs its row count times its longest request, so equal row counts make the last call the heaviest."""

    def parts(cap):
        out, start = [], 0
        for _ in range(n):
            stop = start
            while stop < len(rows) and (stop - start + 1) * sizes[stop] <= cap:
                stop += 1
            out.append(rows[start:stop])
            start = stop
        return out if start == len(rows) else None

    low, high = 0, len(rows) * max(sizes, default=0)
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if parts(middle) is not None else (middle + 1, high)
    return parts(low)


def dry():
    from transformers import AutoProcessor

    proc = common.processor()
    tok = proc.tokenizer
    n_copy, n_refine, copy_length, refine_length = calls_for(tok, proc)
    print(len(common.references()), "references,", K, "copies each; rank rows", len(plan(0)), len(plan(1)))
    print("copy request", copy_length, "tokens ->", n_copy, "calls of", [len(p) for p in chunks(plan(0), n_copy)], "rows,", STEPS, "steps")
    print("typical refine request", refine_length, "tokens ->", n_refine, "calls,", REFINE_STEPS, "steps")
    print("test:", len(test_plan(0)), "rows a rank, one call of", TEST_STEPS, "steps, when WC_TEST=1")


def run_model(trainer, model):
    import torch
    from PIL import Image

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

    def generate(texts, steps, pictures=None):
        """One sampled reply per request, `steps` steps whatever is written."""
        nonlocal calls
        calls += 1
        enc = proc(text=texts, images=pictures, return_tensors="pt", add_special_tokens=False)
        assert bool(enc["attention_mask"].all()), "requests of different lengths in one call"
        enc = {k: v.to(m.device) for k, v in enc.items()}
        gc.collect()  # step 4 ran out of memory on its fifth call with 22 GiB cached in pieces too small to use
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

    shown = lambda ref: Image.open(ref["shown"]).convert("RGB")  # noqa: E731
    keys = ("reply", "tokens", "ended", "verdict", "why", "ops", "answer")
    n_copy, n_refine, _, _ = calls_for(tok, proc)
    rows = plan(rank)
    barrier()
    with _gradient_checkpointing_disabled(m), torch.no_grad():
        log(f"stage 1 step {step}: {len(rows)} copies in {n_copy} calls of {STEPS} steps, refine in {n_refine} calls of {REFINE_STEPS}")
        text = common.copy_request(proc)
        firsts = {}
        for part in chunks(rows, n_copy):
            texts = equalise(tok, lambda said, filler: common.copy_request(proc, caption=said, filler=filler), [cap(ref) for ref, _ in part]) if CAPTIONS else [text] * len(part)
            for (ref, k), reply in zip(part, generate(texts, STEPS, pictures=[[shown(ref)] for ref, _ in part])):
                firsts[(ref["name"], k)] = {**reply, **common.judge("paint", reply["reply"], reply["ended"], salvage=True)}
        drawn = [row for row in rows if firsts[(row[0]["name"], row[1])]["painting"] is not None and row[1] < REFINE_K]
        log(f"copies: {sum(f['painting'] is not None for f in firsts.values())} of {len(rows)} accepted, {sum(f['verdict'] == 'ok' for f in firsts.values())} as written, {sum(not f['ended'] for f in firsts.values())} ran out of room; {len(drawn)} get the refine turn")
        first_of = lambda row: firsts[(row[0]["name"], row[1])]  # noqa: E731
        size = lambda row: count(tok, common.copy_request(proc, first=first_of(row)["ops"], caption=cap(row[0]))) + 2 * PICTURE_TOKENS  # noqa: E731
        seconds, left_out = {}, 0
        drawn = sorted(drawn, key=size)
        for part in balanced(drawn, [size(row) for row in drawn], n_refine):
            real = part or [None]  # a rank with nothing to show still makes the call
            while len(real) > 1 and len(real) * size(real[-1]) > REFINE_CAP:
                real, left_out = real[:-1], left_out + 1  # the longest request sets the length of all: drop it
            pairs = [(first_of(row)["ops"], cap(row[0])) if row else (TYPICAL, cap(rows[0][0])) for row in real]
            texts = equalise(tok, lambda pair, filler: common.copy_request(proc, first=pair[0], caption=pair[1], filler=filler), pairs)
            pictures = [[shown(row[0]), common.shown(first_of(row)["painting"].image)] if row else [common.shown(common.paint(TYPICAL).image)] * 2 for row in real]
            for row, reply in zip(real, generate(texts, REFINE_STEPS, pictures=pictures)):
                if row:
                    seconds[(row[0]["name"], row[1])] = {**reply, **common.judge("paint", reply["reply"], reply["ended"], first=first_of(row)["ops"], salvage=True)}
        verdicts = [s["verdict"] for s in seconds.values()]
        log(f"refine: {verdicts.count('keep')} keep, {verdicts.count('ok') + verdicts.count('ok_lenient')} edited, {verdicts.count('refused')} refused, {sum(not s['ended'] for s in seconds.values())} ran out of room, {left_out} not shown (call too large)")
        with open(os.path.join(out, f"rollouts.rank{rank}.jsonl"), "w") as f:
            for ref, k in rows:
                first, second = firsts[(ref["name"], k)], seconds.get((ref["name"], k))
                line = dict(ref=ref["name"], thing=ref["thing"], k=k, rank=rank, first={x: first[x] for x in keys}, second={x: second[x] for x in keys} if second else None)
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        if os.environ.get("WC_TEST") == "1":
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
            # One pass through the trainer's own forward is needed before generate().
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
