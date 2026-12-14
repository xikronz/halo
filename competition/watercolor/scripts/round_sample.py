"""The sampling step of a round, on 2 GPUs (expert parallelism 2): the model paints a draft, looks at it, and may edit.
With WC_WAY=paint (watercolor only, one turn) there is no second turn and no style request: drafts only.

Runs through Halo's trainer like base_test.py:
  python -m torch.distributed.run --nproc_per_node=2 ... round_sample.py <an Inkling 2 Small SFT config> \
      --output_dir=<scratch> --eval_on_start=false --save_strategy=no
  with WC_OUT=<round folder>, WC_ROUND=<n>, WC_WAY=json|lines, and WC_ADAPTER=<checkpoint of the round before> from
  round 2 on.
No training step runs. WC_DRY=1 python round_sample.py: CPU only, builds the requests with the processor.

  sample   WC_THINGS things of the training split, WC_K drafts of each at temperature 1; each draft the renderer
           accepts is shown back with its program and the model answers once more at temperature 1 (keep or edits)
           WC_WAY=paint with WC_SECOND_LOOK=rewrite (2026-12-10): every draft is shown back, also one the renderer
           could not paint (over a blank sheet, with what the renderer reported), and the answer is keep or one whole
           new program with the room of a first try (WC_STEPS), read as a first try is
  eval     WC_EVAL_THINGS held-out things, WC_EVAL_K drafts of each with both turns at temperature 1: the round's
           progress number; in the same calls, common.STYLE_REQUESTS (phase "style"), only to be looked at.
           One turn: common.test_things() instead (24 reference-style things and 16 held-out QuickDraw things)

Every generate call runs a fixed number of steps on both ranks with early stopping off (replies are cut at their
end-of-message token afterwards), so the ranks stay in step whatever they write and each does its own half. Requests
in one call are made the same number of tokens with filler at the start of the system message, so nothing is padded.
A turn is split into as many calls as keep one call's requests near WC_BUDGET tokens in all; the number of calls is
worked out from the plan alone, so it is the same on both ranks. The rewrite form's second turn (2026-12-10) runs
WC_STEPS steps, so its calls are also held, when they end, to the size of the plan's largest first-turn call, and its
rows are split by request size (balanced()) so that the longest requests are not the ones left out.
Results: rollouts.rank<r>.jsonl (one line per painting: draft, review), the pictures shown in pictures/.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)
import common  # noqa: E402

WAY = os.environ.get("WC_WAY", "lines")
TEMPERATURE = float(os.environ.get("WC_TEMPERATURE") or 1.0)  # every round so far sampled at 1.0; a test may ask for less
TOP_P = float(os.environ.get("WC_TOP_P") or 1.0)  # every round so far sampled the whole distribution; a test may cut its tail (2026-12-10: is the garbage try a tail draw?)
STEPS = int(os.environ.get("WC_STEPS", 1100 if WAY == "json" else 640))  # room for about 35 steps in the lines form
REVIEW_STEPS = int(os.environ.get("WC_REVIEW_STEPS", 320))
PAINT = WAY == "paint"  # watercolor only: its own things, test and number of things a round
REWRITE = PAINT and os.environ.get("WC_SECOND_LOOK") == "rewrite"  # the user, 2026-12-10: every try is shown back, also a refused one, and may be painted again as a whole (common.PAINT_REWRITE)
ONE_TURN = PAINT and os.environ.get("WC_SECOND_LOOK") != "1" and not REWRITE  # WC_SECOND_LOOK=1 (the user, 2026-12-09): the painting is shown back and may be edited
SECOND_STEPS = STEPS if REWRITE else REVIEW_STEPS  # steps of a second-turn call: a rewrite is a whole program and gets a first try's room
THINGS = int(os.environ.get("WC_THINGS", 72 if PAINT else 48))
K = int(os.environ.get("WC_K", 8))
EVAL_THINGS = int(os.environ.get("WC_EVAL_THINGS", 24))  # two turns only; one turn is tested on common.test_things()
EVAL_K = int(os.environ.get("WC_EVAL_K", 4))
BUDGET = int(os.environ.get("WC_BUDGET", 46000))  # request tokens in one call, over all its rows
ARENA = 58000  # never more than this in one call: past 59,904 tokens a rank the expert-parallel buffer regrows (crayon-pen round 1)
SEED = 20261207 + int(os.environ.get("WC_SEED_SHIFT") or 0)  # WC_SEED_SHIFT (2026-12-10): a repeat of a test with other draws (the competition wants a number measured three times)
END, NEVER, PAD = "<|end_message|>", "<|unused_200055|>", "<|endoftext|>"
REL = common.MODEL  # the Hub id; common.processor() loads it at the pinned revision
DUMMY = ("balloon", common.BALLOON)  # keeps a call alive when a rank has nothing to show
PICTURE_TOKENS = 169
# The rewrite form's stand-ins for a first try's record: the mid-sized draft the call plan counts with (the edit form's,
# with two notes of the renderer), and the dummy's.
TYPICAL_FIRST = dict(ops=common.BALLOON * 3, verdict="ok_lenient", why="281 brought into 1..256; left out: A step takes its command, then whole numbers.", reply="")
DUMMY_FIRST = dict(ops=DUMMY[1], verdict="ok", why=None, reply="")


def count(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def equalise(tok, build, rows):
    """One request per row, all the same number of tokens: `build(row, n)` is the request with n repeats of filler."""
    texts = [build(row, 0) for row in rows]
    lengths = [count(tok, text) for text in texts]
    target = max(lengths)
    for i, row in enumerate(rows):
        n = target - lengths[i]
        for _ in range(8):
            if n <= 0:
                break
            texts[i] = build(row, n)
            short = target - count(tok, texts[i])
            if short == 0:
                break
            n += short
        assert count(tok, texts[i]) == target, "filler could not match the request lengths"
    return texts


def chunks(rows, n):
    """`rows` in n consecutive parts of nearly equal size, none empty when there are at least n rows."""
    size, extra = divmod(len(rows), n)
    out, start = [], 0
    for i in range(n):
        stop = start + size + (1 if i < extra else 0)
        out.append(rows[start:stop])
        start = stop
    return out


def plan(rank, number):
    """(sampled rows, eval rows) of this rank: (thing, k) pairs."""
    sampled = [(thing, k) for thing in common.round_things(number, THINGS)[rank::2] for k in range(K)]
    tested = sum(common.test_things(), []) if PAINT else common.things()[1][:EVAL_THINGS]
    held = [(thing, k) for thing in tested[rank::2] for k in range(EVAL_K)]
    return sampled, held + ([] if PAINT else [(request, 0) for request in common.STYLE_REQUESTS[rank::2]])


def typical_review(proc, tok, thing):
    """A review request's size with a mid-sized draft: what the call plan is worked out from (the same on both ranks)."""
    if REWRITE:
        return count(tok, common.request(proc, WAY, thing, rewrite=TYPICAL_FIRST)) + PICTURE_TOKENS
    return count(tok, common.request(proc, WAY, thing, first=common.BALLOON * 3)) + PICTURE_TOKENS


def first_call_end(parts, first_length):
    """The plan's largest first-turn call when it ends, in tokens over all its rows: rows x (request + STEPS). `parts`
    are the rows of each rank and phase (both ranks', so that it is the same on both). This is the size known to fit
    the cards: what a rewrite call is held to (2026-12-10)."""
    return max((-(-len(rows) // -(-len(rows) * first_length // BUDGET)) * (first_length + STEPS) for rows in parts if rows), default=0)


def second_calls(rows, review_length, first_end):
    """The calls of the second turn for `rows` rows, from the plan alone (the same on both ranks). Edit form: by the
    request tokens of a call (BUDGET). Rewrite form (2026-12-10): a call runs STEPS steps like a first try, so it is
    also counted by its size when it ends, rows x (request + STEPS), against the largest first-turn call's."""
    calls = -(-rows * review_length // BUDGET)
    return max(calls, -(-rows * (review_length + STEPS) // first_end)) if REWRITE and first_end else calls


def balanced(rows, n, sizes):
    """The rewrite form's calls of a turn (2026-12-10): `rows`, sorted by request size (`sizes`, with the picture), in
    n consecutive parts with as many rows to a part as keep the largest call small when it ends, rows x (its longest
    request + STEPS), and its requests within ARENA. chunks()' equal parts put the longest requests together in the
    last call, past the first turn's size while the others have room, and the longest are the first tries that most
    need a rewrite (a reply cut off at STEPS is shown with up to common.REWRITE_SHOWN characters): they would be the
    rows left out. Never more than n parts (chunks() when even single rows do not fit ARENA); fewer are padded with
    empty parts, which make the dummy call, so a rank still makes n calls."""

    def cut(cap):
        out, start = [], 0
        for i, size in enumerate(sizes):
            if i > start and ((i + 1 - start) * (size + STEPS) > cap or (i + 1 - start) * size > ARENA):
                out.append(rows[start:i])
                start = i
        return out + [rows[start:]] if rows else out

    low, high = max(sizes, default=0) + STEPS, len(rows) * (max(sizes, default=0) + STEPS)
    while low < high:  # the smallest largest call that n parts allow
        middle = (low + high) // 2
        low, high = (low, middle) if len(cut(middle)) <= n else (middle + 1, high)
    parts = cut(low)
    return chunks(rows, n) if len(parts) > n else parts + [[] for _ in range(n - len(parts))]


def dry():
    from transformers import AutoProcessor

    proc = common.processor()
    tok = proc.tokenizer
    train, held = common.things()
    print("way", WAY, "|", len(train), "things to train on,", len(held), "held out; evaluated:", common.test_things() if ONE_TURN else held[:EVAL_THINGS])
    for rank in (0, 1):
        sampled, evaluated = plan(rank, 1)
        print(f"rank {rank}: {len(sampled)} sampled rows, {len(evaluated)} eval rows; first things {[t for t, _ in sampled[::K]][:6]}")
    sampled, _ = plan(0, 1)
    first_length = max(count(tok, common.request(proc, WAY, thing)) for thing, _ in sampled)
    review_length = 0 if ONE_TURN else typical_review(proc, tok, "cat")
    first_end = first_call_end([part for r in (0, 1) for part in plan(r, 1)], first_length)
    print("draft request", first_length, "tokens; typical review request", review_length, "; calls a turn:", -(-len(sampled) * first_length // BUDGET), "and", second_calls(len(sampled), review_length, first_end), "| steps", STEPS, SECOND_STEPS)
    _, evaluated = plan(0, 1)
    print("eval call:", len(evaluated), "requests,", -(-len(evaluated) * first_length // BUDGET), "call(s)")
    rows = sorted(sampled, key=lambda row: count(tok, common.request(proc, WAY, row[0])))
    for part in chunks(rows, -(-len(rows) * first_length // BUDGET)):
        texts = equalise(tok, lambda row, n: common.request(proc, WAY, row[0], filler=n), part)
        print("draft call:", len(texts), "requests of", {count(tok, t) for t in texts}, "tokens")
    if ONE_TURN:
        return
    if REWRITE:  # the plan of the second turn by phase, and one call with a painted, a repaired, a refused and a cut-off first try
        for phase, rows in zip(("sample", "eval"), plan(0, 1)):
            calls = second_calls(len(rows), review_length, first_end)
            most = -(-len(rows) // max(1, calls))
            print(f"rewrite calls, {phase}: {calls} of at most {most} rows; a typical call ends at {most * (review_length + STEPS)} tokens, the largest first-turn call at {first_end}; rows are left out of a call past {ARENA} request tokens or past that end")
        tried = [("dog", {**common.judge(WAY, common.tokens_of(WAY, common.PAINT_BALLOON), True), "reply": ""}), ("balloon", DUMMY_FIRST), ("alarm clock", TYPICAL_FIRST), ("crab", dict(ops=None, verdict="refused", why="A step takes its command, then whole numbers.", reply="ellipse vermilion 70 18 256 270 rx 90 ry 55\nstroke ink 4 80 12 230 310 256 325 282 310")), ("cat", dict(ops=None, verdict="cut_off", why=None, reply="wash ink 12 10 36 156 476 156 476 356\n" * 40))]
        texts = equalise(tok, lambda row, n: common.request(proc, WAY, row[0], rewrite=row[1], filler=n), tried)
        pictures = [[common.shown((common.paint(first["ops"]) if first["ops"] else common.blank()).image)] for _, first in tried]
        enc = proc(text=texts, images=pictures, return_tensors="pt", add_special_tokens=False)
        print("rewrite call:", tuple(enc["input_ids"].shape), "all real tokens:", bool(enc["attention_mask"].all()), "| counted as", count(tok, texts[0]) + PICTURE_TOKENS, "| steps", SECOND_STEPS)
        return
    second = [("dog", common.BALLOON), DUMMY, ("alarm clock", common.BALLOON * 2)]
    texts = equalise(tok, lambda row, n: common.request(proc, WAY, row[0], first=row[1], filler=n), second)
    pictures = [[common.shown(common.paint(ops).image)] for _, ops in second]
    enc = proc(text=texts, images=pictures, return_tensors="pt", add_special_tokens=False)
    print("review call:", tuple(enc["input_ids"].shape), "all real tokens:", bool(enc["attention_mask"].all()))


def run_model(trainer, model):
    import torch

    from halo.callbacks.generate_examples import _gradient_checkpointing_disabled
    from halo.models.introspection.unwrapping import unwrap_framework_wrappers
    from halo.runtime.collectives import barrier

    rank = int(os.environ.get("RANK", 0))
    number = int(os.environ["WC_ROUND"])
    out = os.environ["WC_OUT"]
    os.makedirs(os.path.join(out, "pictures"), exist_ok=True)
    started = time.time()

    def log(*parts):
        print(f"WC rank{rank} +{time.time() - started:6.0f}s", *parts, flush=True)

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
        torch.manual_seed(SEED + 100000 * number + 1000 * rank + calls)
        begun = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = m.generate(**enc, max_new_tokens=steps, eos_token_id=never, pad_token_id=pad, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=None)
        new = ids[:, enc["input_ids"].shape[1] :].tolist()
        seconds = time.time() - begun
        log(f"call {calls}: {len(new)} replies, request {enc['input_ids'].shape[1]} tokens, {len(new[0])} steps, {seconds:.0f} s, {seconds / max(1, len(new[0])):.3f} s a step")
        replies = []
        for row in new:
            ended = end in row
            row = row[: row.index(end)] if ended else row
            replies.append(dict(reply=tok.decode(row, skip_special_tokens=True), tokens=len(row), ended=ended))
        return replies

    def turns(phase, rows):
        """Both turns for the rows. The calls a turn are counted from the plan (the same on both ranks)."""
        if not rows:
            return
        n = -(-len(rows) * first_length // BUDGET)
        # Rewrite form (2026-12-10, review): the second turn's calls are counted from the larger of the two ranks' rows
        # of this phase, so that they agree also when the ranks' rows differ (an odd WC_THINGS or test set); balanced()
        # pads the rank with fewer rows with dummy calls. The first turn's count, and the other forms', is this rank's
        # own as before: it agrees whenever the rows do, as in every configured job.
        n_second = second_calls(max(len(plan(r, number)[("sample", "eval").index(phase)]) for r in (0, 1)) if REWRITE else len(rows), review_length, first_end)
        firsts = {}
        for part in chunks(sorted(rows, key=lambda row: count(tok, common.request(proc, WAY, row[0]))), n):
            texts = equalise(tok, lambda row, filler: common.request(proc, WAY, row[0], filler=filler), part)
            for row, reply in zip(part, generate(texts, STEPS)):
                firsts[row] = {**reply, **common.judge(WAY, reply["reply"], reply["ended"])}
        drawn = [row for row in rows if firsts[row]["painting"] is not None]
        log(f"{phase} drafts: {len(drawn)} of {len(rows)} accepted, {sum(firsts[row]['verdict'] == 'ok' for row in rows)} as written")
        seconds = {}
        # What the second request and its reading take of a first try: its operations, or in the rewrite form
        # (2026-12-10) its whole record, since a try the renderer could not paint is shown back too.
        shown = lambda row: (dict(rewrite=firsts[row]) if row else dict(rewrite=DUMMY_FIRST)) if REWRITE else dict(first=firsts[row]["ops"] if row else DUMMY[1])  # noqa: E731
        size = lambda row: count(tok, common.request(proc, WAY, row[0], **shown(row))) + PICTURE_TOKENS  # noqa: E731
        ordered = [] if ONE_TURN else sorted(rows if REWRITE else drawn, key=size)
        left_out = 0
        for part in [] if ONE_TURN else balanced(ordered, n_second, [size(row) for row in ordered]) if REWRITE else chunks(ordered, n_second):
            real = part or [None]  # a rank with nothing to show still makes the call
            # Rewrite form: the call runs STEPS steps, so it must also end no larger than the largest first-turn call.
            while len(real) > 1 and (len(real) * size(real[-1]) > ARENA or (REWRITE and len(real) * (size(real[-1]) + STEPS) > first_end)):
                real, left_out = real[:-1], left_out + 1  # the longest request sets the length of all: drop it
            texts = equalise(tok, lambda row, filler: common.request(proc, WAY, row[0] if row else DUMMY[0], filler=filler, **shown(row)), real)
            pictures = [[common.shown((common.paint(DUMMY[1]) if not row else firsts[row]["painting"] or common.blank()).image)] for row in real]  # a first try that painted nothing: the blank sheet (rewrite form)
            for row, reply in zip(real, generate(texts, SECOND_STEPS, pictures=pictures)):
                if row:
                    seconds[row] = {**reply, **common.judge(WAY, reply["reply"], reply["ended"], **shown(row))}
        verdicts = [s["verdict"] for s in seconds.values()]
        if REWRITE:
            rescued = sum(s["ops"] is not None and firsts[row]["ops"] is None for row, s in seconds.items())
            log(f"{phase} second looks (rewrite): {verdicts.count('keep')} keep, {verdicts.count('ok') + verdicts.count('ok_lenient')} painted again ({rescued} of them after a first try that painted nothing), {verdicts.count('refused')} refused, {verdicts.count('cut_off')} cut off, {left_out} not shown (call too large)")
        elif not ONE_TURN:
            log(f"{phase} reviews: {verdicts.count('keep')} keep, {verdicts.count('ok') + verdicts.count('ok_lenient')} edited, {verdicts.count('refused')} refused, {verdicts.count('cut_off')} cut off, {left_out} not shown (call too large)")
        keys = ("reply", "tokens", "ended", "verdict", "why", "ops", "answer")
        with open(os.path.join(out, f"rollouts.rank{rank}.jsonl"), "a") as f:
            for thing, k in rows:
                first, second = firsts[(thing, k)], seconds.get((thing, k))
                line = dict(phase="style" if thing in common.STYLE_REQUESTS else phase, way=WAY, thing=thing, ask=common.ask(thing), system=common.conversation(WAY, thing)[0]["content"] if PAINT else None, k=k, rank=rank, first={x: first[x] for x in keys}, second=None, picture=None)
                if first["painting"] is not None or REWRITE:  # rewrite form: every try has the picture it was shown with, the blank sheet when it painted nothing
                    name = "".join(c if c.isalnum() else "_" for c in thing)[:40]
                    line["picture"] = os.path.join(out, "pictures", f"{phase}-{name}-{rank}-{k}.png")
                    common.shown((first["painting"] or common.blank()).image).save(line["picture"])
                if second:
                    line["second"] = {x: second[x] for x in keys}
                    if REWRITE:
                        line["second"]["form"] = "rewrite"  # what scripts/round_select.py, things_page.py and judge_things.py tell the two forms apart by
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

    sampled, held = plan(rank, number)
    everything = [row for r in (0, 1) for part in plan(r, number) for row in part]  # both ranks' rows: the call counts must agree
    first_length = max(count(tok, common.request(proc, WAY, thing)) for thing in {thing for thing, _ in everything})
    review_length = 0 if ONE_TURN else typical_review(proc, tok, "cat")
    first_end = first_call_end([part for r in (0, 1) for part in plan(r, number)], first_length)  # both ranks' plans: the rewrite form's call counts must agree
    barrier()
    with _gradient_checkpointing_disabled(m), torch.no_grad():
        log(f"round {number} ({WAY}): {len(sampled)} sampled rows, {len(held)} eval rows, {STEPS} and {SECOND_STEPS} steps a call")
        turns("sample", sampled)
        turns("eval", held)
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
