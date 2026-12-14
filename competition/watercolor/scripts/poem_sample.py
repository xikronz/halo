"""The sampling step of a page, on 2 GPUs (expert parallelism 2): from each ask the model picks the page's card,
writes the poem, and paints the things. What is asked and how replies are read is in harness.py; this file runs
the requests the way scripts/round_sample.py does.

Runs through Halo's trainer like round_sample.py:
  python -m torch.distributed.run --nproc_per_node=2 ... poem_sample.py <an Inkling 2 Small SFT config> \
      --output_dir=<scratch> --eval_on_start=false --save_strategy=no
  with WC_OUT=<run folder>, WC_ASK="haiku about summer pears, youth and rural living" (or WC_ASKS=<a file, one
  ask a line>), WC_ADAPTER=<the painting adapter> and WC_RUN=<a name no earlier run in WC_OUT had>.
No training step runs. WC_DRY=1 python poem_sample.py: CPU only, builds the requests with the processor and
prints their sizes. WC_FAKE=1 python poem_sample.py: CPU only, the whole run with scripts/fake_poet.py standing in
for the model (start it once for each rank, with RANK and WORLD_SIZE set).

Order of the calls (jobs/job_poem.sh has the settings):
  card    harness.N_CARD cards an ask                                 the model as released
  view    a fuller request for each thing nobody has described        (only when a card names such a thing)
  poem    harness.N_POEM poems an ask
  mend    drafts off their form, shown back and written again         (up to harness.MEND_ROUNDS calls, only when an
                                                                       ask has too few poems that hold the form exactly)
  copy    the tries of things that have a reference painting          WC_COPY_ADAPTER, or WC_ADAPTER
  again   one more round of them for a thing with too few painted     (only when there is such a thing)
  paint   the tries of the other things                               WC_ADAPTER
  again   one more round of them for a thing with too few painted     (only when there is such a thing)
The text calls come first because a restored adapter stays on the model and the tuned adapters do not write prose.

A call runs a fixed number of steps on both ranks with early stopping off, and each rank must make the same calls.
Every stage's rows are known to both ranks; each generates its own half (rows[rank::ranks]) and then the ranks
exchange their replies through files in WC_OUT/sync (`agree`), so that both read the same replies and decide the
same next stage: which things are painted, whether a mending call runs. After each decision the ranks compare a
digest of their state and stop if they differ. Requests in one call are made the same number of tokens with filler
at the start of the system message; the number of calls of a stage is worked out from all its rows.
A call takes about 0.75 s a step whatever its rows (640 steps: 8 to 9 minutes; a text call: about a minute), so
nearly all of a page's time goes to the painting calls.
Result: WC_OUT/episodes.jsonl, one line an ask: the card, the things and every try, the poem candidates.
"""

import gc
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)
sys.path.append(os.path.join(HERE, "scripts"))
os.environ.setdefault("WC_LIGHT_FIRST", "1")  # the system prompt stage 3b's rounds trained with (runs/stage3b/main5: "views light")
import common  # noqa: E402
import harness  # noqa: E402
from round_sample import ARENA, END, NEVER, PAD, PICTURE_TOKENS, REL, chunks, count, equalise  # noqa: E402

STEPS = int(os.environ.get("WC_STEPS") or 640)  # steps of a painting call, as the tests of the adapters ran
TEMPERATURE = float(os.environ.get("WC_TEMPERATURE") or 1.0)
TOP_P = float(os.environ.get("WC_TOP_P") or 1.0)
COPY_TOP_P = float(os.environ.get("WC_COPY_TOP_P") or TOP_P)  # the copy calls' own top_p (jobs/job_copy_check.sh sampled copies at 0.99)
TEXT_TEMPERATURE = float(os.environ.get("WC_TEXT_TEMPERATURE") or 1.0)
TEXT_TOP_P = float(os.environ.get("WC_TEXT_TOP_P") or 0.95)  # leaves out the far tail of a token's distribution: at top_p 1.0 about one token in 2,000 was a random word from it (scripts/copy_sample.py's note)
BUDGET = int(os.environ.get("WC_BUDGET") or 44000)  # request tokens in one call, over all its rows
SEED = int(os.environ.get("WC_SEED") or 20261210)
RUN = os.environ.get("WC_RUN") or f"p{os.getppid()}"
WAIT = float(os.environ.get("WC_SYNC_WAIT") or 1800)  # seconds a rank waits for the other's replies before it gives up
PAINT, TEXT = dict(temperature=TEMPERATURE, top_p=TOP_P), dict(temperature=TEXT_TEMPERATURE, top_p=TEXT_TOP_P)
COPY = dict(PAINT, top_p=COPY_TOP_P)


def asks():
    if os.environ.get("WC_ASKS"):
        found = [line.strip() for line in open(os.environ["WC_ASKS"]) if line.strip() and not line.startswith("#")]
        if not found:
            raise SystemExit(f"WC_ASKS: no ask in {os.environ['WC_ASKS']}")
        return found
    if os.environ.get("WC_ASK", "").strip():
        return [os.environ["WC_ASK"].strip()]
    raise SystemExit("WC_ASK or WC_ASKS: what the page is asked for")


def key_of(*parts):
    return json.dumps(list(parts))


class Stages:
    """The run of all stages on one rank. `io` gives what differs between the GPUs and the stand-in:
    rank, ranks, out, tok, render(messages) -> the text the model continues, generate(texts, steps, pictures,
    temperature, top_p) -> replies, restore(adapter), picture(path) -> the reference as the model is shown it, log."""

    def __init__(self, io):
        self.io = io
        self.sync = os.path.join(io.out, "sync")
        self.agreed = 0  # exchanges so far: part of an exchange's file name, so that no two share one
        os.makedirs(self.sync, exist_ok=True)
        old = []  # an earlier run's files under this name: this rank's own (a rank writes only its own files), and any rank's after the first exchange (no rank writes its second file before every rank has written its first)
        for name in os.listdir(self.sync):
            number, _, tag = name[len(RUN) + 1 :].partition("-")  # "001" and "start.rank0.json": a tag begins with a letter, so "run7-12-001-start.rank0.json" is no file of a run named run7
            if name.startswith(f"{RUN}-") and number.isdecimal() and tag[:1].isalpha() and (name.endswith(f".rank{io.rank}.json") or (int(number) > 1 and name.endswith(".json"))):
                old.append(name)
        if old and io.ranks > 1:  # the ranks would read them as this run's
            raise RuntimeError(f"rank {io.rank}: {len(old)} exchange files of run {RUN} are already in {self.sync}: give WC_RUN a name no earlier run in WC_OUT had")

    def agree(self, tag, value):
        """Every rank's `value` for `tag`, in rank order: this rank writes its own and waits for the others'."""
        io = self.io
        self.agreed += 1
        tag = f"{self.agreed:03d}-{tag}"
        mine = os.path.join(self.sync, f"{RUN}-{tag}.rank{io.rank}.json")
        with open(mine + ".tmp", "w") as f:
            json.dump(value, f, ensure_ascii=False)
        os.replace(mine + ".tmp", mine)
        out, begun = [], time.time()
        for rank in range(io.ranks):
            path = os.path.join(self.sync, f"{RUN}-{tag}.rank{rank}.json")
            while not os.path.exists(path):
                if time.time() - begun > WAIT:
                    raise RuntimeError(f"rank {io.rank}: no {tag} from rank {rank} after {WAIT:.0f} s ({path})")
                time.sleep(0.2)
            out.append(json.load(open(path)))
        return out

    def same(self, tag, episodes):
        """Stop if the ranks do not hold the same state: their next calls would differ."""
        digest = hashlib.sha1(json.dumps(episodes, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        seen = self.agree("state-" + tag, digest)
        if len(set(seen)) != 1:
            raise RuntimeError(f"the ranks decided differently after {tag}: {seen}")

    def stage(self, tag, rows, steps, build, sampling, picture=None, finish=None):
        """One stage: `rows` are all its rows (every rank's), each with a "key". `build(row, filler)` is a row's
        request (row None: the stand-in request of a rank with nothing to ask), `picture(row)` its picture.
        Returns key -> reply for all rows, the other ranks' too. `finish(row, reply)` is applied before the
        exchange. The calls are counted from all the rows, so every rank makes as many."""
        io = self.io
        extra = PICTURE_TOKENS if picture else 0
        size = {row["key"]: count(io.tok, build(row, 0)) + extra for row in rows}
        most = max(len(rows[rank :: io.ranks]) for rank in range(io.ranks))
        n = max(1, -(-most * max(size.values()) // BUDGET))
        mine = sorted(rows[io.rank :: io.ranks], key=lambda row: size[row["key"]])
        out, left_out = {}, 0
        for part in chunks(mine, n):
            real = part or [None]  # a rank with nothing to ask still makes the call
            while len(real) > 1 and len(real) * size[real[-1]["key"]] > ARENA:
                real, left_out = real[:-1], left_out + 1  # the longest request sets the length of all: drop it
            texts = equalise(io.tok, build, real)
            pictures = [[picture(row)] for row in real] if picture else None
            for row, reply in zip(real, io.generate(texts, steps, pictures, **sampling)):
                if row:
                    out[row["key"]] = finish(row, reply) if finish else reply
        io.log(f"{tag}: {len(out)} of {len(rows)} rows here, {n} call(s) of {steps} steps{f', {left_out} left out (call too large)' if left_out else ''}")
        merged = {}
        for part in self.agree(tag, out):
            merged.update(part)
        return merged

    def run(self):
        io = self.io
        date = self.agree("start", dict(date=os.environ.get("WC_DATE") or time.strftime("%Y.%m.%d"), asks=asks()))[0]  # rank 0's clock
        episodes = harness.start(date["asks"], SEED, date["date"])
        ended = lambda reply: "" if not reply else reply["reply"] if reply.get("ended") else reply["reply"].rpartition("\n")[0]  # noqa: E731  a reply cut off at its last step is read without its unfinished last line
        by = {episode["n"]: episode for episode in episodes}

        # the card: the kind of page and what is painted
        rows = [dict(key=key_of(e["n"], j), n=e["n"], j=j) for e in episodes for j in range(harness.N_CARD)]
        build = lambda row, filler: io.render(harness.card_messages(by[row["n"]]["ask"], by[row["n"]]["seed"] + row["j"], filler) if row else harness.card_messages(harness.DUMMY_ASK, 0, filler))  # noqa: E731
        replies = self.stage("card", rows, harness.STEPS["card"], build, TEXT)
        for e in episodes:
            sampled = [replies.get(key_of(e["n"], j)) for j in range(harness.N_CARD)]
            card = harness.settle_card(e, [reply["reply"] if reply and reply.get("ended") else "" for reply in sampled])
            if card["source"] is None:  # no whole reply holds a card: the cut-off replies are read too. One of them may have lost its last things, so a whole reply's card is taken first
                card = harness.settle_card(e, [ended(reply) for reply in sampled])
            harness.settle_things(e)
            io.log(f"ask {e['n']} ({e['form']}): {common.a(card['kind'])} page of {', '.join(card['things'])} | {', '.join(t['source'] for t in e['things'])}")
        self.same("card", episodes)

        # a fuller request for the things nobody has described
        rows = [dict(key=key_of(e["n"], t, j), n=e["n"], t=t, j=j) for e in episodes for t, thing in enumerate(e["things"]) if thing["source"] == "new" for j in range(harness.N_VIEW)]
        replies = {}
        if rows:
            build = lambda row, filler: io.render(harness.view_messages(by[row["n"]]["things"][row["t"]]["name"] if row else "balloon", filler))  # noqa: E731
            replies = self.stage("view", rows, harness.STEPS["view"], build, TEXT)
        for e in episodes:
            harness.settle_views(e, {t: [ended(replies.get(key_of(e["n"], t, j))) for j in range(harness.N_VIEW)] for t, thing in enumerate(e["things"]) if thing["source"] == "new"})
        self.same("view", episodes)

        # the poem: candidates, then the ones off their form shown back
        steps = max(harness.STEPS["poem"][e["form"]] for e in episodes)
        rows = [dict(key=key_of(e["n"], j), n=e["n"], j=j) for e in episodes for j in range(harness.N_POEM)]
        build = lambda row, filler: io.render(harness.poem_messages(by[row["n"]] if row else dict(about="a red balloon", form="haiku", things=[]), filler))  # noqa: E731
        replies = self.stage("poem", rows, steps, build, TEXT)
        for e in episodes:
            harness.add_poems(e, [replies.get(key_of(e["n"], j)) or dict(reply="", ended=False) for j in range(harness.N_POEM)])
        for round_ in range(1, harness.MEND_ROUNDS + 1):
            drafts = {e["n"]: harness.to_mend(e) for e in episodes}
            rows = [dict(key=key_of(n, draft["id"], j), n=n, draft=draft, j=j) for n in sorted(drafts) for draft in drafts[n] for j in range(harness.MEND_N)]
            if not rows:
                break
            build = lambda row, filler: io.render(harness.mend_messages(by[row["n"]], row["draft"], filler) if row else harness.poem_messages(dict(about="a red balloon", form="haiku", things=[]), filler))  # noqa: E731
            replies = self.stage(f"mend{round_}", rows, steps, build, TEXT)
            for e in episodes:
                mine = [row for row in rows if row["n"] == e["n"]]
                harness.add_poems(e, [replies.get(row["key"]) or dict(reply="", ended=False) for row in mine], round_=round_, parents=[row["draft"]["id"] for row in mine])
        for e in episodes:
            io.log(f"ask {e['n']}: {len(e['poems'])} poems read, {sum(c['ok'] for c in e['poems'])} hold the form, {len(harness.exact(e))} exactly")
        self.same("poem", episodes)
        self.write(episodes, "episodes.text.jsonl")  # the text of the run, should the painting fail

        # the paintings
        painter = os.environ.get("WC_ADAPTER") or None
        copier = os.environ.get("WC_COPY_ADAPTER") or painter

        def judged(row, reply):
            try:
                verdict = common.judge("paint", reply["reply"], reply["ended"], salvage=row["ask"]["form"] == "copy")
            except Exception as error:  # noqa: BLE001  the reader or the renderer failed on this reply: the try is recorded as refused and the run goes on
                io.log(f"try {row['key']} could not be judged: {type(error).__name__}: {error}")
                verdict = dict(verdict="refused", why=f"{type(error).__name__}: {error}", ops=None, painting=None)
            return dict(k=row["k"], **row["ask"], reply=reply["reply"], tokens=reply["tokens"], ended=reply["ended"], verdict=verdict["verdict"], why=verdict["why"], ops=verdict["ops"], coverage=verdict["painting"].coverage if verdict["painting"] is not None else None)

        def paint(form, tag, wanted):
            """One stage of painting: the tries `wanted` ((ask, thing) -> their numbers), all asked in `form`."""
            rows = [dict(key=key_of(n, t, k), n=n, t=t, k=k, ask=by[n]["things"][t]["asks"][k]) for (n, t), ks in wanted.items() for k in ks]
            if not rows:
                return 0
            if form == "copy":
                shown = {ref["name"]: ref["shown"] for refs in harness.known()["refs"].values() for ref in refs}
                first = min(shown)
                build = lambda row, filler: io.render(common.copy_conversation(filler=filler, caption=row["ask"]["caption"] if row else "a pear"))  # noqa: E731
                results = self.stage(tag, rows, STEPS, build, COPY, picture=lambda row: io.picture(shown[row["ask"]["ref"] if row else first]), finish=judged)
            else:
                build = lambda row, filler: io.render(common.conversation("paint", row["ask"]["ask"] if row else "balloon", filler=filler))  # noqa: E731
                results = self.stage(tag, rows, STEPS, build, PAINT, finish=judged)
            for row in rows:
                if row["key"] in results:
                    by[row["n"]]["things"][row["t"]]["tries"].append(results[row["key"]])
            return len(rows)

        def of_form(form):
            return [(e["n"], t, thing) for e in episodes for t, thing in enumerate(e["things"]) if thing["asks"] and thing["asks"][0]["form"] == form]

        for form, adapter in (("copy", copier), ("view", painter)):
            if not of_form(form):
                continue
            io.restore(adapter)
            paint(form, "paint-" + form, {(n, t): range(len(thing["asks"])) for n, t, thing in of_form(form)})
            self.same("paint-" + form, episodes)
            more = {}
            for n, t, thing in of_form(form):  # one more round of tries for a thing with too few painted
                if sum(bool(try_["ops"]) for try_ in thing["tries"]) < harness.FEW:
                    first = len(thing["asks"])
                    thing["asks"] += thing["asks"][:first]
                    more[(n, t)] = range(first, 2 * first)
            if paint(form, "paint-" + form + "-again", more):
                self.same("paint-" + form + "-again", episodes)
        for e in episodes:
            io.log(f"ask {e['n']}: " + "; ".join(f"{thing['name']} {sum(bool(try_['ops']) for try_ in thing['tries'])} of {len(thing['tries'])} painted" for thing in e["things"]))
        self.write(episodes, "episodes.jsonl")
        return episodes

    def write(self, episodes, name):
        if self.io.rank == 0:
            with open(os.path.join(self.io.out, name + ".tmp"), "w") as f:
                for episode in episodes:
                    f.write(json.dumps(episode, ensure_ascii=False) + "\n")
            os.replace(os.path.join(self.io.out, name + ".tmp"), os.path.join(self.io.out, name))


class IO:
    pass


def run_model(trainer, model):
    import torch
    from PIL import Image

    from halo.callbacks.generate_examples import _gradient_checkpointing_disabled
    from halo.data.vlm_render import render_vlm_text
    from halo.models.introspection.unwrapping import unwrap_framework_wrappers
    from halo.runtime.collectives import barrier

    io = IO()
    io.rank = int(os.environ.get("RANK", 0))
    io.ranks = int(os.environ.get("WORLD_SIZE") or 2)
    io.out = os.environ["WC_OUT"]
    os.makedirs(io.out, exist_ok=True)
    started = time.time()

    def log(*parts):
        print(f"WC rank{io.rank} +{time.time() - started:6.0f}s", *parts, flush=True)

    io.log = log
    m = unwrap_framework_wrappers(model)
    m.eval()
    proc = trainer.processing_class
    io.tok = getattr(proc, "tokenizer", proc)
    end, never, pad = (io.tok.convert_tokens_to_ids(x) for x in (END, NEVER, PAD))
    io.render = lambda messages: render_vlm_text(proc, messages, reasoning_effort="none") + "<|message_model|><|content_text|>"
    io.picture = lambda path: Image.open(path).convert("RGB")
    calls = 0
    restored = [None]

    def restore(adapter):
        """The adapter the next calls paint with. None: the model as it is (released, when nothing was restored)."""
        if not adapter or adapter == restored[0]:
            return
        from halo.checkpoint.parallel.adapters import restore_adapters

        found = restore_adapters(adapter, trainer.model, is_cp_mode=False)
        if found is None:
            raise RuntimeError(f"no adapter found at {adapter}")
        restored[0] = adapter
        log("adapter restored from", found)

    io.restore = restore

    def generate(texts, steps, pictures=None, temperature=1.0, top_p=1.0):
        """One sampled reply per request, `steps` steps whatever is written."""
        nonlocal calls
        calls += 1
        enc = proc(text=texts, images=pictures, return_tensors="pt", add_special_tokens=False)
        assert bool(enc["attention_mask"].all()), "requests of different lengths in one call"
        enc = {k: v.to(m.device) for k, v in enc.items()}
        gc.collect()  # as scripts/copy_sample.py, where memory cached in pieces too small to use made a call fail
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated() / 2**30
        torch.manual_seed(SEED + 1000 * io.rank + calls)
        begun = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = m.generate(**enc, max_new_tokens=steps, eos_token_id=never, pad_token_id=pad, do_sample=True, temperature=temperature, top_p=top_p, top_k=None)
        new = ids[:, enc["input_ids"].shape[1] :].tolist()
        seconds = time.time() - begun
        log(f"call {calls}: {len(new)} replies, request {enc['input_ids'].shape[1]} tokens, {len(new[0])} steps, {seconds:.0f} s, {seconds / max(1, len(new[0])):.3f} s a step, memory {before:.0f} GiB before, peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
        del ids, enc
        replies = []
        for row in new:
            ended = end in row
            row = row[: row.index(end)] if ended else row
            replies.append(dict(reply=io.tok.decode(row, skip_special_tokens=True), tokens=len(row), ended=ended))
        return replies

    io.generate = generate
    if os.environ.get("WC_TEXT_ADAPTER"):  # off by default: the text stages are the released model's
        restore(os.environ["WC_TEXT_ADAPTER"])
    barrier()
    with _gradient_checkpointing_disabled(m), torch.no_grad():
        log(f"run {RUN}: painting at temperature {TEMPERATURE}, top_p {TOP_P} (copies: top_p {COPY_TOP_P}), {STEPS} steps; text at temperature {TEXT_TEMPERATURE}, top_p {TEXT_TOP_P}")
        Stages(io).run()
    log("done")
    barrier()


def fake():
    """CPU only: the whole run with scripts/fake_poet.py in the model's place."""
    asks()  # stops here when nothing is asked
    import fake_poet

    io = IO()
    io.rank, io.ranks, io.out = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE") or 1), os.environ["WC_OUT"]
    os.makedirs(io.out, exist_ok=True)
    io.log = lambda *parts: print(f"WC rank{io.rank}", *parts, flush=True)
    io.tok = fake_poet.Tokens()
    io.render = fake_poet.render
    io.picture = lambda path: path
    io.restore = lambda adapter: io.log("adapter:", adapter)
    io.generate = lambda texts, steps, pictures=None, temperature=1.0, top_p=1.0: fake_poet.generate(texts, steps, pictures, SEED + 1000 * io.rank)
    Stages(io).run()
    io.log("done")


def dry():
    """CPU only: the card, view, poem and painting requests built with the processor (no mending request), for the
    first ask and a card it might get."""
    first = asks()[:1]  # stops here when nothing is asked
    from transformers import AutoProcessor

    from halo.data.vlm_render import render_vlm_text

    proc = common.processor()  # the Hub id at the pinned revision
    tok = proc.tokenizer
    render = lambda messages: render_vlm_text(proc, messages, reasoning_effort="none") + "<|message_model|><|content_text|>"  # noqa: E731
    episode = harness.start(first, SEED, time.strftime("%Y.%m.%d"))[0]
    print("ask:", episode["ask"], "| form:", episode["form"], "| about:", episode["about"])
    print("card request:", count(tok, render(harness.card_messages(episode["ask"], episode["seed"]))), "tokens,", harness.N_CARD, "an ask,", harness.STEPS["card"], "steps")
    harness.settle_card(episode, ["page specimen\npaint pear\npaint ribbon bow\npaint guava\npaper speckle\nmarks date number dots"])
    harness.settle_things(episode)
    print("things:", [(thing["name"], thing["source"]) for thing in episode["things"]])
    print("view request:", count(tok, render(harness.view_messages("guava"))), "tokens,", harness.N_VIEW, "a thing,", harness.STEPS["view"], "steps")
    harness.settle_views(episode, {t: ["a green round guava seen from the side, a short brown stem on top and a pale highlight"] for t, thing in enumerate(episode["things"]) if thing["source"] == "new"})
    print("poem request:", count(tok, render(harness.poem_messages(episode))), "tokens,", harness.N_POEM, "an ask,", harness.STEPS["poem"][episode["form"]], "steps")
    for thing in episode["things"]:
        ask = thing["asks"][0]
        if ask["form"] == "copy":
            texts = equalise(tok, lambda row, filler: render(common.copy_conversation(filler=filler, caption=row)), [ask["caption"], "a pear"])
            enc = proc(text=texts, images=[[common.shown(common.paint(common.PAINT_BALLOON).image)]] * 2, return_tensors="pt", add_special_tokens=False)
            print(f"{thing['name']}: copy request", tuple(enc["input_ids"].shape), "all real tokens:", bool(enc["attention_mask"].all()), "|", len(thing["asks"]), "tries,", STEPS, "steps")
        else:
            print(f"{thing['name']}: paint request", count(tok, render(common.conversation("paint", ask["ask"]))), "tokens |", ask["ask"], "|", len(thing["asks"]), "tries,", STEPS, "steps")


def main():
    asks()  # stops here, before the model is loaded, when nothing is asked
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
    dry() if os.environ.get("WC_DRY") else fake() if os.environ.get("WC_FAKE") else main()
