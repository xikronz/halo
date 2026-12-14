"""The pen step, a third turn after the two painting turns, sampled with no training (the user, 2026-12-14: "can we
just add another layer and see how the round 20 model just does on this task? like add a third step", "definately
lets do the faster option"). The model sees its finished painting (the picture and its program) and writes at most
6 thin crayon pen lines (penlayer.py) to give it a mixed-media look.

Runs through Halo's trainer like scripts/look_sample.py (the same launch line, 2 GPUs, expert parallelism 2), with
  WC_PEN_LOOKS=<a look_sample.py shard folder: the paintings after the second look>
  WC_PEN_ORIGINALS=<a JSONL of the paintings the participant drew pen lines on: ctx, thing, number, ops (the program), hand (their traced pen lines), example>
  WC_PEN_COPIES=<a copy round's folder: every copy of a reference, as painted>   WC_PEN_FORMS=<plain,shown or plain>
  WC_PEN_J=<answers a painting a form, 4>   WC_PEN_J_ORIGINAL=<the same for the user's four, 8>
  WC_OUT=<folder>   WC_ADAPTER=<the adapter>   WC_ROUND=<a number of its own: the seed>
Two forms of the request, both on every painting: "plain" (the pen tool described in words) and "shown" (the same
and, as examples, the user's own pen lines on their four paintings, with those paintings' programs).
WC_DRY=1 python scripts/pen_sample.py: CPU only, prints the plan and one request of each form.
Results: <WC_OUT>/pens.rank<r>.jsonl, one line an answer (ctx, thing, form, j, reply, tokens, ended, verdict: ok |
partial | none, lines read, refused lines, painting and picture paths), pictures in <WC_OUT>/pictures.
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
sys.path.insert(0, HERE)
os.environ.setdefault("WC_WAY", "paint")
os.environ.setdefault("WC_SECOND_LOOK", "rewrite")
import round_sample as rs  # noqa: E402

import penlayer  # noqa: E402
import wclang  # noqa: E402

common = rs.common
J = int(os.environ.get("WC_PEN_J", 4))
J_ORIGINAL = int(os.environ.get("WC_PEN_J_ORIGINAL", 8))
STEPS = int(os.environ.get("WC_PEN_STEPS", 400))
END_CAP, MAX_ROWS = 64000, 48  # 2026-12-14: a call of 70 rows ending at 80,800 tokens fit, the next (about 84,000) ran out of memory
FORMS = tuple((os.environ.get("WC_PEN_FORMS") or "plain,shown").split(","))  # WC_PEN_FORMS=plain: the tool in words only

TOOL = (
    "You add crayon pen lines to a finished watercolor painting, for a mixed-media look: thin, dry lines drawn on top "
    "of the paint, the accents an illustrator adds with a crayon or a pen. The sheet is 512 by 512, the same as the "
    "painting program's: coordinates run from 0 to 511, x to the right and y down.\n"
    f"Write at most {penlayer.MAX_STROKES} lines, one stroke a line:\n"
    "pen pigment x y x y ...  a thin line through 2 to 12 points\n"
    "Pigments: " + " ".join(penlayer.PIGMENTS) + ".\n"
    "Pen lines are few and light. They can follow part of an edge, catch a highlight in white, add small rays around a "
    "light, a few hatch lines on a shaded side, or a little mark of texture or movement. The painting is finished: write pen lines only, never stroke, wash, ellipse, wet or dry. Answer with the pen lines only."
)


def examples():
    """The user's pen lines on their four paintings, as the "shown" form's examples."""
    out = []
    for c in originals():
        if c.get("hand"):
            out.append(f"A watercolor of {c['thing']}, painted by this program:\n{wclang.write(c['ops'])}\nPen lines a person added to it:\n{c['hand'].strip()}")
    return "\n\nExamples:\n\n" + "\n\n".join(out) if out else ""


def originals():
    path = os.environ.get("WC_PEN_ORIGINALS")
    return [json.loads(line) for line in open(path)] if path and os.path.exists(path) else []


def paintings():
    """(ctx, thing, ops, number of answers a form, where it came from): round 20's paintings after the second look,
    then the user's four."""
    out = []
    looks = os.environ.get("WC_PEN_LOOKS")
    for path in sorted(glob.glob(os.path.join(looks, "looks.rank*.jsonl"))) if looks else []:
        for line in open(path):
            r = json.loads(line)
            second, first = r["second"], r["first"]
            ops = second.get("ops") if second.get("verdict") in ("ok", "ok_lenient", "keep") and second.get("ops") else first.get("ops")
            if ops:
                out.append(dict(ctx=r["ctx"], thing=r["thing"], ask=r["ask"], ops=ops, j=J, kept=second.get("verdict") == "keep", came="r20 test after the second look"))
    for c in originals():
        out.append(dict(ctx=c["ctx"], thing=c["thing"], ask=None, ops=c["ops"], j=J_ORIGINAL, kept=None, came=f"the user's +4 painting #{c['number']}"))
    copies = os.environ.get("WC_PEN_COPIES")  # a copy round's folder (scripts/copy_sample.py): each copy of a reference, as painted
    for path in sorted(glob.glob(os.path.join(copies, "rollouts.rank*.jsonl"))) if copies else []:
        for line in open(path):
            r = json.loads(line)
            if (r.get("first") or {}).get("ops"):
                out.append(dict(ctx=f"{r['ref']}#{r['k']}", thing=r["thing"], ask=None, ops=r["first"]["ops"], j=J, kept=None, came="a copy of the reference " + r["ref"]))
    out.sort(key=lambda c: c["ctx"])
    return out


def conversation(c, form, filler=0):
    system = common.FILLER * filler + TOOL + (EXAMPLES if form == "shown" else "")
    words = f"Your watercolor of {c['thing']}" + (f" (asked: {c['ask']})" if c.get("ask") else "") + f", painted by this program:\n{wclang.write(c['ops'])}\nThe picture it painted:"
    return [{"role": "system", "content": system}, {"role": "user", "content": [{"type": "text", "text": words}, {"type": "image"}, {"type": "text", "text": f"Add at most {penlayer.MAX_STROKES} crayon pen lines."}]}]


def text_of(proc, c, form, filler=0):
    from halo.data.vlm_render import render_vlm_text

    return render_vlm_text(proc, conversation(c, form, filler), reasoning_effort="none") + "<|message_model|><|content_text|>"


def read(reply):
    """(strokes, refused lines): every line read on its own; the first MAX_STROKES good lines are kept."""
    strokes, refused = [], []
    for raw in wclang.body(reply).splitlines():
        if not raw.strip():
            continue
        try:
            strokes += penlayer.parse(raw)
        except penlayer.PenError as error:
            refused.append(f"{raw.strip()[:80]} ({error})")
    return strokes[: penlayer.MAX_STROKES], refused, len(strokes)


def fits(count, size):
    return count <= MAX_ROWS and count * (size + STEPS) <= END_CAP and count * size <= rs.ARENA


def plan(proc, tok):
    """{rank: [[(painting, form, j), ...] a call]}: rows dealt to the ranks in order of request size, packed while a
    call fits, both ranks with the same number of calls (an empty call is padded with a dummy)."""
    rows = []
    for c in paintings():
        for form in FORMS:
            size = rs.count(tok, text_of(proc, c, form)) + rs.PICTURE_TOKENS
            rows += [(size, c["ctx"], form, j, c) for j in range(c["j"])]
    rows.sort(key=lambda row: row[:4])
    calls = {}
    for rank in (0, 1):
        mine, out, part, top = rows[rank::2], [], [], 0
        for size, _, form, j, c in mine:
            if part and not fits(len(part) + 1, max(top, size)):
                out.append(part)
                part, top = [], 0
            part.append((c, form, j))
            top = max(top, size)
        calls[rank] = out + ([part] if part else [])
    n = max(len(calls[0]), len(calls[1]))
    for rank in (0, 1):
        calls[rank] += [[] for _ in range(n - len(calls[rank]))]
    return calls, n


def dry():
    from transformers import AutoProcessor

    proc = common.processor()  # the Hub id at the pinned revision
    tok = proc.tokenizer
    calls, n = plan(proc, tok)
    ps = paintings()
    print(len(ps), "paintings,", sum(c["j"] for c in ps) * len(FORMS), "answers;", n, "calls a rank of", STEPS, "steps:", {rank: [len(part) for part in calls[rank]] for rank in calls})
    for form in FORMS:
        c = ps[0]
        text = text_of(proc, c, form)
        print(f"--- {form} ({rs.count(tok, text)} tokens + picture) ---\n{text[-3000:]}")
    for reply in ("pen white 200 210 230 200\npen indigo 100 100 120 140 150 160\nsorry\npen gold 1 2 3 4", "nothing"):
        strokes, refused, total = read(reply)
        print(len(strokes), "read,", refused)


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
    end, never, pad = (tok.convert_tokens_to_ids(x) for x in (rs.END, rs.NEVER, rs.PAD))
    calls_made = 0

    def generate(texts, pictures):
        nonlocal calls_made
        calls_made += 1
        enc = proc(text=texts, images=pictures, return_tensors="pt", add_special_tokens=False)
        assert bool(enc["attention_mask"].all()), "requests of different lengths in one call"
        enc = {k: v.to(m.device) for k, v in enc.items()}
        torch.manual_seed(rs.SEED + 100000 * number + 1000 * rank + calls_made)
        begun = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = m.generate(**enc, max_new_tokens=STEPS, eos_token_id=never, pad_token_id=pad, do_sample=True, temperature=rs.TEMPERATURE, top_p=rs.TOP_P, top_k=None)
        new = ids[:, enc["input_ids"].shape[1] :].tolist()
        log(f"call {calls_made}: {len(new)} replies, request {enc['input_ids'].shape[1]} tokens, {time.time() - begun:.0f} s")
        replies = []
        for row in new:
            ended = end in row
            row = row[: row.index(end)] if ended else row
            replies.append(dict(reply=tok.decode(row, skip_special_tokens=True), tokens=len(row), ended=ended))
        return replies

    calls, n = plan(proc, tok)
    name = lambda c: "".join(ch if ch.isalnum() else "_" for ch in c["ctx"])[:48]  # noqa: E731
    painted = {}

    def painting_of(c):
        if c["ctx"] not in painted:
            image = common.paint(c["ops"]).image
            path = os.path.join(out, "pictures", f"painting-{name(c)}.png")
            if rank == 0 or not os.path.exists(path):
                image.convert("RGB").save(path)
            painted[c["ctx"]] = (image, common.shown(image), path)
        return painted[c["ctx"]]

    barrier()
    counts = {}
    with _gradient_checkpointing_disabled(m), torch.no_grad():
        log(f"pen step: {sum(len(part) for part in calls[rank])} answers in {n} calls of {STEPS} steps")
        for part in calls[rank]:
            if part:
                texts = rs.equalise(tok, lambda row, filler: text_of(proc, row[0], row[1], filler=filler), part)
                pictures = [[painting_of(c)[1]] for c, _, _ in part]
            else:
                texts = [common.request(proc, "paint", rs.DUMMY[0], rewrite=rs.DUMMY_FIRST)]
                pictures = [[common.shown(common.paint(rs.DUMMY[1]).image)]]
            replies = generate(texts, pictures)
            if not part:
                continue
            with open(os.path.join(out, f"pens.rank{rank}.jsonl"), "a") as f:
                for (c, form, j), reply in zip(part, replies):
                    strokes, refused, total = read(reply["reply"])
                    verdict = "none" if not strokes else "partial" if refused or total > penlayer.MAX_STROKES else "ok"
                    counts[f"{form} {verdict}"] = counts.get(f"{form} {verdict}", 0) + 1
                    image, _, painting_path = painting_of(c)
                    picture = None
                    if strokes:
                        picture = os.path.join(out, "pictures", f"pen-{name(c)}-{form}-{j}.png")
                        penlayer.draw(image, strokes).save(picture)
                    f.write(json.dumps(dict(ctx=c["ctx"], thing=c["thing"], came=c["came"], kept=c["kept"], form=form, j=j, rank=rank, **reply, verdict=verdict, lines=penlayer.write(strokes), read=len(strokes), written=total, refused=refused, painting=painting_path, picture=picture), ensure_ascii=False) + "\n")
        log("pen answers:", json.dumps(counts, sort_keys=True))
    log("done")
    barrier()


EXAMPLES = examples()

if __name__ == "__main__":
    if os.environ.get("WC_DRY"):
        dry()
    else:
        rs.run_model = run_model
        rs.main()
