"""The selection step of a round: score every painting, keep the winners, and build the rows the model trains on.

    python scripts/round_select.py <round number>      (from the watercolor folder; reads runs/r<n>/rollouts.rank*.jsonl)

WC_SERIES names the run folders (default "r": runs/r<n>). The one-turn watercolor rounds are series "p": there every
painting is a draft, only `first` rows are kept (the best WC_BEST programs of a thing, default 2), and the reference
rows are the tracings' `first` rows (refs_rows/paint). Its test is common.test_things(): summary parts `test_motifs`
(reference-style things) and `test_new` (held-out QuickDraw things), sheets sheet-test-motifs.png and sheet-test-new.png.

Scoring is reward.py (the same for a draft and a reviewed painting). A two-turn painting's final reward is its
reviewed painting's, or its draft's when the review said keep, or 0 when the review was not a usable answer (its
draft's in the rewrite form, below).

Rows kept for training, per thing asked (threshold T = the larger of 0.25 and the median reward of the round's
accepted paintings):
  first    "Paint a <thing>." -> the best two programs of the thing from either turn, each at least T
  improve  a draft and its picture -> the model's own edits, when the result scored at least 0.05 more and at least
           0.6 T (the two largest gains)
  keep     a draft and its picture -> keep, for a draft at least T that is the thing's best draft
There are never more `keep` rows than `improve` rows plus two.
The rewrite form of the second look (scripts/round_sample.py WC_SECOND_LOOK=rewrite, 2026-12-10; the rows' second.form):
`improve` and `keep` rows are rewrite requests (common.PAINT_REWRITE, rebuilt from the first try's record) answered
by one whole program or keep; a try that painted nothing but was painted on the second look is an `improve` from 0;
an unreadable answer leaves the first try's reward as the final one; the summary parts get the rewrite's counts.

The training set is this round's rows, as many again drawn from earlier rounds' rows, and reference rows
(refs_rows/<way>/rows.jsonl: at most as many as this round's rows, at least WC_MIN_REF_ROWS), in blocks of 8 rows of
similar length. Writes runs/r<n>/: scored.jsonl, rows.jsonl, dataset/, summary.json and contact sheets.
"""

import collections
import glob
import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402
import reward  # noqa: E402

MODEL = common.MODEL  # the Hub id; common.processor() loads it at the pinned revision
BLOCK = 8
MAX_ROW = 1450  # estimated tokens; the recipe's max_length is 1536
MIN_REF_ROWS = int(os.environ.get("WC_MIN_REF_ROWS", 96))
SERIES = os.environ.get("WC_SERIES", "r")
BEST = int(os.environ.get("WC_BEST", 2))
# The user, 2026-12-10: "aggressively uplift the samples with +4 ... just take gradient steps along those samples".
# WC_TOP_REPEAT=n: every try the user scored TOP or more is a row (not only the best BEST of its thing) and is in the
# training set n times, under the request it was painted with; every second copy is the same painting flipped left to
# right when the request names no side. WC_VOTES_ONLY=1: a thing the user did not score gives no row (the
# image-text model chooses nothing). WC_EXTRA_VOTED="folder:phase,...": other scored folders with the user's votes
# (the two test pages) whose liked tries are rows of this round too.
TOP = float(os.environ.get("WC_TOP_VOTE", 4))
TOP_REPEAT = int(os.environ.get("WC_TOP_REPEAT", 1))
VOTES_ONLY = os.environ.get("WC_VOTES_ONLY") == "1"


def extra_voted():
    """[(folder, phase)] of WC_EXTRA_VOTED."""
    out = []
    for item in (os.environ.get("WC_EXTRA_VOTED") or "").replace("\n", ",").split(","):
        if item.strip():
            folder, _, phase = item.strip().partition(":")
            out.append((folder if os.path.isabs(folder) else os.path.join(HERE, folder), phase or "sample"))
    return out


def repeated(way, rows):
    """The rows as the training set holds them: a row the user scored TOP or more TOP_REPEAT times."""
    out = []
    for row in rows:
        often = TOP_REPEAT if row["kind"] == "first" and row.get("human", 0.0) >= TOP else 1
        sided = any(word in (row.get("ask") or "").lower().replace(",", " ").split() for word in ("left", "right"))
        for i in range(often):
            if i % 2 == 1 and not sided:
                ops = common.mirrored(row["ops"])
                answer = common.tokens_of(way, ops)
                if common.judge(way, answer, True)["verdict"] == "ok":
                    out.append(dict(row, ops=ops, answer=answer, mirrored=True))
                    continue
            out.append(row)
    return out


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def load(folder):
    return [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "rollouts.rank*.jsonl"))) for line in open(path)]


def key(thing, ops):
    return (thing, json.dumps(ops))


def score_all(rollouts, scorer):
    """Adds first_score, second_score (None without a painting) and final (the two-turn painting's reward) to each."""
    wanted = {}
    for r in rollouts:
        if scorer.knows(r["thing"]):
            for t in (r["first"], r["second"]):
                if t and t.get("ops"):
                    wanted[key(r["thing"], t["ops"])] = dict(thing=r["thing"], ops=t["ops"], ended=True)
    scores = dict(zip(wanted, scorer.score(list(wanted.values()))))
    for r in rollouts:
        for name in ("first", "second"):
            t = r[name]
            r[name + "_score"] = scores.get(key(r["thing"], t["ops"])) if t and t.get("ops") else None
        first = r["first_score"]["reward"] if r["first_score"] else 0.0
        if r["second"] is None or r["second"]["verdict"] == "keep" or (rewritten(r) and not r["second"].get("ops")):  # rewrite form (2026-12-10): an unreadable answer leaves the first try the painting
            r["final"] = first
        else:
            r["final"] = r["second_score"]["reward"] if r["second_score"] else 0.0


def read(r, score=None):
    """Is the recogniser's first choice the thing asked for (or the same thing by another name)? Of the first try, or
    of `score`."""
    score = score or r["first_score"]
    return bool(score.get("read", score["top"] == r["thing"]))


def rewritten(r):
    """Did the row's second look come in the rewrite form (scripts/round_sample.py WC_SECOND_LOOK=rewrite, 2026-12-10):
    every try shown back, also one that painted nothing, and answered keep or with one whole new program?"""
    return (r["second"] or {}).get("form") == "rewrite"


def rewrite_fields(r):
    """What a training row made from a rewrite-form second look carries (2026-12-10): the form, the first try's record
    its request is rebuilt from (common.rewrite_text: the program, the renderer's notes) and the words it was asked
    with. training_row() turns it into the rewrite request with the picture the first try painted."""
    return {"form": "rewrite", "rewrite": {x: r["first"][x] for x in ("reply", "verdict", "why", "ops")}, "ask": r.get("ask")}


def describe(rollouts):
    drawn = [r for r in rollouts if r["first_score"]]
    seconds = [r for r in rollouts if r["second"]]
    verdicts = collections.Counter(r["second"]["verdict"] for r in seconds)
    edited = [r for r in seconds if r["second"]["verdict"] in ("ok", "ok_lenient") and r["first_score"]]
    out = {
        "paintings": len(rollouts),
        "drafts_accepted": sum(r["first"]["ops"] is not None for r in rollouts),
        "drafts_as_written": sum(r["first"]["verdict"] == "ok" for r in rollouts),
        "drafts_cut_off": sum(r["first"]["verdict"] == "cut_off" for r in rollouts),
        "read_as_the_thing_of_all": round(sum(read(r) for r in drawn) / max(1, len(rollouts)), 4),
        "draft_reward": mean(r["first_score"]["reward"] if r["first_score"] else 0.0 for r in rollouts),
        "final_reward": mean(r["final"] for r in rollouts),
        "draft_seen": mean(r["first_score"]["seen"] for r in drawn),
        "draft_read_as_the_thing": sum(read(r) for r in drawn),
        "draft_size": mean(r["first_score"]["size"] for r in drawn),
        "draft_coverage": mean(r["first_score"]["coverage"] for r in drawn),
        "draft_steps": mean(r["first_score"]["steps"] for r in drawn),
        "draft_pigments": mean(r["first_score"]["pigments"] for r in drawn),
        "draft_near_references": mean(r["first_score"]["near"] for r in drawn),
        "draft_tokens": mean(r["first"]["tokens"] for r in drawn),
        "draft_refusals": dict(collections.Counter((r["first"]["why"] or r["first"]["verdict"])[:50] for r in rollouts if r["first"]["ops"] is None).most_common(6)),
        "review_keep": verdicts.get("keep", 0),
        "review_edited": len(edited),
        "review_refused": verdicts.get("refused", 0) + verdicts.get("cut_off", 0),
        "review_better": sum(r["final"] > r["first_score"]["reward"] + 0.02 for r in edited),
        "review_worse": sum(r["final"] < r["first_score"]["reward"] - 0.02 for r in edited),
    }
    if any(rewritten(r) for r in seconds):  # the rewrite form (2026-12-10): the paintings as they stand after it, also those of tries that painted nothing
        finals = [(r, r["second_score"] if r["second"]["verdict"] in ("ok", "ok_lenient") else r["first_score"]) if r["second"] else (r, r["first_score"]) for r in rollouts]
        out.update({
            "second_look": "rewrite", "review_shown": len(seconds), "review_painted_again": sum(r["second"]["verdict"] in ("ok", "ok_lenient") for r in seconds),
            "review_painted_after_nothing": sum(r["second"]["verdict"] in ("ok", "ok_lenient") and r["first"]["ops"] is None for r in seconds),
            "finals_painted": sum(final_ops(r) is not None for r in rollouts),
            "final_read_as_the_thing_of_all": round(sum(read(r, score) for r, score in finals if score) / max(1, len(rollouts)), 4),
        })  # fmt: skip
    return out


def load_votes(folder):
    """The user's votes on a stage 3 round's paintings (scripts/things_page.py, scripts/rate_server.py):
    {(thing, k): -4..4}, or None when the round has none."""
    path = os.path.join(folder, "human.json")
    if not os.path.exists(path):
        return None
    scores = json.load(open(path)).get("scores") or {}
    return {(thing, int(k)): float(v) for thing, per in scores.items() for k, v in per.items()}


def select(rollouts, rng, votes=None):
    """With `votes` (one-turn rounds the user scored, 2026-12-09): for a thing with any vote other than 0 the rows are
    the user's choice alone, the tries scored above 0, best vote first (the recognizer's reward breaks ties), at most
    BEST of them; a try scored below 0 is never a row. A thing without such a vote is chosen by the reward as before.
    The votes only choose rows: nothing is trained against."""
    accepted = [s["reward"] for r in rollouts for s in (r["first_score"], r["second_score"]) if s]
    threshold = max(0.25, statistics.median(accepted)) if accepted else 0.25
    rewrite = any(rewritten(r) for r in rollouts)  # rows made from second looks are then rewrite requests (2026-12-10)
    rows = []
    by_thing = collections.defaultdict(list)
    for r in rollouts:
        by_thing[r["thing"]].append(r)
    for thing, group in by_thing.items():
        voted = {r["k"]: votes.get((thing, r["k"]), 0.0) for r in group} if votes else {}
        if any(voted.values()):
            chosen = set()
            # final_ops(), not the first try's: a rewrite can paint a try whose first reply painted nothing (2026-12-10);
            # in the other forms a row has a final painting exactly when its first try painted.
            for r in sorted((r for r in group if final_ops(r) and voted[r["k"]] > 0), key=lambda r: (-voted[r["k"]], -r.get("final", 0.0))):
                ops = final_ops(r)  # what the user saw: the painting after its second look, when it had one
                program = json.dumps(ops)
                if program not in chosen and (len(chosen) < BEST or (TOP_REPEAT > 1 and voted[r["k"]] >= TOP)):
                    chosen.add(program)
                    rows.append(dict(kind="first", thing=thing, ask=group[0].get("ask"), answer=common.tokens_of(rollouts[0]["way"], ops), ops=ops, reward=r.get("final", 0.0), human=voted[r["k"]]))
                    if ops != r["first"]["ops"] and r.get("picture"):  # the edits (or the rewrite) that made a painting the user liked: a row for the second look itself
                        rows.append(dict(dict(kind="improve", thing=thing, ask=group[0].get("ask"), first=r["first"]["ops"], picture=r["picture"], answer=r["second"]["answer"], ops=ops, reward=r.get("final", 0.0), before=(r["first_score"] or {}).get("reward", 0.0), human=voted[r["k"]]), **(rewrite_fields(r) if rewrite else {})))
            continue
        if VOTES_ONLY:
            continue
        programs = {}
        for r in group:
            for name in ("first", "second"):
                if r[name + "_score"] and r[name]["verdict"] != "keep":
                    programs[json.dumps(r[name]["ops"])] = r[name + "_score"]["reward"]
        for program, value in sorted(programs.items(), key=lambda item: -item[1])[:BEST]:
            if value >= threshold:
                rows.append(dict(kind="first", thing=thing, ask=group[0].get("ask"), answer=common.tokens_of(rollouts[0]["way"], json.loads(program)), ops=json.loads(program), reward=value))
        if rollouts[0]["way"] == "paint" and not any(r["second"] for r in group):
            continue  # one turn: nothing to improve or keep
        firsts = [r for r in group if r["first_score"] and r["picture"]]
        # Rewrite form (2026-12-10): a try that painted nothing was shown back too (over a blank sheet), and the whole
        # program that painted it on the second look is a gain from 0.
        before = lambda r: r["first_score"]["reward"] if r["first_score"] else 0.0  # noqa: E731
        used = set()
        gains = sorted((r for r in firsts + ([r for r in group if r["first"]["ops"] is None and r["picture"]] if rewrite else []) if r["second"] and r["second"]["verdict"] in ("ok", "ok_lenient") and r["second_score"] and r["final"] >= before(r) + 0.05 and r["final"] >= 0.6 * threshold), key=lambda r: before(r) - r["final"])
        for r in gains[:2]:
            used.add(r["k"])
            rows.append(dict(dict(kind="improve", thing=thing, first=r["first"]["ops"], picture=r["picture"], answer=r["second"]["answer"], ops=r["second"]["ops"], reward=r["final"], before=before(r)), **(rewrite_fields(r) if rewrite else {})))
        for r in sorted(firsts, key=lambda r: -r["first_score"]["reward"])[:1]:
            if r["first_score"]["reward"] >= threshold and r["k"] not in used:
                rows.append(dict(dict(kind="keep", thing=thing, first=r["first"]["ops"], picture=r["picture"], answer='{"keep":true}' if r["way"] == "json" else "keep", ops=r["first"]["ops"], reward=r["first_score"]["reward"], before=r["first_score"]["reward"]), **(rewrite_fields(r) if rewrite else {})))
    keeps = [row for row in rows if row["kind"] == "keep"]
    allowed = sum(row["kind"] == "improve" for row in rows) + 2
    if len(keeps) > allowed:
        dropped = set(map(id, rng.sample(keeps, len(keeps) - allowed)))
        rows = [row for row in rows if id(row) not in dropped]
    return rows, threshold


def training_row(way, row):
    """A kept row as Halo's SFT reads it: the conversation as JSON text, the picture files, the reasoning effort."""
    # A row carries the request its painting was sampled with ("ask", rounds with fuller requests); a row without
    # one was sampled with the bare name, whatever WC_VIEWS says now.
    asked = row.get("ask") or (row["thing"] if row["thing"].startswith("Paint ") else f"Paint {common.a(row['thing'])}.")
    if row.get("form") == "rewrite":  # 2026-12-10: the rewrite request rebuilt from the first try's record, with the picture it painted (the blank sheet when none); the answer is keep or a whole program
        messages = common.training_messages(way, asked, row["answer"], rewrite=row["rewrite"])
        return {"prompt": json.dumps(messages, ensure_ascii=False), "images": [row["picture"]], "reasoning_effort": "none"}
    messages = common.training_messages(way, asked, row["answer"], first=row.get("first"))
    return {"prompt": json.dumps(messages, ensure_ascii=False), "images": [row["picture"]] if row.get("first") is not None else [], "reasoning_effort": "none"}


def build_dataset(way, rows, out, rng):
    return write_dataset([training_row(way, row) for row in rows], out, rng)


def write_dataset(made, out, rng, max_row=None):
    """Rows as Halo's SFT reads them ({"prompt", "images", "reasoning_effort"}) -> a dataset folder in blocks of 8
    rows of similar length. Rows longer than `max_row` estimated tokens (MAX_ROW unless given) are left out."""
    max_row = MAX_ROW if max_row is None else max_row
    import datasets.arrow_writer as writer
    from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value
    from transformers import AutoProcessor

    writer.embed_table_storage = lambda table, *args, **kwargs: table  # keep picture paths, not picture bytes
    tok = common.processor().tokenizer
    sizes = [len(tok(row["prompt"], add_special_tokens=False)["input_ids"]) + 169 * len(row["images"]) for row in made]
    order = [i for i in sorted(range(len(made)), key=lambda i: sizes[i]) if sizes[i] <= max_row]  # the collator refuses a row over max_length
    blocks = [order[i : i + BLOCK] for i in range(0, len(order) - len(order) % BLOCK, BLOCK)] or [order]  # whole blocks only
    rng.shuffle(blocks)
    longest = max(range(len(blocks)), key=lambda b: max(sizes[i] for i in blocks[b]))
    blocks.insert(0, blocks.pop(longest))  # the longest block first: a run that cannot hold it fails at step 1
    train = [made[i] for block in blocks for i in block]
    test = [made[i] for i in order[:: max(1, len(order) // 16)]][:16]
    features = Features({"prompt": Value("string"), "images": Sequence(Image()), "reasoning_effort": Value("string")})
    as_set = lambda items: Dataset.from_dict({key: [item[key] for item in items] for key in features}, features=features)  # noqa: E731
    DatasetDict(train=as_set(train), test=as_set(test)).save_to_disk(out)
    return {"train_rows": len(train), "blocks": len(blocks), "longest_row_estimate": max(sizes[i] for i in order), "rows_too_long": len(made) - len(order), "test_rows": len(test)}


def sheet(items, path, columns=10, cell=150):
    """A grid of paintings: (operations or None, caption line 1, caption line 2)."""
    from PIL import Image, ImageDraw

    if not items:
        return
    page = Image.new("RGB", (columns * cell, -(-len(items) // columns) * (cell + 30)), "white")
    draw = ImageDraw.Draw(page)
    for i, (ops, one, two) in enumerate(items):
        x, y = (i % columns) * cell, (i // columns) * (cell + 30)
        if ops:
            page.paste(common.paint(ops).image.resize((cell - 6, cell - 6), Image.LANCZOS), (x + 3, y + 3))
        draw.text((x + 3, y + cell), one[:25], fill="black")
        draw.text((x + 3, y + cell + 13), two[:25], fill="black")
    page.save(path)


def final_ops(r):
    second = r["second"]
    return second["ops"] if second and second["verdict"] in ("ok", "ok_lenient") else r["first"]["ops"]


def main(number):
    folder = os.path.join(common.RUNS, f"{SERIES}{number}")
    rng = random.Random(7000 + number)
    rollouts = load(folder)
    way = rollouts[0]["way"]
    score_all(rollouts, reward.Scorer())
    with open(os.path.join(folder, "scored.jsonl"), "w") as f:
        for r in rollouts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sampled = [r for r in rollouts if r["phase"] == "sample"]
    held = [r for r in rollouts if r["phase"] == "eval"]
    votes = load_votes(folder) if way == "paint" else None
    rows, threshold = select(sampled, rng, votes)
    extras = {}
    for other, phase in extra_voted():  # the user's votes on other scored folders (the test pages)
        theirs = [r for r in map(json.loads, open(os.path.join(other, "scored.jsonl"))) if r["phase"] == phase]
        more = select(theirs, rng, load_votes(other) or {("", 0): 0.0})[0] if theirs else []
        more = [dict(row, source=os.path.relpath(other, HERE)) for row in more if "human" in row]
        extras[os.path.relpath(other, HERE) + ":" + phase] = {"rows": len(more), "scored_%g_or_more" % TOP: sum(row["human"] >= TOP for row in more)}
        rows += more
    with open(os.path.join(folder, "rows.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    earlier = [json.loads(line) for n in range(1, number) if os.path.exists(os.path.join(common.RUNS, f"{SERIES}{n}", "rows.jsonl")) for line in open(os.path.join(common.RUNS, f"{SERIES}{n}", "rows.jsonl"))]
    replay = rng.sample(earlier, min(len(earlier), len(rows)))
    if os.environ.get("WC_REPLAY_VOTED") == "1":  # every row the user chose in an earlier round stays in; the rest of the replay is drawn from the others
        voted_before = [row for row in earlier if "human" in row]
        others = [row for row in earlier if "human" not in row]
        replay = voted_before + rng.sample(others, min(len(others), max(0, len(rows) - len(voted_before))))
    references = os.path.join(HERE, "refs_rows", way, "rows.jsonl")
    shown = [json.loads(line) for line in open(references)] if os.path.exists(references) else []
    motifs, new = common.test_things()
    shown = rng.sample(shown, min(len(shown), max(MIN_REF_ROWS, len(rows))))
    if os.environ.get("WC_NO_REF_ROWS") == "1":  # Dec 9: label requests answered by programs made while looking at a reference made label-only painting worse (experiment s2warm)
        shown = []
    summary = {
        "round": number, "way": way, "threshold": round(threshold, 4), "sampled": describe(sampled), "held_out": describe(held),
        "test_motifs": describe([r for r in held if r["thing"] in motifs]), "test_new": describe([r for r in held if r["thing"] in new]),
        "rows": dict(collections.Counter(row["kind"] for row in rows)), "replayed_rows": len(replay), "reference_rows": len(shown),
        "votes": None if votes is None and not extras else {"paintings_scored": len(votes or {}), "above_0": sum(v > 0 for v in (votes or {}).values()), "below_0": sum(v < 0 for v in (votes or {}).values()), "things_chosen_by_the_user": len({thing for (thing, _), v in (votes or {}).items() if v}), "rows_from_votes": sum("human" in row for row in rows), "rows_from_the_reward": sum("human" not in row for row in rows)},
        "extra_voted": extras, "rows_scored_top": sum(row.get("human", 0.0) >= TOP for row in rows), "top_repeat": TOP_REPEAT,
    }  # fmt: skip
    if rows or shown:
        try:  # a test-only run has a handful of rows, which may all be too long for a block: that must not lose its summary
            training = repeated(way, rows)
            summary["rows_in_training_set"] = {"this_round": len(training), "of_them_flipped_copies": sum(bool(row.get("mirrored")) for row in training)}
            summary["dataset"] = build_dataset(way, training + replay + shown, os.path.join(folder, "dataset"), rng)
        except ValueError as error:
            summary["dataset"] = {"failed": repr(error)[:120]}
    json.dump(summary, open(os.path.join(folder, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    firsts = sorted((row for row in rows if row["kind"] == "first"), key=lambda row: -row["reward"])
    sheet([(row["ops"], row["thing"], f"R {row['reward']:.2f}") for row in firsts], os.path.join(folder, "sheet-kept-first.png"))
    pairs = []
    for row in rows:
        if row["kind"] == "improve":
            pairs += [(row["first"], row["thing"], f"before {row['before']:.2f}"), (row["ops"], "improve", f"after {row['reward']:.2f}")]
    sheet(pairs, os.path.join(folder, "sheet-kept-improve.png"))
    finals = lambda rows, order: [(final_ops(r), r["thing"], f"R {r['final']:.2f} {(r['second'] or r['first'])['verdict']}") for r in sorted(rows, key=lambda r: (order(r["thing"]), r["k"]))]  # noqa: E731
    if way == "paint":  # the test's two parts, each in its own order, four paintings of a thing to a row
        sheet(finals([r for r in held if r["thing"] in motifs], motifs.index), os.path.join(folder, "sheet-test-motifs.png"), columns=8)
        sheet(finals([r for r in held if r["thing"] in new], new.index), os.path.join(folder, "sheet-test-new.png"), columns=8)
        if any(r["second"] for r in held):  # with a second look: the same paintings before it
            drafts = lambda rows, order: [(r["first"]["ops"], r["thing"], f"R {(r['first_score'] or {}).get('reward', 0.0):.2f} first try") for r in sorted(rows, key=lambda r: (order(r["thing"]), r["k"]))]  # noqa: E731
            sheet(drafts([r for r in held if r["thing"] in motifs], motifs.index), os.path.join(folder, "sheet-test-motifs-before.png"), columns=8)
            sheet(drafts([r for r in held if r["thing"] in new], new.index), os.path.join(folder, "sheet-test-new-before.png"), columns=8)
    else:
        sheet(finals(held, lambda thing: thing), os.path.join(folder, "sheet-held-out.png"), columns=8)
    styled = []
    for r in sorted((r for r in rollouts if r["phase"] == "style"), key=lambda r: common.STYLE_REQUESTS.index(r["thing"])):
        styled.append((r["first"]["ops"], r["thing"][6:], r["thing"][31:] or r["first"]["verdict"]))
        styled.append((final_ops(r) if r["second"] else None, "after review:", r["second"]["verdict"] if r["second"] else "none"))
    sheet(styled, os.path.join(folder, "sheet-style.png"), columns=8, cell=180)
    groups = collections.defaultdict(list)
    for r in sampled:
        groups[r["thing"]].append(r)
    some = []
    for thing in sorted(groups)[:12]:
        for r in sorted(groups[thing], key=lambda r: r["k"]):
            score = r["first_score"]
            some.append((r["first"]["ops"], thing, f"R {score['reward']:.2f} seen {score['seen']:.2f}" if score else r["first"]["verdict"]))
    sheet(some, os.path.join(folder, "sheet-samples.png"), columns=8)


if __name__ == "__main__":
    main(int(sys.argv[1]))
