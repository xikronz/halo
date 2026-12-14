"""Stage 1 selection: how closely did each copy recreate its reference, which is the best recreation of each
reference so far, and the rows the model trains on next.

    python scripts/copy_select.py <step>      (from the watercolor folder; reads runs/s1-<nn>/rollouts.rank*.jsonl)

fit    how closely a painting recreates a reference: the overlap of the two pictures' pigment (optical density)
       after a 4-pixel blur, 1 = the same pigment in the same places, 0 = nothing in common (trace_refs.fit; the
       script's own tracings reach 0.86 on average).
Every reference has an archive entry (runs/s1-archive.json): the best recreation of it so far. The script's own
tracing of the reference holds the entry (step 0) until a copy of the model's, first try or refined, fits better
(WC_TRACED=0: only the model's copies, as in the first run of stage 1, whose best-of-three taught it too little).
Rows for training:
  copy     the reference picture -> the archive's program, for every reference whose best fit is at least FLOOR
  improve  a first try, the reference and the first try's picture -> the model's own edits, when they raised the fit
           by at least GAIN (the largest gain of a reference this step)
  keep     the same request -> keep, for a first try with a fit of at least KEEP_FIT that is its reference's best
           painting this step and that the edits did not improve (never more keep rows than half the improve rows,
           or 2: after step 1's 25 keep rows the model answered keep to 272 of 320 copies, poor ones included)
and as many improve rows again from earlier steps (runs/s1-refine-pool.jsonl), at most 64, with a few of its good keeps.
Writes runs/s1-<nn>/: scored.jsonl, rows.jsonl, dataset/, summary.json, sheet-copies.png (reference | best copy).
If the step painted the text test (test.rank*.jsonl), its numbers are added to the summary (round_select.describe).
"""

import collections
import glob
import json
import os
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
import common  # noqa: E402
import round_select  # noqa: E402
import wcpaint  # noqa: E402
from trace_refs import density_of, fit  # noqa: E402

FLOOR = float(os.environ.get("WC_FLOOR", 0.10))
GAIN = 0.02
KEEP_FIT = 0.70  # only a copy this close is worth keeping as it is
TRACED = os.environ.get("WC_TRACED", "1") == "1"  # the script's tracings compete for the archive (the user agreed, 2026-12-07)
RUNS = common.RUNS
ARCHIVE = os.path.join(RUNS, "s1-archive.json")
POOL = os.path.join(RUNS, "s1-refine-pool.jsonl")
# Coarse to fine. A whole script tracing is about 14 paint steps, and its first 4 already fit 0.81 of the final 0.86:
# the rest are small irregular patches. Trained on whole tracings, the model copied their form and not their geometry
# (second run, step 2: fit of accepted copies 0.60 -> 0.44, 47% of its wash outlines crossed themselves). With
# runs/stage1-plan.json, {"start": 4, "paint_steps": [[4, 4], [10, 6], [15, 9]]}, the tracing that competes for a
# reference from step `start` on is cut to its first N paint steps (4 from step 4, 6 from step 10, 9 from step 15),
# and step `start` begins again from an empty archive and refine pool (jobs/stage1_inner.sh starts it from the
# untrained model). Without the file, or before `start`, the whole tracing competes as before.
PLAN = os.path.join(RUNS, "stage1-plan.json")
# With "look": true in the plan the score of a copy is half overlap, half look (score()), and the tracings do not
# compete: by look a whole tracing is hardly ahead of the untrained model's own best copies (0.81 against 0.79) and
# its first 4 shapes are behind (0.77), while overlap put them far ahead (0.86 and 0.81 against 0.66); two steps of
# training toward them made the copies look worse (second run, steps 2 and 3).
LOOK_MODEL = "google/siglip2-base-patch16-224"
LOOK_LOW, LOOK_HIGH = 0.60, 0.95
# With a judge named in the plan ("judge": "gpt-6-sol"; true means "opus") and its key file on the box, half of a
# copy's score is that model's 0 to 10 rating of it and half is the score above (the user, 2026-12-08: first Claude
# Opus 5.5, then OpenAI's gpt-6-sol). The judge runs as its own process, one request per reference with all of its
# attempts; a reference it gives no rating for keeps the score above.
# name -> (script, key file, PYTHONPATH of its process or None for the container's own, $ per million input / output tokens)
JUDGES = {
    "gpt-6-sol": ("judge_openai.py", "", None, (2.0, 10.0)),
    "opus": ("judge_opus.py", "", os.path.join(HERE, "vendor"), (4.0, 20.0)),
}
JUDGE = None  # the judge in use, set by ready_judge()


def ready_judge(value):
    """The plan's "judge" value -> the judge's name when its key file is there (and JUDGE is set), else None."""
    global JUDGE
    name = "opus" if value is True else value if value in JUDGES else None
    JUDGE = name if name and os.path.exists(os.environ.get("JUDGE_KEY_FILE") or JUDGES[name][1]) else None
    return JUDGE


def judge_cost(report):
    if not JUDGE or not report.get("calls"):
        return None
    return round((report.get("input_tokens", 0) * JUDGES[JUDGE][3][0] + report.get("output_tokens", 0) * JUDGES[JUDGE][3][1]) / 1e6, 2)


# With "reward" in the plan (the user, 2026-12-08, from the redone step 16) a copy's score is a weighted mean in place
# of half judge, half measured: {"judge": 0.4, "measured": 0.3, "human": 0.2, "clean": 0.1}. "human" is the user's own
# score of each drawing, -1..1 (runs/s1-<nn>/human.json, written by scripts/rate_server.py; a drawing without one
# counts as 0), "clean" is clean_of() of the program as the model wrote it. The step is scored twice: `--pre` after
# sampling (measured, judge and clean; writes the pictures the user scores, changes no archive), then in full with the
# user's scores. What the first pass measured is kept in score-cache.json, so the judge is asked once.
REWARD = None  # the plan's weights, or None
HUMAN = None  # {(reference, k): -1..1} once the user has scored the step, else None


def clean_of(turn):
    """How clean a program was as the model wrote it: 1 when every line was accepted as written, 0.5 after small
    repairs (a number out of range, an unpaired last number, the last line cut by the room), 0 when a line had to be
    left out (stray tokens, an unknown step or pigment)."""
    if turn["verdict"] in ("ok", "keep"):
        return 1.0
    return 0.0 if "left out: " in (turn.get("why") or "") else 0.5


def load_human(folder):
    """The user's scores of a step's drawings, {(reference, k): -1..1}, or None before they exist."""
    path = os.path.join(folder, "human.json")
    if not os.path.exists(path):
        return None
    scores = json.load(open(path)).get("scores", {})
    return {(name, int(k)): max(-1.0, min(1.0, float(value))) for name, per in scores.items() for k, value in per.items() if value is not None}


JUDGE_LIMIT = 600  # seconds the judge's process may take
DESCRIBED = False  # set by main() from the plan ("captions": true): rows are written with the described request (common.caption)
PREFIXES = os.path.join(HERE, "refs_v2_14_8", "prefix-fits.json")  # name -> [[paint steps, steps, fit, kind of the last step], ...]
# Rows up to this estimate go into a second dataset, `dataset-long`, trained at batch 4 with max_length 2048
# (jobs/stage1_inner.sh). At batch 8 training already peaks at 241 of a card's 268 GiB with rows of 1,450 tokens, and
# 43 of the 50 refine rows of step 1 of the second run were longer than that (1,460 to 1,860).
LONG_ROW = 1962


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def folder_of(step):
    return os.path.join(RUNS, f"s1-{step:02d}")


def plan_of(step):
    """The plan in force at this step (scripts/plan.py), or {}: start, from_untrained, paint_steps, tracings, look,
    judge, captions."""
    import plan

    return plan.plan_at(step, PLAN)


def cut_tracings(refs, paint_steps):
    """Each reference's tracing cut to its best-fitting beginning of at most `paint_steps` paint steps."""
    prefixes = json.load(open(PREFIXES))
    for name, ref in refs.items():
        paints, steps, fit_, _ = max((row for row in prefixes[name] if row[0] <= paint_steps and row[2] is not None), key=lambda row: (row[2], -row[1]))
        ref["traced"], ref["traced_fit"] = ref["traced"][:steps], fit_


def crosses(points):
    """Whether a wash's outline crosses itself."""
    def side(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    n = len(points)
    for i in range(n):
        for j in range(i + 2, n):
            if (j + 1) % n == i:
                continue
            a, b, c, d = points[i], points[(i + 1) % n], points[j], points[(j + 1) % n]
            if side(c, d, a) * side(c, d, b) < 0 and side(a, b, c) * side(a, b, d) < 0:
                return True
    return False


def look_of(pictures, references):
    """How alike each picture and its reference look: cosine of the two in SigLIP2's picture features (two unrelated
    references score about 0.72, two references of the same thing 0.95). pictures: {key: (reference name, image)};
    references: {name: image}. Returns ({key: cosine}, {key: name of the nearest reference})."""
    import torch
    from transformers import AutoModel, AutoProcessor

    def run(device):
        model = AutoModel.from_pretrained(LOOK_MODEL).eval().to(device)
        proc = AutoProcessor.from_pretrained(LOOK_MODEL)

        def features(images):
            out = []
            with torch.no_grad():
                for i in range(0, len(images), 64):
                    f = model.get_image_features(**proc(images=images[i : i + 64], return_tensors="pt").to(device))
                    f = f.pooler_output if hasattr(f, "pooler_output") else f
                    out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu())
            return torch.cat(out)

        names = sorted(references)
        ref = features([references[n] for n in names])
        keys = list(pictures)
        sims = features([pictures[k][1] for k in keys]) @ ref.T
        own = {k: float(sims[i, names.index(pictures[k][0])]) for i, k in enumerate(keys)}
        nearest = {k: names[int(sims[i].argmax())] for i, k in enumerate(keys)}
        return own, nearest

    try:
        return run("cuda" if torch.cuda.is_available() else "cpu")
    except Exception as error:  # noqa: BLE001  a card that is busy or missing must not stop the step
        print("look on the first device failed, trying the CPU:", repr(error)[:200], flush=True)
        return run("cpu")


def score(rollouts, refs, look=False, judge_folder=None, kept=None, cache_folder=None, prompts=None):
    """Adds first_fit and second_fit (None without a painting) and best_fit / best_ops to each copy. The score is the
    overlap of pigment (trace_refs.fit); with `look`, half of it is how alike the copy and the reference look
    (LOOK_LOW..LOOK_HIGH of the cosine brought to 0..1), because overlap alone rated blobs in the right place as
    high as recognisable copies. first_overlap / first_look (and second_) keep the two parts. Returns the names of
    the references nearest in look to each (reference, program), or {} without `look`.
    With `judge_folder` every painting, and the copy kept so far of each reference (`kept`: name -> operations), is
    also rated by the judge, and a rated painting's score is half that rating; first_judge / second_judge keep the
    rating. Returns (nearest, this step's score of each kept copy, the judge's own report)."""
    want = {name: density_of(Image.open(ref["picture"])) for name, ref in refs.items()}

    def one(job):
        name, ops = job
        image = common.paint(ops).image
        return round(fit(want[name], density_of(image)), 4), image.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)

    jobs = {}
    for r in rollouts:
        for turn in (r["first"], r["second"]):
            if turn and turn.get("ops"):
                jobs[(r["ref"], json.dumps(turn["ops"]))] = (r["ref"], turn["ops"])
    kept_keys = {}
    if judge_folder:
        for name, ops in (kept or {}).items():
            kept_keys[name] = (name, json.dumps(ops))
            jobs[kept_keys[name]] = (name, ops)
    cache_path = os.path.join(cache_folder, "score-cache.json") if cache_folder else None
    cached = json.load(open(cache_path)) if cache_path and os.path.exists(cache_path) else None
    if cached and not all("\t".join(key) in cached["overlap"] for key in jobs):
        print("score-cache.json does not hold every painting of this step: measuring again", flush=True)
        cached = None
    if cached:  # the first pass (--pre) measured these paintings and asked the judge: the same numbers are used again
        back = lambda table: {key: table["\t".join(key)] for key in jobs if "\t".join(key) in table}  # noqa: E731
        painted, overlap, cosine, nearest, rating, report = {}, back(cached["overlap"]), back(cached["cosine"]), back(cached["nearest"]), back(cached["rating"]), cached["report"]
    else:
        with ThreadPoolExecutor(8) as pool:
            painted = dict(zip(jobs, pool.map(one, jobs.values())))
        overlap = {key: value[0] for key, value in painted.items()}
        cosine, nearest = {}, {}
    if look and painted:
        try:
            cosine, nearest = look_of({key: (key[0], value[1].resize((256, 256), Image.Resampling.LANCZOS)) for key, value in painted.items()}, {name: Image.open(ref["picture"]).convert("RGB") for name, ref in refs.items()})
        except Exception as error:  # noqa: BLE001  without the look the step still has the overlap
            print("look failed, the score is the overlap alone:", repr(error)[:200], flush=True)

    def measured(key):
        if key not in cosine:
            return overlap[key]
        return round(0.5 * overlap[key] + 0.5 * min(1.0, max(0.0, (cosine[key] - LOOK_LOW) / (LOOK_HIGH - LOOK_LOW))), 4)

    if not cached:
        rating, report = {}, {}
    if judge_folder and painted:
        try:
            # `prompts` (stage 2, the user 2026-12-09): {reference name: the written request}. The judge then rates a
            # painting twice, as a painting of the request on its own and against the reference; its rating is their mean.
            rating, report = judge({key: value[1] for key, value in painted.items()}, refs, judge_folder, prompts)
        except Exception as error:  # noqa: BLE001  without the judge the step still has the measured score
            print("judge failed, the score is the measured one alone:", repr(error)[:200], flush=True)
            report = {"failed": repr(error)[:200]}
    if cache_path and not cached:
        flat = lambda table: {"\t".join(key): value for key, value in table.items()}  # noqa: E731
        json.dump({"overlap": flat(overlap), "cosine": flat(cosine), "nearest": flat(nearest), "rating": flat(rating), "report": report}, open(cache_path + ".new", "w"))
        os.replace(cache_path + ".new", cache_path)

    def judged(key, clean=1.0, human=None):
        """A painting's score. Without the plan's reward weights: half the judge's rating, half the measured score
        (the measured score alone without a rating). With them: the weighted mean of its parts; a part that is not
        there (no rating for this reference; the user has not scored the step yet) leaves its weight to the others."""
        if not REWARD:
            return round(0.5 * rating[key] + 0.5 * measured(key), 4) if key in rating else measured(key)
        parts = {"measured": measured(key), "clean": clean}
        if key in rating:
            parts["judge"] = rating[key]
        if HUMAN is not None:
            parts["human"] = ((human or 0.0) + 1) / 2
        total = sum(REWARD.get(name, 0) for name in parts)
        return round(sum(REWARD.get(name, 0) * value for name, value in parts.items()) / total, 4) if total else measured(key)

    for r in rollouts:
        first, second = r["first"], r["second"]
        edited = bool(second) and second["verdict"] in ("ok", "ok_lenient") and bool(second.get("ops"))
        r["human"] = HUMAN.get((r["ref"], r["k"])) if HUMAN is not None else None  # the user scores a copy's better version; both versions carry it
        for turn, name, there in ((first, "first", bool(first.get("ops"))), (second, "second", edited)):
            key = (r["ref"], json.dumps(turn["ops"])) if there else None
            r[name + "_clean"] = clean_of(turn) if there else None
            r[name + "_fit"] = judged(key, r[name + "_clean"], r["human"]) if there else None
            r[name + "_overlap"] = overlap[key] if there else None
            r[name + "_look"] = round(cosine[key], 4) if there and key in cosine else None
            r[name + "_judge"] = rating.get(key) if there else None
            r[name + "_judge_parts"] = (report.get("parts_by_key") or {}).get("\t".join(key)) if there else None
        r["best_fit"], r["best_ops"] = max([(r["first_fit"], first.get("ops")), (r["second_fit"], second["ops"] if edited else None)], key=lambda pair: -1 if pair[0] is None else pair[0])
    return nearest, {name: judged(key) for name, key in kept_keys.items()}, report


def judge(pictures, refs, folder, prompts=None):
    """pictures: {(reference name, program): image}. Writes them under `folder`, asks scripts/judge_opus.py (its own
    process, the SDK from watercolor/vendor) and returns ({key: rating 0..1}, the judge's report)."""
    import subprocess

    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    by_ref, keys = collections.defaultdict(list), {}
    for number, (key, image) in enumerate(pictures.items()):
        path = os.path.join(folder, f"{number:04d}.jpg")
        image.save(path, quality=92)
        keys[str(number)] = key
        by_ref[key[0]].append({"id": str(number), "picture": path})
    request, result = os.path.join(folder, "request.json"), os.path.join(folder, "result.json")
    json.dump({"references": [{"ref": name, "reference": refs[name]["picture"], "attempts": attempts, **({"prompt": prompts[name]} if prompts and prompts.get(name) else {})} for name, attempts in sorted(by_ref.items())]}, open(request, "w"))
    try:
        script, key_file, path, _ = JUDGES[JUDGE]
        env = {**os.environ, "JUDGE_KEY_FILE": os.environ.get("JUDGE_KEY_FILE") or key_file, **({"PYTHONPATH": path} if path else {})}
        done = subprocess.run([sys.executable, os.environ.get("WC_JUDGE_SCRIPT") or os.path.join(HERE, "scripts", script), request, result], env=env, timeout=JUDGE_LIMIT, capture_output=True, text=True)
        print("judge:", (done.stdout or done.stderr or "").strip()[-300:], flush=True)
    except subprocess.TimeoutExpired:
        print(f"judge: stopped after {JUDGE_LIMIT} s", flush=True)
    if not os.path.exists(result):
        return {}, {"failed": "no result"}
    report = json.load(open(result))
    report["parts_by_key"] = {"\t".join(keys[i]): value for i, value in (report.pop("parts", None) or {}).items() if i in keys}
    return {keys[i]: value for i, value in report.pop("ratings").items() if i in keys}, report


def training_row(row, refs):
    ref = refs[row["ref"]]
    first = row.get("first")
    messages = common.copy_messages(row["answer"], first=first, caption=common.caption(ref) if DESCRIBED else None)
    return {"prompt": json.dumps(messages, ensure_ascii=False), "images": [ref["shown"]] + ([row["picture"]] if first is not None else []), "reasoning_effort": "none"}


def sheet(cells, path, columns=12, cell=150):
    """cells: (PIL image or None, caption line 1, caption line 2)."""
    page = Image.new("RGB", (columns * cell, -(-len(cells) // columns) * (cell + 30)), "white")
    draw = ImageDraw.Draw(page)
    for i, (picture, one, two) in enumerate(cells):
        x, y = (i % columns) * cell, (i // columns) * (cell + 30)
        if picture is not None:
            page.paste(picture.convert("RGB").resize((cell - 6, cell - 6), Image.LANCZOS), (x + 3, y + 3))
        draw.text((x + 3, y + cell), one[:25], fill="black")
        draw.text((x + 3, y + cell + 13), two[:25], fill="black")
    page.save(path)


def rating_pictures(folder, refs, by_ref):
    """What the user scores: runs/s1-<nn>/rate/ holds every reference and each copy's better version (by the parts
    measured so far) as a JPEG, and index.json lists them: [{"ref", "thing", "reference", "drawings": [{"k", "file"}]}]."""
    out = os.path.join(folder, "rate")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    side = 320

    def save(job):
        name, image = job
        (image() if callable(image) else image).convert("RGB").resize((side, side), Image.Resampling.LANCZOS).save(os.path.join(out, name), quality=88)

    jobs, index = [], []
    for name, ref in sorted(refs.items()):
        jobs.append((f"ref__{name}.jpg", lambda ref=ref: Image.open(ref["picture"])))
        drawings = []
        for r in sorted(by_ref.get(name, []), key=lambda r: r["k"]):
            file = f"{name}__{r['k']}.jpg" if r["best_ops"] else None
            if file:
                jobs.append((file, lambda ops=r["best_ops"]: common.paint(ops).image))
            drawings.append({"k": r["k"], "file": file})
        index.append({"ref": name, "thing": ref["thing"], "reference": f"ref__{name}.jpg", "drawings": drawings})
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, jobs))
    json.dump(index, open(os.path.join(out, "index.json"), "w"))
    return sum(d["file"] is not None for entry in index for d in entry["drawings"])


def main(step, pre=False):
    folder = folder_of(step)
    rng = random.Random(9000 + step)
    refs = {ref["name"]: ref for ref in common.references()}
    global DESCRIBED, REWARD, HUMAN
    plan = plan_of(step)
    DESCRIBED = bool(plan.get("captions"))
    REWARD = plan.get("reward")
    HUMAN = None if pre or not REWARD or not REWARD.get("human") else load_human(folder)
    if REWARD and REWARD.get("human") and not pre and HUMAN is None:
        print("no human.json in this step's folder: the score is made of the other parts", flush=True)
    start, paint_steps, look = plan.get("start"), plan.get("paint_steps"), plan.get("look", False)
    traced = TRACED and plan.get("tracings", True) and not look  # a tracing's own score is overlap alone
    if paint_steps is not None:
        cut_tracings(refs, paint_steps)
    rollouts = [json.loads(line) for path in sorted(glob.glob(os.path.join(folder, "rollouts.rank*.jsonl"))) for line in open(path)]
    if step == start:  # the plan's first step: what the steps before it kept is put aside, once
        for path in (ARCHIVE, POOL):
            if os.path.exists(path) and not os.path.exists(f"{path}.before-step-{step}"):
                shutil.move(path, f"{path}.before-step-{step}")
    archive = json.load(open(ARCHIVE)) if os.path.exists(ARCHIVE) else {}
    if start is not None:
        archive = {name: entry for name, entry in archive.items() if entry["step"] == 0 or entry["step"] >= start}
    archive = {name: entry for name, entry in archive.items() if entry["step"] < step}  # a step run again starts from the steps before it
    judging = ready_judge(plan.get("judge")) is not None
    nearest, kept_now, judge_report = score(rollouts, refs, look, judge_folder=os.path.join(folder, "judge") if judging else None, kept={name: entry["ops"] for name, entry in archive.items()}, cache_folder=folder if REWARD else None)
    for name, value in kept_now.items():  # a kept copy is scored again beside this step's attempts, by the same judge call
        archive[name]["fit"] = value
    with open(os.path.join(folder, "scored-pre.jsonl" if pre else "scored.jsonl"), "w") as f:
        for r in rollouts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_ref = collections.defaultdict(list)
    for r in rollouts:
        by_ref[r["ref"]].append(r)
    if pre:  # the first pass: nothing is kept or written for training before the user has scored the drawings
        shown = rating_pictures(folder, refs, by_ref)
        firsts = [r["first"] for r in rollouts]
        report = {
            "step": step, "copies": len(rollouts), "copies_accepted": sum(f["ops"] is not None for f in firsts), "drawings_to_score": shown,
            "copies_with_a_line_left_out": sum(r["first_clean"] == 0.0 for r in rollouts), "copies_repaired": sum(r["first_clean"] == 0.5 for r in rollouts),
            "judge": judge_report.get("model", "asked, no answer") if judging else "off", "judge_first_try_accepted": mean(r["first_judge"] for r in rollouts),
            "judge_references_without_a_rating": len(judge_report.get("refused_or_failed", {})) if judging else None, "judge_cost_usd": judge_cost(judge_report), "judge_seconds": judge_report.get("seconds"),
            "overlap_first_try_accepted": mean(r["first_overlap"] for r in rollouts), "look_first_try_accepted": mean(r["first_look"] for r in rollouts),
            "steps_a_copy": mean(len(f["ops"]) for f in firsts if f["ops"]), "tokens_a_copy": mean(f["tokens"] for f in firsts if f["ops"]),
        }  # fmt: skip
        json.dump(report, open(os.path.join(folder, "summary-pre.json"), "w"), indent=1)
        print(json.dumps(report, indent=1))
        return
    best_now = {name: max(group, key=lambda r: -1 if r["best_fit"] is None else r["best_fit"]) for name, group in by_ref.items()}
    if traced:  # the script's tracing is a candidate like any copy: it holds a reference's entry (step 0) until a copy of the model's fits better
        for name, ref in refs.items():
            if ref["traced_fit"] > archive.get(name, {"fit": -1})["fit"]:
                archive[name] = dict(fit=ref["traced_fit"], ops=ref["traced"], step=0)
    improved = 0
    for name, r in best_now.items():
        if r["best_fit"] is not None and r["best_fit"] > archive.get(name, {"fit": -1})["fit"]:
            archive[name] = dict(fit=r["best_fit"], ops=r["best_ops"], step=step)
            improved += 1
    json.dump(archive, open(ARCHIVE, "w"))

    rows = [dict(kind="copy", ref=name, answer=wcpaint.write(entry["ops"]), fit=entry["fit"], found=entry["step"]) for name, entry in sorted(archive.items()) if entry["fit"] >= FLOOR]
    os.makedirs(os.path.join(folder, "pictures"), exist_ok=True)
    refine = []
    for name, group in by_ref.items():
        gains = [r for r in group if r["second_fit"] is not None and r["second_fit"] >= r["first_fit"] + GAIN]
        chosen = max(gains, key=lambda r: r["second_fit"] - r["first_fit"]) if gains else None
        if chosen:
            refine.append(dict(kind="improve", ref=name, k=chosen["k"], first=chosen["first"]["ops"], answer=chosen["second"]["answer"], before=chosen["first_fit"], fit=chosen["second_fit"]))
        top = best_now[name]
        if top["first_fit"] is not None and top["first_fit"] >= KEEP_FIT and top["best_fit"] == top["first_fit"] and top["second"] is not None and top is not chosen:
            refine.append(dict(kind="keep", ref=name, k=top["k"], first=top["first"]["ops"], answer="keep", before=top["first_fit"], fit=top["first_fit"]))
    keeps = [row for row in refine if row["kind"] == "keep"]
    allowed = max(2, sum(row["kind"] == "improve" for row in refine) // 2)
    if len(keeps) > allowed:
        dropped = set(map(id, rng.sample(keeps, len(keeps) - allowed)))
        refine = [row for row in refine if id(row) not in dropped]
    for row in refine:
        row["picture"] = os.path.join(folder, "pictures", f"{row['ref']}-{row['k']}.png")
        common.shown(common.paint(row["first"]).image).save(row["picture"])
        row["step"] = step
    earlier = [row for row in map(json.loads, open(POOL)) if (start or 0) <= row["step"] < step] if os.path.exists(POOL) else []
    old_improve = [row for row in earlier if row["kind"] == "improve"]
    old_keep = [row for row in earlier if row["kind"] == "keep" and row["fit"] >= KEEP_FIT]
    replay = rng.sample(old_improve, min(len(old_improve), max(len(refine), 16), 64))
    replay += rng.sample(old_keep, min(len(old_keep), len(replay) // 4))
    with open(POOL, "w") as f:
        for row in earlier + refine:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(folder, "rows.jsonl"), "w") as f:
        for row in rows + refine:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    firsts = [r["first"] for r in rollouts]

    def better(r):  # the turn whose painting is the copy's best
        return "second" if r["second_fit"] is not None and r["second_fit"] > (-1 if r["first_fit"] is None else r["first_fit"]) else "first"

    tops = [r for r in best_now.values() if r["best_ops"]]
    near = [nearest.get((r["ref"], json.dumps(r["best_ops"]))) for r in tops]
    seconds = [r for r in rollouts if r["second"]]
    edited = [r for r in seconds if r["second_fit"] is not None]
    verdicts = collections.Counter(r["second"]["verdict"] for r in seconds)
    summary = {
        "stage": 1, "step": step, "references": len(refs), "copies": len(rollouts),
        "copies_accepted": sum(f["ops"] is not None for f in firsts), "copies_as_written": sum(f["verdict"] == "ok" for f in firsts),
        "copies_ran_out_of_room": sum(not f["ended"] for f in firsts),
        "refusals": dict(collections.Counter((f["why"] or f["verdict"])[:50] for f in firsts if f["ops"] is None).most_common(5)),
        "fit_first_try_all": mean(r["first_fit"] or 0.0 for r in rollouts), "fit_first_try_accepted": mean(r["first_fit"] for r in rollouts),
        "fit_after_refine_all": mean(r["best_fit"] if r["second_fit"] is None else r["second_fit"] for r in rollouts if r["first_fit"] is not None),
        "fit_best_of_a_reference": mean((best_now[name]["best_fit"] or 0.0) if name in best_now else 0.0 for name in refs),
        "fit_archive": mean(archive[name]["fit"] if name in archive else 0.0 for name in refs), "references_improved": improved,
        "archive_from_the_script": sum(entry["step"] == 0 for entry in archive.values()), "archive_from_the_model": sum(entry["step"] > 0 for entry in archive.values()),
        "fit_of_the_script_tracings": mean(ref["traced_fit"] for ref in refs.values()), "tracing_paint_steps": paint_steps or "all",
        "score": "overlap and look" if look else "overlap", "tracings_compete": traced, "described_request": DESCRIBED,
        "judge": judge_report.get("model", "asked, no answer") if judging else "off", "judge_first_try_accepted": mean(r["first_judge"] for r in rollouts), "judge_best_of_a_reference": mean(r[better(r) + "_judge"] for r in tops),
        "judge_references_without_a_rating": len(judge_report.get("refused_or_failed", {})) if judging else None, "judge_calls": judge_report.get("calls"),
        "judge_tokens": [judge_report.get("input_tokens"), judge_report.get("output_tokens")] if judging else None,
        "judge_cost_usd": judge_cost(judge_report), "judge_seconds": judge_report.get("seconds"),
        "overlap_first_try_accepted": mean(r["first_overlap"] for r in rollouts), "look_first_try_accepted": mean(r["first_look"] for r in rollouts),
        "overlap_best_of_a_reference": mean(r[better(r) + "_overlap"] for r in tops), "look_best_of_a_reference": mean(r[better(r) + "_look"] for r in tops),
        "best_copy_nearest_reference_is_its_own": mean(float(n == r["ref"]) for r, n in zip(tops, near) if n), "best_copy_nearest_reference_is_the_same_thing": mean(float(refs[n]["thing"] == refs[r["ref"]]["thing"]) for r, n in zip(tops, near) if n),
        "washes_crossing_themselves": mean(float(crosses(op[1])) for f in firsts if f["ops"] for op in f["ops"] if op[0] == "wash"),
        "steps_a_copy": mean(len(f["ops"]) for f in firsts if f["ops"]), "tokens_a_copy": mean(f["tokens"] for f in firsts if f["ops"]),
        "refine_keep": verdicts.get("keep", 0), "refine_edited": len(edited), "refine_refused": verdicts.get("refused", 0), "refine_ran_out_of_room": sum(not r["second"]["ended"] for r in seconds),
        "refine_better": sum(r["second_fit"] > r["first_fit"] + 0.01 for r in edited), "refine_worse": sum(r["second_fit"] < r["first_fit"] - 0.01 for r in edited),
        "refine_mean_change": mean(r["second_fit"] - r["first_fit"] for r in edited),
        "rows": dict(collections.Counter(row["kind"] for row in rows + refine)), "replayed_refine_rows": len(replay),
        "reward": REWARD or "half judge, half measured", "copies_with_a_line_left_out": sum(r["first_clean"] == 0.0 for r in rollouts), "copies_repaired": sum(r["first_clean"] == 0.5 for r in rollouts),
        "human_scored": None if HUMAN is None else len(HUMAN), "human_mean": None if not HUMAN else mean(HUMAN.values()),
        "human_mean_of_the_best_copy": None if not HUMAN else mean(r["human"] or 0.0 for r in tops),
    }  # fmt: skip
    made = [training_row(row, refs) for row in rows + refine + replay]
    if made:
        summary["dataset"] = round_select.write_dataset(made, os.path.join(folder, "dataset"), rng)
        long_folder = os.path.join(folder, "dataset-long")
        try:  # the step can train without this dataset, so a failure here must not stop it
            shutil.rmtree(long_folder, ignore_errors=True)
            summary["dataset_long"] = round_select.write_dataset(made, long_folder, random.Random(step), max_row=plan.get("long_length", LONG_ROW + 86) - 86)
        except Exception as error:  # noqa: BLE001
            shutil.rmtree(long_folder, ignore_errors=True)
            summary["dataset_long"] = {"failed": repr(error)[:200]}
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
    cells = []
    for name, ref in sorted(refs.items()):
        r = best_now.get(name)
        cells.append((Image.open(ref["picture"]), ref["thing"], "reference"))
        cells.append((common.paint(r["best_ops"]).image if r and r["best_ops"] else None, "best copy this step", f"score {r['best_fit']:.2f}" if r and r["best_fit"] is not None else "none accepted"))
    sheet(cells, os.path.join(folder, "sheet-copies.png"))


if __name__ == "__main__":
    main(int(sys.argv[1]), pre="--pre" in sys.argv[2:])
