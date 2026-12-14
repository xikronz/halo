"""The pages of a sampled run: the judge scores the tries of each thing, the best go on the page with the poem.

    python scripts/poem_page.py <run folder> [--no-judge] [--ratings <file>] [--poem-judge] [--variants 3] [--px 1.5]
    --variants takes 1 to 26: the arrangements made of each page.

Reads <run folder>/episodes.jsonl (scripts/poem_sample.py). CPU only: numpy, scipy, Pillow; the judge also needs
the openai package and its key file, as scripts/judge_pref.py says. For each ask:
  1. Every painted try is rendered and saved as the tile the judge was tuned on (320 pixels, JPEG).
  2. scripts/judge_pref.py with runs/stage3b/judge-spec.json rates the tries of each thing as one group, on the
     user's scale (-4 .. 4). Without a key file, or with --no-judge, the tries are ordered by harness.sanity alone.
     When the judge leaves tries unrated (its budget is used up, a group failed, it did not end in 10 minutes), a
     line that starts "no rating for" says how many and why.
  3. harness.page_things takes the best try of each thing; on a stack or scatter page the best four and, if
     the judge did not dislike it, the fifth (a stack shows three or four of them, and the record keeps only
     those that one of the page's arrangements shows); on a plate the best alone.
  4. harness.choose_poem takes the candidate nearest its form. With --poem-judge the judge's model also rates the
     candidates that hold the form; the best rated of those that hold it exactly is printed, or the best rated
     of the others when none holds it exactly. The judge only rates.
  5. leaf.layout.plan arranges the page from --variants seeds. The page is the arrangement of the type drawn for
     the ask's own seed, the cheapest when several seeds drew that type; leaf.page.compose paints it.
Writes <run folder>/pages/<n>-<words of the ask>.png, a .json beside it (the plan, the poem, which tries were
taken and their ratings), the other arrangements as -b.png, -c.png, and prints one line a page.
The date on a page is the day it was sampled; its number counts the pages made so far (runs/pages.log).
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(HERE)
import common  # noqa: E402
import harness  # noqa: E402
import verse  # noqa: E402
from leaf import layout, page, typed  # noqa: E402

SPEC = os.environ.get("WC_JUDGE_SPEC") or os.path.join(common.RUNS, "stage3b", "judge-spec.json")
TAG = os.environ.get("JUDGE_PREF_TAG") or "pages"
LOG = os.environ.get("WC_PAGES_LOG") or os.path.join(common.RUNS, "pages.log")


def judge_paintings(run, episodes):
    """thing -> {try number -> rating} for every ask, and the judge's one-line reasons. None when the judge could
    not be asked (no key file). When it rated fewer tries than it was asked, a line that starts "no rating for"
    says how many are missing and why."""
    folder = os.path.join(run, "judge")
    os.makedirs(folder, exist_ok=True)
    groups = []
    for e in episodes:
        for t, thing in enumerate(e["things"]):
            attempts = []
            for try_ in thing["tries"]:
                if not try_.get("ops"):
                    continue
                tile = os.path.join(folder, f"{e['n']}-{t}-{try_['k']}-{hashlib.sha1(json.dumps(try_['ops'], sort_keys=True).encode()).hexdigest()[:10]}.jpg")  # named after its program too: a run sampled again has other paintings under the same numbers
                if not os.path.exists(tile):
                    common.paint(try_["ops"]).image.convert("RGB").resize((320, 320), Image.Resampling.LANCZOS).save(tile, quality=88)
                attempts.append({"id": f"{e['n']}|{t}|{try_['k']}", "picture": tile})
            if len(attempts) > 1:  # the judge grades inside a group: one try alone has nothing to be graded against
                groups.append({"ref": f"{os.path.basename(os.path.normpath(run))}-{e['n']}-{t}-{thing['name']}", "prompt": thing["judge_ask"], "attempts": attempts})
    if not groups:
        return {}, {}
    request, result = os.path.join(folder, "request.json"), os.path.join(folder, "result.json")
    json.dump({"references": groups}, open(request, "w"), ensure_ascii=False, indent=1)
    if os.path.exists(result):
        os.remove(result)  # an earlier run's answer is not this run's
    asked, out = sum(len(group["attempts"]) for group in groups), {}
    for attempt in range(3):  # the judge keeps its good answers, so asking again asks only the groups that failed
        try:
            code = subprocess.run([sys.executable, os.path.join(HERE, "scripts", "judge_pref.py"), SPEC, result, "--request", request], cwd=HERE, env={**os.environ, "JUDGE_PREF_TAG": TAG}, timeout=600).returncode
        except subprocess.TimeoutExpired:  # the judge saves after every group: what it had is in the result file
            code = "none (stopped after 10 minutes)"
        if code == 2:
            return None
        out = json.load(open(result)) if os.path.exists(result) else {}
        failed = out.get("refused_or_failed", {})
        if code == 0 and len(out.get("ratings", {})) >= asked and not failed:
            break
        print(f"judge: exit code {code}, {len(out.get('ratings', {}))} of {asked} tries rated, {len(failed)} group(s) without an answer: {list(failed.values())[:2]}", flush=True)
        if attempt == 2 or (failed and all(str(why).startswith("budget reached") for why in failed.values())):
            break  # asking again cannot change a budget that is used up
        time.sleep(20 * (attempt + 1))
    short = asked - len(out.get("ratings", {}))
    if short > 0:
        reasons = "; ".join(sorted(set(str(why) for why in out.get("refused_or_failed", {}).values()))) or f"the judge's exit code: {code}"
        print(f"no rating for {short} of {asked} tries ({reasons[:200]}): these are ordered by harness.sanity", flush=True)
    return read_ratings(out)


def read_ratings(result):
    """The judge's result file as (ask -> thing -> {try number -> rating}, its reasons by try id)."""
    ratings = {}
    for name, score in result.get("ratings", {}).items():
        n, t, k = (int(x) for x in name.split("|"))
        ratings.setdefault(n, {}).setdefault(t, {})[k] = float(score)
    return ratings, result.get("why", {})


POEM_JUDGE = (
    "You rate short poems for a small illustrated book, as its editor would. All the poems you are shown answer one request. "
    "Rate each from 0 to 10: does it answer the request, does it show something that can be seen or touched, does it leave something unsaid, "
    "is every word needed, does it read aloud without a stumble. A list of nouns, a slogan, an explanation or a greeting-card line is low. "
    "Give each poem its number and its rating."
)


def judge_poems(episodes):
    """ask -> {candidate id -> rating 0..10} for the candidates that hold their form. Asks the model
    scripts/judge_pref.py asks, the same way, and writes its cost to the same ledger. {} when it cannot be asked."""
    sys.path.append(os.path.join(HERE, "scripts"))
    os.environ.setdefault("JUDGE_PREF_TAG", TAG)  # judge_pref reads its tag when it is imported; its own default is "lead"
    import judge_pref

    if not os.path.exists(judge_pref.KEY_FILE):
        print("poem judge: no key file at", judge_pref.KEY_FILE, flush=True)
        return {}
    import openai

    client = openai.OpenAI(api_key=open(judge_pref.KEY_FILE).read().strip(), max_retries=4, timeout=180.0)
    model = os.environ.get("JUDGE_MODEL", "gpt-6-sol")
    schema = {"type": "object", "properties": {"scores": {"type": "array", "items": {"type": "object", "properties": {"poem": {"type": "integer"}, "rating": {"type": "number"}}, "required": ["poem", "rating"], "additionalProperties": False}}}, "required": ["scores"], "additionalProperties": False}
    out = {}
    for e in episodes:
        pool = [c for c in e.get("poems", []) if c["ok"]]
        if len(pool) < 2:
            continue
        mine, total = judge_pref.spent()
        if mine >= judge_pref.TAG_BUDGET or total >= judge_pref.TOTAL_BUDGET:
            print(f"poem judge, ask {e['n']}: the budget is used up ({judge_pref.TAG}: {mine:.2f} of {judge_pref.TAG_BUDGET}, all: {total:.2f} of {judge_pref.TOTAL_BUDGET} dollars)", flush=True)
            continue
        shown = "\n\n".join(f"Poem {i + 1}:\n" + "\n".join(c["lines"]) for i, c in enumerate(pool))
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": POEM_JUDGE}, {"role": "user", "content": f"Request: \"{e['ask']}\" ({e['form']})\n\n{shown}"}],
                response_format={"type": "json_schema", "json_schema": {"name": "scores", "strict": True, "schema": schema}},
                reasoning_effort="medium",
                max_completion_tokens=6000,
            )
        except openai.OpenAIError as error:
            print(f"poem judge, ask {e['n']}: {str(error)[:160]}", flush=True)
            continue
        usage = response.usage
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        usd = ((usage.prompt_tokens - cached) * judge_pref.PRICE["input"] + cached * judge_pref.PRICE["cached"] + usage.completion_tokens * judge_pref.PRICE["output"]) / 1e6
        with open(judge_pref.LEDGER, "a") as f:
            f.write(json.dumps({"time": round(time.time()), "tag": judge_pref.TAG, "spec": "poems", "hash": "-", "group": e["ask"][:60], "input": usage.prompt_tokens, "cached": cached, "output": usage.completion_tokens, "usd": round(usd, 5)}) + "\n")
        try:
            listed = json.loads(response.choices[0].message.content)["scores"]
            out[e["n"]] = {pool[int(item["poem"]) - 1]["id"]: float(item["rating"]) for item in listed if 1 <= int(item["poem"]) <= len(pool)}
        except (ValueError, KeyError, TypeError, IndexError) as error:
            print(f"poem judge, ask {e['n']}: answer not read ({error})", flush=True)
    return out


def number_of(run, n):
    """The page's number: the pages made before it, plus one. A page made again keeps its number."""
    name = f"{os.path.abspath(run)}#{n}"
    lines = [line.rstrip("\n") for line in open(LOG)] if os.path.exists(LOG) else []
    if name in lines:
        return lines.index(name) + 1
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(name + "\n")
    return len(lines) + 1


FLAGS = {"--no-judge": False, "--poem-judge": False, "--ratings": True, "--variants": True, "--px": True}  # flag -> a value follows it
MOST = 26  # arrangements of a page: the page itself, then -b.png to -z.png


def arguments(argv):
    """(run folder, the flags given, the values of the flags that take one). A call that cannot be read ends the
    script with the usage and, on the last line, what is wrong in the call."""
    flags, values, wrong = [], {}, []
    run = argv[0] if argv and not argv[0].startswith("--") else None
    rest = list(argv[1:] if run else argv)
    if run is None:
        wrong.append("the run folder comes first")
    elif not os.path.exists(os.path.join(run, "episodes.jsonl")):
        wrong.append(f"{run} is not a sampled run: it has no episodes.jsonl")
    while rest:
        arg = rest.pop(0)
        if arg not in FLAGS:
            wrong.append(f"not a flag of poem_page.py: {arg}")
        elif not FLAGS[arg]:
            flags.append(arg)
        elif not rest or rest[0].startswith("--"):
            wrong.append(f"{arg} needs a value")
        else:
            values[arg] = rest.pop(0)
    for name, number in (("--variants", int), ("--px", float)):
        try:
            values[name] = number(values[name]) if name in values else {"--variants": 3, "--px": 1.5}[name]
        except ValueError:
            wrong.append(f"{name} needs a number, {values[name]} was given")
    if wrong:
        raise SystemExit("\n".join(line.strip() for line in __doc__.split("\n\n")[1].splitlines()) + "\n" + "; ".join(wrong))  # the fault last: jobs/poem_page.sh shows the log's last line in the status
    return run, flags, values


def main(argv):
    run, flags, values = arguments(argv)
    asked, px = values["--variants"], values["--px"]
    variants = min(MOST, max(1, asked))
    if variants != asked:
        print(f"--variants {asked}: {variants} made (1 to {MOST})", flush=True)
    episodes = [json.loads(line) for line in open(os.path.join(run, "episodes.jsonl"))]
    out = os.path.join(run, "pages")
    os.makedirs(out, exist_ok=True)
    stored = values.get("--ratings")
    if stored:  # ratings the judge gave before, in its result file's form: {"ratings": {"<ask>|<thing>|<try>": score}, "why": {...}}
        found = read_ratings(json.load(open(stored)))
    else:
        found = None if "--no-judge" in flags else judge_paintings(run, episodes)
    if found is None:
        print(f"no judge: {'--no-judge' if '--no-judge' in flags else 'no key file'}; the tries are ordered by harness.sanity (painted as written, share of the sheet covered, number of steps)", flush=True)
    ratings, why = found or ({}, {})
    scores = judge_poems(episodes) if "--poem-judge" in flags else {}
    faces = {role: typed.find(role)[0] for role in ("typewriter", "typewriter-bold", "serif", "sans", "seal", "mono-bold")}
    print("fonts: " + ", ".join(f"{role} = {os.path.basename(path) if path else 'Pillow built-in'}" for role, path in faces.items()) + f". To set one, put <role>.ttf in {os.path.join(HERE, 'fonts')} (leaf/typed.py)", flush=True)
    made = 0
    for e in episodes:
        kind, picked, names, notes = harness.page_things(e, ratings.get(e["n"], {}))
        poem = harness.choose_poem(e, scores.get(e["n"]))
        slug = "-".join(re.findall(r"[a-z]+", e["ask"].lower())[:6]) or "page"
        base = os.path.join(out, f"{e['n']:02d}-{slug}")
        if not picked or poem is None:
            reasons = ([] if picked else ["nothing was painted"]) + (["no poem was written"] if poem is None else [])
            print(f"ask {e['n']} \"{e['ask']}\": NO PAGE ({'; '.join(reasons + [note for note in notes if note not in reasons])})", flush=True)
            continue
        if not poem["held"]:
            notes.append(f"no poem held the form: the nearest is printed ({'; '.join(poem['faults'])})")
        programs = [try_["ops"] for try_ in picked]
        pieces = page.pieces_of(programs)
        number = number_of(run, e["n"])
        parts = verse.parts(poem["lines"], e["form"], np.random.default_rng(e["seed"] + 7))
        plans = []
        for v in range(variants):
            try:
                plans.append(layout.plan(kind, pieces, parts, seed=e["seed"] + v, card=harness.card_for_layout(e), date=e["date"], number=number, names=names))
            except ValueError as error:
                notes.append(f"arrangement {v}: {error}")
        if not plans:
            print(f"ask {e['n']} \"{e['ask']}\": NO PAGE ({'; '.join(notes)})", flush=True)
            continue
        mode = plans[0]["score"]["mode"]  # the type drawn for the page's own seed: a cost compares arrangements of one type only
        plans.sort(key=lambda plan: (plan["score"]["mode"] != mode, plan["score"]["cost"]))
        for v in range(1, MOST):  # arrangements an earlier run with more variants left beside this page
            if os.path.exists(f"{base}-{chr(ord('a') + v)}.png"):
                os.remove(f"{base}-{chr(ord('a') + v)}.png")
        for v, plan in enumerate(plans):
            page.compose(plan, programs, px=px, pieces=pieces).save(base + ("" if v == 0 else f"-{chr(ord('a') + v)}") + ".png")
        shown = {place["piece"] for plan in plans for place in plan["paintings"]}
        picked = [try_ for i, try_ in enumerate(picked) if i in shown]  # the tries the printed pages show (programs keeps them all: the plans point into it)
        record = dict(ask=e["ask"], form=e["form"], about=e["about"], date=e["date"], number=number, kind=kind, card=e["card"], poem={key: poem[key] for key in ("id", "round", "lines", "counts", "off", "held", "faults")}, poem_rating=scores.get(e["n"], {}).get(poem["id"]),
                      things=[dict(try_, why=why.get(f"{e['n']}|{try_['thing']}|{try_['k']}")) for try_ in picked], notes=notes, plan=plans[0], programs=programs)
        json.dump(record, open(base + ".json", "w"), ensure_ascii=False, indent=1)
        made += 1
        rated = ", ".join(f"{try_['name']} #{try_['k']}" + ("" if try_["rating"] is None else f" ({try_['rating']:+g})") for try_ in picked)
        print(f"ask {e['n']} \"{e['ask']}\": {kind} page {number} -> {base}.png | {' / '.join(poem['lines'])} | {rated}{' | ' + '; '.join(notes) if notes else ''}", flush=True)
    print(f"{made} of {len(episodes)} pages made in {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
