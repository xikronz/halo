"""A judge tuned on the user's own votes: OpenAI's gpt-6-sol scores the tries of one request on the user's scale, from
a prompt that holds the user's description of the scale and examples of the scores they gave (the user, 2026-12-10:
"prompt tune the LLM judge so its more aligned with my preferences and upweight it to eat up my voting ... give it a
-1, 1 scale and tell it explicitly that -/+4 are labels/scores for extremely bad drawings that are incomprehensible
with blobs and missing coherence or a really, really nice/perfect drawing. give it some in context examples of my
scores as well from the full spectrum of votes i gave").

    python scripts/judge_pref.py <spec.json> <out.json> --split dev|test|examples [--limit n]       tuning: groups of
                                                                    runs/judge-pref/groups.jsonl (scripts/judge_pref_data.py)
    python scripts/judge_pref.py <spec.json> <result.json> --request <request.json>                  use: the request
                                                                    file of scripts/judge_openai.py ("prompt" + "attempts")
    JUDGE_DRY=1 ...   builds the first request and prints its size without calling the API.

Run inside the container (PIL, openai). The key is read from JUDGE_KEY_FILE (no default) and is
never printed. Every picture in a request (the tries to score and the scored examples) leaves this machine for the
OpenAI API, with the request texts and the example scores.

spec.json  {"name": str,
            "system": str,          the rubric: the scale, what the person likes and dislikes
            "intro": str,           optional words before the scored examples
            "examples": [{"group": <group id of the examples split>, "tries": [k, ...] (optional: all), "comment": str (optional)}, ...],
            "ask": str,             optional words after the paintings to score
            "scale": [-4, -1, -0.5, 0, 0.5, 1, 4], "reasons": false (true: a short reason before each score),
            "example_side": 256, "side": 512, "detail": "auto", "reasoning_effort": "medium", "model": "gpt-6-sol"}
One call a group: the system rubric, then the scored examples (always in the same order, so the API can cache that
part), then the group's tries in an order shuffled per group, each scored through a JSON schema.
Answers are kept in runs/judge-pref/cache/<hash of the spec>/, so a group is paid for once per spec. Every call's
tokens and estimated cost go to runs/judge-pref/spend.jsonl; no call is started once JUDGE_PREF_TAG's calls have cost
JUDGE_PREF_BUDGET_USD (default 6) or all calls together JUDGE_PREF_TOTAL_USD (default 40).
The test split is refused unless JUDGE_PREF_ALLOW_TEST=1, and examples must come from the examples split: the honest
number is the one on things the prompt never showed and was never tuned on.
"""
import base64
import hashlib
import io
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402  (the run folders: common.RUNS)
ROOT = os.path.join(common.RUNS, "judge-pref")
KEY_FILE = os.environ.get("JUDGE_KEY_FILE") or ""
WORKERS = int(os.environ.get("JUDGE_WORKERS", 8))
TAG = os.environ.get("JUDGE_PREF_TAG", "lead")
TAG_BUDGET = float(os.environ.get("JUDGE_PREF_BUDGET_USD", 6))
TOTAL_BUDGET = float(os.environ.get("JUDGE_PREF_TOTAL_USD", 40))
PRICE = {"input": 2.0, "cached": 0.5, "output": 10.0}  # dollars a million tokens, as scripts/copy_select.py counts gpt-6-sol (cached input estimated at a quarter)
SCALE = [-4, -1, -0.5, 0, 0.5, 1, 4]
LEDGER = os.path.join(ROOT, "spend.jsonl")
_pictures, _lock = {}, threading.Lock()


def picture(path, side, detail):
    key = (path, side)
    if key not in _pictures:
        from PIL import Image

        image = Image.open(path).convert("RGB")
        if image.size != (side, side):
            image = image.resize((side, side), Image.Resampling.LANCZOS)
        data = io.BytesIO()
        image.save(data, format="JPEG", quality=90)
        _pictures[key] = "data:image/jpeg;base64," + base64.standard_b64encode(data.getvalue()).decode()
    part = {"type": "image_url", "image_url": {"url": _pictures[key]}}
    if detail in ("low", "high"):
        part["image_url"]["detail"] = detail
    return part


def number(value):
    value = float(value)
    return ("+" if value > 0 else "") + (str(int(value)) if value == int(value) else str(value))


def spec_of(path):
    spec = json.load(open(path))
    spec = {"intro": "", "examples": [], "ask": "", "scale": SCALE, "reasons": False, "example_side": 256, "side": 512, "detail": "auto", "reasoning_effort": "medium", "model": os.environ.get("JUDGE_MODEL", "gpt-6-sol"), **spec}
    if not spec.get("system", "").strip():
        raise SystemExit("the spec has no system rubric")
    return spec


def spec_hash(spec):
    kept = {key: spec[key] for key in ("system", "intro", "examples", "ask", "scale", "reasons", "example_side", "side", "detail", "reasoning_effort", "model")}
    return hashlib.sha1(json.dumps(kept, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def groups_of():
    return {group["id"]: group for group in map(json.loads, open(os.path.join(ROOT, "groups.jsonl")))}


def example_parts(spec, known):
    """The scored examples as message parts: for each, its request, then each shown try with the user's score."""
    parts = []
    if spec["examples"]:
        parts.append({"type": "text", "text": spec["intro"] or "First, paintings this person has already scored, each with the request it was painted from and the score they gave."})
    for index, example in enumerate(spec["examples"], 1):
        group = known.get(example["group"])
        if group is None:
            raise SystemExit(f"example group {example['group']!r} is not in groups.jsonl")
        if group["split"] != "examples" and os.environ.get("JUDGE_PREF_ANY_EXAMPLES") != "1":
            raise SystemExit(f"example group {example['group']!r} is in the {group['split']} split: examples must come from the examples split")
        wanted = example.get("tries")
        tries = [t for t in group["tries"] if wanted is None or t["k"] in wanted]
        if wanted is not None:
            tries.sort(key=lambda t: wanted.index(t["k"]))
        parts.append({"type": "text", "text": f"Example {index}. Request: \"{group['request']}\"" + (f"\n{example['comment']}" if example.get("comment") else "")})
        for t in tries:
            parts += [picture(t["picture"], spec["example_side"], spec["detail"]), {"type": "text", "text": f"The person's score: {number(t['vote'])}"}]
    return parts


def content_of(spec, examples, request, attempts, seed):
    """(the user message's content, the attempts in the order they are shown)."""
    attempts = list(attempts)
    random.Random(seed).shuffle(attempts)  # the order a try is shown in must not favour it
    content = list(examples) + [{"type": "text", "text": ("Now the paintings to score. " if examples else "") + f"Request: \"{request}\""}]
    for index, attempt in enumerate(attempts, 1):
        content += [{"type": "text", "text": f"Painting {index}:"}, picture(attempt["picture"], spec["side"], spec["detail"])]
    content.append({"type": "text", "text": (spec["ask"] + "\n" if spec["ask"] else "") + f"Score paintings 1 to {len(attempts)}."})
    return content, attempts


def schema_of(spec):
    row = {"painting": {"type": "integer"}}
    if spec["reasons"]:
        row["why"] = {"type": "string"}
    row["score"] = {"type": "number", "enum": [float(value) for value in spec["scale"]]}
    return {"type": "object", "properties": {"scores": {"type": "array", "items": {"type": "object", "properties": row, "required": list(row), "additionalProperties": False}}}, "required": ["scores"], "additionalProperties": False}


def spent():
    mine = total = 0.0
    if os.path.exists(LEDGER):
        for line in open(LEDGER):
            try:
                entry = json.loads(line)
            except ValueError:  # a line cut short by a writer that was killed: not a reason to stop every judge run
                continue
            total += entry["usd"]
            mine += entry["usd"] if entry["tag"] == TAG else 0.0
    return mine, total


def main(argv):
    spec_path, target = argv[0], argv[1]
    options = dict(zip(argv[2::2], argv[3::2]))
    spec = spec_of(spec_path)
    known = groups_of() if (spec["examples"] or "--request" not in options) and os.path.exists(os.path.join(ROOT, "groups.jsonl")) else {}  # a spec without examples needs no groups file to score a request
    if "--request" in options:  # the request file of scripts/judge_openai.py
        items = [{"id": item["ref"], "request": item["prompt"], "tries": [{"id": a["id"], "picture": a["picture"]} for a in item["attempts"]]} for item in json.load(open(options["--request"]))["references"] if item["attempts"]]
    else:
        part = options.get("--split", "dev")
        if part == "test" and os.environ.get("JUDGE_PREF_ALLOW_TEST") != "1":
            raise SystemExit("the test split is for the one final check: refused (JUDGE_PREF_ALLOW_TEST=1 allows it)")
        items = [group for group in known.values() if part == "all" or group["split"] == part]
        if "--limit" in options:
            items = items[: int(options["--limit"])]
    examples = example_parts(spec, known)
    cache = os.path.join(ROOT, "cache", spec_hash(spec))
    os.makedirs(cache, exist_ok=True)
    # An answer is kept under the group's name AND its pictures (path and size): the same thing painted again in a
    # later round is another group and must be judged again.
    stored = lambda item: os.path.join(cache, hashlib.sha1(json.dumps([item["id"], [[t["id"], t["picture"], os.path.getsize(t["picture"])] for t in item["tries"]]], ensure_ascii=False).encode()).hexdigest()[:24] + ".json")  # noqa: E731
    if os.environ.get("JUDGE_DRY") == "1":
        content, attempts = content_of(spec, examples, items[0]["request"], items[0]["tries"], items[0]["id"])
        print(f"dry: spec {spec['name']} ({spec_hash(spec)}), {len(items)} groups; a request holds {sum(part['type'] == 'image_url' for part in content)} pictures ({sum(part['type'] == 'image_url' for part in examples)} in examples), {sum(len(json.dumps(part)) for part in content) // 1000} kB, system {len(spec['system'])} characters")
        return
    if not os.path.exists(KEY_FILE):
        print("no key file at", KEY_FILE, flush=True)
        sys.exit(2)
    import openai

    client = openai.OpenAI(api_key=open(KEY_FILE).read().strip(), max_retries=4, timeout=240.0)
    out = {"spec": spec["name"], "spec_hash": spec_hash(spec), "ratings": {}, "why": {}, "refused_or_failed": {}, "calls": 0, "from_cache": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "usd": 0.0, "seconds": 0.0, "model": spec["model"]}
    begun = time.time()

    def judge(item):
        if os.path.exists(stored(item)):
            return item, json.load(open(stored(item))), None, None
        with _lock:
            mine, total = spent()
        if mine >= TAG_BUDGET or total >= TOTAL_BUDGET:
            return item, None, f"budget reached ({TAG}: {mine:.2f} of {TAG_BUDGET}, all: {total:.2f} of {TOTAL_BUDGET} dollars)", None
        content, attempts = content_of(spec, examples, item["request"], item["tries"], item["id"])
        try:
            response = client.chat.completions.create(
                model=spec["model"],
                messages=[{"role": "system", "content": spec["system"]}, {"role": "user", "content": content}],
                response_format={"type": "json_schema", "json_schema": {"name": "scores", "strict": True, "schema": schema_of(spec)}},
                reasoning_effort=spec["reasoning_effort"],
                max_completion_tokens=12000,
            )
        except openai.RateLimitError as error:
            return item, None, f"rate limited after retries: {str(error)[:80]}", None
        except openai.APIStatusError as error:
            return item, None, f"API error {error.status_code}: {str(error)[:160]}", None
        except openai.APIConnectionError as error:
            return item, None, f"connection error: {str(error)[:80]}", None
        usage, choice = response.usage, response.choices[0]
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        usd = ((usage.prompt_tokens - cached) * PRICE["input"] + cached * PRICE["cached"] + usage.completion_tokens * PRICE["output"]) / 1e6
        with _lock:
            with open(LEDGER, "a") as f:
                f.write(json.dumps({"time": round(time.time()), "tag": TAG, "spec": spec["name"], "hash": spec_hash(spec), "group": item["id"], "input": usage.prompt_tokens, "cached": cached, "output": usage.completion_tokens, "usd": round(usd, 5)}) + "\n")
        used = {"input": usage.prompt_tokens, "cached": cached, "output": usage.completion_tokens, "usd": usd}
        if choice.finish_reason != "stop" or getattr(choice.message, "refusal", None):
            return item, None, f"stopped with {choice.finish_reason}{', refused' if getattr(choice.message, 'refusal', None) else ''}", used
        try:
            listed = json.loads(choice.message.content)["scores"]
            if len(listed) != len(attempts):  # a painting listed twice would take the later score without a word
                return item, None, f"{len(listed)} scores for {len(attempts)} paintings", used
            rows = {int(row["painting"]): row for row in listed}
            given = {index: float(row["score"]) for index, row in rows.items()}
        except (ValueError, KeyError, TypeError):
            return item, None, "answer could not be read", used
        if set(given) != set(range(1, len(attempts) + 1)):
            return item, None, f"scored paintings {sorted(given)} of {len(attempts)}", used
        answer = {"ratings": {attempt["id"]: given[index] for index, attempt in enumerate(attempts, 1)}, "why": {attempt["id"]: rows[index].get("why") for index, attempt in enumerate(attempts, 1) if rows[index].get("why")}}
        json.dump(answer, open(stored(item) + ".new", "w"), ensure_ascii=False)
        os.replace(stored(item) + ".new", stored(item))
        return item, answer, None, used

    def save():
        out["seconds"], out["usd"] = round(time.time() - begun, 1), round(out["usd"], 4)
        json.dump(out, open(target + ".new", "w"), ensure_ascii=False)
        os.replace(target + ".new", target)

    with ThreadPoolExecutor(WORKERS) as pool:
        for future in as_completed([pool.submit(judge, item) for item in items]):
            item, answer, why, used = future.result()
            with _lock:
                if used is not None:
                    out["calls"] += 1
                    out["input_tokens"] += used["input"]
                    out["cached_tokens"] += used["cached"]
                    out["output_tokens"] += used["output"]
                    out["usd"] += used["usd"]
                elif answer is not None:
                    out["from_cache"] += 1
                if answer is None:
                    out["refused_or_failed"][item["id"]] = why
                else:
                    out["ratings"].update(answer["ratings"])
                    out["why"].update(answer.get("why") or {})
                save()
    save()
    print(f"judge {spec['name']} ({out['spec_hash']}, {spec['model']}): {len(items)} groups, {out['calls']} calls, {out['from_cache']} from the cache, {len(out['ratings'])} scores, {len(out['refused_or_failed'])} groups without ({'; '.join(sorted(set(out['refused_or_failed'].values())))[:200]}), {out['input_tokens']} input tokens ({out['cached_tokens']} cached), {out['output_tokens']} output, about ${out['usd']:.2f}, {out['seconds']} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
