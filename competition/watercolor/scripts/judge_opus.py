"""The judge of stage 1's copies: Claude Opus 5.5 rates how closely each attempt recreates its reference.

    PYTHONPATH=vendor python scripts/judge_opus.py <request.json> <result.json>

Run as its own process (scripts/copy_select.py starts it and gives it a time limit), with the Anthropic SDK from
watercolor/vendor so that nothing in the container's own packages changes. The key is read from the file
JUDGE_KEY_FILE names (no default); without it the process ends with code 2 and the step
is scored without a judge.

One request per reference: the reference, then every attempt at it (this step's copies, their edited versions and
the best copy kept so far), in an order shuffled per request, each rated 0 to 10. Every picture in the request and
the reference itself leave this machine for the Anthropic API.

request.json  {"references": [{"ref": name, "reference": path, "attempts": [{"id": "...", "picture": path}, ...]}]}
result.json   {"ratings": {id: 0..1}, "refused_or_failed": {ref: why}, "calls": n, "input_tokens": n,
               "output_tokens": n, "seconds": s}; written again as answers arrive, so a run that is stopped keeps
               what it has. Server-side fallback to another model is left off on purpose: a rating from a different
               judge would not be comparable, and a reference without a rating keeps the score it had.
"""

import base64
import io
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

MODEL = "claude-opus-5-5"
KEY_FILE = os.environ.get("JUDGE_KEY_FILE") or ""
SECONDS = float(os.environ.get("JUDGE_SECONDS", 480))  # no request is started after this long
WORKERS = int(os.environ.get("JUDGE_WORKERS", 8))
SIDE = 512
RUBRIC = (
    "You are judging attempts to copy a watercolor painting. The first picture is the painting. Each attempt was "
    "painted by a program that was shown the painting and tried to recreate it.\n"
    "Rate every attempt from 0 to 10 for how closely it recreates the painting: is it recognisably the same thing, "
    "with the same shapes in the same places, at the same sizes, in the same colours, with its characteristic "
    "details?\n"
    "10: could be mistaken for the painting. 7: clearly the same thing, with the main shapes, colours and details "
    "right. 4: about the right colours in about the right place, but the thing is hard to recognise. 1: blobs or "
    "marks that do not read as the painting. 0: blank or unrelated.\n"
    "Judge closeness to the painting only, not which attempt is the nicer picture. Use the whole scale, and let the "
    "ratings of different attempts show how they differ."
)
SCHEMA = {
    "type": "object",
    "properties": {
        "ratings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"attempt": {"type": "integer"}, "rating": {"type": "integer"}},
                "required": ["attempt", "rating"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ratings"],
    "additionalProperties": False,
}


def picture(path):
    from PIL import Image

    image = Image.open(path).convert("RGB")
    if image.size != (SIDE, SIDE):
        image = image.resize((SIDE, SIDE), Image.Resampling.LANCZOS)
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=92)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(data.getvalue()).decode()}}


def main(source, target):
    begun = time.time()
    if not os.path.exists(KEY_FILE):
        print("no key file at", KEY_FILE, flush=True)
        sys.exit(2)
    import anthropic

    client = anthropic.Anthropic(api_key=open(KEY_FILE).read().strip(), max_retries=4, timeout=180.0)
    references = json.load(open(source))["references"]
    out = {"ratings": {}, "refused_or_failed": {}, "calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0, "model": MODEL}
    lock = threading.Lock()

    def save():
        out["seconds"] = round(time.time() - begun, 1)
        json.dump(out, open(target + ".new", "w"))
        os.replace(target + ".new", target)

    def judge(item):
        if time.time() - begun > SECONDS:
            return item["ref"], None, "time was up before this request", None
        attempts = list(item["attempts"])
        random.Random(item["ref"]).shuffle(attempts)  # the order an attempt is shown in must not favour a turn
        content = [{"type": "text", "text": "The painting:"}, picture(item["reference"])]
        for number, attempt in enumerate(attempts, 1):
            content += [{"type": "text", "text": f"Attempt {number}:"}, picture(attempt["picture"])]
        content.append({"type": "text", "text": f"Rate attempts 1 to {len(attempts)}."})
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=RUBRIC,
                thinking={"type": "adaptive"},
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": content}],
            )
        except anthropic.RateLimitError as error:
            return item["ref"], None, f"rate limited after retries: {error.message[:80]}", None
        except anthropic.APIStatusError as error:
            return item["ref"], None, f"API error {error.status_code}: {error.message[:80]}", None
        except anthropic.APIConnectionError as error:
            return item["ref"], None, f"connection error: {str(error)[:80]}", None
        if response.stop_reason != "end_turn":
            return item["ref"], None, f"stopped with {response.stop_reason}", response.usage
        text = next((block.text for block in response.content if block.type == "text"), "")
        try:
            given = {int(row["attempt"]): int(row["rating"]) for row in json.loads(text)["ratings"]}
        except (ValueError, KeyError, TypeError):
            return item["ref"], None, "answer could not be read", response.usage
        if set(given) != set(range(1, len(attempts) + 1)):
            return item["ref"], None, f"rated attempts {sorted(given)} of {len(attempts)}", response.usage
        return item["ref"], {attempt["id"]: min(10, max(0, given[number])) / 10 for number, attempt in enumerate(attempts, 1)}, None, response.usage

    with ThreadPoolExecutor(WORKERS) as pool:
        for future in as_completed([pool.submit(judge, item) for item in references if item["attempts"]]):
            ref, ratings, why, usage = future.result()
            with lock:
                if usage is not None:
                    out["calls"] += 1
                    out["input_tokens"] += usage.input_tokens
                    out["output_tokens"] += usage.output_tokens
                if ratings is None:
                    out["refused_or_failed"][ref] = why
                else:
                    out["ratings"].update(ratings)
                save()
    save()
    print(f"judge {MODEL}: {out['calls']} calls, {len(out['ratings'])} ratings, {len(out['refused_or_failed'])} references without, {out['input_tokens']} input and {out['output_tokens']} output tokens, {out['seconds']} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
