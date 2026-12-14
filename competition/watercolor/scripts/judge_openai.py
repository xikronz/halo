"""The judge of the copies: OpenAI's gpt-6-sol rates how closely each attempt recreates its reference (the user,
2026-12-08; it replaces the Claude Opus 5.5 judge of scripts/judge_opus.py, whose request and result files it shares).

    python scripts/judge_openai.py <request.json> <result.json>

Run as its own process (scripts/copy_select.py starts it and gives it a time limit) with the container's own openai
package. The key is read from the file JUDGE_KEY_FILE names (no default): a job in the
container cannot see a variable exported in a shell. Without the file the process ends with code 2 and the step is
scored without a judge.

One request per reference: the reference, then every attempt at it (this step's copies, their edited versions and
the best copy kept so far), in an order shuffled per request, each rated 0 to 10 through a JSON schema. Every
picture in the request and the reference itself leave this machine for the OpenAI API.

request.json  {"references": [{"ref": name, "reference": path, "attempts": [{"id": "...", "picture": path}, ...]}]}
              An entry may carry "prompt", the written request the attempts were painted from (the user, 2026-12-09):
              with a prompt and a reference every attempt gets two ratings, as a painting of the request judged on its
              own and for closeness to the reference (stage 2: the program saw the words, not the picture), and its
              rating is their mean; with a prompt and no reference (new things, the test sheets) one rating, as a
              painting of the request. Both are in "parts": {id: {"request": 0..1, "reference": 0..1}}.
result.json   {"ratings": {id: 0..1}, "refused_or_failed": {ref: why}, "calls": n, "input_tokens": n,
               "output_tokens": n, "seconds": s, "model": "gpt-6-sol"}; written again as answers arrive, so a run
               that is stopped keeps what it has. A reference without a rating keeps the score it had.
JUDGE_DRY=1 builds the first request and prints its size without calling the API.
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

MODEL = os.environ.get("JUDGE_MODEL", "gpt-6-sol")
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
ON_ITS_OWN = (
    "is it recognisably the thing asked for, in the view and framing the request gives, in the colours it names, "
    "with the parts it names (a stem, a handle, stripes, leaves) present and in the right places?\n"
    "10: anyone would say it is that, and every named detail is there. 7: clearly the thing, with most of the named "
    "details right. 4: the right colours or rough shape, but the thing is hard to recognise or its main named parts "
    "are missing. 1: blobs or marks that do not read as the thing. 0: blank or unrelated."
)
RUBRIC_REQUEST = (
    "You are judging watercolor paintings made by a program from a written request. The program saw only the words.\n"
    "The request: \"{prompt}\"\n"
    "Rate every attempt from 0 to 10 as a painting of that request, judged on its own: " + ON_ITS_OWN + "\n"
    "Use the whole scale, and let the ratings of different attempts show how they differ."
)
RUBRIC_BOTH = (
    "You are judging watercolor paintings made by a program from a written request. The program saw only the words, "
    "not the reference painting.\nThe request: \"{prompt}\"\n"
    "The first picture is a reference painting of that request. Give every attempt two ratings from 0 to 10.\n"
    "request: as a painting of the request, judged on its own without the reference: " + ON_ITS_OWN + "\n"
    "reference: how closely it matches the reference painting: the same thing, with the same shapes in the same "
    "places, at the same sizes, in the same colours. 10: could be mistaken for the reference. 7: clearly the same "
    "thing, with the main shapes, colours and details right. 4: about the right colours in about the right place, "
    "but hard to recognise. 1: blobs or marks that do not read as it. 0: blank or unrelated.\n"
    "Use the whole scale for both, and let the ratings of different attempts show how they differ."
)
SCHEMA_BOTH = {
    "type": "object",
    "properties": {
        "ratings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"attempt": {"type": "integer"}, "request": {"type": "integer"}, "reference": {"type": "integer"}},
                "required": ["attempt", "request", "reference"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ratings"],
    "additionalProperties": False,
}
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
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.standard_b64encode(data.getvalue()).decode()}}


def content_of(item):
    """(the user message's content, the attempts in the order they are shown)."""
    attempts = list(item["attempts"])
    random.Random(item["ref"]).shuffle(attempts)  # the order an attempt is shown in must not favour a turn
    if item.get("prompt") and item.get("reference"):
        content = [{"type": "text", "text": RUBRIC_BOTH.format(prompt=item["prompt"]) + "\n\nThe reference painting:"}, picture(item["reference"])]
    elif item.get("prompt"):
        content = [{"type": "text", "text": RUBRIC_REQUEST.format(prompt=item["prompt"])}]
    else:
        content = [{"type": "text", "text": RUBRIC + "\n\nThe painting:"}, picture(item["reference"])]
    for number, attempt in enumerate(attempts, 1):
        content += [{"type": "text", "text": f"Attempt {number}:"}, picture(attempt["picture"])]
    content.append({"type": "text", "text": f"Rate attempts 1 to {len(attempts)}."})
    return content, attempts


def main(source, target):
    begun = time.time()
    references = [item for item in json.load(open(source))["references"] if item["attempts"]]
    if os.environ.get("JUDGE_DRY") == "1":
        content, attempts = content_of(references[0])
        print(f"dry: {len(references)} requests; the first shows {len(attempts)} attempts, {len(content)} parts, {sum(len(json.dumps(part)) for part in content) // 1000} kB")
        return
    if not os.path.exists(KEY_FILE):
        print("no key file at", KEY_FILE, flush=True)
        sys.exit(2)
    import openai

    client = openai.OpenAI(api_key=open(KEY_FILE).read().strip(), max_retries=4, timeout=180.0)
    out = {"ratings": {}, "parts": {}, "refused_or_failed": {}, "calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0, "model": MODEL}
    lock = threading.Lock()

    def save():
        out["seconds"] = round(time.time() - begun, 1)
        json.dump(out, open(target + ".new", "w"))
        os.replace(target + ".new", target)

    def judge(item):
        if time.time() - begun > SECONDS:
            return item["ref"], None, "time was up before this request", None
        content, attempts = content_of(item)
        both = bool(item.get("prompt") and item.get("reference"))
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_schema", "json_schema": {"name": "ratings", "strict": True, "schema": SCHEMA_BOTH if both else SCHEMA}},
                reasoning_effort="medium",
                max_completion_tokens=8000,
            )
        except openai.RateLimitError as error:
            return item["ref"], None, f"rate limited after retries: {str(error)[:80]}", None
        except openai.APIStatusError as error:
            return item["ref"], None, f"API error {error.status_code}: {str(error)[:120]}", None
        except openai.APIConnectionError as error:
            return item["ref"], None, f"connection error: {str(error)[:80]}", None
        choice = response.choices[0]
        if choice.finish_reason != "stop" or getattr(choice.message, "refusal", None):
            return item["ref"], None, f"stopped with {choice.finish_reason}{', refused' if getattr(choice.message, 'refusal', None) else ''}", response.usage
        ten = lambda value: min(10, max(0, int(value))) / 10  # noqa: E731
        try:
            rows = {int(row["attempt"]): row for row in json.loads(choice.message.content)["ratings"]}
            if both:
                parts = {number: {"request": ten(row["request"]), "reference": ten(row["reference"])} for number, row in rows.items()}
                given = {number: round((part["request"] + part["reference"]) / 2, 3) for number, part in parts.items()}
            else:
                given = {number: ten(row["rating"]) for number, row in rows.items()}
                parts = {number: {"request": value} for number, value in given.items()} if item.get("prompt") else {}
        except (ValueError, KeyError, TypeError):
            return item["ref"], None, "answer could not be read", response.usage
        if set(given) != set(range(1, len(attempts) + 1)):
            return item["ref"], None, f"rated attempts {sorted(given)} of {len(attempts)}", response.usage
        with lock:
            out["parts"].update({attempt["id"]: parts[number] for number, attempt in enumerate(attempts, 1) if number in parts})
        return item["ref"], {attempt["id"]: given[number] for number, attempt in enumerate(attempts, 1)}, None, response.usage

    with ThreadPoolExecutor(WORKERS) as pool:
        for future in as_completed([pool.submit(judge, item) for item in references]):
            ref, ratings, why, usage = future.result()
            with lock:
                if usage is not None:
                    out["calls"] += 1
                    out["input_tokens"] += usage.prompt_tokens
                    out["output_tokens"] += usage.completion_tokens
                if ratings is None:
                    out["refused_or_failed"][ref] = why
                else:
                    out["ratings"].update(ratings)
                save()
    save()
    print(f"judge {MODEL}: {out['calls']} calls, {len(out['ratings'])} ratings, {len(out['refused_or_failed'])} references without, {out['input_tokens']} input and {out['output_tokens']} output tokens, {out['seconds']} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
