"""Two-pass Halo serving, reference comparison, and post-training row builders."""

import argparse
import base64
from io import BytesIO
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

from wetpaper import MAX_EDITS, MAX_OPS, PIGMENTS, ProgramError, draft, render, revise


MATERIAL = f"""Paint on a 512×512 sheet of damp cold-pressed watercolor paper.
Use flat, recognizable silhouettes, simple proportions, translucent washes, and a few characteristic details.
Use pencil sparingly where the subject calls for a dry accent. Leave some paper visible.
Output JSON only. Coordinates range from 0 to 511. Load and water range from 0 to 1.
Use only these pigments: {', '.join(PIGMENTS)}.
Each operation is one array:
["wet", [cx,cy,rx,ry], amount]
["ellipse", [cx,cy,rx,ry], pigment, load, water]
["wash", [[x,y],...], pigment, load, water]
["stroke", [[x,y],...], width, pigment, load, water]
["pencil", [[x,y],...], width, pigment, load]
["dry", ticks]
Ellipse radii are 1–256. Stroke width is 1–48 and pencil width is 1–9. Dry takes 1–8 ticks.
Watercolor flows into wet paper. Drying helps later marks stay crisp. Keep the total at {MAX_OPS} operations or fewer."""

DRAFT_RULE = MATERIAL + '\nReturn {"ops":[...]}.'
REVIEW_RULE = MATERIAL + f"""
Inspect the supplied PNG to decide what would improve the drawing. Keep the strongest parts.
Return {{"keep":true}} if the drawing already meets the request.
Otherwise return {{"edits":[...]}} with 1–{MAX_EDITS} edits:
["append", operation], ["replace", current_zero_based_index, operation], or ["delete", current_zero_based_index].
Edits replay in order on the original paper. Use the fewest edits that improve the result."""


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def draft_messages(prompt):
    return [{"role": "system", "content": DRAFT_RULE}, {"role": "user", "content": prompt}]


def png_uri(image):
    out = BytesIO()
    image.save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def review_messages(prompt, ops, image_uri, *, for_training=False):
    text = f"Drawing request:\n{prompt}\n\nCurrent drawing program:\n{compact({'ops': ops})}"
    image = {"type": "image", "image": image_uri} if for_training else {
        "type": "image_url", "image_url": {"url": image_uri}
    }
    return [
        {"role": "system", "content": REVIEW_RULE},
        {"role": "user", "content": [image, {"type": "text", "text": text}]},
    ]


def paint_turns(sample, prompt, *, seed, wetness=0.39, paper_scan=None, review_sample=None):
    """Run exactly two assistant calls, conditioning the second on the draft pixels."""
    draft_text = sample(draft_messages(prompt), 1800)
    initial = draft(draft_text)
    options = {"seed": seed, "wetness": wetness, "paper_scan": paper_scan}
    first = render(initial, **options)
    reviewer = review_sample or sample
    edit_text = reviewer(review_messages(prompt, initial, png_uri(first.image)), 800)
    final = render(revise(initial, edit_text), **options)
    return draft_text, edit_text, first, final


STYLE_RUBRIC = """Compare A and B as illustrations in a loose handmade watercolor collection.
Favor simple readable shapes, clear silhouettes, expressive imperfections, soft pigment blooms,
subtle paper tooth, translucent layers, and economical dry marks. Preserve paper as negative space.
Judge the rendering style across different subjects. Avoid rewarding text, signatures, texture alone,
overly smooth vector edges, or photorealistic detail. Reply with just A, B, or TIE."""


def style_messages(candidate_uri, reference_uri, *, candidate_first):
    a, b = (candidate_uri, reference_uri) if candidate_first else (reference_uri, candidate_uri)
    return [
        {"role": "system", "content": STYLE_RUBRIC},
        {"role": "user", "content": [
            {"type": "text", "text": "A"}, {"type": "image_url", "image_url": {"url": a}},
            {"type": "text", "text": "B"}, {"type": "image_url", "image_url": {"url": b}},
        ]},
    ]


def judge_score(pairs):
    """Each pair holds the answers with the candidate shown first and second."""
    if len(pairs) != 4:
        raise ValueError("Use two references from each tier, with both presentation orders.")
    wins = 0.0
    for forward, reverse in pairs:
        if forward not in {"A", "B", "TIE"} or reverse not in {"A", "B", "TIE"}:
            raise ValueError("A judge response must be A, B, or TIE.")
        wins += (1.0 if forward == "A" else 0.5 if forward == "TIE" else 0.0)
        wins += (1.0 if reverse == "B" else 0.5 if reverse == "TIE" else 0.0)
    return wins / 8.0


def paint_reward(painting, pairs, hps_raw, *, hps_calibration, coverage_band=(0.012, 0.75)):
    """A missing render marks invalid code. A missing scorer marks an ungraded rollout."""
    if painting is None or painting.paint_operations == 0:
        return 0.0
    if not coverage_band[0] <= painting.coverage <= coverage_band[1]:
        return 0.0
    if pairs is None or hps_raw is None or not math.isfinite(hps_raw):
        return None
    lo, hi = hps_calibration
    if not math.isfinite(lo) or not math.isfinite(hi) or not lo < hi:
        raise ValueError("Supply fixed, ordered HPSv3 calibration endpoints.")
    hps = min(1.0, max(0.0, (hps_raw - lo) / (hi - lo)))
    length = min(1.0, painting.paint_operations / 12.0)
    return 0.05 + 0.05 * length + 0.60 * judge_score(pairs) + 0.30 * hps


def draft_grpo_row(prompt, candidates):
    """Candidates are pairs of a draft response and its scored final revision reward."""
    usable = [(code, score) for code, score in candidates if score is not None]
    if len(usable) < 2:
        return None
    if any(not 0.0 <= score <= 1.0 for _, score in usable):
        raise ValueError("Each precomputed reward must be between 0 and 1.")
    return {
        "prompt": draft_messages(prompt),
        "completions": [[{"role": "assistant", "content": code}] for code, _ in usable],
        "rewards": [score for _, score in usable],
    }


def revision_sft_row(prompt, draft_code, draft_uri, selected_edit):
    ops = draft(draft_code)
    revise(ops, selected_edit)
    messages = review_messages(prompt, ops, draft_uri, for_training=True)
    return {"prompt": [*messages, {"role": "assistant", "content": selected_edit}]}


def halo_sampler(base_url, model, timeout):
    url = base_url.rstrip("/") + "/v1/chat/completions"

    def sample(messages, max_tokens):
        request = Request(url, data=compact({
            "model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.7,
        }).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=timeout) as response:
            choice = json.load(response)["choices"][0]
        content = choice["message"].get("content")
        if choice.get("finish_reason") == "length" or not isinstance(content, str) or not content.strip():
            raise ProgramError("The Halo response ended before returning complete drawing JSON.")
        return content

    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Small")
    parser.add_argument("--review-model", help="Optional Halo-served adapter alias for the image review turn.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--paper-scan", type=Path)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory for the two-pass result.")
    sample = halo_sampler(args.endpoint, args.model, args.timeout)
    reviewer = halo_sampler(args.endpoint, args.review_model, args.timeout) if args.review_model else None
    source, edits, first, final = paint_turns(
        sample, args.prompt, seed=args.seed, paper_scan=args.paper_scan, review_sample=reviewer
    )
    args.output.mkdir(parents=True)
    first.image.save(args.output / "draft.png")
    final.image.save(args.output / "refined.png")
    (args.output / "episode.json").write_text(json.dumps({
        "model": args.model, "review_model": args.review_model or args.model,
        "prompt": args.prompt, "seed": args.seed,
        "draft": json.loads(source), "edits": json.loads(edits),
        "draft_coverage": first.coverage, "final_coverage": final.coverage,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
