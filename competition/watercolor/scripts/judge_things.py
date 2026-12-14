"""The judge's rating of paintings made from a request alone (the user, 2026-12-09: the judge scores new things and the
test sheets 0 to 1, each as a standalone drawing against its prompt).

    python scripts/judge_things.py <scored folder> [eval|sample]      (CPU; reads scored.jsonl)

Every painting of the phase (the test's paintings by default), as it stood after its second look when it had one, is
rated by scripts/judge_openai.py against the words it was asked with ("ask", or the bare request of older rounds):
one call a thing with all its tries. The pictures (the model's own paintings) and the requests leave this machine for
the OpenAI API. Writes <folder>/judge-<phase>.json ({"ratings": {"thing\\tk": 0..1}, "means": ..., the judge's
report}) and sheets with the rating under each painting (sheet-<phase>-judged-*.png).
"""
import collections
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
import common  # noqa: E402
import round_select  # noqa: E402

KEY_FILE = os.environ.get("JUDGE_KEY_FILE") or ""

if __name__ == "__main__":
    folder = sys.argv[1]
    phase = sys.argv[2] if len(sys.argv) > 2 else "eval"
    # Every row with a final painting (round_select.final_ops): in the rewrite form of the second look (2026-12-10) also
    # one whose first try painted nothing and whose rewrite did; in the other forms exactly the rows whose first try painted.
    rows = [r for r in map(json.loads, open(os.path.join(folder, "scored.jsonl"))) if r["phase"] == phase and round_select.final_ops(r)]
    pictures = os.path.join(folder, f"judge-{phase}")
    os.makedirs(pictures, exist_ok=True)
    by_thing = collections.defaultdict(list)
    for number, r in enumerate(rows):
        path = os.path.join(pictures, f"{number:04d}.jpg")
        common.paint(round_select.final_ops(r)).image.convert("RGB").save(path, quality=92)
        by_thing[r["thing"]].append({"id": f"{r['thing']}\t{r['k']}", "picture": path})
    asked = {r["thing"]: r.get("ask") or f"Paint {common.a(r['thing'])}." for r in rows}
    request, result = os.path.join(pictures, "request.json"), os.path.join(pictures, "result.json")
    json.dump({"references": [{"ref": thing, "prompt": asked[thing], "attempts": attempts} for thing, attempts in sorted(by_thing.items())]}, open(request, "w"))
    done = subprocess.run([sys.executable, os.path.join(HERE, "scripts", "judge_openai.py"), request, result], env={**os.environ, "JUDGE_KEY_FILE": KEY_FILE}, timeout=900, capture_output=True, text=True)
    print("judge:", (done.stdout or done.stderr or "").strip()[-300:], flush=True)
    report = json.load(open(result))
    ratings = report.pop("ratings")
    report.pop("parts", None)
    motifs, new = common.test_things()
    of = lambda things: [ratings[key] for key in ratings if key.split("\t")[0] in things]  # noqa: E731
    mean = lambda values: round(sum(values) / len(values), 4) if values else None  # noqa: E731
    means = {"all": mean(list(ratings.values())), "rated": len(ratings), "paintings": len(rows)}
    if phase == "eval":
        means.update(reference_style=mean(of(motifs)), new_things=mean(of(new)), tries_rated_0_7_or_more=round(sum(v >= 0.7 for v in ratings.values()) / max(1, len(ratings)), 4))
    json.dump({"ratings": ratings, "means": means, "report": report}, open(os.path.join(folder, f"judge-{phase}.json"), "w"), indent=1)
    cells = lambda things, order: [(round_select.final_ops(r), r["thing"], f"judge {ratings.get(r['thing'] + chr(9) + str(r['k']), float('nan')):.1f}   reader {r.get('final', 0.0):.2f}") for r in sorted((r for r in rows if r["thing"] in things), key=lambda r: (order(r["thing"]), r["k"]))]  # noqa: E731
    if phase == "eval":
        round_select.sheet(cells(motifs, motifs.index), os.path.join(folder, "sheet-eval-judged-motifs.png"), columns=8)
        round_select.sheet(cells(new, new.index), os.path.join(folder, "sheet-eval-judged-new.png"), columns=8)
    else:
        things = sorted(by_thing)
        round_select.sheet(cells(things, things.index), os.path.join(folder, f"sheet-{phase}-judged.png"), columns=8)
    print(json.dumps(means))
