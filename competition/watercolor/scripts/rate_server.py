"""The page on which the user scores a stage 1 step's drawings, each from -1 to 1.

    python3 scripts/rate_server.py <step> [port]        (on the host; standard library only; listens on 127.0.0.1)

Reads runs/s1-<nn>/rate/ (index.json and the JPEGs written by `python scripts/copy_select.py <step> --pre`) and
writes runs/s1-<nn>/human.json: {"scores": {reference: {k: -4..4}}, "done": bool, "saved": time}, again after
every click (only from a page that names this folder: a tab left open on another step's page is refused). "Finished" on the page also writes runs/s1-<nn>/human.done, the sign that the step's selection and
training may start. A drawing without a score counts as 0. WC_RUNS names another runs folder (tests).
"""

import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import common  # noqa: E402  (the run folders: common.RUNS)
RUNS = common.RUNS
STEP = int(sys.argv[1])
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
FOLDER = os.environ.get("WC_FOLDER") or os.path.join(RUNS, f"s1-{STEP:02d}")  # WC_FOLDER: another folder holding rate/ (drawings of an older step)
TITLE = os.environ.get("WC_TITLE") or f"Step {STEP}"
COLUMNS = int(os.environ.get("WC_COLUMNS") or 7)  # cells in a row: the first picture and the drawings (stage 3 rounds: a name tile and 8 paintings)
HOW = os.environ.get("WC_HOW") or "&minus;1 bad &middot; 0 neutral &middot; +1 great &middot; &minus;4 and +4 for the extremes (four times the weight in training). The first picture of a row is the reference. A drawing you leave unscored counts as 0."
KEY = os.path.basename(FOLDER.rstrip("/"))  # the browser keeps a copy of the scores under this name: one per folder
RATE = os.path.join(FOLDER, "rate")
HUMAN = os.path.join(FOLDER, "human.json")

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__: score the drawings</title>
<style>
  body { font: 14px/1.4 system-ui, sans-serif; margin: 0; background: #f6f5f1; color: #1d1d1b; }
  header { position: sticky; top: 0; z-index: 2; background: #fffdf8; border-bottom: 1px solid #d8d4c8; padding: 10px 16px; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  header h1 { font-size: 16px; margin: 0; }
  header .how { color: #55524a; }
  #count { font-weight: 600; }
  #state { color: #55524a; min-width: 9em; }
  #done { margin-left: auto; font: inherit; font-weight: 600; padding: 7px 14px; border: 1px solid #1d5c3a; background: #1d5c3a; color: #fff; border-radius: 6px; cursor: pointer; }
  #done[disabled] { background: #9aa39d; border-color: #9aa39d; cursor: default; }
  main { padding: 8px 16px 60px; }
  section { display: grid; grid-template-columns: repeat(__COLUMNS__, minmax(0, 1fr)); gap: 8px; padding: 10px 0; border-bottom: 1px solid #e2ded2; align-items: start; }
  figure { margin: 0; }
  figure img { width: 100%; aspect-ratio: 1; display: block; background: #fff; border: 1px solid #d8d4c8; border-radius: 4px; }
  figure.ref img { border: 2px solid #1d1d1b; }
  figcaption { font-size: 12px; color: #55524a; padding: 3px 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .none { aspect-ratio: 1; display: flex; align-items: center; justify-content: center; color: #8a867b; border: 1px dashed #c9c5b8; border-radius: 4px; font-size: 12px; text-align: center; }
  .marks { display: grid; grid-template-columns: repeat(7, 1fr); gap: 2px; }
  .marks button { font: inherit; font-size: 11px; padding: 5px 0; border: 1px solid #c9c5b8; background: #fff; border-radius: 4px; cursor: pointer; color: #1d1d1b; }
  .marks button:hover { border-color: #1d1d1b; }
  .marks button.on { color: #fff; font-weight: 600; }
  .marks button.on[data-v="-4"] { background: #5c0f0a; border-color: #5c0f0a; }
  .marks button.on[data-v="4"] { background: #0b3a22; border-color: #0b3a22; }
  .marks button[data-v="-4"], .marks button[data-v="4"] { font-weight: 700; }
  .marks button.on[data-v="-1"] { background: #a3271f; border-color: #a3271f; }
  .marks button.on[data-v="-0.5"] { background: #c9695f; border-color: #c9695f; }
  .marks button.on[data-v="0"] { background: #6d6a61; border-color: #6d6a61; }
  .marks button.on[data-v="0.5"] { background: #5f9a78; border-color: #5f9a78; }
  .marks button.on[data-v="1"] { background: #1d5c3a; border-color: #1d5c3a; }
  #fallback { display: none; margin: 12px 16px; }
  #fallback textarea { width: 100%; height: 120px; }
</style></head><body>
<header>
  <h1>__TITLE__: score each drawing</h1>
  <span class="how">__HOW__</span>
  <span id="count"></span><span id="state"></span>
  <button id="done">Finished: start training</button>
</header>
<div id="fallback"><p>Saving to the server failed. Copy this text and paste it to Claude instead:</p><textarea id="dump" readonly></textarea></div>
<main id="rows"></main>
<script>
const VALUES = [-4, -1, -0.5, 0, 0.5, 1, 4], LABELS = ["−4", "−1", "−½", "0", "+½", "+1", "+4"];
let scores = {}, total = 0, finished = false, timer = null;
const key = "wc-__KEY__";
function counted() { let n = 0; for (const r in scores) n += Object.keys(scores[r]).length; return n; }
function show() {
  document.getElementById("count").textContent = "scored " + counted() + " of " + total;
  document.querySelectorAll(".marks").forEach(m => {
    const v = (scores[m.dataset.ref] || {})[m.dataset.k];
    m.querySelectorAll("button").forEach(b => b.classList.toggle("on", v !== undefined && Number(b.dataset.v) === v));
  });
  document.getElementById("done").disabled = finished;
  if (finished) document.getElementById("done").textContent = "Finished: sent";
}
async function save(done) {
  const body = JSON.stringify({key: key, scores: scores, done: !!done});
  localStorage.setItem(key, body);
  document.getElementById("state").textContent = "saving...";
  try {
    const r = await fetch("scores", {method: "POST", headers: {"Content-Type": "application/json"}, body: body});
    if (r.status === 409) {
      document.getElementById("state").textContent = "NOT saved: this tab shows another page";
      alert("This tab shows a page that is no longer at this address, so nothing more is saved from it. Reload the tab to get the page that is here now. Your earlier scores on the old page are kept.");
      return;
    }
    if (!r.ok) throw new Error(r.status);
    document.getElementById("state").textContent = "saved " + new Date().toLocaleTimeString();
    document.getElementById("fallback").style.display = "none";
    if (done) { finished = true; show(); }
  } catch (e) {
    document.getElementById("state").textContent = "NOT saved";
    document.getElementById("fallback").style.display = "block";
    document.getElementById("dump").value = body;
  }
}
function mark(ref, k, v) {
  scores[ref] = scores[ref] || {};
  if (scores[ref][k] === v) delete scores[ref][k]; else scores[ref][k] = v;
  if (!Object.keys(scores[ref]).length) delete scores[ref];
  show(); clearTimeout(timer); timer = setTimeout(() => save(false), 300);
}
async function start() {
  const index = await (await fetch("index.json")).json();
  const saved = await (await fetch("scores")).json();
  scores = saved.scores || {}; finished = !!saved.done;
  if (!counted()) { try { scores = JSON.parse(localStorage.getItem(key) || "{}").scores || {}; } catch (e) {} }
  const rows = document.getElementById("rows");
  for (const entry of index) {
    const section = document.createElement("section");
    section.innerHTML = '<figure class="ref"><img loading="lazy" src="img/' + entry.reference + '" alt="' + entry.thing + '"><figcaption>' + (entry.caption !== undefined ? entry.caption : "reference: " + entry.thing) + "</figcaption></figure>";
    for (const d of entry.drawings) {
      const figure = document.createElement("figure");
      if (!d.file) { figure.innerHTML = '<div class="none">no drawing<br>(program refused)</div>'; section.appendChild(figure); continue; }
      total += 1;
      figure.innerHTML = '<img loading="lazy" src="img/' + d.file + '" alt="drawing ' + (d.k + 1) + " of " + entry.thing + '">';
      if (d.label) figure.innerHTML += "<figcaption>" + d.label + "</figcaption>";
      const marks = document.createElement("div");
      marks.className = "marks"; marks.dataset.ref = entry.ref; marks.dataset.k = String(d.k);
      VALUES.forEach((v, i) => {
        const b = document.createElement("button");
        b.textContent = LABELS[i]; b.dataset.v = String(v); b.title = "score " + v;
        b.onclick = () => mark(entry.ref, String(d.k), v);
        marks.appendChild(b);
      });
      figure.appendChild(marks); section.appendChild(figure);
    }
    rows.appendChild(section);
  }
  show();
}
document.getElementById("done").onclick = () => {
  if (confirm("Send your scores (" + counted() + " of " + total + " drawings scored; the rest count as 0) and start the step's training?")) save(true);
};
start();
</script></body></html>
"""


def read_scores():
    if os.path.exists(HUMAN):
        try:
            return json.load(open(HUMAN))
        except ValueError:
            pass
    return {"scores": {}, "done": False}


def clean(body):
    """Only what the page may write: {reference: {k: number in -4..4}} for references and copies of this step."""
    index = {entry["ref"]: {str(d["k"]) for d in entry["drawings"] if d["file"]} for entry in json.load(open(os.path.join(RATE, "index.json")))}
    scores = {}
    for name, per in (body.get("scores") or {}).items():
        if name in index and isinstance(per, dict):
            kept = {k: max(-4.0, min(4.0, float(v))) for k, v in per.items() if k in index[name] and isinstance(v, (int, float))}
            if kept:
                scores[name] = kept
    return {"scores": scores, "done": bool(body.get("done")), "saved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


class Handler(BaseHTTPRequestHandler):
    def send(self, code, kind, data):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store" if kind.startswith(("application/json", "text/html")) else "max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self.send(200, "text/html; charset=utf-8", PAGE.replace("__STEP__", str(STEP)).replace("__TITLE__", TITLE).replace("__KEY__", KEY).replace("__COLUMNS__", str(COLUMNS)).replace("__HOW__", HOW).encode())
        if path == "/index.json":
            return self.send(200, "application/json", open(os.path.join(RATE, "index.json"), "rb").read())
        if path == "/scores":
            return self.send(200, "application/json", json.dumps(read_scores()).encode())
        name = path[len("/img/") :] if path.startswith("/img/") else ""
        if re.fullmatch(r"[A-Za-z0-9_.\-]+\.jpg", name) and os.path.exists(os.path.join(RATE, name)):
            return self.send(200, "image/jpeg", open(os.path.join(RATE, name), "rb").read())
        self.send(404, "text/plain", b"not found")

    def do_POST(self):  # noqa: N802
        if self.path.split("?")[0] != "/scores":
            return self.send(404, "text/plain", b"not found")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 2_000_000:
                raise ValueError("too large")
            body = json.loads(self.rfile.read(length))
            # A tab that was opened on another page (another step's drawings once served at this address) must not
            # write here: the same reference names and copy numbers would be taken for scores of these drawings.
            if not isinstance(body, dict) or body.get("key") != "wc-" + KEY:
                return self.send(409, "text/plain", b"this tab shows another page: reload it")
            saved = clean(body)
        except (ValueError, TypeError, AttributeError) as error:
            return self.send(400, "text/plain", repr(error).encode())
        if read_scores().get("done") and not saved["done"]:
            saved["done"] = True  # once sent, the step's scores stay marked as finished
        json.dump(saved, open(HUMAN + ".new", "w"))
        os.replace(HUMAN + ".new", HUMAN)
        if saved["done"]:
            open(os.path.join(FOLDER, "human.done"), "w").close()
        self.send(200, "application/json", json.dumps({"ok": True, "scored": sum(len(per) for per in saved["scores"].values())}).encode())

    def log_message(self, *args):  # the page saves after every click: no line a request
        pass


if __name__ == "__main__":
    if not os.path.exists(os.path.join(RATE, "index.json")):
        sys.exit(f"no drawings to score yet: {RATE}/index.json is missing (python scripts/copy_select.py {STEP} --pre writes it)")
    print(f"scoring page of {TITLE}: http://127.0.0.1:{PORT}/  ({RATE})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
