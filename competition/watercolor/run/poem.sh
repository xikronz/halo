#!/bin/bash
# Poem pages, on 2 GPUs inside the Halo image, from the repo root:
#
#   bash competition/watercolor/run/poem.sh <adapter dir> <name> "<ask>" ["<ask>" ...]
#   bash competition/watercolor/run/poem.sh <adapter dir> <name> <file of asks, one a line>
#
# For each ask (e.g. "haiku about summer pears, youth and rural living") the model picks the kind of page and what
# is painted, writes the poem and paints the things (scripts/poem_sample.py, harness.py), then scripts/poem_page.py
# composes the page on the CPU, without a judge (--no-judge: each thing's tries are ordered by harness.sanity).
# -> $WC_RUNS/pages/<name>/pages/*.png with a .json beside each (WC_RUNS defaults to <repo>/out/watercolor).
# The poem is the model's own in every word: the harness only reads, counts and chooses. Without reference pictures
# (they are not in this repository) every thing is painted from words. Settings of the sampling step may be passed
# as environment variables, e.g. WC_K=8 WC_PAGE_KIND=stack. WC_TIME_LIMIT (default 90m) caps the sampling.
# The box's own job scripts are as_run/job_poem.sh and as_run/poem_page.sh.
set -euo pipefail
ADAPTER=${1:?usage: poem.sh <adapter dir> <name> "<ask>" ["<ask>" ...] | poem.sh <adapter dir> <name> <file of asks>}
NAME=${2:?usage: poem.sh <adapter dir> <name> "<ask>" ...}
shift 2
[ $# -gt 0 ] || { echo "give at least one ask, or a file of asks" >&2; exit 2; }
case "$NAME" in .|..|*[!A-Za-z0-9._-]*) echo "the name may hold letters, digits, . _ and - only: $NAME" >&2; exit 2;; esac
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter_model.safetensors in $ADAPTER" >&2; exit 2; }
AD=$(cd "$ADAPTER" && pwd)
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
C=$REPO/competition/watercolor
export WC_RUNS=${WC_RUNS:-$REPO/out/watercolor}
R=$WC_RUNS/pages/$NAME
mkdir -p "$R/logs"
if [ $# -eq 1 ] && [ -f "$1" ]; then cp "$1" "$R/asks.txt"; else printf '%s\n' "$@" > "$R/asks.txt"; fi

# The sampler loads the model through Halo's SFT trainer, which runs one evaluation pass first: the tiny text-only
# dataset of run/eval.py feeds it. Nothing is trained.
[ -d "$R/warmup" ] || PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python "$C/run/eval.py" warmup "$R/warmup" > "$R/logs/warmup.log" 2>&1
sed -e "s#__DATASET__#$R/warmup#" -e "s#__OUTPUT__#$R/sample-out#" "$C/recipes/round.yaml" > "$R/sample.yaml"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" WC_BUDGET=${WC_BUDGET:-44000} WC_LIGHT_FIRST=1

rm -f "$R/episodes.jsonl" "$R/episodes.text.jsonl"
PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
(cd "$REPO" && env WC_OUT="$R" WC_RUN="run$(date +%s)-$$" WC_ASKS="$R/asks.txt" WC_ADAPTER="$AD" WC_WAY=paint \
  timeout --foreground --signal=TERM --kill-after=60 "${WC_TIME_LIMIT:-90m}" \
  python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port="$PORT" \
    "$C/scripts/poem_sample.py" "$R/sample.yaml" --eval_on_start=false --save_strategy=no > "$R/logs/sample.log" 2>&1) \
  || { echo "sampling failed: $R/logs/sample.log" >&2; exit 3; }
[ -f "$R/episodes.jsonl" ] || { echo "no episodes written: $R/logs/sample.log" >&2; exit 3; }

# The pages, on the CPU.
(cd "$C" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python scripts/poem_page.py "$R" --no-judge > "$R/logs/page.log" 2>&1) \
  || { echo "pages failed: $R/logs/page.log" >&2; exit 4; }
ls "$R"/pages/*.png
