#!/bin/bash
# One round of stage 3, on 2 GPUs inside the Halo image, from the repo root. Portable form of the box's
# as_run/job_s3b_chain.sh (one round of its loop) and as_run/job_s3b_train.sh; the box's guards and retries are left out.
#
#   bash competition/watercolor/run/stage3_round.sh <round folder> <round number> <start adapter> <ratings | judge spec.json> \
#        [mode=signed] [learning rate=2e-5] [accumulation=12] [things=48]
#
#   1. the start adapter paints <things> training things 8 times each, one turn, with the fuller request words and the
#      light-first prompt (scripts/round_sample.py; the things depend on <round number>);
#   2. ratings: a judge spec (.json with the rubric, as runs/stage3b/judge-spec.json on the box) asks the LLM judge
#      (scripts/judge_pref.py, needs JUDGE_KEY_FILE: the pictures go to the OpenAI API); a file already holding the
#      ratings ({"ratings": ...}, as judge_pref.py writes it) is used as it is;
#   3. scripts/s3_groups.py turns the ratings into advantages inside each group of 8 tries (<mode>);
#   4. one pass of recipes/stage3b.yaml from the start adapter (scripts/grpo_picture.py) -> <round folder>/train.
# Run folders hold absolute paths; WC_RUNS (default <repo>/out/watercolor) is where the judge keeps its cache.
set -euo pipefail
R=$(mkdir -p "$1" && cd "$1" && pwd); N=${2:?round number}; PREV=$(cd "${3:?start adapter}" && pwd); RATE=${4:?ratings file or judge spec}
MODE=${5:-signed}; LR=${6:-2e-5}; ACC=${7:-12}; THINGS=${8:-48}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); C=$REPO/competition/watercolor
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" WC_RUNS=${WC_RUNS:-$REPO/out/watercolor}
port() { python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }
mkdir -p "$R/logs"

# 1. Sample (the warm-up dataset as in run/eval.sh).
[ -d "$R/warmup" ] || python "$C/run/eval.py" warmup "$R/warmup" > "$R/logs/warmup.log" 2>&1
sed -e "s#__DATASET__#$R/warmup#" -e "s#__OUTPUT__#$R/sample-out#" "$C/recipes/round.yaml" > "$R/sample.yaml"
rm -f "$R"/rollouts.rank*.jsonl
(cd "$REPO" && env WC_THINGS="$THINGS" WC_K=8 WC_EVAL_K=0 WC_BUDGET=44000 WC_VIEWS=1 WC_VIEW_ROUND="$N" WC_LIGHT_FIRST=1 \
  WC_OUT="$R" WC_ROUND="$N" WC_ADAPTER="$PREV" WC_WAY=paint \
  python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port="$(port)" \
    "$C/scripts/round_sample.py" "$R/sample.yaml" --eval_on_start=false --save_strategy=no > "$R/logs/sample.log" 2>&1)
python "$C/scripts/s3b_round.py" report "$R"  # painted share, clean programs, variety: what the box's first guard read

# 2. Ratings on the user's scale (-4..+4).
if python -c 'import json, sys; sys.exit(0 if "ratings" in json.load(open(sys.argv[1])) else 1)' "$RATE"; then
  RATINGS=$RATE
else
  [ -n "${JUDGE_KEY_FILE:-}" ] || { echo "the judge needs JUDGE_KEY_FILE (a file holding an OpenAI key)" >&2; exit 2; }
  (cd "$C" && python scripts/s3b_round.py request "$R" > "$R/logs/judge.log" 2>&1 \
    && python scripts/judge_pref.py "$RATE" "$R/judge/result.json" --request "$R/judge/request.json" >> "$R/logs/judge.log" 2>&1)
  RATINGS=$R/judge/result.json
fi

# 3. Groups and advantages (CPU).
(cd "$C" && python scripts/s3_groups.py "$R/groups" "$MODE" "$R:sample:$RATINGS" > "$R/logs/groups.log" 2>&1)
tail -n 1 "$R/logs/groups.log"

# 4. One pass of offline GRPO from the start adapter (as job_s3b_train.sh: raw advantages, the pictures of the rows).
sed -e "s#__DATASET__#$R/groups/dataset#" -e "s#__OUTPUT__#$R/train#" -e "s#__LR__#$LR#" -e "s#__ACC__#$ACC#g" "$C/recipes/stage3b.yaml" > "$R/train.yaml"
(cd "$REPO" && env WC_RAW_ADVANTAGE=1 WC_GRPO_IMAGES="$R/groups/images.json" INIT_ADAPTER="$PREV" \
  python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port="$(port)" \
    "$C/scripts/grpo_picture.py" "$R/train.yaml" > "$R/logs/train.log" 2>&1)
ls -d "$R"/train/checkpoint-* | sort -V | tail -n 1  # the round's adapter
