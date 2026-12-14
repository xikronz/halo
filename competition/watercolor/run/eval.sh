#!/bin/bash
# The held-out test of the watercolor entry, on 2 GPUs inside the Halo image, from the repo root:
#
#   bash competition/watercolor/run/eval.sh <adapter dir | none> <seed> [rewrite]
#
# The model (thinkingmachines/Inkling-2-Small at revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c, with the adapter,
# or as released for "none") paints the 34 held-out QuickDraw things 8 times each (scripts/round_sample.py, the same
# settings as the box's jobs/job_exp_test.sh views light fresh seed=<seed>, kept in as_run/). reward.py scores every
# painting with a frozen SigLIP2 recognizer (scripts/round_select.py). The last line printed is one JSON object:
# paintings, drafts_accepted, read_as_the_thing_of_all, draft_reward, ... and, with "rewrite", the final_* numbers
# after the second look. Seed 0 is the box's run without seed=.
#
# Downloads (public): the model and google/siglip2-base-patch16-224, unless the Hugging Face cache holds them.
# Results go to $WC_RUNS/exp-test/<tag>-1 (WC_RUNS defaults to <repo>/out/watercolor, which git ignores).
# WC_TIME_LIMIT (default 70m, 120m with rewrite) caps the sampling, as the box's job did.
set -euo pipefail
ADAPTER=${1:?usage: eval.sh <adapter dir | none> <seed> [rewrite]}
SEED=${2:?usage: eval.sh <adapter dir | none> <seed> [rewrite]}
FORM=${3:-}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
C=$REPO/competition/watercolor
export WC_RUNS=${WC_RUNS:-$REPO/out/watercolor}

if [ "$ADAPTER" = none ]; then
  AD=""; NAME=base
else
  [ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter_model.safetensors in $ADAPTER" >&2; exit 2; }
  AD=$(cd "$ADAPTER" && pwd); NAME=$(echo "$AD" | awk -F/ '{print $(NF-2)"-"$(NF-1)"-"$NF}')  # e.g. r9-train-checkpoint-6
fi
REWRITE=0; MORE=(); SUFFIX=""; LIMIT=${WC_TIME_LIMIT:-70m}
case "$FORM" in
  "") ;;
  rewrite) REWRITE=1; MORE=(WC_SECOND_LOOK=rewrite); SUFFIX=-rewrite; LIMIT=${WC_TIME_LIMIT:-120m};;
  *) echo "third argument: rewrite or nothing, not '$FORM'" >&2; exit 2;;
esac
TAG=${WC_TAG:-eval-$NAME}-views-light-fresh$SUFFIX-seed$SEED  # WC_TAG names the folder
R=$WC_RUNS/exp-test/$TAG-1
mkdir -p "$R/logs"

# The sampler loads the model through Halo's SFT trainer, which runs one evaluation pass before it generates: a tiny
# text-only dataset feeds it (run/eval.py warmup). Nothing is trained.
[ -d "$R/warmup" ] || PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" python "$C/run/eval.py" warmup "$R/warmup" > "$R/logs/warmup.log" 2>&1
sed -e "s#__DATASET__#$R/warmup#" -e "s#__OUTPUT__#$R/sample-out#" "$C/recipes/round.yaml" > "$R/sample.yaml"

# As jobs/job_exp_test.sh, whose settings hold for both steps: 2 training things are sampled too (the sampler cannot
# paint none; they are not in the test's numbers), 8 tries a test thing, the fuller request words (WC_VIEWS=1,
# things_views.json), the light-first system prompt and the 34 fresh held-out things (WC_TEST_SET=fresh, which the
# scoring step needs too). WC_ADAPTER is empty for the model as released.
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" WC_SERIES="exp-test/$TAG-" WC_EVAL_K=8 WC_THINGS=2 WC_BUDGET=44000 \
  WC_VIEWS=1 WC_VIEW_ROUND=0 WC_LIGHT_FIRST=1 WC_TEST_SET=fresh WC_SEED_SHIFT="$SEED" "${MORE[@]}"

# Sampling, 2 GPUs. WC_EVAL_SCORE_ONLY=1 skips it and scores the rollouts already in the folder.
if [ "${WC_EVAL_SCORE_ONLY:-0}" != 1 ]; then
  rm -f "$R"/rollouts.rank*.jsonl
  PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
  (cd "$REPO" && env WC_OUT="$R" WC_ROUND=1 WC_ADAPTER="$AD" WC_WAY=paint \
    timeout --foreground --signal=TERM --kill-after=60 "$LIMIT" \
    python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port="$PORT" \
      "$C/scripts/round_sample.py" "$R/sample.yaml" --eval_on_start=false --save_strategy=no > "$R/logs/sample.log" 2>&1) \
    || { echo "sampling failed: $R/logs/sample.log" >&2; exit 3; }
  grep -a -q 'WC rank0 .* done' "$R/logs/sample.log" && grep -a -q 'WC rank1 .* done' "$R/logs/sample.log" \
    || { echo "sampling did not finish on both ranks: $R/logs/sample.log" >&2; exit 3; }
fi

# Scoring with reward.py (scripts/round_select.py; CPU is enough, a GPU is used when the process sees one).
(cd "$C" && python scripts/round_select.py 1 > "$R/logs/select.log" 2>&1) || { echo "scoring failed: $R/logs/select.log" >&2; exit 4; }
python "$C/run/eval.py" report "$R" "$ADAPTER" "$SEED" "$REWRITE"
