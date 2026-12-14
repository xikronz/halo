#!/bin/bash
# job_s3b_train.sh <groups folder> <start adapter> <output folder> <learning rate> [accumulation=12] [passes=1]:
# one training step of the restarted stage 3 (recipes/stage3b.yaml), 2 GPUs. <groups folder> is what
# scripts/s3_groups.py wrote (its dataset/ holds the advantages). A step that already has its train.done is skipped.
# Several steps in one job, one after the other: job_s3b_train.sh --many <step>,<step's arguments joined by commas> ...
S=/scratch; C=$S/watercolor; W=$S/ft-inkling
say() { echo "$(date -Is) stage3b: $*" >> $C/runs/logs/status; }
last() { ls -d $1/checkpoint-* 2>/dev/null | sort -V | tail -1; }
one() {
  local G=$1 PREV=$2 O=$3 LR=$4 ACC=${5:-12} PASSES=${6:-1}
  [ -f $O/train.done ] && return 0
  [ -d $G/dataset ] && [ -f $PREV/adapter_model.safetensors ] || { say "cannot train $O: no dataset in $G or no adapter at $PREV"; return 2; }
  [ -e $O/train ] && { say "cannot train $O: $O/train exists without train.done (a run that failed: move it away first)"; return 2; }
  mkdir -p $O/logs
  sed -e "s#__DATASET__#$G/dataset#" -e "s#__OUTPUT__#$O/train#" -e "s#__LR__#$LR#" -e "s#__ACC__#$ACC#g" -e "s#^num_train_epochs: 1#num_train_epochs: $PASSES#" ${S3B_RECIPE:-$C/recipes/stage3b.yaml} > $O/train.yaml
  grep -q "^learning_rate: $LR\$" $O/train.yaml && grep -q "^gradient_accumulation_steps: $ACC\$" $O/train.yaml && grep -q "^dataset: $G/dataset\$" $O/train.yaml || { say "cannot train $O: the recipe was not filled in"; return 2; }
  timeout --foreground --signal=TERM --kill-after=60 40m gdx halo-carrie-saego bash -c "set -e; export PYTHONPATH=$W HF_HUB_OFFLINE=1 WC_RAW_ADVANTAGE=1 WC_GRPO_IMAGES=$G/images.json; cd $W; INIT_ADAPTER=$PREV WC_PROCESSOR=$S/hf/hub/models--thinkingmachines--Inkling-2-Small/snapshots/885d78bfca61a7e9a498e33cfa7ad35850533b8c python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=\$(python -c 'import socket; s=socket.socket(); s.bind((\"127.0.0.1\",0)); print(s.getsockname()[1])') $C/scripts/grpo_picture.py $O/train.yaml > $O/logs/train.log 2>&1; chmod -R a+rwX $O" >> $O/logs/job.log 2>&1
  local CODE=$? A=$(last $O/train)
  [ $CODE = 0 ] && [ -n "$A" ] && [ -f $A/adapter_model.safetensors ] || { say "training FAILED for $O (exit $CODE; logs/train.log)"; return 3; }
  ln -sfn train/$(basename $A) $O/adapter; touch $O/train.done
  say "trained $(echo $O | sed "s#$C/##"): from $(echo $PREV | sed "s#$C/##"), lr $LR, $ACC x 8 tries a step, $PASSES pass(es) -> $(basename $A). $(python3 - $A/trainer_state.json <<'PY'
import json, sys
h = [x for x in json.load(open(sys.argv[1]))["log_history"] if "positive/logps_mean" in x]
f = lambda k: " ".join("%.3f" % x[k] for x in h if k in x)
print("By optimizer step: log-probability a token of the tries not pushed [%s], of the tries pushed (unclamped) [%s], gradient norm [%s], formulation and floor in logs/train.log" % (f("positive/logps_mean"), f("negative/logps_unclamped_mean"), f("grad_norm")))
PY
)"
}
if [ "$1" = "--many" ]; then shift; for ARGS in "$@"; do one $(echo "$ARGS" | tr ',' ' ') || echo "step failed: $ARGS"; done; else one "$@"; fi
