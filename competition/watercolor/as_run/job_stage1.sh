#!/bin/bash
# job_stage1.sh <first step> <last step>: steps of stage 1 of the curriculum, one after another on 2 GPUs (expert
# parallelism 2). A step: the model is shown every reference painting and copies it three times, sees each copy beside
# the reference and may edit it; the best recreation of each reference so far is trained on (SFT, 2 epochs), starting
# from the step before's adapter. The text test (no picture shown) is painted on steps 1 (the untrained model), 6, 11
# and 16, before that step's training.
# Results runs/s1-<nn>/ (summary.json, sheet-copies.png, train/checkpoint-*), one line a step in runs/logs/status.
# Stops at the first step that does not finish.
FIRST=$1; LAST=${2:-$1}
S=/scratch; C=$S/watercolor
for N in $(seq $FIRST $LAST); do
  R=$C/runs/s1-$(printf %02d $N); PREV=none
  if [ "$N" -gt 1 ]; then
    PREV=$(ls -d $C/runs/s1-$(printf %02d $((N-1)))/train/checkpoint-* 2>/dev/null | sort -V | tail -1)
    [ -z "$PREV" ] && { echo "$(date -Is) stage 1 step $N: no adapter from step $((N-1))" >> $C/runs/logs/status; exit 2; }
  fi
  TEST=0  # the label-only test is not painted during stage 1 (the user, 2026-12-07): this stage trains copying
  mkdir -p $R/logs
  sed -e "s#__DATASET__#$S/crayon-pen/runs/r0/dataset#" -e "s#__OUTPUT__#$R/sample-out#" $C/recipes/stage1.yaml > $R/sample.yaml
  sed -e "s#__DATASET__#$R/dataset#" -e "s#__OUTPUT__#$R/train#" $C/recipes/stage1.yaml > $R/train.yaml
  for BUDGET in 41000 30000; do  # request tokens in one sampling call; a step that does not finish is tried once more, in smaller calls
    timeout --foreground --signal=TERM --kill-after=60 ${SOFT:-100m} gdx halo-carrie-saego bash $C/jobs/stage1_inner.sh $N $PREV $TEST $BUDGET >> $R/logs/job.log 2>&1
    [ -f $R/train.done ] && break
    echo "$(date -Is) stage 1 step $N did not finish with calls of $BUDGET tokens: $(cd $R && ls sample.done select.done train.done 2>/dev/null | tr '\n' ' ')" >> $C/runs/logs/status
    [ -f $R/sample.done ] || cp $R/logs/sample.log $R/logs/sample.failed-$BUDGET.log 2>/dev/null
  done
  DONE=$(cd $R && ls sample.done select.done train.done 2>/dev/null | tr '\n' ' ')
  echo "$(date -Is) stage 1 step $N finished parts: $DONE(adapter before: $PREV, test: $TEST)" >> $C/runs/logs/status
  [ -f $R/train.done ] || exit 3
done
