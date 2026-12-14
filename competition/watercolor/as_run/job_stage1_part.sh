#!/bin/bash
# job_stage1_part.sh <step> <sample|train>: one part of a stage 1 step whose copies the user scores (2 GPUs).
#   sample  the model copies every reference (the plan's `copies` a reference) and refines some; then the job ends.
#           Next, on the CPU: python scripts/copy_select.py <step> --pre (measured score, judge, cleanliness, the
#           pictures of the scoring page); the user scores every drawing (scripts/rate_server.py -> human.json).
#   train   selection with the user's scores (scripts/copy_select.py <step>) and the step's training; with
#           runs/s1-<nn>/smpo.yaml in place the training is a preference step on those scores (jobs/stage1_smpo_inner.sh).
# The adapter the step starts from is the last checkpoint of the step before. One line a part in runs/logs/status.
N=$1; PART=$2
S=/scratch; C=$S/watercolor
R=$C/runs/s1-$(printf %02d $N)
PREV=$(ls -d $C/runs/s1-$(printf %02d $((N-1)))/train/checkpoint-* 2>/dev/null | sort -V | tail -1)
# runs/s1-<nn>/start-adapter names the checkpoint this step starts from, in place of the step before's (Dec 9: step 17's
# own adapter recites; step 18 is sampled from the adapter the steering check chose).
[ -s $R/start-adapter ] && PREV=$(cat $R/start-adapter)
[ -z "$PREV" ] && { echo "$(date -Is) stage 1 step $N ($PART): no adapter from step $((N-1))" >> $C/runs/logs/status; exit 2; }
mkdir -p $R/logs
if [ "$PART" = sample ]; then
  sed -e "s#__DATASET__#$S/crayon-pen/runs/r0/dataset#" -e "s#__OUTPUT__#$R/sample-out#" $C/recipes/stage1.yaml > $R/sample.yaml
  sed -e "s#__DATASET__#$R/dataset#" -e "s#__OUTPUT__#$R/train#" $C/recipes/stage1.yaml > $R/train.yaml
  for BUDGET in 41000 30000; do  # request tokens in one sampling call; sampling that does not finish is tried once more, in smaller calls
    timeout --foreground --signal=TERM --kill-after=60 ${SOFT:-230m} gdx halo-carrie-saego bash $C/jobs/stage1_inner.sh $N $PREV 0 $BUDGET sample >> $R/logs/job.log 2>&1
    [ -f $R/sample.done ] && break
    echo "$(date -Is) stage 1 step $N: sampling did not finish with calls of $BUDGET tokens" >> $C/runs/logs/status
    cp $R/logs/sample.log $R/logs/sample.failed-$BUDGET.log 2>/dev/null
  done
  echo "$(date -Is) stage 1 step $N: sampling $([ -f $R/sample.done ] && echo done || echo FAILED) (adapter before: $PREV); next: scoring, the user's scores, then the train part" >> $C/runs/logs/status
  [ -f $R/sample.done ] || exit 3
elif [ "$PART" = train ]; then
  [ -f $R/sample.done ] || { echo "$(date -Is) stage 1 step $N (train): no sampling to train on" >> $C/runs/logs/status; exit 2; }
  if [ -f $R/smpo.yaml ]; then  # the step trains as a preference step on the user's scores (scripts/pref_pairs.py, recipes/stage1-smpo.yaml)
    [ -f $R/select.done ] || { echo "$(date -Is) stage 1 step $N (train): the preference step needs the selection first" >> $C/runs/logs/status; exit 2; }
    timeout --foreground --signal=TERM --kill-after=60 ${SOFT:-105m} gdx halo-carrie-saego bash $C/jobs/stage1_smpo_inner.sh $N $PREV >> $R/logs/job.log 2>&1
  else
    timeout --foreground --signal=TERM --kill-after=60 ${SOFT:-120m} gdx halo-carrie-saego bash $C/jobs/stage1_inner.sh $N $PREV 0 41000 >> $R/logs/job.log 2>&1
  fi
  DONE=$(cd $R && ls sample.done select.done train.done 2>/dev/null | tr '\n' ' ')
  echo "$(date -Is) stage 1 step $N finished parts: $DONE(adapter before: $PREV, selection with the user's scores)" >> $C/runs/logs/status
  [ -f $R/train.done ] || exit 3
else
  echo "job_stage1_part.sh <step> <sample|train>"; exit 2
fi
