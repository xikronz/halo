#!/bin/bash
# job_stage2.sh <first step> <last step>: steps of stage 2 of the curriculum, one after another on 2 GPUs (expert
# parallelism 2). A step: the model is asked for every reference by its description in stage 1's words, without the
# picture, and paints it three times; a painting's reward is stage 1's score against that reference; one pass of
# Halo's offline GRPO over the step's groups, starting from the step before's adapter (step 1: stage 1's last adapter).
# The text test is painted on steps 1 (the model as stage 1 left it), 6, 11, 16, 21 and 26, before the step's update.
# Results runs/s2-<nn>/ (summary.json, sheet-labels.png, train/checkpoint-*), one line a step in runs/logs/status.
FIRST=$1; LAST=${2:-$1}
S=/scratch; C=$S/watercolor
for N in $(seq $FIRST $LAST); do
  R=$C/runs/s2-$(printf %02d $N)
  # Step 1 starts from the last stage 1 step whose training finished (train.done): a step the job's time limit cut
  # short leaves a train folder with a mid-training checkpoint, which must not be picked.
  if [ "$N" -gt 1 ]; then BEFORE=$C/runs/s2-$(printf %02d $((N-1))); else BEFORE=$(ls $C/runs/s1-*/train.done 2>/dev/null | sort -V | tail -1 | xargs -r dirname); fi
  PREV=$(ls -d $BEFORE/train/checkpoint-* 2>/dev/null | sort -V | tail -1)
  # runs/stage2.start-adapter names the checkpoint step 1 starts from, in place of the last stage 1 step's (Dec 9:
  # the last trained stage 1 step recites; the adapter that painted round 16, or the steering experiment's, is used).
  if [ "$N" = 1 ] && [ -s $C/runs/stage2.start-adapter ]; then PREV=$(cat $C/runs/stage2.start-adapter); BEFORE=$PREV; fi
  [ -z "$PREV" ] && { echo "$(date -Is) stage 2 step $N: no adapter to start from ($BEFORE)" >> $C/runs/logs/status; exit 2; }
  TEST=0; [ $(( (N-1) % 5 )) -eq 0 ] && TEST=1
  mkdir -p $R/logs
  sed -e "s#__DATASET__#$S/crayon-pen/runs/r0/dataset#" -e "s#__OUTPUT__#$R/sample-out#" $C/recipes/stage1.yaml > $R/sample.yaml
  sed -e "s#__DATASET__#$R/grpo.jsonl#" -e "s#__OUTPUT__#$R/train#" $C/recipes/stage2.yaml > $R/train.yaml
  for BUDGET in 40000 30000; do  # request tokens in one sampling call; a step that does not finish is tried once more, in smaller calls
    timeout --foreground --signal=TERM --kill-after=60 ${SOFT:-120m} gdx halo-carrie-saego bash $C/jobs/stage2_inner.sh $N $PREV $TEST $BUDGET >> $R/logs/job.log 2>&1
    [ -f $R/train.done ] && break
    echo "$(date -Is) stage 2 step $N did not finish with calls of $BUDGET tokens: $(cd $R && ls sample.done select.done train.done 2>/dev/null | tr '\n' ' ')" >> $C/runs/logs/status
    [ -f $R/sample.done ] || cp $R/logs/sample.log $R/logs/sample.failed-$BUDGET.log 2>/dev/null
  done
  DONE=$(cd $R && ls sample.done select.done train.done 2>/dev/null | tr '\n' ' ')
  echo "$(date -Is) stage 2 step $N finished parts: $DONE(adapter before: $PREV, test: $TEST)" >> $C/runs/logs/status
  [ -f $R/train.done ] || exit 3
  # Guard (Dec 9): this step's paintings come from the adapter the step before trained. If they are clearly worse
  # than the step before's, that update hurt and the chain stops here instead of building on it: mean reward more
  # than 0.02 lower (about two standard errors of the difference), under 90% of the paintings accepted, or the share
  # written without a repair more than 6 points lower.
  if [ "$N" -gt 1 ] && [ -f $BEFORE/summary.json ] && [ -f $R/summary.json ]; then
    VERDICT=$(python3 - $BEFORE/summary.json $R/summary.json <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
share = lambda d, key: d[key] / max(1, d["paintings"])
why = []
rated = lambda d: d.get("judge_of_painted") is not None and (d.get("judge_calls") or 0) > 0
if rated(a) == rated(b):
    if b["reward_mean"] < a["reward_mean"] - 0.02: why.append("mean reward %.4f after %.4f" % (b["reward_mean"], a["reward_mean"]))
else:  # the judge rated only one of the two steps (its key ran out, or came back): the rewards are not on one scale, so the measured parts are compared
    for key in ("overlap_of_painted", "look_of_painted"):
        if b[key] < a[key] - 0.02: why.append("%s %.4f after %.4f (the judge rated only one of the two steps)" % (key, b[key], a[key]))
if share(b, "painted") < 0.90: why.append("%d of %d paintings accepted" % (b["painted"], b["paintings"]))
if share(b, "as_written") < share(a, "as_written") - 0.06: why.append("written without a repair %.0f%% after %.0f%%" % (100 * share(b, "as_written"), 100 * share(a, "as_written")))
print("reward %.4f -> %.4f, accepted %d/%d, as written %.0f%% -> %.0f%%, judge %s -> %s | %s" % (a["reward_mean"], b["reward_mean"], b["painted"], b["paintings"], 100 * share(a, "as_written"), 100 * share(b, "as_written"), a.get("judge_of_painted"), b.get("judge_of_painted"), "WORSE: " + "; ".join(why) if why else "ok"))
PY
)
    echo "$(date -Is) stage 2 step $N against step $((N-1)): $VERDICT" >> $C/runs/logs/status
    if echo "$VERDICT" | grep -q "WORSE:"; then
      echo "$(date -Is) stage 2 STOPPED after step $N: the update of step $((N-1)) made the paintings worse; the adapter before it was $(grep -a -o 'adapter before: [^,)]*' $BEFORE/logs/job.log 2>/dev/null | tail -1 | cut -d' ' -f3-)" >> $C/runs/logs/status
      exit 4
    fi
  fi
done
