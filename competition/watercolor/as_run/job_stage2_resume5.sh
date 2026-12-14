#!/bin/bash
# job_stage2_resume5.sh <last step>: the main stage 2 chain again after its guard stopped it at step 5 (Dec 9, 14:04 UTC:
# written without a repair 96% -> 88%, strokes without their load and water). Step 5's paintings and scores are kept;
# its GRPO groups were written again with the cleanliness part in their rewards (scripts/label_regroup.py, the old ones
# and the old update are kept as grpo.without-clean-part.jsonl and train.without-clean-part). This trains step 5's
# update again on them, from the adapter that painted step 5, and goes on with jobs/job_stage2.sh 6 <last> (guard on).
# After gcancel, kill this script on the host too.
LAST=${1:-8}
S=/scratch; C=$S/watercolor; R=$C/runs/s2-05; PREV=$C/runs/s2-04/train/checkpoint-5
[ -f $R/train.done ] || timeout --foreground --signal=TERM --kill-after=60 60m gdx halo-carrie-saego bash $C/jobs/stage2_inner.sh 5 $PREV 0 40000 >> $R/logs/job.log 2>&1
[ -f $R/train.done ] || { echo "$(date -Is) stage 2 step 5: the update with the cleanliness part FAILED (runs/s2-05/logs/train.log)" >> $C/runs/logs/status; exit 3; }
echo "$(date -Is) stage 2 step 5: update trained again with the cleanliness part in the groups' rewards: $(ls -d $R/train/checkpoint-* | sort -V | tail -1); steps 6 to $LAST follow" >> $C/runs/logs/status
exec $C/jobs/job_stage2.sh 6 $LAST
