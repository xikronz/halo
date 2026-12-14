#!/bin/bash
# rejudge_when_up.sh [minutes between looks=5] [the chain's last round=19]: as a user service (2026-12-10 22:50 UTC: the judge's OpenAI account ran
# out of credits again at about 22:47, in the middle of the held-out test of round 12, seed 2: 79 of 269 paintings rated;
# round 13's test got none). Once jobs/judge_watch.sh has written that the judge's API is up, every held-out test of
# the main line (runs/exp-test/s3b-main5-r*-views-light-fresh*-1) whose paintings are not all rated by the 0-to-1 judge
# is rated again with scripts/judge_things.py (CPU; the paintings and their requests go to the OpenAI API, as in the
# test itself; the key stays in its file). At most 3 attempts a folder. One status line a folder. Ends once the last round's
# test is rated and nothing is left, or after 36 hours. A test still running (no summary.json yet) is left to its job.
EVERY=${1:-5}; LASTR=${2:-19}; export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH
S=/scratch; C=$S/watercolor; W=$S/ft-inkling; X=$C/runs/exp-test; cd $C
say() { echo "$(date -Is) rejudge: $*" >> $C/runs/logs/status; }
rated() {  # prints "<rated> <painted>" for a test folder
  python3 - "$1" <<'PY'
import json, os, sys
d = sys.argv[1]
painted = json.load(open(d + "/summary.json"))["held_out"]["drafts_accepted"]
path = d + "/judge-eval.json"
ratings = json.load(open(path))["ratings"] if os.path.exists(path) else {}
print(sum(isinstance(v, (int, float)) for v in ratings.values()), painted)
PY
}
declare -A TRIED; END=$(( $(date +%s) + 36 * 3600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  LEFT=0
  if grep "judge watch: the judge's API is" $C/runs/logs/status | tail -1 | grep -q "is up"; then
    for R in $X/s3b-main5-r*-views-light-fresh*-1; do
      [ -f $R/summary.json ] || continue
      case "$R" in *rewrite*) continue;; esac
      gqueue -f 'NAME,ST' | sed 's/\x1b\[[0-9;]*m//g' | grep -E ' (R|PD) *$' | grep -q -- "held-out" && [ ! -f $R/judge-eval.json ] && [ -z "$(find $R/summary.json -mmin +10)" ] && continue  # its own job may still be judging it
      read HAVE WANT <<< "$(rated $R)"
      [ "${HAVE:-0}" -ge "${WANT:-1}" ] && continue
      T=${TRIED[$R]:-0}; [ $T -ge 3 ] && continue
      TRIED[$R]=$((T + 1)); LEFT=1
      docker exec -i -e CUDA_VISIBLE_DEVICES= -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 -e PYTHONPATH=$W -w $C halo-carrie-saego bash -c "python scripts/judge_things.py $R eval > $R/logs/rejudge.log 2>&1; chmod -R a+rwX $R" < /dev/null
      read HAVE2 WANT2 <<< "$(rated $R)"
      say "$(basename $R): the 0-to-1 judge had rated $HAVE of $WANT paintings, now ${HAVE2:-?} of ${WANT2:-?} (attempt $((T + 1)); log logs/rejudge.log)"
    done
    [ $LEFT = 0 ] && [ -f $X/s3b-main5-r$LASTR-views-light-fresh-1/judge-eval.json ] && { say "every held-out test of the main line is rated; the rejudge service ends"; exit 0; }
  fi
  sleep $((EVERY * 60))
done
