#!/bin/bash
# judge_watch.sh [minutes between looks=5] [last round=9] [lines="main5:signed:2.0e-05 pull5:pull:4.0e-05"] [test every=2]: as a user service (2026-12-10). The judge's OpenAI account ran out of
# credits at 06:58 UTC; the stage 3 chains stop when a round cannot be scored (no reward, no training). This asks the
# API one tiny question every few minutes (no picture leaves the machine for it; the key is read from its file and
# never printed) and, once it answers, queues again every chain line of LINES that is neither running, nor queued, nor
# finished, nor stopped by its guard, then goes on watching: a line that stops later for want of credits is queued
# again when they are back. One line in runs/logs/status when the judge's state changes.
EVERY=${1:-5}; export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH
S=/scratch; C=$S/watercolor; X=$C/runs/stage3b; cd $C
LAST=${2:-9}; LINES_=${3:-"main5:signed:2.0e-05 pull5:pull:4.0e-05"}; TESTS=${4:-2}; SPEC=$X/judge-spec.json  # 2nd-4th argument (2026-12-10 20:10): the last round, the lines, held-out test every so many rounds
say() { echo "$(date -Is) judge watch: $*" >> $C/runs/logs/status; }
answers() {
  docker exec -i -e CUDA_VISIBLE_DEVICES= halo-carrie-saego python - <<'PY' 2> /dev/null | grep -q '^up$'
import os
import openai
client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0, timeout=30.0)
try:
    client.chat.completions.create(model="gpt-6-sol", messages=[{"role": "user", "content": "Reply with the word ok."}], max_completion_tokens=200, reasoning_effort="low")
    print("up")
except Exception as error:
    print("down", type(error).__name__)
PY
}
WAS=unknown
while true; do
  if answers; then NOW=up; else NOW=down; fi
  [ $NOW != $WAS ] && say "the judge's API is $NOW$([ $NOW = down ] && echo ' (no answer: out of credits, or unreachable); the chains wait')"
  WAS=$NOW
  if [ $NOW = up ]; then
    for ITEM in $LINES_; do
      LINE=${ITEM%%:*}; REST=${ITEM#*:}; MODE=${REST%%:*}; LR=${REST#*:}
      [ -f $X/$LINE/r$LAST/train.done ] && continue
      [ -e $X/$LINE/stopped-by-guard ] && continue
      [ -e $X/$LINE/stop ] && continue
      gqueue -f 'NAME,ST' | sed 's/\x1b\[[0-9;]*m//g' | grep -i -- "-$LINE-chain" | grep -q -E ' (R|PD|H) *$' && continue
      FIRST=2; for N in $(seq 2 $LAST); do [ -f $X/$LINE/r$N/train.done ] && FIRST=$((N+1)); done
      J=$(gbatch --gpus 2 -t 08:00:00 -p 120 -n wc-stage3b-$LINE-chain-rounds-$FIRST-$LAST-queued-by-the-judge-watch ./jobs/job_s3b_chain.sh $LINE $FIRST $LAST $MODE $LR 8 $SPEC 48 1.0 $TESTS | grep -o 'job [0-9]*' | grep -o '[0-9]*' | head -1)
      say "line $LINE queued again from round $FIRST as job ${J:-NONE (gbatch gave no job)}"
    done
  fi
  sleep $((EVERY * 60))
done
