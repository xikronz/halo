#!/bin/bash
# job_s3b_chain.sh <line> <first round> <last round> <mode: signed|pull> <learning rate> <accumulation> <judge spec.json>
#                  [things a round=48] [top_p=1.0] [held-out test every=2]
# The chain of the restarted stage 3 (runs/stage3b/<line>/r<N>), 2 GPUs, one round after the other. Round N:
#   1. the adapter of round N-1 (r<N-1>/adapter) paints <things> training things 8 times each, one turn, with the
#      fuller requests and the light-first prompt (scripts/round_sample.py);
#   2. a first guard on those tries, BEFORE anything is trained on them: they measure round N-1's adapter. The
#      line's first sampled round sets the measure (runs/stage3b/<line>/guard-baseline.json). Under 90% painted,
#      written without a repair more than 10 points under that first round (or under 60%), opening like a sibling
#      over 25% or 15 points over the first round (the variety the user likes is going), a stray word in over 6%:
#      the chain stops and says round N-1's adapter is suspect;
#   3. the judge tuned on the user's votes (scripts/judge_pref.py with <judge spec.json>, the user's scale -4..+4)
#      scores every try that painted something, all tries of a thing in one call; the pictures leave this machine
#      for the OpenAI API. It is asked up to 6 times over half an hour (answers it gave are kept, so only what failed
#      is asked again). No reward, no training: with under 90% of the tries scored the chain stops; a thing without a
#      score is left out of the round's training (scripts/s3_groups.py);
#   4. scripts/s3_groups.py turns the scores into advantages inside each group of 8 (<mode>);
#   5. one pass of recipes/stage3b.yaml from the adapter that painted (jobs/job_s3b_train.sh) -> r<N>/adapter;
#   6. one status line with what the round's tries looked like, and a second guard on the training log: the chain
#      stops when the log-probability of the tries not pushed fell by more than 0.15 a token or the gradient norm
#      grew fivefold (round N's adapter is then not to be used without a look).
# Round 1 is not made here: runs/stage3b/<line>/r1/adapter must point at the adapter the chain starts from (the vote
# round's). A file runs/stage3b/<line>/stop ends the chain before its next round. Every <held-out test every> rounds
# and after the last, the 34 held-out things are painted by the round's adapter in a job of its own
# (jobs/job_exp_test.sh views light fresh), tag s3b-<line>-r<N>, once. A part that already finished is skipped, so
# the job can be queued again after a failure (a training that failed is moved aside to train.failed-<time>).
# The job runs a copy of this file made when it starts (runs/stage3b/<line>/chain.sh): editing this file later does
# not change a chain that is running. scripts/*.py and jobs/job_s3b_train.sh are read again every round.
LINE=$1; FIRST=$2; LAST=$3; MODE=$4; LR=$5; ACC=$6; SPEC=$7; THINGS=${8:-48}; TOPP=${9:-1.0}; EVERY=${10:-2}
S=/scratch; C=$S/watercolor; W=$S/ft-inkling; X=$C/runs/stage3b/$LINE
export PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH
say() { echo "$(date -Is) stage3b $LINE: $*" >> $C/runs/logs/status; }
if [ -z "$S3B_FROZEN" ]; then mkdir -p $X && cp "$0" $X/chain.sh && S3B_FROZEN=1 exec bash $X/chain.sh "$@"; fi
N=$FIRST; WAIT=${S3B_RETRY_SLEEP:-120}
trap 'say "interrupted in round $N: the chain ends here"; exit 130' INT TERM HUP
[ -f "$SPEC" ] || { say "no judge spec at $SPEC: the chain does not start"; exit 2; }
for N in $(seq $FIRST $LAST); do
  R=$X/r$N; PREV=$(readlink -f $X/r$((N-1))/adapter)
  [ -n "$PREV" ] && [ -f "$PREV/adapter_model.safetensors" ] || { say "round $N: no adapter of round $((N-1)) ($X/r$((N-1))/adapter)"; exit 2; }
  [ -e $X/stop ] && { say "the stop file is there: the chain ends before round $N"; exit 0; }
  mkdir -p $R/logs
  if [ ! -f $R/sample.done ]; then
    sed -e "s#__DATASET__#$S/crayon-pen/runs/r0/dataset#" -e "s#__OUTPUT__#$R/sample-out#" $C/recipes/round.yaml > $R/sample.yaml
    timeout --foreground --signal=TERM --kill-after=60 75m gdx halo-carrie-saego bash -c "set -e; export PYTHONPATH=$W HF_HUB_OFFLINE=1 WC_SERIES=stage3b/$LINE/r WC_THINGS=$THINGS WC_K=8 WC_EVAL_K=0 WC_BUDGET=44000 WC_VIEWS=1 WC_VIEW_ROUND=$N WC_LIGHT_FIRST=1 WC_TOP_P=$TOPP; rm -f $R/rollouts.rank*.jsonl; cd $W; WC_OUT=$R WC_ROUND=$N WC_ADAPTER=$PREV WC_WAY=paint python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=\$(python -c 'import socket; s=socket.socket(); s.bind((\"127.0.0.1\",0)); print(s.getsockname()[1])') $C/scripts/round_sample.py $R/sample.yaml --eval_on_start=false --save_strategy=no > $R/logs/sample.log 2>&1; chmod -R a+rwX $R" >> $R/logs/job.log 2>&1
    if grep -a -q "WC rank0 .* done" $R/logs/sample.log && grep -a -q "WC rank1 .* done" $R/logs/sample.log; then touch $R/sample.done; else say "round $N: the sampling FAILED (runs/stage3b/$LINE/r$N/logs/sample.log); the chain stops"; exit 3; fi
  fi
  if [ ! -f $R/train.done ]; then  # the first guard: the tries as painted, before the judge is paid and anything is trained
    VERDICT=$(python3 - "$(python3 $C/scripts/s3b_round.py report $R)" $X/guard-baseline.json <<'PY'
import json, os, sys
# The line's own first sampled round is the measure for the later ones (2026-12-10: the stage 2 step 5 adapter writes
# about 80% of its programs without a repair under this prompt, mostly strokes without load and water, where the
# stage 2 end adapter wrote 90%: a fixed 80% line stopped the chain on its base's own habit).
report, base_path, why = json.loads(sys.argv[1]), sys.argv[2], []
first = not os.path.exists(base_path)
if first:
    json.dump({k: report[k] for k in ("painted", "written_without_a_repair", "same_opening_as_a_sibling", "stray_word")}, open(base_path, "w"))
base = report if first else json.load(open(base_path))
clean_floor = 0.60 if first else max(0.60, (base["written_without_a_repair"] or 0) - 0.10)
same_cap = max(0.25, (base["same_opening_as_a_sibling"] or 0) + 0.15)
stray_cap = max(0.06, (base["stray_word"] or 0) + 0.04)
if report["painted"] is not None and report["painted"] < 0.90: why.append("only %.0f%% of the tries painted" % (100 * report["painted"]))
if report["written_without_a_repair"] is not None and report["written_without_a_repair"] < clean_floor: why.append("only %.0f%% written without a repair (the line's first round: %.0f%%)" % (100 * report["written_without_a_repair"], 100 * (base["written_without_a_repair"] or 0)))
if report["same_opening_as_a_sibling"] is not None and report["same_opening_as_a_sibling"] > same_cap: why.append("%.0f%% of the tries open like a sibling (the line's first round: %.0f%%): the variety is going" % (100 * report["same_opening_as_a_sibling"], 100 * (base["same_opening_as_a_sibling"] or 0)))
if report["stray_word"] is not None and report["stray_word"] > stray_cap: why.append("%.1f%% of the tries hold a stray word" % (100 * report["stray_word"]))
print("STOP: " + "; ".join(why) if why else "ok")
PY
)
    if [ "$VERDICT" != ok ]; then say "round $N: guard on the tries painted by round $((N-1))'s adapter: $VERDICT. The chain stops before judging or training round $N: round $((N-1))'s adapter is suspect, round $((N-2))'s is the last one before it"; touch $X/stopped-by-guard; exit 7; fi
  fi
  if [ ! -f $R/judge.done ]; then
    STATE=short
    for TRY in 1 2 3 4 5 6; do
      timeout --foreground --signal=TERM --kill-after=60 30m gdx halo-carrie-saego bash -c "cd $C && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=$W && python scripts/s3b_round.py request $R >> $R/logs/judge.log 2>&1 && JUDGE_PREF_TAG=chain-$LINE JUDGE_PREF_BUDGET_USD=30 JUDGE_PREF_TOTAL_USD=90 python scripts/judge_pref.py $SPEC $R/judge/result.json --request $R/judge/request.json >> $R/logs/judge.log 2>&1; chmod -R a+rwX $R" >> $R/logs/job.log 2>&1
      STATE=$(python3 - $R <<'PY'
import json, os, sys
folder = sys.argv[1]
request, result = os.path.join(folder, "judge", "request.json"), os.path.join(folder, "judge", "result.json")
asked = sum(len(item["attempts"]) for item in json.load(open(request))["references"]) if os.path.exists(request) else 0
out = json.load(open(result)) if os.path.exists(result) else {}
got, failed = len(out.get("ratings", {})), len(out.get("refused_or_failed", {}))
print("complete" if asked and got >= asked and not failed else "enough" if asked and got >= 0.9 * asked else "short")
PY
)
      [ "$STATE" = complete ] && break
      [ $TRY = 6 ] || sleep $((TRY * WAIT))
    done
    if [ "$STATE" = short ]; then say "round $N: the judge did not score the tries after 6 tries over half an hour ($(tail -c 300 $R/logs/judge.log | tr '\n' ' ')); no reward, so no training: the chain stops"; exit 4; fi
    [ "$STATE" = enough ] && say "round $N: the judge left some things without a score after 6 tries; they are left out of this round's training"
    touch $R/judge.done
  fi
  if [ ! -f $R/train.done ]; then
    gdx halo-carrie-saego bash -c "cd $C && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONPATH=$W python scripts/s3_groups.py $R/groups $MODE $R:sample:$R/judge/result.json > $R/logs/groups.log 2>&1; chmod -R a+rwX $R" >> $R/logs/job.log 2>&1
    [ -d $R/groups/dataset ] || { say "round $N: the groups were not built (logs/groups.log); the chain stops"; exit 5; }
    [ -e $R/train ] && mv $R/train $R/train.failed-$(date +%s)  # what a training that failed left behind
    $C/jobs/job_s3b_train.sh $R/groups $PREV $R $LR $ACC
    [ -f $R/train.done ] || { say "round $N: the training failed; the chain stops"; exit 6; }
  fi
  say "round $N ($MODE, lr $LR): the tries painted by round $((N-1))'s adapter: $(python3 $C/scripts/s3b_round.py report $R) | groups: $(tail -1 $R/logs/groups.log | cut -c1-420)"
  VERDICT=$(python3 - $R/adapter/trainer_state.json <<'PY'
import json, sys
why = []
log = [x for x in json.load(open(sys.argv[1]))["log_history"] if "positive/logps_mean" in x]
if len(log) >= 2:
    if log[-1]["positive/logps_mean"] < log[0]["positive/logps_mean"] - 0.15: why.append("the tries not pushed fell from %.3f to %.3f a token during the training" % (log[0]["positive/logps_mean"], log[-1]["positive/logps_mean"]))
    if log[-1].get("grad_norm", 0) > 5 * max(1e-9, log[0].get("grad_norm", 0)): why.append("the gradient norm grew from %.3f to %.3f" % (log[0]["grad_norm"], log[-1]["grad_norm"]))
print("STOP: " + "; ".join(why) if why else "ok")
PY
)
  if [ "$VERDICT" != ok ]; then say "round $N: guard on the training log: $VERDICT. The chain stops; round $N's adapter is NOT to be used without a look (round $((N-1))'s is the last one before it)"; touch $X/stopped-by-guard; exit 7; fi
  if { [ $((N % EVERY)) = 0 ] || [ $N = $LAST ]; } && [ ! -e $R/test.queued ]; then
    J=$(gbatch --gpus 2 -t 01:30:00 -p 100 -n wc-stage3b-$LINE-held-out-34-things-after-round-$N $C/jobs/job_exp_test.sh views light fresh s3b-$LINE-r$N=$(readlink -f $R/adapter) | grep -o 'job [0-9]*' | grep -o '[0-9]*' | head -1)
    [ -n "$J" ] && echo $J > $R/test.queued
    if [ -n "$J" ]; then say "round $N: held-out test of its adapter queued as job $J -> runs/exp-test/s3b-$LINE-r$N-views-light-fresh-1"; else say "round $N: the held-out test of its adapter was NOT queued (gbatch gave no job)"; fi
  fi
done
say "the chain ended after round $LAST"
