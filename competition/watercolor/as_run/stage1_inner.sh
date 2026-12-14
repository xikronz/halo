#!/bin/bash
# Runs inside the container: stage1_inner.sh <step> <adapter of the step before, or "none"> <test: 0|1> <request tokens a sampling call> [sample].
# With "sample" as the fifth word only sampling runs (jobs/job_stage1_part.sh: a step whose copies the user scores
# before selection and training).
# sample (copy and refine, 2 GPUs) -> score and select (one process) -> train (2 GPUs). A part that already finished is
# skipped, so a step whose later part failed can be run again without sampling twice.
# Training has two recipes. The long one is tried first, once a step: every kept row up to 1,962 tokens (dataset-long,
# which holds the refine rows: two pictures and the first try's text) at batch 4 with 2 accumulation steps and
# max_length 2048. If it does not finish, or runs/long-rows.off exists, the short one runs: rows up to 1,450 tokens at
# batch 8 and max_length 1536, the recipe of every step before this was added (it peaks at 241 of a card's 268 GiB, so
# batch 8 cannot take longer rows). The plan's long_epochs sets the long recipe's epochs (the short one keeps the recipe's).
set -e
N=$1; PREV=$2; TEST=0; ONLY=${5:-}; [ "$PREV" = none ] && PREV=""  # the label-only test is not painted during stage 1 any more (the user, Dec 7): this stage trains copying
export WC_BUDGET=${4:-41000}  # request tokens in one sampling call: 195 GiB of a card is taken before any call and a call adds about 0.9 GiB per 1,000 (54,000 did not fit)
S=/scratch; W=$S/ft-inkling; C=$S/watercolor; R=$C/runs/s1-$(printf %02d $N)
export PYTHONPATH=$W HF_HUB_OFFLINE=1
# The plan (scripts/plan.py, runs/stage1-plan.json) says whether this step begins again from the untrained model, how
# many steps a copy call runs, whether requests are described, and how many request tokens a first try's call may hold.
eval "$(python $C/scripts/plan.py $N 2>/dev/null || echo 'START=0 WC_STEPS=576 WC_CAPTIONS=0 FIRST_BUDGET=41000 LONG_LENGTH=2048 LONG_EPOCHS=2 LONG_BATCH=4 LONG_ACCUM=2 WC_K=3 WC_REFINE_K=3 WC_TOP_P=1.0')"
export WC_STEPS WC_CAPTIONS WC_K WC_REFINE_K WC_TOP_P
# runs/stage1.stop-before holds a step number: that step and later ones do not start, so the job ends at a step's end
# instead of being cut by its time limit in the middle of one.
STOP=$(cat $C/runs/stage1.stop-before 2>/dev/null || echo 9999)
if [ "$N" -ge "$STOP" ] && [ ! -f $R/sample.done ]; then echo "stage 1 stops before step $STOP (runs/stage1.stop-before)"; exit 9; fi
[ "$WC_BUDGET" = 41000 ] && export WC_BUDGET=$FIRST_BUDGET  # the job's loop passes 41000 for a step's first try and 30000 for its second
if [ "$N" = "$START" ]; then
  PREV=""
  [ -f $R/restart.noted ] || echo "$(date -Is) stage 1 step $N begins again from the untrained model (runs/stage1-plan.json: $(tr -d '\n' < $C/runs/stage1-plan.json))" >> $C/runs/logs/status
  touch $R/restart.noted
fi
echo "stage 1 step $N: $WC_K copies a reference ($WC_REFINE_K refined), copy calls of $WC_STEPS steps and $WC_BUDGET request tokens, described requests $WC_CAPTIONS, sampling top_p $WC_TOP_P, adapter before: ${PREV:-none}"
free_port() { python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
two() { python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$(free_port) "$@"; }
if [ ! -f $R/sample.done ]; then
  rm -f $R/rollouts.rank*.jsonl $R/test.rank*.jsonl
  cd $W; WC_OUT=$R WC_STEP=$N WC_ADAPTER=$PREV WC_TEST=$TEST two $C/scripts/copy_sample.py $R/sample.yaml --eval_on_start=false --save_strategy=no > $R/logs/sample.log 2>&1
  grep -a -q "WC rank0 .* done" $R/logs/sample.log && grep -a -q "WC rank1 .* done" $R/logs/sample.log && touch $R/sample.done
fi
[ -f $R/sample.done ] || { echo "sampling did not finish"; exit 3; }
[ "$ONLY" = sample ] && { echo "sampling done: scoring, the user's scores and training come next (jobs/job_stage1_part.sh $N train)"; exit 0; }
# One try of a step has a time limit in the job script (100 minutes in the first job). With longer copy calls sampling
# alone takes most of that, so selection (with the judge's calls) and training are left to the job's second try of the
# step, which has its own limit and skips the finished parts.
if [ ! -f $R/select.done ] && [ $SECONDS -gt 4500 ]; then echo "sampling took $SECONDS s: selection and training run in the job's next try of this step"; exit 7; fi
if [ ! -f $R/select.done ]; then
  cd $C; python scripts/copy_select.py $N > $R/logs/select.log 2>&1 && touch $R/select.done
fi
[ -f $R/select.done ] || { echo "selection failed"; exit 5; }
if [ ! -f $R/train.done ] && [ $SECONDS -gt 4500 ]; then echo "sampling and selection took $SECONDS s: training runs in the job's next try of this step"; exit 7; fi
if [ ! -f $R/train.done ]; then
  [ -d $R/dataset ] || { echo "no rows were kept: nothing to train on"; exit 4; }
  if [ -d $R/dataset-long ] && [ ! -f $R/long.tried ] && [ ! -f $C/runs/long-rows.off ]; then
    rm -rf $R/train  # long.tried is written only when the long recipe itself fails, not when the job's timer stops this script
    sed -e "s#^dataset: .*#dataset: $R/dataset-long#" -e "s/^max_length: .*/max_length: ${LONG_LENGTH:-2048}/" -e "s/^num_train_epochs: .*/num_train_epochs: ${LONG_EPOCHS:-2}/" -e "s/^per_device_train_batch_size: .*/per_device_train_batch_size: ${LONG_BATCH:-4}/" -e "s/^per_device_eval_batch_size: .*/per_device_eval_batch_size: ${LONG_BATCH:-4}/" -e "s/^gradient_accumulation_steps: .*/gradient_accumulation_steps: ${LONG_ACCUM:-2}/" $R/train.yaml > $R/train-long.yaml
    cd $W; INIT_ADAPTER=$PREV timeout --signal=TERM --kill-after=30 ${LONG_LIMIT:-60m} python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$(free_port) $C/scripts/train_round.py $R/train-long.yaml > $R/logs/train-long.log 2>&1 || true
    if ls -d $R/train/checkpoint-* > /dev/null 2>&1 && grep -a -q "SFT training completed successfully" $R/logs/train-long.log; then
      touch $R/train.long $R/train.done
    else
      touch $R/long.tried
      echo "$(date -Is) stage 1 step $N: the long training recipe did not finish, the short one runs" >> $C/runs/logs/status
      pkill -9 -f "[s]1-$(printf %02d $N)/train-long.yaml" || true; sleep 10  # nothing of the failed try may hold a card
    fi
  fi
  if [ ! -f $R/train.done ]; then
    rm -rf $R/train
    cd $W; INIT_ADAPTER=$PREV two $C/scripts/train_round.py $R/train.yaml > $R/logs/train.log 2>&1
    ls -d $R/train/checkpoint-* > /dev/null 2>&1 && touch $R/train.done
  fi
fi
[ -f $R/train.done ] || { echo "training left no checkpoint"; exit 6; }
