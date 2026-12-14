#!/bin/bash
# Runs inside the container: round_inner.sh <round number> <adapter of the round before, or "none">
# <way: lines|json|paint> <series: the letter of the run folders, r or p>.
# sample (two turns, or one for paint; 2 GPUs) -> score and select (one process) -> train (2 GPUs). A step that already finished is
# skipped, so a round whose later step failed can be queued again without sampling twice.
set -e
N=$1; PREV=$2; WAY=${3:-lines}; SERIES=${4:-r}; UPTO=$5; [ "$PREV" = none ] && PREV=""  # 5th argument "select": sample and score only (the user votes before the training)
S=/scratch; W=$S/ft-inkling; C=$S/watercolor; R=$C/runs/$SERIES$N
export PYTHONPATH=$W HF_HUB_OFFLINE=1 WC_SERIES=$SERIES
free_port() { python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
two() { python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$(free_port) "$@"; }
if [ ! -f $R/sample.done ]; then
  rm -f $R/rollouts.rank*.jsonl; rm -rf $R/pictures
  cd $W; WC_OUT=$R WC_ROUND=$N WC_ADAPTER=$PREV WC_WAY=$WAY two $C/scripts/round_sample.py $R/sample.yaml --eval_on_start=false --save_strategy=no > $R/logs/sample.log 2>&1
  grep -a -q "WC rank0 .* done" $R/logs/sample.log && grep -a -q "WC rank1 .* done" $R/logs/sample.log && touch $R/sample.done
fi
[ -f $R/sample.done ] || { echo "sampling did not finish"; exit 3; }
if [ ! -f $R/select.done ]; then
  cd $C; python scripts/round_select.py $N > $R/logs/select.log 2>&1 && touch $R/select.done
fi
[ "$UPTO" = select ] && { echo "sampled and scored; no training asked for"; exit 0; }
if [ ! -f $R/train.done ]; then
  [ -d $R/dataset ] || { echo "no rows were kept: nothing to train on"; exit 4; }
  cd $W; INIT_ADAPTER=$PREV two $C/scripts/train_round.py $R/train.yaml > $R/logs/train.log 2>&1
  ls -d $R/train/checkpoint-* > /dev/null 2>&1 && touch $R/train.done
fi
