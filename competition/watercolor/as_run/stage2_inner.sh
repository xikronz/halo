#!/bin/bash
# Runs inside the container: stage2_inner.sh <step> <adapter the step starts from> <test: 0|1>.
# sample (label only, 2 GPUs) -> score against the references and write the GRPO groups (one process) -> one pass of
# Halo's offline GRPO over them (2 GPUs). A part that already finished is skipped.
set -e
N=$1; PREV=$2; TEST=${3:-0}
export WC_BUDGET=${4:-41000}  # request tokens in one sampling call: 195 GiB of a card is taken before any call and a call adds about 0.9 GiB per 1,000 request tokens (stage 1 step 4), so 55000 does not fit
S=/scratch; W=$S/ft-inkling; C=$S/watercolor; R=$C/runs/s2-$(printf %02d $N)
export PYTHONPATH=$W HF_HUB_OFFLINE=1 WC_STAGE=2
# Described requests (one per reference, in stage 1's words, rewarded against that reference by stage 1's score), three
# paintings a request, 576 steps a call (about 27 paint steps, the room stage 1 gives a copy from its step 15 on; the
# user, Dec 8: relax the limit on strokes); the judge takes part when the key file is there (scripts/label_score.py).
export WC_CAPTIONS=1 WC_G=${WC_G:-3} WC_STEPS=${WC_STEPS:-576} WC_JUDGE=gpt-6-sol
# Nucleus sampling (scripts/label_sample.py): runs/stage2.top-p holds lines "<first step> <top_p>"; the last line whose
# step is not after this one counts. Without the file a token is drawn from the whole vocabulary, as in steps 1 and 2.
export WC_TOP_P=$(awk -v n=$N '$1 <= n {p = $2} END {print (p == "" ? "1.0" : p)}' $C/runs/stage2.top-p 2>/dev/null || echo 1.0)
[ -n "$WC_TOP_P" ] || export WC_TOP_P=1.0
echo "stage 2 step $N: sampling top_p $WC_TOP_P"
free_port() { python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
two() { python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$(free_port) "$@"; }
if [ ! -f $R/sample.done ]; then
  rm -f $R/rollouts.rank*.jsonl $R/test.rank*.jsonl
  cd $W; WC_OUT=$R WC_STEP=$N WC_ADAPTER=$PREV WC_TEST=$TEST two $C/scripts/label_sample.py $R/sample.yaml --eval_on_start=false --save_strategy=no > $R/logs/sample.log 2>&1
  grep -a -q "WC rank0 .* done" $R/logs/sample.log && grep -a -q "WC rank1 .* done" $R/logs/sample.log && touch $R/sample.done
fi
[ -f $R/sample.done ] || { echo "sampling did not finish"; exit 3; }
if [ ! -f $R/select.done ]; then
  cd $C; python scripts/label_score.py $N > $R/logs/select.log 2>&1 && touch $R/select.done
fi
[ -f $R/select.done ] || { echo "scoring failed"; exit 5; }
if [ ! -f $R/train.done ]; then
  rm -rf $R/train
  # Through scripts/grpo_picture.py, as the runs on the user's votes: it loads the model in the class the stage 1
  # adapter was trained in, with its processor, and renders a request exactly as label_sample.py asks it (checked on
  # the CPU, Dec 9). A stage 2 request shows no picture, and the advantages are Halo's own inside each group.
  cd $W; INIT_ADAPTER=$PREV WC_PROCESSOR=$S/hf/hub/models--thinkingmachines--Inkling-2-Small/snapshots/885d78bfca61a7e9a498e33cfa7ad35850533b8c two $C/scripts/grpo_picture.py $R/train.yaml > $R/logs/train.log 2>&1
  ls -d $R/train/checkpoint-* > /dev/null 2>&1 && touch $R/train.done
fi
[ -f $R/train.done ] || { echo "the GRPO update left no checkpoint"; exit 6; }
