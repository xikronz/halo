#!/bin/bash
# job_poem.sh <name> "<ask>" ["<ask>" ...]   or   job_poem.sh <name> <a file of asks, one a line>
# One page for each ask, e.g. "haiku about summer pears, youth and rural living": Inkling 2 Small picks the kind of
# page and what is painted, writes the poem and paints the things (scripts/poem_sample.py, 2 GPUs), then the judge
# rates the tries of each thing and the page is composed (scripts/poem_page.py, CPU, in the same container)
# -> runs/pages/<name>/pages/*.png with a .json beside each, and lines in runs/logs/status: the number of asks and
# the settings when the sampling starts, the pages made at the end. <name> may hold letters, digits, . _ and - only.
#   gbatch --gpus 2 -t 02:00:00 -n poem ./jobs/job_poem.sh pears "haiku about summer pears, youth and rural living"
# Time: 45 s to load; two to five text calls of 56 to 104 steps (about a minute each); then the painting calls
# of 640 steps (8 to 9 minutes each): one for the things that have a reference picture, one for the others, and
# one more of either kind when a thing got fewer than three paintings. One ask takes 25 to 45 minutes. All asks of
# a job share its calls, but a call holds 44,000 tokens of requests on each GPU (WC_BUDGET) and a request with a
# reference picture is about 1,930 tokens: 44 such tries (7 things at 6 tries) fill a call and every 44 more add
# one. Ten asks of three such things make 4 of these calls where one ask makes 1, about 25 minutes more. Past about
# fifteen asks raise LIMIT and the queue time.
# Settings, as environment variables of the job:
#   ADAPTER       the painting adapter (default runs/stage3b/main5/r9/adapter)
#   COPY_ADAPTER  another adapter for the things painted from a reference picture (default: ADAPTER)
#   MORE          settings of the sampling step, e.g. "WC_PAGE_KIND=stack WC_PAGE_REF_FORM=view WC_K=8 WC_SEED=7"
#   PAGE          flags of scripts/poem_page.py, e.g. "--poem-judge --variants 4"
#   LIMIT         the sampling step's time limit (default 90m). Queue the job with 30 minutes more than this, so
#                 that the limit ends a slow sampling before the queue does and the judge and the pages have time
# Until a run is sampled, each call under its name writes the asks it is given to runs/pages/<name>/asks.txt. A run
# that was sampled is not sampled again and asks given to it are not read (delete runs/pages/<name>/episodes.jsonl
# to sample it again); its pages are made again each time. The poem is the model's own in every word: the harness
# only reads, counts and chooses.
S=/scratch; C=$S/watercolor; W=$S/ft-inkling; X=$C/runs/pages
NAME=$1; shift
[ -n "$NAME" ] && [ -n "$1" ] || { echo "job_poem.sh <name> \"<ask>\" [\"<ask>\" ...] | job_poem.sh <name> <file of asks>"; exit 2; }
case "$NAME" in .|..|*[!A-Za-z0-9._-]*) echo "the name may hold letters, digits, . _ and - only: $NAME"; exit 2;; esac
mkdir -p $C/runs/logs
say() { echo "$(date -Is) page $NAME: $*" >> $C/runs/logs/status; }
# A single argument with a / in it or .txt at its end is taken for a file of asks: without the file the job stops.
NOFILE="no file of asks at $1 (an ask that has a / in it or ends in .txt goes in a file of asks)"
[ $# -gt 1 ] || [ -f "$1" ] || case "$1" in */*|*.txt) echo "$NOFILE"; say "$NOFILE"; exit 2;; esac
R=$X/$NAME; mkdir -p $R/logs
if [ ! -f $R/episodes.jsonl ]; then if [ -f "$1" ]; then cp "$1" $R/asks.txt; else printf '%s\n' "$@" > $R/asks.txt; fi; else say "already sampled: the asks given now are not read (delete runs/pages/$NAME/episodes.jsonl to sample again)"; fi
AD=${ADAPTER:-$C/runs/stage3b/main5/r9/adapter}; COPY=${COPY_ADAPTER:-}
[ -f "$AD/adapter_model.safetensors" ] || { say "no adapter at $AD"; exit 2; }
[ -z "$COPY" ] || [ -f "$COPY/adapter_model.safetensors" ] || { say "no adapter at $COPY"; exit 2; }
if [ ! -f $R/episodes.jsonl ]; then
  rm -f $R/episodes.text.jsonl  # an earlier sampling's cards and poems: this one writes its own after its text stages
  say "sampling $(grep -v '^#' $R/asks.txt | grep -c '[^[:space:]]') ask(s) with $AD${COPY:+, copies with $COPY}${MORE:+, $MORE}, limit ${LIMIT:-90m}${PAGE:+; page flags $PAGE}"
  sed -e "s#__DATASET__#$S/crayon-pen/runs/r0/dataset#" -e "s#__OUTPUT__#$R/sample-out#" $C/recipes/round.yaml > $R/sample.yaml
  timeout --foreground --signal=TERM --kill-after=60 ${LIMIT:-90m} gdx halo-carrie-saego bash -c "set -e; export PYTHONPATH=$W HF_HUB_OFFLINE=1 WC_BUDGET=44000 WC_LIGHT_FIRST=1 $MORE; cd $W; WC_OUT=$R WC_RUN=run\$(date +%s)-\$\$ WC_ASKS=$R/asks.txt WC_ADAPTER=$AD WC_COPY_ADAPTER=$COPY WC_WAY=paint python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=\$(python -c 'import socket; s=socket.socket(); s.bind((\"127.0.0.1\",0)); print(s.getsockname()[1])') $C/scripts/poem_sample.py $R/sample.yaml --eval_on_start=false --save_strategy=no > $R/logs/sample.log 2>&1; grep -a -q 'WC rank0 .* done' $R/logs/sample.log; grep -a -q 'WC rank1 .* done' $R/logs/sample.log; chmod -R a+rwX $R" >> $R/logs/job.log 2>&1
  CODE=$?
  [ -f $R/episodes.jsonl ] || { say "SAMPLING FAILED (exit $CODE; runs/pages/$NAME/logs/sample.log)$([ -f $R/episodes.text.jsonl ] && echo '; the cards and poems are in episodes.text.jsonl')"; exit 3; }
fi
# The page step goes into the container through gdx, like the sampling above and the judge's CPU step in
# job_s3b_chain.sh: no queued job has used docker exec yet. Started with bash, it does not need its x bit.
RUN_IN=gdx bash $C/jobs/poem_page.sh $NAME $PAGE
