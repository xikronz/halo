#!/bin/bash
# job_exp_test.sh <tag>=<adapter> [<tag>=<adapter> ...]: the text test alone for adapters that exist already, with 8
# drafts a thing instead of 4 (Dec 9: with 160 drafts the test's reward has +-0.03 of noise and cannot rank adapters).
# For each adapter, on 2 GPUs: scripts/round_sample.py one-turn (2 training things, only because it cannot paint none,
# and the 40 test things 8 times each, as experiment s3's rounds do), then scripts/round_select.py scores them with
# reward.py -> runs/exp-test/<tag>-1/summary.json (test_motifs, test_new), sheets, one status line. Nothing is trained.
S=/scratch; C=$S/watercolor; W=$S/ft-inkling; X=$C/runs/exp-test
# First argument "views": ask with the fuller requests (WC_VIEWS=1: view, whole body or head, colour; things_views.json);
# the folders are then runs/exp-test/<tag>-views-1.
# "stage2": stage 2's own form of request (its system prompt with four examples and "Paint a watercolor painting of
# <the fuller words>."), folders <tag>-stage2-1; "temp=<t>": sample at that temperature (<tag>...-t<t>-1); "k=<n>": drafts a thing.
MORE=""; SUFFIX=""; EVALK=8; LIMIT=70m
while true; do case "$1" in
  views) MORE="$MORE WC_VIEWS=1 WC_VIEW_ROUND=0"; SUFFIX=$SUFFIX-views; shift;;
  stage2) MORE="$MORE WC_VIEWS=1 WC_VIEW_ROUND=0 WC_STAGE2_FORM=1"; SUFFIX=$SUFFIX-stage2; shift;;
  temp=*) MORE="$MORE WC_TEMPERATURE=${1#temp=}"; SUFFIX=$SUFFIX-t${1#temp=}; shift;;
  topp=*) MORE="$MORE WC_TOP_P=${1#topp=}"; SUFFIX=$SUFFIX-p${1#topp=}; shift;;  # sample only the top share of each token's distribution (2026-12-10); folders <tag>...-p<p>-1
  look) MORE="$MORE WC_SECOND_LOOK=1"; SUFFIX=$SUFFIX-look; shift;;
  rewrite) MORE="$MORE WC_SECOND_LOOK=rewrite"; SUFFIX=$SUFFIX-rewrite; LIMIT=120m; shift;;  # the second look in its rewrite form (2026-12-10): every try is shown back, also one the renderer refused, with the renderer's notes, and answered keep or with one whole new program of a first try's length (640 steps), so its second-turn calls take twice as long as "look"'s (about 85 to 95 minutes for the whole test against 55, from runs/exp-test/grpo9-views-look-1's call times): its time limit is 120 minutes and the job wants at least 2:15 of queue time
  light) MORE="$MORE WC_LIGHT_FIRST=1"; SUFFIX=$SUFFIX-light; shift;;  # the system prompt stage 3's rounds use (paint the light parts first)
  fresh) MORE="$MORE WC_TEST_SET=fresh"; SUFFIX=$SUFFIX-fresh; shift;;  # the 34 held-out things no page has shown for a vote (2026-12-10)  # the second look: each painting is shown back with its request and may be edited
  k=*) EVALK=${1#k=}; shift;;
  seed=*) MORE="$MORE WC_SEED_SHIFT=${1#seed=}"; SUFFIX=$SUFFIX-seed${1#seed=}; shift;;  # a repeat with other draws (2026-12-10); folders <tag>...-seed<n>-1
  *) break;; esac; done
say() { echo "$(date -Is) experiment test: $*" >> $C/runs/logs/status; }
for PAIR in "$@"; do
  TAG=${PAIR%%=*}$SUFFIX; ADAPTER=${PAIR#*=}; R=$X/$TAG-1; mkdir -p $R/logs
  [ -d "$ADAPTER" ] || [ "$ADAPTER" = none ] || { say "$TAG: no adapter at $ADAPTER"; continue; }
  AD=$ADAPTER; [ "$AD" = none ] && AD=""  # <tag>=none: the model as released, no adapter (2026-12-10: the baseline of the competition's result)
  if [ ! -f $R/summary.json ]; then
    sed -e "s#__DATASET__#$S/crayon-pen/runs/r0/dataset#" -e "s#__OUTPUT__#$R/sample-out#" $C/recipes/round.yaml > $R/sample.yaml
    timeout --foreground --signal=TERM --kill-after=60 $LIMIT gdx halo-carrie-saego bash -c "set -e; export PYTHONPATH=$W HF_HUB_OFFLINE=1 WC_SERIES=exp-test/$TAG- WC_EVAL_K=$EVALK WC_THINGS=2 WC_BUDGET=44000 $MORE; rm -f $R/rollouts.rank*.jsonl; cd $W; WC_OUT=$R WC_ROUND=1 WC_ADAPTER=$AD WC_WAY=paint python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=\$(python -c 'import socket; s=socket.socket(); s.bind((\"127.0.0.1\",0)); print(s.getsockname()[1])') $C/scripts/round_sample.py $R/sample.yaml --eval_on_start=false --save_strategy=no > $R/logs/sample.log 2>&1; grep -a -q 'WC rank0 .* done' $R/logs/sample.log; grep -a -q 'WC rank1 .* done' $R/logs/sample.log; cd $C; python scripts/round_select.py 1 > $R/logs/select.log 2>&1; python scripts/judge_things.py $R eval > $R/logs/judge.log 2>&1 || true; chmod -R a+rwX $R" >> $R/logs/job.log 2>&1
  fi
  [ -f $R/summary.json ] || { say "$TAG FAILED (runs/exp-test/$TAG-1/logs)"; continue; }
  say "$TAG ($ADAPTER), $EVALK drafts a thing: $(python3 -c "
import json; d = json.load(open('$R/summary.json')); m, n = d['test_motifs'], d['test_new']
both = ((m['draft_reward'] or 0) * m['paintings'] + (n['draft_reward'] or 0) * n['paintings']) / max(1, m['paintings'] + n['paintings'])
print('reference-style things read as the thing %.0f%%, reward %s, %d of %d accepted | new things read %.0f%%, reward %s, %d of %d accepted | both %.3f' % (100 * m['read_as_the_thing_of_all'], m['draft_reward'], m['drafts_accepted'], m['paintings'], 100 * n['read_as_the_thing_of_all'], n['draft_reward'], n['drafts_accepted'], n['paintings'], both))
import os
j = json.load(open('$R/judge-eval.json'))['means'] if os.path.exists('$R/judge-eval.json') else None
print('| JUDGE, each painting against its request, 0 to 1: reference-style', j['reference_style'], 'new things', j['new_things'], 'tries rated 0.7 or more', j['tries_rated_0_7_or_more']) if j else print('| no judge rating')
r = [p for p in (m, n) if p.get('second_look') == 'rewrite']  # the rewrite form (2026-12-10): the numbers above are the first tries'; better and worse (by reward.py) show a rewrite that kept only a few steps
print('| AFTER THE REWRITE: read as the thing %.0f%%, reward %.3f, %d of %d painted, %d painted again (%d after a first try that painted nothing; of those that replaced a painting %d scored better, %d worse), %d kept' % (100 * sum(p['final_read_as_the_thing_of_all'] * p['paintings'] for p in r) / max(1, sum(p['paintings'] for p in r)), sum((p['final_reward'] or 0) * p['paintings'] for p in r) / max(1, sum(p['paintings'] for p in r)), sum(p['finals_painted'] for p in r), sum(p['paintings'] for p in r), sum(p['review_painted_again'] for p in r), sum(p['review_painted_after_nothing'] for p in r), sum(p['review_better'] for p in r), sum(p['review_worse'] for p in r), sum(p['review_keep'] for p in r))) if r else None" | tr '\n' ' ')"
done
