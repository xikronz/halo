#!/bin/bash
# poem_page.sh <name> [flags of scripts/poem_page.py]: the pages of a sampled run (runs/pages/<name>/episodes.jsonl),
# CPU only, inside the container: the judge rates the tries of each thing, the best go on the page with the poem.
# jobs/job_poem.sh ends with this; run it alone to make a run's pages again, e.g. with --variants 6 or --no-judge.
# The judge's calls are counted under the tag "pages" in runs/judge-pref/spend.jsonl and stop at JUDGE_PREF_BUDGET_USD
# dollars for the tag (default here 4; a group of 8 tries costs about 1.2 cents) or JUDGE_PREF_TOTAL_USD for all tags
# (default here 90, as the stage 3b chain sets it). Without the key file the tries are ordered by harness.sanity.
# RUN_IN is the command that runs a command in the container: "docker exec -i" (the default, from the host) or
# "gdx" (inside a queued job; job_poem.sh sets it).
# One line in runs/logs/status: the pages made, the asks left without one, and 160 characters of each line of
# page.log that starts with "no " (no judge, no rating for, and judge_pref.py's own no key file at). The fonts
# used are in page.log only, on its "fonts:" line. When scripts/poem_page.py fails or no page is there, the line
# is NO PAGES with the exit code and the log's last line, and this script exits with 3.
S=/scratch; C=$S/watercolor; R=$C/runs/pages/$1; NAME=$1; shift
say() { echo "$(date -Is) page $NAME: $*" >> $C/runs/logs/status; }
[ -f $R/episodes.jsonl ] || { echo "no $R/episodes.jsonl: sample first (jobs/job_poem.sh)"; exit 2; }
mkdir -p $R/logs; rm -f $R/logs/page.log
${RUN_IN:-docker exec -i} halo-carrie-saego bash -c "cd $C && export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONPATH=$S/ft-inkling JUDGE_PREF_TAG=${JUDGE_PREF_TAG:-pages} JUDGE_PREF_BUDGET_USD=${JUDGE_PREF_BUDGET_USD:-4} JUDGE_PREF_TOTAL_USD=${JUDGE_PREF_TOTAL_USD:-90} && python scripts/poem_page.py $R $* > $R/logs/page.log 2>&1; CODE=\$?; chmod -R a+rwX $R; exit \$CODE"; CODE=$?
if [ $CODE = 0 ] && ls $R/pages/*.png > /dev/null 2>&1; then say "$(tail -1 $R/logs/page.log) | $(grep -a -c 'NO PAGE' $R/logs/page.log) without a page | $(grep -a '^no ' $R/logs/page.log | cut -c1-160 | awk '{printf "%s%s", sep, $0; sep = "; "}')"; else say "NO PAGES (exit $CODE; runs/pages/$NAME/logs/page.log$([ -f $R/logs/page.log ] && echo ": $(tail -1 $R/logs/page.log | cut -c1-160)" || echo " was not written"))"; exit 3; fi
