# Watercolor painting with Inkling 2 Small

This folder holds the task code of the ft-inkling entry. Inkling 2 Small (`thinkingmachines/Inkling-2-Small`, revision `885d78bfca61a7e9a498e33cfa7ad35850533b8c`) is post-trained with Halo to paint a small watercolor of a thing it is asked for. It answers with a short program, and a renderer paints that program on simulated damp paper. Halo's own code is unchanged; training goes through Halo's SFT and offline GRPO trainers.

## Layout

- `common.py` holds the system prompts, the request words, the held-out split (`test_things`) and how a reply is read. `things_views.json` holds the fuller request words and `labels/quickdraw_categories.txt` the recognizer's labels.
- The canvas: `wetpaper.py` is the renderer of the five paint commands (`wet`, `ellipse`, `wash`, `stroke`, `dry`), `wcpaint.py` and `wclang.py` read and write programs, and `recipe.py` holds the older JSON form of a program. `penlayer.py` is the pen tool: thin crayon lines drawn on top of a finished painting (below).
- `reward.py` scores a painting with a frozen SigLIP2 recognizer.
- `scripts/`, sampling: `round_sample.py` (one painting turn, and the second look), `copy_sample.py` (stage 1 copies), `label_sample.py` (stage 2), `poem_sample.py` (poem pages), `pen_sample.py` (the pen turn).
- `scripts/`, scoring and selection: `round_select.py`, `copy_select.py` with `trace_refs.py`, `label_score.py` with `label_regroup.py`, `score_tries.py`, `score_votes.py`, `vote_groups.py`, `tries_groups.py`, and `plan.py` (the stage 1 plan).
- `scripts/`, the judges: `judge_pref.py` with `judge_pref_data.py` (the stage 3 judge on the participant's scale), `judge_openai.py` and `judge_opus.py` (the copy judges of stage 1), `judge_things.py` (0 to 1 ratings of the held-out tests).
- `scripts/`, training: `train_round.py` (Halo's SFT from the adapter before), `grpo_rows.py` with `pref_pairs.py`, `s3_groups.py`, `s3b_round.py`, and `grpo_picture.py`, the image patch to Halo's offline GRPO: the picture stays in the request, the collator expands its placeholder per patch and the trainer hands the picture tensors to the model; `look_key.py` is the request key it reads.
- `scripts/`, the participant's votes and the request words: `rate_server.py` and `things_page.py` (the voting pages), `make_things_views.py` and `outline_examples.py` (how `things_views.json` and the prompt examples were made).
- The poem harness: `harness.py`, `verse.py`, `leaf/` (page layout, paper, ink, type) and `scripts/poem_page.py` (below).
- `recipes/` holds the Halo configs: `stage1.yaml` (SFT), `stage2.yaml` and `stage3b.yaml` (offline GRPO), and `round.yaml`, which loads the model for sampling.
- `run/` holds the portable commands: `eval.sh` (with `eval.py`) for the held-out test, `stage3_round.sh` for one round of stage 3 and `poem.sh` for poem pages.
- `as_run/` holds the main line's job scripts as they ran on the box, with the box's scratch folder written as `/scratch`. They name its queue (`gdx`) and container, so read them as the record and use `run/` to rerun.

## The paint language

A program has one step a line. Coordinates run from 0 to 511 on a 512 by 512 sheet, and load and water are percentages.

```
wet cx cy rx ry amount
ellipse pigment load water cx cy rx ry
wash pigment load water x y x y ...
stroke pigment width load water x y x y ...
dry ticks
```

There are 13 pigments (rose, vermilion, coral, ochre, lemon, moss, olive, teal, sky, indigo, violet, umber, ink) and at most 48 steps. Pigment only darkens the paper, and paint spreads on wet paper. The example in the system prompt (`common.PAINT_BALLOON`) is a red balloon on a string:

```
wash vermilion 70 15 351 190 323 271 256 305 189 271 161 190 189 109 256 75 323 109
wash vermilion 80 12 244 300 268 300 274 322 238 322
dry 4
wash rose 40 12 300 215 318 250 290 285 262 296 285 262
stroke umber 3 70 10 256 322 246 370 266 425 252 475
```

`wcpaint.read` repairs small slips, such as a number off its scale or a stroke written without its water, and reports each repair. A program with more than two unreadable lines is refused.

## Training

The adapter is an attention LoRA (rank 64, alpha 128) on q, k, v, o and the relative position bias of all 48 language-model layers, 117.2M trainable parameters. The MoE experts stay frozen and quantized and the vision tower is untouched. Every stage ran at expert parallelism 2 on 2 B300 GPUs, each from the last adapter of the stage before.

| Stage | What the model learns | Job script (`as_run/`) | Recipe | Adapter |
|---|---|---|---|---|
| 1 | copy a shown reference watercolor | `job_stage1.sh`, `stage1_inner.sh` | `stage1.yaml` | `runs/s1-15/train/checkpoint-84` |
| 2 | paint from words alone | `job_stage2.sh 1 5`, then `job_stage2_resume5.sh` | `stage2.yaml` | `runs/s2-05/train/checkpoint-5` |
| 3, round 1 | the participant's votes | `job_s3b_train.sh` | `stage3b.yaml` | `runs/stage3b/r1-s2-05/signed-lr2e-5/train/checkpoint-7` |
| 3, rounds 2 to 9 | tries scored by the tuned judge | `job_s3b_chain.sh main5 2 9 signed 2.0e-05 8 <judge spec>` | `stage3b.yaml` | `runs/stage3b/main5/r9/train/checkpoint-6` |
| 3, rounds 10 to 20 | the same, continued | `job_s3b_chain.sh main5 10 19 signed 2.0e-05 8 <judge spec> 48 1.0 1`, then `main5 15 19 ...` and `main5 20 29 ...` (below) | `stage3b.yaml` | `runs/stage3b/main5/r20/train/checkpoint-6`, the submitted adapter |

Rounds 10 to 20 ran as three jobs of the same script with the same arguments apart from the rounds. The judge's OpenAI account ran out of credits during round 15, so the first job stopped at round 15's judge step without training it (`job_s3b_chain.sh` exits when under 90% of the tries are scored). `judge_watch.sh` waited for the API to answer and queued rounds 15 to 19 again from round 14's adapter; `rejudge_when_up.sh` rated again the held-out tests that the outage had cut short. The third job trained rounds 20 to 29; round 20 is its first. Each round ends with a held-out test of its adapter (the last argument, 1).

In stage 1 the model is shown each reference picture, paints three copies, sees each copy beside the reference and may edit it (`copy_sample.py`). `copy_select.py` keeps the best recreation of each reference so far, measured by pixel overlap of pigment, and the next step trains on those rows with SFT (`train_round.py`). Stage 2 starts from the adapter of stage 1's step 15 (`runs/stage2.start-adapter`).

In stage 2 the model gets a reference's description without its picture and paints it three times (`label_sample.py`). A painting's reward is its fit to the closest reference of that thing (`label_score.py`), and one pass of offline GRPO trains on each step's groups. Step 5 was trained again with a cleanliness part in the reward that takes off up to 0.125 for a repaired program.

In stage 3, round 1 trains on the participant's votes (-4 to +4) as rewards inside each group of 8 tries (`s3_groups.py`, signed advantages, at learning rate 2e-5). Rounds 2 to 20 each paint 48 fresh training things 8 times (`round_sample.py`). The LLM judge scores every try on the participant's scale, `s3_groups.py` turns the scores into advantages inside each group, and one pass of `stage3b.yaml` trains at learning rate 2e-5. The recipe uses the reinforce form of the loss with a constant log-probability floor of -9.2.

The second look shows the model its first try: the program, the renderer's notes and the picture (`common.PAINT_REWRITE`). The model answers `keep` or writes one whole new program. One training round of it was tried from round 9's adapter, with scripts not kept in this folder: it took 64 of round 9's judged first tries and sampled 8 answers to each, and each answer's reward was the judge's score of what it leaves on the paper. The trained second look did not beat the untrained one on the held-out test, so it is not in the submitted adapter, and the submitted result does not use the second look.

## Reward and judge

`reward.py` gives `reward = gate * seen * size`. The gate is 1 when the renderer accepts the program and the painted share of the sheet is between 0.012 and 0.75. `seen` is the probability that a frozen SigLIP2 model (`google/siglip2-base-patch16-224`) gives the thing asked for among the QuickDraw labels, as a geometric mean over the picture and its mirror image. `size` gives full marks once the box around the pigment covers 20% of the sheet. A painting is "read as the thing" when SigLIP2's first choice is that thing or a label that `common.ALSO` lists as the same thing.

`scripts/judge_pref.py` asks OpenAI's gpt-6-sol to score all tries of one request in one call, on the participant's scale (-4, -1, -0.5, 0, 0.5, 1, 4). Its rubric, a system prompt that describes the participant's taste with no scored examples, is the spec `runs/stage3b/judge-spec.json` on the box. The pictures and request texts go to the OpenAI API. `scripts/judge_things.py` gives the 0 to 1 ratings of the held-out tests.

## Evaluation

```bash
bash competition/watercolor/run/eval.sh <adapter dir | none> <seed> [rewrite]
```

It paints the 34 held-out QuickDraw things 8 times each and scores the 272 paintings with `reward.py`. Sampling is one turn at temperature 1.0 and top_p 1.0, with at most 640 new tokens, the fuller request words and the light-first system prompt. `none` scores the model as released, and `rewrite` adds the second look. The last line printed is one JSON object; `read_as_the_thing_of_all` is the headline.

As run on the box (`as_run/job_exp_test.sh views light fresh`, with `seed=1` and `seed=2` for the other seeds). The judge's mean is over the paintings it rated, which are the painted ones:

| Adapter | Seeds | Painted | Read as the thing | Reward | Judge, 0 to 1 | Paintings rated 0.2 or lower |
|---|---|---|---|---|---|---|
| none (the model as released) | 0, 1, 2 | 644 of 816 | 191 of 816 (23.4%) | 0.153 | 0.490 | 92 of 644 |
| stage 2 step 5 | 0 | 267 of 272 | 144 of 272 (52.9%) | 0.363 | 0.563 | 20 of 267 |
| stage 3 round 9 | 0, 1, 2 | 810 of 816 | 464 of 816 (56.9%) | 0.418 | 0.625 | 15 of 810 |
| stage 3 round 20, submitted | 0, 1, 2 | 807 of 816 | 520 of 816 (63.7%) | 0.477 | 0.636 | 9 of 807 |

The numbers come from `runs/exp-test/<tag>-views-light-fresh[-seedN]-1` (`summary.json`, `judge-eval.json`), with the tags `base`, `s2step5`, `s3b-main5-r9` and `s3b-main5-r20`. `run/eval.sh` from this folder gives the same numbers: on round 20's adapter with seed 0 it read 181 of 272 paintings as their thing with reward 0.4761, as the box's run did.

Paired by thing over the 34 held-out things, round 20 against round 9 reads +6.9 ± 3.2 points more paintings as their thing. The judge's mean with an unpainted try counted as 0 is +0.009 ± 0.010, inside the noise. Rounds 14 to 29 were all tested. Rounds 14, 16 and 20 have three seeds each, and no pair of them differs by more than 1.2 standard errors on either measure. Rounds 23 to 29, one seed each, are level with round 20 on the judge (-0.001 ± 0.006) and slightly below it on read (-2.5 ± 2.1 points). Round 20 has the highest read and reward means of the three-seed rounds, and the participant preferred its paintings.

Copying a shown picture, the skill of stage 1, was checked on round 20's adapter against stage 1's adapter, 2 copies of each of the 111 references at top_p 0.99 (`scripts/copy_sample.py`): derailed copies 3.1% before and 1.8% after, and the judge's mean rating of the copies 0.495 before and 0.507 after (+0.012 ± 0.011).

## The pen layer

`penlayer.py` adds a third step after the painting turns: the model sees its finished painting, the picture and its program, and writes at most 6 pen lines, one a line:

```
pen pigment x y x y ...
```

A line runs through 2 to 12 points in the program's 512-unit coordinates and is drawn on top of the paint as a thin, dry crayon line (2.4 units wide, a waxy edge, no bleeding). The pigments are the 13 paint pigments and `white`. `scripts/pen_sample.py` samples the turn in two forms: `plain` describes the tool in words; `shown` adds, as examples, pen lines the participant drew by hand on four of their own +4 paintings, traced into pen programs. The pen turn was tried without training, on round 20 and round 24; it is not part of the submitted adapter's training.

## Poem pages

```bash
bash competition/watercolor/run/poem.sh <adapter dir> <name> "haiku about summer pears, youth and rural living"
```

For each ask the model picks the kind of page and what is painted, writes the poem and paints each thing several times (`scripts/poem_sample.py`, `harness.py`); `scripts/poem_page.py` then lays out the page on the CPU. The poem is the model's own in every word: the harness only reads, counts and chooses. Without a judge (`--no-judge`) each thing's tries are ordered by `harness.sanity`. The reference pictures are not in this repository, so every thing is painted from words. `verse.py` counts syllables by rule; it uses the CMU Pronouncing Dictionary instead when `WC_CMUDICT` names a copy of it (not included).

## What a rerun needs

- The Halo image and 2 GPUs with room for Inkling 2 Small at expert parallelism 2.
- The model and SigLIP2 from the Hugging Face Hub, both public.
- For stages 1 and 2, the reference watercolor pictures, which are not in the repository.
- For stage 3 and the second look, an OpenAI API key for the judge. Round 1 also needs the participant's votes.

## Open before submitting

- The reference pictures and the votes are not published, so stages 1 and 2 and round 1 of stage 3 cannot be rerun from the repository.
- The judge spec is a run file on the box; it needs a home in this folder if `run/stage3_round.sh` is to be rerun.
- The participant confirms that stage 3 round 20 is the submitted adapter.
