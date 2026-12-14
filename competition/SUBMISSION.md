# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @xikronz
- Branch of the public fork that holds the final code: ft-inkling-watercolor

## What changed and why

Inkling 2 Small learns to paint a small watercolor of a thing it is asked for. It answers with a program in a five-command paint language (wet, ellipse, wash, stroke, dry; 13 pigments), and `competition/watercolor/wetpaper.py` paints that program on simulated damp paper. The adapter is an attention LoRA, rank 64 and alpha 128, on q, k, v, o and the relative position bias of all 48 language-model layers. The MoE experts stay frozen and quantized and the vision tower is untouched; training ran at expert parallelism 2 on 2 B300 GPUs.

The stages run in one sequence, each from the last adapter of the stage before. Stage 1 copies reference watercolors and trains (SFT) on the best copy of each reference so far. Stage 2 paints from words alone with Halo's offline GRPO, rewarded by how closely a painting matches the references. Stage 3 learns the participant's taste: one round on their votes, then nineteen rounds on fresh tries scored by an LLM judge (OpenAI gpt-6-sol) whose rubric was written from those votes. The published adapter is the one after round 24; the headline numbers below are round 20's three seeds, and round 24 reads 0.636 of its held-out paintings on seed 0.

Halo's code is unchanged; the task code, recipes and job scripts are in `competition/watercolor/`, and its README says which script ran each stage. A trained second look, in which the model sees its first try and keeps it or writes a new program, was tried for one round and did not beat the untrained one; it is not part of this submission.

## Result

The metric is the share of 272 held-out paintings that a frozen SigLIP2 recognizer (`google/siglip2-base-patch16-224`, `reward.py`) reads as the thing asked for. The 34 held-out QuickDraw things were never painted in training, and each gets 8 tries. Sampling is one turn at temperature 1.0 and top_p 1.0 with at most 640 new tokens, using the fuller request words and the light-first system prompt, on 2 GPUs at expert parallelism 2.

Over seeds 0, 1 and 2 the model as released reads 0.2341 of its paintings as the thing asked for (0.2390, 0.2316, 0.2316) and the adapter of stage 3 round 20 reads 0.6373 (0.6654, 0.6066, 0.6397).

## How to reproduce

```bash
bash competition/watercolor/run/eval.sh <adapter dir | none> <seed>
```

It needs 2 GPUs and was measured on B300. `none` scores the model as released.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- The recognizer reads about six in ten held-out paintings as their thing, and a few tries still paint nothing (9 of 816).
- Stage 3 levelled off: rounds 14 to 29 score alike on the held-out test within the noise of a few seeds. Round 20 was chosen among them for its higher read and recognizer reward means and the participant's eye, not for a significant lead over rounds 14 and 16.
- The rewards of stage 3 come from the OpenAI API, so those rounds cannot be rerun without a key and their scores are not bit-reproducible. The judge's ratings are not part of the eval command.
- Stages 1 and 2 score paintings against reference watercolor pictures that are not in the repository.
- Every number comes from one 8-GPU B300 machine: the headline with 3 seeds, most other adapters with one.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
