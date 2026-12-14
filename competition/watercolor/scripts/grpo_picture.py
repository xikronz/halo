"""Offline GRPO on copies of a shown picture: Halo's scripts/training/grpo/offline.py with the reference picture let
into the request (the user, 2026-12-09: "allowing image into grpo makes a lot of sense"; a reward-weighted gradient
that strongly discourages the drawings they scored -1). Launch exactly like offline.py, with INIT_ADAPTER=<checkpoint
dir> and WC_GRPO_IMAGES=<images.json of scripts/grpo_rows.py>.

Halo's offline GRPO is text only: its script refuses a request that holds a picture, its collator pads token ids
alone and its trainer forwards ids and mask. This file changes those three places and nothing in the loss:
  request   rendered as sampling and SFT render it (halo.data.vlm_render.render_vlm_text, reasoning_effort "none"),
            the picture staying one placeholder token in the text
  model     loaded in the class its checkpoint declares, with its processor (load_policy_model, vlm_run), as SFT
            and SMPO load it; the adapter's module names are those of that class
  cut rows  a row marked `cut` gives the start of the reply as context and one token as the completion, so the
            loss acts on that token alone (scripts/steer_rows.py: the stray token of a derailed program)
  batch     the placeholder token of each request repeated once per picture patch (what the processor does: 169
            for the 520-pixel reference) and the picture's pixel_values / image_grid_thw added from the image
            processor; which picture a row shows is read from the caption in its request (every reference has its own)
  forward   the trainer hands the picture tensors to the model with the ids
With WC_RAW_ADVANTAGE=1 (the runs on the user's votes, jobs/stage1_grpo_inner.sh) an advantage is the reward itself,
not a rank inside the group: the reward is the user's score of the drawing, so a drawing they scored -1 is pushed
down by its full weight whatever its neighbours got, a +1 lifted, a 0 left alone. Without it (stage 2, whose
requests show no picture and whose rewards are measured) Halo's advantage_method compares inside each group. Halo's own methods (z_norm, minmax, ...) only compare inside a group, which would lift the least bad of
six bad drawings.
"""
import functools
import json
import os
import re
import sys

import torch
from transformers import TrainerCallback

sys.path.insert(0, os.getcwd())
import halo.entrypoints.model_setup as model_setup  # noqa: E402
import halo.trainers.grpo.offline.group_rows as group_rows  # noqa: E402
import halo.trainers.grpo.offline.trainer as trainer_module  # noqa: E402
import scripts.training.grpo.offline as offline  # noqa: E402
from halo.data.pipeline.prompt_completion import render_prompt_completions  # noqa: E402
from halo.data.vlm_render import render_vlm_text  # noqa: E402
from halo.runtime.ranks import is_global_main_process  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look_key import key_of  # noqa: E402

STATE = {"processor": None, "pictures": {}, "tensors": {}, "by_ids": {}}
ASKED = re.compile(r"This is a watercolor painting of (.+?)\. Paint it again, following the reference picture\.")
VISION = ("pixel_values", "image_grid_thw")
OPENING = "<|message_model|><|content_text|>"  # what the template writes before a reply; a rendered reply starts with it


def processor():
    if STATE["processor"] is None:  # the row map may run before the model load: the checkpoint's own processor
        from transformers import AutoProcessor

        if os.environ.get("WC_PROCESSOR"):  # a local folder, as the box passed it
            STATE["processor"] = AutoProcessor.from_pretrained(os.environ["WC_PROCESSOR"])
        else:  # the Hub id at the pinned revision (common.processor())
            sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            import common

            STATE["processor"] = common.processor()
    return STATE["processor"]


def render_row(row, tokenizer=None, **template_columns):
    """offline.render_offline_grpo_row for a request with a picture: the same split into the request and each reply."""
    render = functools.partial(render_vlm_text, processor(), reasoning_effort="none")
    # how many pictures the request shows: one for a copy request, none for stage 2's request by description alone
    pictures = sum(isinstance(message.get("content"), list) and sum(part.get("type") == "image" for part in message["content"]) for message in row["prompt"])
    if row.get("cut"):
        # A reply cut at the token to act on (scripts/steer_rows.py, a stray token): the reply up to that token belongs
        # to the context, after the tokens that open the model's turn, and the token alone is the completion.
        request, _ = render_prompt_completions(render, row["prompt"], [("completions", row["completions"][0])])
        row["prompt"] = request + OPENING + (row.get("prefix") or "")
        row["completions"] = [completion[-1]["content"] for completion in row["completions"]]
    else:
        row["prompt"], row["completions"] = render_prompt_completions(render, row["prompt"], [("completions", completion) for completion in row["completions"]])
    if "Thinking effort level: 0<|end_message|>" not in row["prompt"] or row["prompt"].count(processor().image_token) != pictures:
        raise RuntimeError(f"a request was not rendered as it is sampled (effort none, {pictures} picture): " + repr(row["prompt"][-300:]))
    return row


def raw_advantages(rewards, method=None, emphasis=None):
    """The user's score of a drawing is its advantage (see the module text)."""
    return [float(reward) for reward in rewards]


def centered_advantages(rewards, method=None, emphasis=None):
    """WC_ADVANTAGE=centered (2026-12-10, the user: the vote is the GRPO reward inside the group of 8 tries of one
    request, not a count of copies to imitate): a try's advantage is its vote less the mean vote of its group, a
    quarter of it (votes run -4..4). The group is the baseline, as in GRPO, and the vote keeps its size: a +4 pulls
    four times as hard as a +1, a -4 pushes away four times as hard as a -1. Halo's z_norm divides by the group's
    spread, so the best try of a group pulls alike whether the user scored it +4 or +1."""
    mean = sum(float(reward) for reward in rewards) / max(1, len(rewards))
    return [(float(reward) - mean) / 4.0 for reward in rewards]


def load_with_processor(context, training_config, model_config, args, *, attn_default=None, **kwargs):
    loaded = model_setup.load_policy_model(context, training_config, model_config, args, vlm_run=True, attn_default=attn_default, **kwargs)
    if not loaded.is_vlm:
        raise RuntimeError("the checkpoint did not load with a processor: no picture can be shown")
    STATE["processor"] = loaded.processing_class
    return loaded.model, loaded.tokenizer


def picture_of(prompt_ids):
    """(pixel_values, image_grid_thw) of the reference a request shows, found by the caption in the request."""
    key = tuple(prompt_ids)
    if key not in STATE["by_ids"]:
        proc = processor()
        if not STATE["pictures"]:
            STATE["pictures"] = json.load(open(os.environ["WC_GRPO_IMAGES"]))
        text = proc.tokenizer.decode(prompt_ids)
        asked = ASKED.findall(text)
        # A rewrite request (the second look, 2026-12-10) shows the picture its own first try painted: filed under a
        # hash of the request's words (scripts/look_key.py, written by scripts/look_groups.py).
        name = asked[-1] if asked else key_of(text)
        if name is None or name not in STATE["pictures"]:
            raise RuntimeError(f"no picture for the request ending {proc.tokenizer.decode(prompt_ids[-60:])!r}")
        path = STATE["pictures"][name]
        if path not in STATE["tensors"]:
            from PIL import Image

            made = proc.image_processor(images=[Image.open(path).convert("RGB")], return_tensors="pt")
            STATE["tensors"][path] = (made["pixel_values"], made["image_grid_thw"])
        STATE["by_ids"][key] = path
    return STATE["tensors"][STATE["by_ids"][key]]


class PictureCollator(trainer_module.OfflineGRPODataCollatorWithPadding):
    """Halo's collator, then every request's one placeholder token repeated once per patch of its picture and the
    pictures' tensors added (in row order, as the processor stacks them)."""

    def __call__(self, features):
        batch = super().__call__(features)
        tokenizer = processor().tokenizer
        image_id = tokenizer.convert_tokens_to_ids(processor().image_token)
        # A cut row (its context already holds the tokens that open the model's turn) is the token to act on and
        # nothing else: Halo's tokenizing closes every completion with the end-of-sampling token, which is taken off
        # again here, or half of a one-token row's weight would go to "do not stop after the stray token".
        opening = tokenizer.convert_tokens_to_ids("<|message_model|>")
        if any(opening in feature["prompt_input_ids"] for feature in features):
            if len(features) != 1:
                raise RuntimeError("a cut row needs per_device_train_batch_size 1")
            if batch["completion_input_ids"].shape[1] > 1 and int(batch["completion_input_ids"][0, -1]) == tokenizer.eos_token_id:
                batch["completion_input_ids"] = batch["completion_input_ids"][:, :-1]
                batch["completion_attention_mask"] = batch["completion_attention_mask"][:, :-1]
        ids, mask, pixels, grids = [], [], [], []
        shown = [image_id in feature["prompt_input_ids"] for feature in features]
        if not any(shown):
            return batch  # requests without a picture (stage 2): Halo's batch as it is
        if not all(shown):
            raise RuntimeError("requests with and without a picture in one batch")
        for row, feature in zip(range(len(features)), features, strict=True):
            pixel_values, grid = picture_of(feature["prompt_input_ids"])
            places = (batch["prompt_input_ids"][row] == image_id).nonzero().flatten().tolist()
            patches = pixel_values.shape[0]
            if len(places) != 1:
                raise RuntimeError(f"a request holds {len(places)} picture placeholders, expected 1 (was the request cut? max_prompt_length); its picture has {patches} patches")
            at = places[0]
            ids.append(torch.cat([batch["prompt_input_ids"][row, :at], torch.full((patches,), image_id, dtype=torch.long), batch["prompt_input_ids"][row, at + 1 :]]))
            mask.append(torch.cat([batch["prompt_attention_mask"][row, :at], torch.ones(patches, dtype=batch["prompt_attention_mask"].dtype), batch["prompt_attention_mask"][row, at + 1 :]]))
            pixels.append(pixel_values)
            grids.append(grid)
        if len({len(row) for row in ids}) != 1:
            raise RuntimeError("pictures of different sizes in one batch: use per_device_train_batch_size 1")
        batch["prompt_input_ids"], batch["prompt_attention_mask"] = torch.stack(ids), torch.stack(mask)
        batch["pixel_values"], batch["image_grid_thw"] = torch.cat(pixels), torch.cat(grids)
        return batch


class PictureOfflineGRPOTrainer(trainer_module.OfflineGRPOTrainer):
    """Halo's trainer; the forward that scores the replies also takes the batch's picture tensors."""

    _picture = {}

    @staticmethod
    def _image_id():
        return processor().tokenizer.convert_tokens_to_ids(processor().image_token)

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        self._picture = {name: inputs[name] for name in VISION if name in inputs}
        if len(self._picture) not in (0, len(VISION)):
            raise RuntimeError("a batch reached the loss with part of its picture tensors")
        if not self._picture and bool((inputs["prompt_input_ids"] == self._image_id()).any()):
            raise RuntimeError("a batch reached the loss without its picture tensors")
        try:
            return super()._compute_loss_inner(model, inputs, normalizer)
        finally:
            self._picture = {}

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
        try:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=logits_to_keep + 1, **self._picture).logits
        except TypeError:  # a model class without logits_to_keep: all positions, cut below
            logits = model(input_ids=input_ids, attention_mask=attention_mask, **self._picture).logits
        logits = logits[:, -(logits_to_keep + 1) : -1, :].float()  # the reply's tokens, scored at fp32
        return trainer_module.selective_log_softmax(logits, input_ids[:, -logits_to_keep:])


class StartFrom(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, **kwargs):
        source = os.environ.get("INIT_ADAPTER")
        if source and state.global_step == 0:
            from halo.checkpoint.parallel.adapters import restore_adapters

            restored = restore_adapters(source, self.trainer.model, is_cp_mode=False)
            if restored is None:
                raise RuntimeError(f"INIT_ADAPTER: no adapter found at {source}")
            if is_global_main_process():
                print("INIT_ADAPTER restored from", restored, flush=True)


def install():
    offline.render_offline_grpo_row = render_row
    offline.load_model_and_tokenizer = load_with_processor
    offline.OfflineGRPOTrainer = PictureOfflineGRPOTrainer
    trainer_module.OfflineGRPODataCollatorWithPadding = PictureCollator
    if os.environ.get("WC_RAW_ADVANTAGE") == "1":  # votes: the reward is the advantage; else Halo's own, inside each group
        group_rows.compute_group_advantages = raw_advantages
    elif os.environ.get("WC_ADVANTAGE") == "centered":  # votes as GRPO rewards: less the group's mean, size kept
        group_rows.compute_group_advantages = centered_advantages
    run_trainer = offline.run_trainer

    def run(trainer, context, **kwargs):
        trainer.add_callback(StartFrom(trainer))
        if is_global_main_process():
            data = trainer.train_dataset
            advantages = [float(value) for value in data["advantage"]]
            print("GRPO with pictures:", len(data), "rows,", len(set(int(value) for value in data["group_id"])), "groups | advantages", {value: advantages.count(value) for value in sorted(set(advantages))}, "| raw advantages", os.environ.get("WC_RAW_ADVANTAGE") == "1", "| WC_ADVANTAGE", os.environ.get("WC_ADVANTAGE"), "| collator", type(trainer.data_collator).__name__, "| formulation", trainer.args.policy_gradient_formulation, "| floor", trainer.min_log_prob, flush=True)
        return run_trainer(trainer, context, **kwargs)

    offline.run_trainer = run


install()
if __name__ == "__main__":
    offline.with_distributed_teardown(offline.main)()
