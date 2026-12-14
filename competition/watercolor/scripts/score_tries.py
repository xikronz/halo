"""How likely does an adapter find each stored try of a text request, token by token? (2026-12-10: is the garbage try
of a group a rare slip of one token, which sampling could cut, or something the model does on purpose?)

Runs through Halo's trainer like scripts/score_votes.py (2 GPUs, no training step):
  python -m torch.distributed.run --nproc_per_node=2 ... score_tries.py <an Inkling 2 Small SFT config> \
      --output_dir=<scratch> --eval_on_start=false --save_strategy=no
  with WC_GROUPS="name=groups.jsonl,..." (offline GRPO's form: prompt, completions, rewards; scripts/tries_groups.py
  or scripts/vote_groups.py write it; requests without a picture only), WC_ADAPTERS="name=checkpoint dir,..." and
  WC_OUT=<folder>.
Every reply is put through the model once per adapter behind its request, tokenized as offline GRPO tokenizes it, and
for each of its tokens are read: its log-probability, the probability mass of the tokens the model liked better
("above": a try can only be sampled with top_p above the largest of these), and the entropy of the distribution.
Results: <WC_OUT>/tries.rank<r>.jsonl, one line a reply and adapter.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_model(trainer, model):
    import importlib.util

    import torch

    from halo.callbacks.generate_examples import _gradient_checkpointing_disabled
    from halo.checkpoint.parallel.adapters import restore_adapters
    from halo.models.introspection.unwrapping import unwrap_framework_wrappers
    from halo.runtime.collectives import barrier

    spec = importlib.util.spec_from_file_location("grpo_picture_parts", os.path.join(HERE, "scripts", "grpo_picture.py"))
    gp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)  # only its functions are used here: this process trains nothing
    import halo.trainers.grpo.offline.group_rows as group_rows

    rank = int(os.environ.get("RANK", 0))
    out = os.environ["WC_OUT"]
    started = time.time()

    def log(*parts):
        print(f"WC rank{rank} +{time.time() - started:6.0f}s", *parts, flush=True)

    gp.STATE["processor"] = trainer.processing_class
    tok = trainer.processing_class.tokenizer
    groups = []
    for pair in os.environ["WC_GROUPS"].split(","):
        if pair.strip():
            name, path = pair.strip().split("=", 1)
            groups += [(name, json.loads(line)) for line in open(path) if line.strip()]
    group_rows.compute_group_advantages = lambda rewards, method=None, emphasis=None: [float(reward) for reward in rewards]  # the reward as it is
    rendered = [gp.render_row({"prompt": row["prompt"], "completions": row["completions"], "rewards": row["rewards"]}, tokenizer=tok) for _, row in groups]
    cols = group_rows.tokenize_offline_grpo_rows({key: [row[key] for row in rendered] for key in ("prompt", "completions", "rewards")}, list(range(len(rendered))), processing_class=tok, max_prompt_length=1792, max_completion_length=768, advantage_method="minmax", best_completion_emphasis=0.0, eos_token_ids=frozenset(), drop_degenerate_groups=False)
    where = [(name, g, j) for g, (name, row) in enumerate(groups) for j in range(len(row["completions"]))]
    if len(where) != len(cols["advantage"]):
        raise RuntimeError(f"{len(where)} replies in the groups, {len(cols['advantage'])} tokenized")
    features = [{"source": where[i][0], "group": where[i][1], "j": where[i][2], **{key: cols[key][i] for key in cols}} for i in range(len(where))]
    image_id = tok.convert_tokens_to_ids(trainer.processing_class.image_token)
    if any(image_id in feature["prompt_input_ids"] for feature in features):
        raise RuntimeError("a request shows a picture: this script scores text requests only (scripts/score_votes.py scores copies)")
    mine = features[rank::2]
    both = max(len(features[0::2]), len(features[1::2]))  # the two cards forward in step: the same number of rows each
    m = unwrap_framework_wrappers(model)
    m.eval()
    adapters = [pair.split("=", 1) for pair in os.environ["WC_ADAPTERS"].split(",") if pair]
    log(f"{len(groups)} groups, {len(features)} replies, {len(mine)} on this card; adapters {[name for name, _ in adapters]}")
    barrier()
    with open(os.path.join(out, f"tries.rank{rank}.jsonl"), "w") as f, _gradient_checkpointing_disabled(m), torch.no_grad():
        for name, path in adapters:
            restored = restore_adapters(path, trainer.model, is_cp_mode=False)
            if restored is None:
                raise RuntimeError(f"no adapter found at {path}")
            log(f"adapter {name}: {restored}")
            barrier()
            for i in range(both):
                feature = mine[i] if i < len(mine) else mine[-1]  # a last row twice keeps the cards in step
                reply = list(feature["completion_input_ids"])
                ids = torch.tensor([list(feature["prompt_input_ids"]) + reply], dtype=torch.long, device=m.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
                kept = len(reply)
                logp_all = torch.log_softmax(logits[0, -(kept + 1) : -1].float(), dim=-1)
                chosen = logp_all.gather(1, ids[0, -kept:].unsqueeze(1))
                probs = logp_all.exp()
                above = (probs * (logp_all > chosen)).sum(dim=1)  # mass of the tokens the model liked better than the one written
                entropy = -(probs * logp_all.clamp(min=-50)).sum(dim=1)
                logps = chosen.squeeze(1)
                if i < len(mine):
                    f.write(json.dumps(dict(adapter=name, source=feature["source"], group=feature["group"], j=feature["j"], reward=float(feature["advantage"]), tokens=kept, mean=round(float(logps.mean()), 4), sum=round(float(logps.sum()), 2), least=round(float(logps.min()), 3), least_at=int(logps.argmin()), rare=int((logps < -6.9).sum()), above_most=round(float(above.max()), 5), above_most_at=int(above.argmax()), ids=reply, logps=[round(x, 3) for x in logps.tolist()], above=[round(x, 4) for x in above.tolist()], entropy=[round(x, 3) for x in entropy.tolist()])) + "\n")
                del logits, logp_all, probs, above, entropy, chosen, ids
                if i in (0, 9) or (i + 1) % 200 == 0:
                    log(f"adapter {name}: {i + 1} of {both} replies, memory peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
            f.flush()
            barrier()
    if rank == 0:
        json.dump({str(i): tok.convert_ids_to_tokens([i])[0] for i in sorted({t for feature in features for t in feature["completion_input_ids"]})}, open(os.path.join(out, "token-names.json"), "w"), ensure_ascii=False)
    log("done")
    barrier()


def main():
    from transformers import TrainerCallback

    sys.path.insert(0, os.getcwd())
    import scripts.training.sft as sft

    class Score(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            rows = self.trainer.eval_dataset
            self.trainer.evaluate(eval_dataset=rows.select(range(min(8, len(rows)))), metric_key_prefix="warm")
            run_model(self.trainer, model)
            control.should_training_stop = True
            return control

    run_trainer = sft.run_trainer

    def run(trainer, context, **kwargs):
        trainer.add_callback(Score(trainer))
        trainer._run_epoch = lambda **_: None  # no training step
        return run_trainer(trainer, context, **kwargs)

    sft.run_trainer = run
    sft.with_distributed_teardown(sft.main)()


if __name__ == "__main__":
    main()
