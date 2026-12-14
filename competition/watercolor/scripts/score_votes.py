"""How likely does the model find each drawing the user scored, under one or more adapters?

Runs through Halo's trainer like copy_sample.py (2 GPUs, no training step):
  python -m torch.distributed.run --nproc_per_node=2 ... score_votes.py <an Inkling 2 Small SFT config> \
      --output_dir=<scratch> --eval_on_start=false --save_strategy=no
  with WC_ROWS=<the dataset folder of scripts/grpo_rows.py>, WC_GRPO_IMAGES=<its images.json>, WC_OUT=<folder> and
  WC_ADAPTERS="name=checkpoint dir,name=checkpoint dir,..." (scored in that order).
Every reply of every group is put through the model once per adapter, with the copy request and the reference
picture exactly as offline GRPO will see them (scripts/grpo_picture.py builds the batch), and the log-probability of
each of its tokens is read: the mean over the reply's tokens, their sum, the least likely token and how many tokens
the model gives less than 1 chance in 1,000. Results: <WC_OUT>/likelihood.rank<r>.jsonl; scripts/score_votes.py
--table <WC_OUT> prints the means by the user's score (CPU).
"""
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def table(out):
    import glob

    rows = [json.loads(line) for path in sorted(glob.glob(os.path.join(out, "likelihood.rank*.jsonl"))) for line in open(path)]
    names = list(dict.fromkeys(row["adapter"] for row in rows))
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        by[row["reward"]][row["adapter"]].append(row)
    mean = lambda values: sum(values) / len(values) if values else float("nan")  # noqa: E731
    report = {"adapters": names, "by_score": {}}
    print("score   drawings  " + "  ".join(f"{name:>22}" for name in names) + "   (mean log-probability per token; in brackets: tokens under 1 in 1,000, per drawing)")
    for reward in sorted(by):
        cells, entry = [], {}
        for name in names:
            got = by[reward][name]
            entry[name] = {"drawings": len(got), "mean_logp": round(mean([r["mean"] for r in got]), 4), "sum_logp": round(mean([r["sum"] for r in got]), 1), "rare_tokens": round(mean([r["rare"] for r in got]), 2), "tokens": round(mean([r["tokens"] for r in got]), 1)}
            cells.append(f"{entry[name]['mean_logp']:>14.4f} [{entry[name]['rare_tokens']:>4.2f}]")
        report["by_score"][str(reward)] = entry
        print(f"{reward:>+5.1f}  {len(by[reward][names[0]]):>8}  " + "  ".join(cells))
    json.dump(report, open(os.path.join(out, "likelihood.json"), "w"), indent=1)
    return report


def run_model(trainer, model):
    import importlib.util

    import torch
    from datasets import load_from_disk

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
    data = load_from_disk(os.environ["WC_ROWS"])["train"]
    rendered = [gp.render_row(dict(data[i]), tokenizer=tok) for i in range(len(data))]
    cols = group_rows.tokenize_offline_grpo_rows({key: [row[key] for row in rendered] for key in ("prompt", "completions", "rewards")}, list(range(len(rendered))), processing_class=tok, max_prompt_length=1984, max_completion_length=768, advantage_method="minmax", best_completion_emphasis=0.0, eos_token_ids=frozenset(), drop_degenerate_groups=False)
    features = [{key: cols[key][i] for key in cols} for i in range(len(cols["advantage"]))]
    mine = features[rank::2]
    both = max(len(features[0::2]), len(features[1::2]))  # the two cards forward in step: the same number of rows each
    collate = gp.PictureCollator(pad_token_id=tok.pad_token_id)
    m = unwrap_framework_wrappers(model)
    m.eval()
    adapters = [pair.split("=", 1) for pair in os.environ["WC_ADAPTERS"].split(",") if pair]
    barrier()
    with open(os.path.join(out, f"likelihood.rank{rank}.jsonl"), "w") as f, _gradient_checkpointing_disabled(m), torch.no_grad():
        for name, path in adapters:
            restored = restore_adapters(path, trainer.model, is_cp_mode=False)
            if restored is None:
                raise RuntimeError(f"no adapter found at {path}")
            log(f"adapter {name}: {restored}; {len(mine)} replies on this card")
            barrier()
            for i in range(both):
                feature = mine[i] if i < len(mine) else mine[-1]  # a last row twice keeps the cards in step
                batch = collate([feature])
                ids = torch.cat([batch["prompt_input_ids"], batch["completion_input_ids"]], dim=1).to(m.device)
                mask = torch.ones_like(ids)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = m(input_ids=ids, attention_mask=mask, pixel_values=batch["pixel_values"].to(m.device), image_grid_thw=batch["image_grid_thw"].to(m.device)).logits
                kept = batch["completion_input_ids"].shape[1]
                logps = torch.log_softmax(logits[0, -(kept + 1) : -1].float(), dim=-1).gather(1, ids[0, -kept:].unsqueeze(1)).squeeze(1)
                if i < len(mine):
                    f.write(json.dumps(dict(adapter=name, group=int(feature["group_id"]), reward=float(feature["advantage"]), tokens=kept, mean=float(logps.mean()), sum=float(logps.sum()), least=float(logps.min()), rare=int((logps < -6.9).sum()))) + "\n")
                del logits, logps, ids
                if i in (0, 9) or (i + 1) % 100 == 0:
                    log(f"adapter {name}: {i + 1} of {both} replies, memory peak {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
            f.flush()
            barrier()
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
    table(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--table" else main()
