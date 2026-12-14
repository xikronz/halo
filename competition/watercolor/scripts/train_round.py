"""The training step of a round: Halo's scripts/training/sft.py, started from the adapter of the round before.
Launch exactly like sft.py, with INIT_ADAPTER=<checkpoint dir> from round 2 on (fresh optimizer and schedule)."""
import os
import sys

from transformers import TrainerCallback

sys.path.insert(0, os.getcwd())
import scripts.training.sft as sft  # noqa: E402
from halo.runtime.ranks import is_global_main_process  # noqa: E402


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


_run_trainer = sft.run_trainer


def run(trainer, context, **kwargs):
    trainer.add_callback(StartFrom(trainer))
    return _run_trainer(trainer, context, **kwargs)


sft.run_trainer = run
if __name__ == "__main__":
    sft.with_distributed_teardown(sft.main)()
