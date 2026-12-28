"""Run the authors' ``loo.py`` unchanged and keep what it throws away: weights and answers.

    python run.py REPO WORK TARGET SEED OUT [--epochs N]

``WORK`` holds ``data/prepared`` and ``data/automl`` from ``prepare.py``. The training function is
wrapped, not edited, so that the best model is saved after training. ``--epochs`` shortens a run to
measure speed and memory; such a run is not a result.

Their batch of 64 needs more than 8 GB. Gradient checkpointing computes intermediate values twice
instead of keeping them, with the same dropout masks, so it changes the time and not the method.
The cache for text generation is switched off for the same reason; a classifier never reads it.

Two runs with one seed will not give the same weights: their script creates the new classification
layer before it sets the seed.
"""

from __future__ import annotations

import json
import os
import re
import runpy
import sys
import time
from pathlib import Path
from typing import Any


def main() -> None:
    repo, work, target, seed, out = sys.argv[1:6]
    repo = str(Path(repo).resolve())
    epochs = int(sys.argv[7]) if sys.argv[6:7] == ["--epochs"] else None
    target_dir = Path(out).resolve() / f"{target}__s{seed}"
    target_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path(repo).resolve()))
    os.chdir(work)
    import torch
    import utils.train_eval as theirs

    train, inference, answers = theirs.train, theirs.compute_metrics, []

    def keep_model(*args: Any, **kwargs: Any) -> Any:
        if epochs:
            kwargs["epochs"] = epochs
        kwargs["save_result_prefix"] = str(target_dir / "log")
        args[1].gradient_checkpointing_enable()
        args[1].config.use_cache = False
        start = time.time()
        best = train(*args, **kwargs)
        print("SECONDS", round(time.time() - start), flush=True)
        print("PEAK_MIB", torch.cuda.max_memory_reserved() // 2**20, flush=True)
        best.gradient_checkpointing_disable()
        best.save_pretrained(target_dir / "model")
        answers.clear()  # what follows is the test
        return best

    def keep_answers(preds: Any, golds: Any) -> Any:
        answers.append({"predictions": list(preds), "labels": list(golds)})
        return inference(preds, golds)

    theirs.train, theirs.compute_metrics = keep_model, keep_answers
    sys.argv = ["loo.py", "--seed", seed, "--base_model", "gpt2", "--leaved_dataset_name", target]
    sys.argv += ["--serialization_mode", "mode1", "--train_data", "attr+row"]
    sys.argv += ["--row_sample_func", "automl_filter_flip", "--patience_start", "20"]
    runpy.run_path(str(Path(repo).resolve() / "loo.py"), run_name="__main__")
    names = ["abt", "amgo", "beer", "dbac", "dbgo", "foza", "itam", "waam", "wdc"]
    own = answers[names.index(target)]
    f1 = 100 * inference(own["predictions"], own["labels"])[0]
    result = {"target": target, "seed": int(seed), "f1": f1, **own}
    (target_dir / "test.json").write_text(json.dumps(result))
    print("RESULT", target, seed, re.sub(r"0+$", "", f"{f1:.4f}"), flush=True)


if __name__ == "__main__":
    main()
