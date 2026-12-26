"""One whole exact training of either program, with a view of every epoch.

    python -m examples.research.anymatch.why.whole_run research|langres full__ITAM__s3 --out FOLDER

The program itself is unchanged. Beside it, this keeps a moving average of the weights (after every
step, ``average = 0.999 * average + 0.001 * weights``) and records after every epoch the answers
of the current and of the averaged weights on the paper's test pairs. The training never sees them.
Needs CUBLAS_WORKSPACE_CONFIG=:4096:8. Keeps the trained weights of both.
"""

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

DECAY = 0.999

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("program", choices=["research", "langres"])
parser.add_argument("run")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

import torch  # noqa: E402

torch.use_deterministic_algorithms(True)
sys.path.insert(0, "..")
import train  # noqa: E402

folder = args.out / args.program
target = args.run.split("__")[1]
view = folder / "epochs" / f"{args.run}.json"
view.parent.mkdir(parents=True, exist_ok=True)
tests = train.read(Path("../box/pairs") / f"{target}.json.gz")["paper_test"]
tokenizer = train.GPT2TokenizerFast.from_pretrained(train.MODEL, revision=train.REVISION)
test_ids, _ = train.encode(tokenizer, [(a, b) for _, a, b, _ in tests])
epochs: list[dict[str, Any]] = []
now: dict[str, Any] = {"average": None, "steps": 0, "valid": None, "best": -1.0}


def wrap(step: Any, predict: Any, f1: Any) -> tuple[Any, Any, Any]:
    def new_step(model: Any, *rest: Any) -> float:
        if now["average"] is None:
            now["average"] = copy.deepcopy(model).requires_grad_(False)
        loss = step(model, *rest)
        with torch.no_grad():
            pairs = zip(now["average"].parameters(), model.parameters(), strict=True)
            for mean, p in pairs:
                mean.lerp_(p, 1 - DECAY)
        now["steps"] += 1
        return loss

    def new_predict(model: Any, ids: Any, pad: int) -> list[float]:
        out = predict(model, ids, pad)
        if now["steps"]:  # the validation pass after an epoch
            now["steps"] = 0
            now["valid"] = predict(now["average"], ids, pad)
            epochs.append(
                {
                    "test": predict(model, test_ids, pad),
                    "average_test": predict(now["average"], test_ids, pad),
                }
            )
        return out

    def new_f1(probabilities: Any, labels: Any) -> float:
        score = f1(probabilities, labels)
        if now["valid"] is not None:
            mean = f1(now["valid"], labels)
            now["valid"] = None
            epochs[-1] |= {"valid_f1": score, "average_valid_f1": mean}
            if mean > now["best"]:
                now["best"] = mean
                now["average"].save_pretrained(folder / "average_models" / args.run)
            labels_ = [r[3] for r in tests]
            view.write_text(
                json.dumps({"ids": [r[0] for r in tests], "labels": labels_, "epochs": epochs})
            )
        return score

    return new_step, new_predict, new_f1


if args.program == "research":
    train.train_step, train.predict, train.f1 = wrap(train.train_step, train.predict, train.f1)
    sys.argv = [
        "train.py",
        args.run,
        "--box",
        "../box",
        "--out",
        str(folder / "out"),
        "--minutes",
        "600",
    ]
    raise SystemExit(train.main())

from examples.research.anymatch import library_run  # noqa: E402
from langres.core.matchers import sequence_classifier as sc  # noqa: E402

sc._train_step, sc._predict, sc._f1 = wrap(sc._train_step, sc._predict, sc._f1)
sys.argv = ["library_run", args.run, "--box", "library", "--out", str(folder / "out")]
sys.argv += ["--models", str(folder / "models")]
library_run.main()
