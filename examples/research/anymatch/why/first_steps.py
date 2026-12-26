"""Where do two trainings with the same seed separate? Runs the real programs, stops after N steps.

    python -m examples.research.anymatch.why.first_steps research|langres OUT.json [--exact]

Wraps the training step of ``train.py`` or of ``SequenceClassifierMatcher``, nothing else. After
every step it records a fingerprint of the batch (token ids and labels), of all weights, and now and
then a fixed sample of the weights. ``--exact`` makes the GPU calculate repeatably.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("program", choices=["research", "langres"])
parser.add_argument("out", type=Path)
parser.add_argument("--run", default="full__ABT__s1")
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--exact", action="store_true")
args = parser.parse_args()

import torch  # noqa: E402

if args.exact:  # needs CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment
    torch.use_deterministic_algorithms(True)

rows: list[dict[str, Any]] = []


def fingerprint(model: Any) -> str:
    h = hashlib.sha256()
    for p in model.state_dict().values():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def wrap(step: Any) -> Any:
    def recorded(model: Any, optimizer: Any, ids: Any, labels: Any, pad: int) -> float:
        n = len(rows)
        if n == 0:
            rows.append({"step": 0, "weights": fingerprint(model)})
            n = 1
        loss = step(model, optimizer, ids, labels, pad)
        row = {
            "step": n,
            "batch": hashlib.sha256(json.dumps([ids, list(map(int, labels))]).encode()).hexdigest()[
                :16
            ],
            "loss": loss,
        }
        if n <= 10 or n % 10 == 0:
            row["weights"] = fingerprint(model)
            row["sample"] = [
                x for p in model.parameters() for x in p.detach().flatten()[::4999].float().tolist()
            ]
        rows.append(row)
        if n == args.steps:
            args.out.write_text(
                json.dumps(
                    {
                        "program": args.program,
                        "exact": args.exact,
                        "torch": torch.__version__,
                        "rows": rows,
                    }
                )
            )
            print("written", args.out, flush=True)
            sys.exit(0)
        return loss

    return recorded


scratch = tempfile.mkdtemp()
if args.program == "research":
    sys.path.insert(0, "..")
    import train

    train.train_step = wrap(train.train_step)
    sys.argv = [
        "train.py",
        args.run,
        "--box",
        "../box",
        "--out",
        f"{scratch}/out",
        "--minutes",
        "60",
    ]
    train.main()
else:
    from examples.research.anymatch import library_run
    from langres.core.matchers import sequence_classifier

    sequence_classifier._train_step = wrap(sequence_classifier._train_step)
    sys.argv = [
        "library_run",
        args.run,
        "--box",
        "library",
        "--out",
        f"{scratch}/out",
        "--models",
        f"{scratch}/models",
    ]
    library_run.main()
