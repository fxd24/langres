"""Train and test with langres what the research script trained and tested. One run, on the GPU.

    python -m examples.research.anymatch.library_run full__ABT__s1

Reads the files of ``library_build.py``, checks every text against ``results/text_hashes.json``
before training, trains with ``SequenceClassifierMatcher.fit``, saves the pipeline, loads it and
scores the test pairs with the loaded one. Writes ``<out>/<run>.json`` in the format of
``train.py``. Prints the loss and the early-stopping score only, never a test score.

langres has no checkpoints: a run that is interrupted starts again.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, create_model

from langres import Resolver
from langres.core.matchers.sequence_classifier import SequenceClassifierMatcher, record_text
from langres.core.models import ERCandidate
from langres.tracking.trackers import NoOpTracker

from examples.research.anymatch.build import text_hash

HASHES = Path(__file__).with_name("results") / "text_hashes.json"
MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # as in train.py


@cache
def _schema(names: tuple[str, ...]) -> type[BaseModel]:
    fields: dict[str, Any] = {n: (str | None, None) for n in names if n != "id"}
    return create_model("Record", id=(str, ...), **fields)


def pair(row: list[Any]) -> ERCandidate[Any]:
    left, right = (_schema(tuple(r))(**r) for r in row[:2])
    return ERCandidate(left=left, right=right, blocker_name="labels")


def _hash(rows: list[Any]) -> str:
    pairs = [pair(r) for r in rows]
    return text_hash(
        [
            [record_text(c.left), record_text(c.right), int(r[2])]
            for c, r in zip(pairs, rows, strict=True)
        ]
    )


def check_run(run: str, value: dict[str, Any]) -> None:
    """Stop unless the seed and all training and validation texts are those of the research run."""
    expected = json.loads(HASHES.read_text())
    same = (
        value["seed"] == int(run.rsplit("__s")[-1])
        and _hash(value["train"]) == expected["train"][run]
        and all(_hash(rows) == expected["pairs"][k]["valid"] for k, rows in value["valid"].items())
    )
    if not same:
        raise SystemExit(f"{run}: this is not the input of the research run")


def check_tests(target: str, tests: dict[str, Any]) -> None:
    """Stop unless the test texts and labels are those of the research run."""
    expected = json.loads(HASHES.read_text())["pairs"][target]
    if any(_hash(rows) != expected[name] for name, rows in tests.items()):
        raise SystemExit(f"{target}: these are not the test pairs of the research run")


class History(NoOpTracker):
    """Keeps and prints the loss and the early-stopping score of every epoch."""

    def __init__(self, run: str) -> None:
        self.run, self.epochs, self.last = run, [], time.time()  # type: ignore[var-annotated]

    def log_metrics(self, metrics: Any, *, step: int | None = None) -> None:
        now = time.time()
        self.epochs.append(
            {
                "epoch": step,
                "loss": round(metrics["loss"], 5),
                "valid_f1": round(metrics["early_stopping_f1"], 3),
                "seconds": round(now - self.last, 1),
            }
        )
        self.last = now
        print(self.run, self.epochs[-1], flush=True)


def execute(
    run: str, value: dict[str, Any], tests: dict[str, Any], base: str, models: Path
) -> dict[str, Any]:
    """Train, save to ``models/run``, load, score. The saved pipeline stays."""
    history = History(run)
    matcher: SequenceClassifierMatcher[Any] = SequenceClassifierMatcher(base)
    matcher.fit(
        [pair(r) for r in value["train"]],
        [r[2] for r in value["train"]],
        valid=[(pair(r), r[2]) for rows in value["valid"].values() for r in rows],
        seed=value["seed"],
        tracker=history,
    )
    schema = _schema(tuple(tests["test"][0][0]))
    folder = models / run
    if folder.exists():  # left over from a run that did not finish
        folder.rename(folder.with_name(f"{run}.unfinished-{int(time.time())}"))
    Resolver.from_schema(schema, matcher=matcher, threshold=0.5).save(folder)
    trained = Resolver.load(folder).module
    predictions = {
        name: {
            "ids": [r[3] for r in rows],
            "probabilities": [
                round(j.score, 6)  # type: ignore[arg-type]  # as in train.py
                for j in trained.forward(iter([pair(r) for r in rows]))
            ],
            "labels": [int(r[2]) for r in rows],
        }
        for name, rows in tests.items()
    }
    scores = [e["valid_f1"] for e in history.epochs]
    return {
        "run": run,
        "examples": len(value["train"]),
        "best_epoch": scores.index(max(scores)),
        "history": history.epochs,
        "predictions": predictions,
    }


def read(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--box", type=Path, default=Path("tmp/anymatch/library"))
    parser.add_argument("--out", type=Path, default=Path("out_library"))
    parser.add_argument("--models", type=Path, default=Path("models"), help="trained pipelines")
    parser.add_argument("--check-only", action="store_true", help="stop before training")
    args = parser.parse_args()
    done = args.out / f"{args.run}.json"
    if done.exists():
        return
    target = args.run.split("__")[1]
    value = read(args.box / "runs" / f"{args.run}.json.gz")
    tests = read(args.box / "tests" / f"{target}.json.gz")
    check_run(args.run, value)
    check_tests(target, tests)
    if args.check_only:
        print(args.run, "input is equal to the research run")
        return

    import torch
    from huggingface_hub import snapshot_download

    result = execute(
        args.run, value, tests, snapshot_download(MODEL, revision=REVISION), args.models
    )
    if torch.cuda.is_available():
        print(args.run, "peak MiB", torch.cuda.max_memory_allocated() // 2**20, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    done.with_suffix(".part").write_text(json.dumps(result))
    done.with_suffix(".part").rename(done)


if __name__ == "__main__":
    main()
