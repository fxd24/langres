"""What happens when the weights of two matchers trained with the same recipe are averaged?

    python average_two.py MODELS LIBRARY OUT TARGET...     (runs on the CPU)

``MODELS/full__<TARGET>__s1`` and ``__s2`` are pipelines saved by
``examples/research/anymatch/library_run.py``; ``LIBRARY`` holds the files of its ``library_build.py``.

Fixed before the first run: one half and one half, cutoff 0.5, nothing chosen on test pairs.
For comparison: each model alone, and the mean of the two answers (which needs both models).
Pairs: 400 validation pairs (datasets seen in training) and the test pairs of the unseen dataset.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from langres.core.matchers.sequence_classifier import SequenceClassifierMatcher
from transformers import AutoModelForSequenceClassification

from examples.research.anymatch.library_run import MODEL, REVISION, pair, read

Weights = dict[str, torch.Tensor]
SEEN = 400  # a fixed sample; all of them take too long on a CPU


def f1(probabilities: list[float], labels: list[int]) -> float:
    said = [p >= 0.5 for p in probabilities]
    both = sum(bool(s and y) for s, y in zip(said, labels, strict=True))
    return round(200 * both / max(1, sum(said) + sum(labels)), 2)


def movements(one: Weights, two: Weights, base: Weights) -> dict[str, dict[str, float]]:
    """How far training moved each part from GPT-2, and whether both runs moved the same way."""
    parts: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for name, start in base.items():
        if name in one:
            key = "block " + name.split(".")[2] if ".h." in name else name.split(".")[1]
            moved = ((w[name] - start).flatten().double() for w in (one, two))
            parts.setdefault(key, []).append(tuple(moved))  # type: ignore[arg-type]
    result = {}
    for key, pieces in parts.items():
        a, b = (torch.cat([p[i] for p in pieces]) for i in (0, 1))
        result[key] = {
            "moved_1": round(a.norm().item(), 3),
            "moved_2": round(b.norm().item(), 3),
            "same_direction": round((a @ b / (a.norm() * b.norm())).item(), 3),
        }
    return result


def main() -> None:
    models, library, out = (Path(a) for a in sys.argv[1:4])
    results: dict[str, Any] = json.loads(out.read_text()) if out.exists() else {}
    for target in sys.argv[4:]:
        start = time.time()
        folders = [models / f"full__{target}__s{s}" for s in (1, 2)]
        matcher, other = SequenceClassifierMatcher[Any](), SequenceClassifierMatcher[Any]()
        matcher.load_state(folders[0] / "module")
        other.load_state(folders[1] / "module")
        one = {k: v.clone() for k, v in matcher._model.state_dict().items()}
        two = other._model.state_dict()
        gpt2 = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION)
        base = gpt2.state_dict()
        base = {k: v for k, v in base.items() if k != "score.weight"}  # new and random in each run
        valid = read(library / "runs" / f"full__{target}__s1.json.gz")["valid"]
        pairs = {
            "seen": random.Random(0).sample([r for rows in valid.values() for r in rows], SEEN),
            "unseen": read(library / "tests" / f"{target}.json.gz")["paper_test"],
        }
        answers: dict[str, dict[str, list[float]]] = {}
        average = {k: (one[k] + two[k]) / 2 if one[k].is_floating_point() else one[k] for k in one}
        for name, weights in (("model 1", one), ("model 2", two), ("average", average)):
            matcher._model.load_state_dict(weights)
            answers[name] = {
                k: [j.score for j in matcher.forward(iter([pair(r) for r in rows]))]
                for k, rows in pairs.items()
            }
        answers["both asked"] = {
            k: [(a + b) / 2 for a, b in zip(answers["model 1"][k], answers["model 2"][k])]
            for k in pairs
        }
        labels = {k: [int(r[2]) for r in rows] for k, rows in pairs.items()}
        results[target] = {
            "pairs": {k: len(v) for k, v in labels.items()},
            "f1": {n: {k: f1(v[k], labels[k]) for k in labels} for n, v in answers.items()},
            "movements": movements(one, two, base),
            "answers": {n: [round(p, 6) for p in v["unseen"]] for n, v in answers.items()},
            "labels": labels["unseen"],
            "seconds": round(time.time() - start),
        }
        out.write_text(json.dumps(results))
        print(target, json.dumps({k: results[target][k] for k in ("pairs", "f1", "seconds")}))
        for part, row in results[target]["movements"].items():
            print("   ", part, row, flush=True)


if __name__ == "__main__":
    main()
