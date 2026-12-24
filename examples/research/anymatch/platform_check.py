"""Does another machine choose the same hard matches? Seed 1, train splits only.

Run ``python -m examples.research.anymatch.platform_check <out.json>`` on each machine, then
``... compare <a.json> <b.json> ...`` to write ``results/platform_check.json``. The first file
is the reference.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def collect(path: Path) -> None:
    import numpy
    import rapidfuzz
    import sklearn

    from langres.data.mining import (
        _feature_matrix,
        _oof_predictions,
        _resolve_feature_specs,
        mine_misclassified_pairs,
        named_rng,
        pairs_from_labels,
    )

    from examples.research.anymatch.data import TARGETS
    from examples.research.anymatch.reproduce import source

    out: dict[str, Any] = {
        "machine": f"{platform.system()} {platform.machine()}",
        "versions": {m.__name__: m.__version__ for m in (rapidfuzz, sklearn, numpy)},
        "datasets": {},
    }
    for key in TARGETS:
        pairs = pairs_from_labels(*source(key, "train"))
        if len(pairs) <= 1200:  # used whole, nothing is chosen
            continue
        named_rng("record", key, 1).shuffle(pairs)
        x = _feature_matrix(pairs, _resolve_feature_specs(pairs, None))
        answers = _oof_predictions(x, [int(y) for _, y in pairs], cv=5, seed=1, method="predict")
        assert answers is not None
        chosen = mine_misclassified_pairs(pairs, cap=400, seed=1)
        out["datasets"][key] = {
            "features": _hash(x),
            "answers": [int(a) for a in answers],
            "chosen": [f"{c.left.id} {c.right.id}" for c, _ in chosen],
        }
    path.write_text(json.dumps(out))


def compare(paths: list[Path]) -> None:
    first, *others = [json.loads(p.read_text()) for p in paths]
    table = [
        {
            "machine": other["machine"],
            "versions": other["versions"],
            "datasets": {
                key: {
                    "same features": a["features"] == b["features"],
                    "pairs": len(a["answers"]),
                    "forest answers that differ": sum(
                        i != j for i, j in zip(a["answers"], b["answers"], strict=True)
                    ),
                    "chosen matches not shared": len(set(a["chosen"]) - set(b["chosen"])),
                    "same matches in the same order": a["chosen"] == b["chosen"],
                }
                for key, a in first["datasets"].items()
                for b in [other["datasets"][key]]
            },
        }
        for other in others
    ]
    result = {"reference": {k: first[k] for k in ("machine", "versions")}, "compared": table}
    out = Path(__file__).with_name("results") / "platform_check.json"
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare([Path(a) for a in sys.argv[2:]])
    else:
        collect(Path(sys.argv[1]))
