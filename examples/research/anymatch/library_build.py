"""Record what langres trains on in the comparison with the research run. On the laptop.

Calls ``AnyMatch(...).fit_matcher(...)`` with the original tables and labels, like a user, and
keeps the arguments that it hands to ``SequenceClassifierMatcher.fit`` instead of training.
``library_run.py`` trains with exactly these arguments on the GPU box. The pairs are not built
there, because the forest that finds hard matches answers slightly differently on that machine
(``results/platform_check.json``). Every text is checked against ``results/text_hashes.json``.

    PYTHONPATH=src:. python -m examples.research.anymatch.library_build full__ABT__s1 ...

Writes ``tmp/anymatch/library/``. Not committed: three datasets have no licence.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langres import AnyMatch
from langres.core.matchers.sequence_classifier import SequenceClassifierMatcher
from langres.data import pairs_from_labels

from examples.research.anymatch import data as research
from examples.research.anymatch.library_run import check_run, check_tests
from examples.research.anymatch.reproduce import _valid, raw, source

OUT = Path("tmp/anymatch/library")


def row(candidate: Any, label: bool, pair_id: str = "") -> list[Any]:
    return [candidate.left.model_dump(), candidate.right.model_dump(), bool(label), pair_id]


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(value, handle)


def build_run(run: str) -> dict[str, Any]:
    """The arguments of ``fit`` for one run."""
    _, target, seed_text = run.split("__")
    keys = [k for k in research.TARGETS if k != target]
    with patch.object(SequenceClassifierMatcher, "fit", autospec=True) as fit:
        AnyMatch().fit_matcher(
            {k: source(k, "train") for k in keys},
            valid={k: _valid(k) for k in keys},
            seed=int(seed_text.removeprefix("s")),
        )
    [(matcher, candidates, labels), given] = fit.call_args
    assert matcher.base == "openai-community/gpt2" and given["tracker"] is None
    valid: dict[str, list[Any]] = {k: [] for k in keys}
    for c, y in given["valid"]:
        valid[c.left.id.split(":")[0]].append(row(c, y))  # ids start with the dataset name
    assert [r for rows in valid.values() for r in rows] == [row(c, y) for c, y in given["valid"]]
    return {
        "seed": given["seed"],
        "train": [row(c, y) for c, y in zip(candidates, labels, strict=True)],
        "valid": valid,
    }


def build_tests(key: str) -> dict[str, Any]:
    """The test pairs of one target, with their pair ids."""
    chosen = {
        "test": list(raw(key)[1]["test"]),
        "paper_test": [p.pair_id for p in research.load(key).paper_test],
    }
    return {
        name: [
            row(c, y, i)
            for (c, y), i in zip(pairs_from_labels(*source(key, "test", ids)), ids, strict=True)
        ]
        for name, ids in chosen.items()
    }


def main() -> None:
    for run in sys.argv[1:]:
        value = build_run(run)
        check_run(run, value)
        write(OUT / "runs" / f"{run}.json.gz", value)
        target = run.split("__")[1]
        tests = build_tests(target)
        check_tests(target, tests)
        write(OUT / "tests" / f"{target}.json.gz", tests)
        print(run, len(value["train"]), "examples, equal to the research run")


if __name__ == "__main__":
    main()
