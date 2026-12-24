"""Write everything the GPU box needs, and the checks on the data that need no GPU.

Usage, from the repository root::

    uv run --extra trained python -m examples.research.anymatch.build checks
    uv run --extra trained python -m examples.research.anymatch.build texts --seeds 1 2 3
    uv run --extra trained python -m examples.research.anymatch.build hashes

``texts`` fills ``tmp/anymatch/box`` (gitignored: it holds text of datasets that we may not
commit). ``checks`` writes ``results/checks.json``, aggregates only. ``hashes`` writes one
sha256 per training text list and evaluation set, so that another implementation can be
compared with these texts although we may not commit them.
"""

from __future__ import annotations

import argparse
import difflib
import gzip
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

from sklearn.metrics import f1_score

from langres.data.mining import _feature_matrix, _oof_predictions, _resolve_feature_specs
from langres.training.finetune import LabeledCandidate

from examples.research.anymatch.data import (
    CACHE,
    SPLITS,
    TARGETS,
    Dataset,
    Pair,
    input_columns,
    load,
    to_candidates,
)
from examples.research.anymatch.prompt import serialize_record
from examples.research.anymatch.recipe import (
    VARIANTS,
    Example,
    attribute_level,
    record_level,
    rng,
)

RESULTS = Path(__file__).with_name("results")
BOX = CACHE / "box"
OVERLAP_LIMIT = 0.05
VALID_SEED = 0

#: The column that names the thing, used to see whether two datasets share records.
TITLE = {"ABT": "name", "BEER": "Beer_Name", "FOZA": "name", "ITAM": "Song_Name"}


# --- shared with the tests ----------------------------------------------------------


def cap_pairs(pairs: Sequence[Pair], generator: Any) -> list[Pair]:
    """At most 250 matches and 1,000 non-matches, as MatchGPT caps its test sets."""
    out: list[Pair] = []
    for label, cap in ((1, 250), (0, 1000)):
        group = [p for p in pairs if p.label == label]
        out += group if len(group) <= cap else generator.sample(group, cap)
    return out


def titles(pairs: Sequence[Pair], column: str) -> set[str]:
    """Titles of both sides in lower case, letters and digits only."""
    found = {
        "".join(c for c in record[column].lower() if c.isalnum())
        for p in pairs
        for record in (p.left, p.right)
    }
    return found - {""}


# --- checks -------------------------------------------------------------------------


def _title(key: str) -> str:
    return TITLE.get(key, "title")


def overlap_table() -> dict[str, dict[str, float]]:
    """Share of the target's test titles that another dataset shows in train or valid."""
    table: dict[str, dict[str, float]] = {}
    for target in TARGETS:
        test = titles(load(target).paper_test, _title(target))
        table[target] = {
            other: len(test & titles(load(other).train + load(other).valid, _title(other)))
            / len(test)
            for other in TARGETS
            if other != target
        }
    return table


def _string_sim(key: str, keep_label_columns: bool) -> float:
    """The paper's StringSim: values joined with commas, ``difflib`` ratio above 0.5."""
    data = load(key)
    columns = input_columns(data, keep_label_columns=keep_label_columns)
    guesses = [
        difflib.SequenceMatcher(
            None, ", ".join(p.left[c] for c in columns), ", ".join(p.right[c] for c in columns)
        ).ratio()
        > 0.5
        for p in data.paper_test
    ]
    return 100 * float(f1_score([p.label for p in data.paper_test], guesses))


def _label_columns(data: Dataset) -> dict[str, dict[str, float]]:
    """For each column: how often both sides agree, among matches and among non-matches."""
    out = {}
    for c in data.columns:
        same: dict[int, list[bool]] = {0: [], 1: []}
        for p in data.train:
            same[p.label].append(bool(p.left[c]) and p.left[c] == p.right[c])
        out[c] = {
            "equal_in_matches": round(sum(same[1]) / len(same[1]), 4),
            "equal_in_non_matches": round(sum(same[0]) / len(same[0]), 4),
        }
    return out


def _mining(key: str) -> dict[str, Any]:
    """How many matches the forest gets wrong, and the features' out-of-fold F1."""
    labeled, _ = candidates(key)
    x = _feature_matrix(labeled, _resolve_feature_specs(labeled, None))
    y = [int(label) for _, label in labeled]
    guesses = _oof_predictions(x, y, cv=5, seed=1, method="predict")
    assert guesses is not None
    return {
        "matches": sum(y),
        "matches_missed": int(sum(1 for a, b in zip(y, guesses, strict=True) if a and not b)),
        "forest_f1_out_of_fold": round(100 * float(f1_score(y, guesses)), 2),
    }


def _check(key: str) -> dict[str, Any]:
    data = load(key)
    return {
        "sizes": {
            s: [sum(p.label for p in getattr(data, s)), len(getattr(data, s))]
            for s in (*SPLITS, "paper_test")
        },
        "columns": _label_columns(data),
        "mining_seed_1": _mining(key),
        "string_sim_f1": _string_sim(key, False),
        "string_sim_f1_with_label_columns": _string_sim(key, True),
    }


def checks() -> None:
    """Write ``results/checks.json``."""
    for key in TARGETS:  # download once, before the processes start
        load(key)
    with ProcessPoolExecutor(6) as pool:
        per_dataset = dict(zip(TARGETS, pool.map(_check, TARGETS), strict=True))
    table = overlap_table()
    dropped = {
        t: [o for o, share in row.items() if share >= OVERLAP_LIMIT] for t, row in table.items()
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "checks.json").write_text(
        json.dumps({"datasets": per_dataset, "overlap": table, "dropped": dropped}, indent=1) + "\n"
    )


# --- texts for the box --------------------------------------------------------------


@cache
def candidates(key: str) -> tuple[list[LabeledCandidate], tuple[str, ...]]:
    """Train split of one dataset as candidates, with the columns a matcher may read."""
    data = load(key)
    columns = input_columns(data)
    return to_candidates(data.train, columns, key), columns


def _record_level(job: tuple[str, str, int]) -> list[Example]:
    source, variant, seed = job
    labeled, columns = candidates(source)
    return record_level(labeled, columns, source=source, variant=VARIANTS[variant], seed=seed)


def _rows(pairs: Sequence[Pair], columns: Sequence[str]) -> list[list[Any]]:
    return [
        [
            p.pair_id,
            serialize_record([p.left[c] for c in columns]),
            serialize_record([p.right[c] for c in columns]),
            p.label,
        ]
        for p in pairs
    ]


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)


def texts(seeds: Sequence[int]) -> None:
    """Write evaluation pairs per dataset and one training file per run."""
    dropped = json.loads((RESULTS / "checks.json").read_text())["dropped"]
    for key in TARGETS:
        data = load(key)
        columns = input_columns(data)
        sets = {
            "valid": _rows(cap_pairs(data.valid, rng("valid", key, VALID_SEED)), columns),
            "paper_test": _rows(data.paper_test, columns),
            "test": _rows(data.test, columns),
        }
        everything = input_columns(data, keep_label_columns=True)
        if everything != columns:
            sets["paper_test_label_column"] = _rows(data.paper_test, everything)
        _dump(BOX / "pairs" / f"{key}.json.gz", sets)

    jobs = [(k, v, s) for s in seeds for v in VARIANTS for k in TARGETS]
    with ProcessPoolExecutor(6) as pool:
        records = dict(zip(jobs, pool.map(_record_level, jobs), strict=True))
    summary = {}
    for seed in seeds:
        for target in TARGETS:
            runs = {v: (v, [k for k in TARGETS if k != target]) for v in VARIANTS}
            if dropped[target]:
                kept = [k for k in TARGETS if k != target and k not in dropped[target]]
                runs["no_overlap"] = ("full", kept)
            for run, (variant, sources) in runs.items():
                examples = [e for k in sources for e in records[(k, variant, seed)]]
                if VARIANTS[variant].attributes:
                    examples += attribute_level(
                        {k: candidates(k) for k in sources},
                        cap=VARIANTS[variant].attribute_pairs,
                        seed=seed,
                    )
                assert target not in {e.source for e in examples}
                name = f"{run}__{target}__s{seed}"
                _dump(
                    BOX / "train" / f"{name}.json.gz",
                    {
                        "sources": sources,
                        "examples": [[e.left, e.right, e.label] for e in examples],
                    },
                )
                summary[name] = {
                    "sources": sources,
                    "examples": len(examples),
                    "matches": sum(e.label for e in examples),
                    "by_level": Counter(e.level.split(":")[0] for e in examples),
                }
    path = RESULTS / "training_sets.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(dict(sorted({**old, **summary}.items())), indent=1) + "\n")


def text_hash(rows: Sequence[Sequence[Any]]) -> str:
    """Hash of the rows' left text, right text and label, in order."""
    return hashlib.sha256(json.dumps([list(r) for r in rows]).encode()).hexdigest()


def hashes() -> None:
    """Write ``results/text_hashes.json`` from the files made for the GPU box."""
    out: dict[str, dict[str, Any]] = {"train": {}, "pairs": {}}
    for path in sorted((BOX / "train").glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            out["train"][path.name.removesuffix(".json.gz")] = text_hash(
                json.load(handle)["examples"]
            )
    for path in sorted((BOX / "pairs").glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            sets = json.load(handle)
        out["pairs"][path.name.removesuffix(".json.gz")] = {
            name: text_hash([row[1:] for row in rows]) for name, rows in sets.items()
        }
    (RESULTS / "text_hashes.json").write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("checks", "texts", "hashes"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    if args.step == "checks":
        checks()
    elif args.step == "hashes":
        hashes()
    else:
        texts(args.seeds)


if __name__ == "__main__":
    main()
