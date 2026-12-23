"""Do the langres classes build exactly what the research script trained on? Step 1, no GPU.

Starts from the original tables and label files: one record per original id, shuffled. The
expected values come from the research script (``results/text_hashes.json``, ``train.py``).
Writes ``results/reproduction_step1.json``. Run with a langres that has
``langres.training.anymatch`` and with torch and transformers::

    PYTHONPATH=<that langres>/src:. python -m examples.research.anymatch.reproduce
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import sys
import zipfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, create_model

from langres.core.matchers import sequence_classifier as library
from langres.curation.harvest import Correction
from langres.data import _benchmark_utils as _bu
from langres.training.anymatch import anymatch_pairs

from examples.research.anymatch import data as research
from examples.research.anymatch.build import RESULTS, VALID_SEED, cap_pairs, text_hash
from examples.research.anymatch.recipe import rng

SEEDS = (1, 2, 3)
Labels = list[Correction]


def _rows(key: str, file: str) -> list[dict[str, str]]:
    if key in research._VENDORED:
        return _bu.read_csv_rows(f"langres.data.datasets.{research._VENDORED[key]}", f"{file}.csv")
    name = research._DEEPMATCHER[key]
    url = research._DEEPMATCHER_URL.format(name=name, file=file)
    with research.fetch(url, f"{name}/{file}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _wdc(split: str) -> list[dict[str, Any]]:
    part = {"train": "train_small", "valid": "valid_small", "test": "gs"}[split]
    archive = zipfile.ZipFile(research.fetch(research._WDC_URL, "wdc_80pair.zip"))
    raw = gzip.decompress(archive.read(research._WDC_FILE.format(part=part)))
    return [json.loads(line) for line in raw.splitlines()]


@cache
def raw(key: str) -> tuple[list[BaseModel], dict[str, dict[str, Correction]]]:
    """Records with their original ids, shuffled, and the labels of each split by pair id."""
    labels: dict[str, dict[str, Correction]] = {}
    table: dict[str, dict[str, Any]] = {}
    if key == "WDC":
        columns: Sequence[str] = research._WDC_COLUMNS
        for split in research.SPLITS:
            labels[split] = {}
            for r in _wdc(split):
                ids = [str(r["id_left"]), str(r["id_right"])]
                for side, i in zip(("left", "right"), ids, strict=True):
                    record = {c: r[f"{c}_{side}"] for c in columns}
                    if table.setdefault(i, record) != record:
                        raise ValueError("one WDC id has two contents")
                labels[split][str(r["pair_id"])] = Correction(
                    left_id=ids[0], right_id=ids[1], label=bool(r["label"])
                )
    else:
        for side in ("tableA", "tableB"):
            for r in _rows(key, side):
                table[side[-1] + r["id"]] = {k: v for k, v in r.items() if k != "id"}
        columns = [c for c in next(iter(table.values())) if (key, c) != ("FOZA", "class")]
        for split in research.SPLITS:
            labels[split] = {
                f"{r['ltable_id']}-{r['rtable_id']}": Correction(
                    left_id="A" + r["ltable_id"],
                    right_id="B" + r["rtable_id"],
                    label=r["label"] == "1",
                )
                for r in _rows(key, split)
            }
    fields: dict[str, Any] = {c: (str | None, None) for c in columns}
    schema = create_model("Record", id=(str, ...), **fields)
    records = [
        schema(id=i, **{c: None if r[c] is None else str(r[c]) for c in columns})
        for i, r in table.items()
    ]
    random.Random(7).shuffle(records)
    return records, labels


def source(key: str, split: str, pair_ids: Sequence[str] | None = None) -> tuple[Any, Labels]:
    records, labels = raw(key)
    ids = labels[split] if pair_ids is None else pair_ids
    return records, [labels[split][i] for i in ids]


def _texts(pairs: Sequence[Any]) -> list[list[Any]]:
    return [[library.record_text(c.left), library.record_text(c.right), int(y)] for c, y in pairs]


def _valid(key: str) -> tuple[Any, Labels]:
    """The same validation pairs as the research script: at most 250 and 1,000."""
    chosen = cap_pairs(research.load(key).valid, rng("valid", key, VALID_SEED))
    return source(key, "valid", [p.pair_id for p in chosen])


def check(job: tuple[str, int]) -> dict[str, Any]:
    """Compare one training set, and for seed 1 also tokens, batches and starting weights."""
    target, seed = job
    keys = [k for k in research.TARGETS if k != target]
    train, valid = anymatch_pairs(
        {k: source(k, "train") for k in keys}, valid={k: _valid(k) for k in keys}, seed=seed
    )
    expected = json.loads((RESULTS / "text_hashes.json").read_text())
    texts = _texts(train)
    out: dict[str, Any] = {
        "examples": len(train),
        "training texts, labels and order": text_hash(texts)
        == expected["train"][f"full__{target}__s{seed}"],
    }
    start, same = 0, True
    held = _texts(valid)
    for k in keys:
        n = len(_valid(k)[1])
        same &= text_hash(held[start : start + n]) == expected["pairs"][k]["valid"]
        start += n
    out["validation texts"] = same and start == len(held)
    if seed == 1:
        out |= _model_input(train, texts, seed)
    return out


def _model_input(train: Sequence[Any], texts: list[list[Any]], seed: int) -> dict[str, bool]:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).parent))
    import train as script  # the research trainer

    base = snapshot_download(script.MODEL, revision=script.REVISION)
    tokenizer = AutoTokenizer.from_pretrained(base)
    limit = 1024
    matcher = library.SequenceClassifierMatcher[Any](base)
    ids = library._token_ids(matcher, tokenizer, limit, [c for c, _ in train])
    script_tokenizer = script.GPT2TokenizerFast.from_pretrained(
        script.MODEL, revision=script.REVISION
    )
    script_ids, _ = script.encode(script_tokenizer, [(a, b) for a, b, _ in texts])
    lengths = [len(i) for i in ids]
    torch.manual_seed(seed)
    ours = AutoModelForSequenceClassification.from_pretrained(base, num_labels=2).state_dict()
    torch.manual_seed(seed)
    theirs = script.GPT2ForSequenceClassification.from_pretrained(
        script.MODEL, revision=script.REVISION, num_labels=2
    ).state_dict()
    return {
        "token ids": ids == script_ids,
        "batches of the first epoch": library._batches(lengths, random.Random(f"{seed}-0"))
        == script.batches(lengths, script.BATCH, random.Random(f"{seed}-0")),
        "starting weights": ours.keys() == theirs.keys()
        and all(torch.equal(v, theirs[k]) for k, v in ours.items()),
        "training constants": (
            library.LEARNING_RATE, library.WEIGHT_DECAY, library.EPOCHS, library.PATIENCE,
            library.BATCH, library.RECORD_TOKENS, library.TRAIN_TOKENS, library.PREDICT_TOKENS,
        )
        == (
            script.LEARNING_RATE, script.WEIGHT_DECAY, script.EPOCHS, script.PATIENCE,
            script.BATCH, script.RECORD_TOKENS, script.TRAIN_TOKENS, script.PREDICT_TOKENS,
        ),
    }  # fmt: skip


def check_tests(key: str) -> dict[str, bool]:
    """The test pairs of a target: texts and labels, by hash. No pair is printed."""
    from langres.data.mining import pairs_from_labels

    expected = json.loads((RESULTS / "text_hashes.json").read_text())["pairs"][key]
    chosen = {"test": None, "paper_test": [p.pair_id for p in research.load(key).paper_test]}
    return {
        name: text_hash(_texts(pairs_from_labels(*source(key, "test", ids)))) == expected[name]
        for name, ids in chosen.items()
    }


def main() -> None:
    for key in research.TARGETS:
        raw(key)
    jobs = [(t, s) for s in SEEDS for t in research.TARGETS]
    with ProcessPoolExecutor(5) as pool:
        runs = dict(zip([f"{t}__s{s}" for t, s in jobs], pool.map(check, jobs), strict=True))
        tests = dict(zip(research.TARGETS, pool.map(check_tests, research.TARGETS), strict=True))
    out = {"training sets": runs, "test sets": tests}
    (RESULTS / "reproduction_step1.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
