"""Load the nine AnyMatch datasets with their fixed splits, in their original columns.

Six come from langres's own files or from langres's rebuilt MatchGPT samples. Three
(Beer, iTunes-Amazon, Fodors-Zagats) and WDC Products state no licence that would let us
commit them, so ``fetch`` downloads them to a gitignored cache and checks their hashes.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, create_model

from langres.core.comparators import StringComparator
from langres.core.models import ERCandidate
from langres.data import _benchmark_utils as _bu
from langres.training.finetune import LabeledCandidate

CACHE = Path(__file__).resolve().parents[3] / "tmp" / "anymatch"

#: Targets in the order of the paper's tables.
TARGETS = ("ABT", "AMGO", "BEER", "DBAC", "DBGO", "FOZA", "ITAM", "WAAM", "WDC")
SPLITS = ("train", "valid", "test")

_VENDORED = {
    "ABT": "abt_buy",
    "AMGO": "amazon_google",
    "DBAC": "dblp_acm",
    "DBGO": "dblp_scholar",
    "WAAM": "walmart_amazon",
}
_DEEPMATCHER = {"BEER": "Beer", "FOZA": "Fodors-Zagats", "ITAM": "iTunes-Amazon"}
_DEEPMATCHER_URL = (
    "https://pages.cs.wisc.edu/~anhai/data1/deepmatcher_data/Structured/{name}/exp_data/{file}.csv"
)
_WDC_URL = (
    "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/"
    "wdc-products/80pair.zip"
)
_WDC_FILE = "wdcproducts80cc20rnd000un_{part}.json.gz"
_WDC_COLUMNS = ("brand", "title", "description", "price", "priceCurrency")
_MATCHGPT_URL = (
    "https://media.githubusercontent.com/media/wbsg-uni-mannheim/MatchGPT/"
    "main/LLMForEM/prompts-and-answers/prompts_and_answers.zip"
)
_MATCHGPT_WDC = (
    "wdcproducts-80cc-seen-sampled-250-gs-2_domain-complex-force_default_gpt-4-0613_run-1.jsonl"
)

#: ``class`` in Fodors-Zagats is equal on both sides exactly when the label is a match.
LABEL_COLUMNS = {"FOZA": frozenset({"class"})}


@dataclass(frozen=True)
class Pair:
    """One labelled pair, with the two records as ``column -> value``."""

    pair_id: str
    left: dict[str, str]
    right: dict[str, str]
    label: int


@dataclass(frozen=True)
class Dataset:
    """One dataset: its columns, its three splits and the paper's test sample."""

    key: str
    columns: tuple[str, ...]
    train: tuple[Pair, ...]
    valid: tuple[Pair, ...]
    test: tuple[Pair, ...]
    paper_test: tuple[Pair, ...]


# --- download -----------------------------------------------------------------------


def _hashes() -> dict[str, str]:
    path = Path(__file__).with_name("sources.json")
    return json.loads(path.read_text()) if path.exists() else {}


def fetch(url: str, name: str) -> Path:
    """Download ``url`` once to the cache and check it against ``sources.json``."""
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)  # noqa: S310 (fixed https hosts)
        part.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if _hashes().get(name) != digest:
        raise ValueError(f"{name}: sha256 {digest} is not the one in sources.json")
    return path


# --- loaders ------------------------------------------------------------------------


def _join(
    rows: list[tuple[str, str, int]], a: dict[str, dict[str, str]], b: dict[str, dict[str, str]]
) -> tuple[Pair, ...]:
    return tuple(Pair(f"{left}-{right}", a[left], b[right], y) for left, right, y in rows)


def _two_tables(read: Any) -> tuple[tuple[str, ...], dict[str, tuple[Pair, ...]]]:
    """Join the pair files of a DeepMatcher folder with its two tables."""
    tables = {
        side: {r["id"]: {k: v or "" for k, v in r.items() if k != "id"} for r in read(side)}
        for side in ("tableA", "tableB")
    }
    columns = tuple(next(iter(tables["tableA"].values())))
    splits = {
        s: _join(
            [(r["ltable_id"], r["rtable_id"], int(r["label"])) for r in read(s)],
            tables["tableA"],
            tables["tableB"],
        )
        for s in SPLITS
    }
    return columns, splits


def matchgpt_sample(test: tuple[Pair, ...]) -> tuple[Pair, ...]:
    """MatchGPT's test sample: at most 250 matches, then 1,000 non-matches, seed 42.

    The same rule as ``langres.data.peeters.regenerate_sample_rows``. It is repeated here
    because importing that module imports litellm, which reads ``.env`` files.
    """
    matches = [p for p in test if p.label]
    others = [p for p in test if not p.label]
    if len(matches) > 250:
        chosen = np.random.RandomState(42).choice(len(matches), size=250, replace=False)
        matches = [matches[i] for i in chosen]
    chosen = np.random.RandomState(42).choice(len(others), size=1000, replace=False)
    return tuple(matches + [others[i] for i in chosen])


def _load_vendored(key: str) -> Dataset:
    package = f"langres.data.datasets.{_VENDORED[key]}"
    columns, splits = _two_tables(lambda f: _bu.read_csv_rows(package, f"{f}.csv"))
    sample = matchgpt_sample(splits["test"])
    return Dataset(key, columns, splits["train"], splits["valid"], splits["test"], sample)


def _load_deepmatcher(key: str) -> Dataset:
    name = _DEEPMATCHER[key]

    def read(file: str) -> list[dict[str, str]]:
        path = fetch(_DEEPMATCHER_URL.format(name=name, file=file), f"{name}/{file}.csv")
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    columns, splits = _two_tables(read)
    return Dataset(key, columns, splits["train"], splits["valid"], splits["test"], splits["test"])


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _alnum(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def match_prompts(prompts: list[str], pairs: tuple[Pair, ...]) -> tuple[Pair, ...]:
    """Find the one pair behind each MatchGPT prompt, or fail.

    A MatchGPT record is brand (5 words), title (50), currency (50) and price (5). Letters
    and digits only are compared.
    """

    def key(record: dict[str, str]) -> str:
        cut = (("brand", 5), ("title", 50), ("priceCurrency", 50), ("price", 5))
        return "".join(_alnum(" ".join(record[c].split(" ")[:n])) for c, n in cut)

    index: dict[tuple[str, str], list[Pair]] = {}
    for pair in pairs:
        index.setdefault((key(pair.left), key(pair.right)), []).append(pair)
    found = []
    for prompt in prompts:
        left, right = re.split(r"Product 2: ", prompt, maxsplit=1)
        hits = index.get((_alnum(left.split("Product 1: ", 1)[1]), _alnum(right)), [])
        if len(hits) != 1:
            raise ValueError(f"a prompt matches {len(hits)} pairs, expected 1")
        found.append(hits[0])
    if len({p.pair_id for p in found}) != len(found):
        raise ValueError("two prompts match the same pair")
    return tuple(found)


def _load_wdc() -> Dataset:
    archive = zipfile.ZipFile(fetch(_WDC_URL, "wdc_80pair.zip"))

    def read(part: str) -> tuple[Pair, ...]:
        rows = [
            json.loads(line)
            for line in gzip.decompress(archive.read(_WDC_FILE.format(part=part))).splitlines()
        ]
        return tuple(
            Pair(
                str(r["pair_id"]),
                {c: _text(r[f"{c}_left"]) for c in _WDC_COLUMNS},
                {c: _text(r[f"{c}_right"]) for c in _WDC_COLUMNS},
                int(r["label"]),
            )
            for r in rows
        )

    test = read("gs")
    answers = zipfile.ZipFile(fetch(_MATCHGPT_URL, "matchgpt_answers.zip"))
    prompts = [json.loads(line)["prompt"] for line in answers.read(_MATCHGPT_WDC).splitlines()]
    return Dataset(
        "WDC",
        _WDC_COLUMNS,
        read("train_small"),
        read("valid_small"),
        test,
        match_prompts(prompts, test),
    )


@cache
def load(key: str) -> Dataset:
    """Load one dataset by its acronym in the paper."""
    if key == "WDC":
        return _load_wdc()
    return _load_vendored(key) if key in _VENDORED else _load_deepmatcher(key)


# --- langres candidates -------------------------------------------------------------


def input_columns(dataset: Dataset, *, keep_label_columns: bool = False) -> tuple[str, ...]:
    """The columns a matcher may read."""
    hidden = frozenset() if keep_label_columns else LABEL_COLUMNS.get(dataset.key, frozenset())
    return tuple(c for c in dataset.columns if c not in hidden)


def to_candidates(
    pairs: tuple[Pair, ...], columns: tuple[str, ...], key: str
) -> list[LabeledCandidate]:
    """Turn pairs into labelled langres candidates that carry a comparison vector."""
    fields: dict[str, Any] = {c: (str | None, None) for c in columns}
    schema: type[BaseModel] = create_model(f"AnyMatch{key}", id=(str, ...), **fields)
    comparator: StringComparator[BaseModel] = StringComparator.from_schema(schema)
    out: list[LabeledCandidate] = []
    for p in pairs:
        left, right = (
            schema(id=f"{p.pair_id}:{side}", **{c: record[c] or None for c in columns})
            for side, record in (("l", p.left), ("r", p.right))
        )
        out.append(
            (
                ERCandidate[Any](
                    left=left,
                    right=right,
                    blocker_name="fixed_split",
                    comparison=comparator.compare(left, right),
                ),
                bool(p.label),
            )
        )
    return out
