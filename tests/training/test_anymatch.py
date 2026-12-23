"""Tests for the AnyMatch training set (:mod:`langres.training.anymatch`)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Any

import pytest
from pydantic import BaseModel, create_model

import langres.training.anymatch as module
from langres.core.matchers.sequence_classifier import record_text
from langres.curation.harvest import Correction, align_pairs
from langres.data import _benchmark_utils as _bu
from langres.data.mining import pairs_from_labels
from langres.training.anymatch import anymatch_pairs
from langres.training.finetune import LabeledCandidate


class Product(BaseModel):
    id: str
    title: str | None = None
    brand: str | None = None


def dataset(n_match: int, n_other: int, word: str = "thing") -> tuple[list[Any], list[Correction]]:
    """``a<i>`` and ``b<i>``: the same title for a match, another one otherwise."""
    records: list[Any] = []
    labels = []
    for i in range(n_match + n_other):
        same = i < n_match
        records.append(Product(id=f"a{i}", title=f"{word} number {i}", brand="X"))
        records.append(Product(id=f"b{i}", title=f"{word} number {i if same else -i}", brand="X"))
        labels.append(Correction(left_id=f"a{i}", right_id=f"b{i}", label=same))
    return records, labels


def record_pairs(pairs: list[LabeledCandidate]) -> list[LabeledCandidate]:
    return [(c, y) for c, y in pairs if type(c.left) is Product]


def key(candidate: Any) -> frozenset[str]:
    return frozenset({candidate.left.id, candidate.right.id})


def test_small_datasets_are_used_whole_and_flipped() -> None:
    train, valid = anymatch_pairs({"p": dataset(20, 40)})
    assert [sum(y for _, y in valid), len(valid)] == [2, 6]
    records = record_pairs(train)
    assert len(records) == 2 * 54
    forward, flipped = records[:54], records[54:]
    assert [(c.right.id, c.left.id, y) for c, y in forward] == [
        (c.left.id, c.right.id, y) for c, y in flipped
    ]


def test_large_datasets_are_cut_to_the_paper_s_numbers() -> None:
    train, _ = anymatch_pairs({"p": dataset(600, 1500)})
    assert Counter(y for _, y in record_pairs(train)) == {True: 800, False: 1600}
    values = Counter(
        (name, y)
        for c, y in train
        if type(c.left) is not Product
        for name in type(c.left).model_fields
        if name != "id"
    )
    assert sum(n for (name, _), n in values.items() if name == "title") == 600
    assert sum(n for (name, _), n in values.items() if name == "brand") == 600


def test_nothing_of_the_pairs_set_aside_is_trained_on() -> None:
    """Not the pair, its flip or its single values."""
    train, valid = anymatch_pairs({"p": dataset(20, 40), "q": dataset(20, 40, "other")})
    assert not {key(c) for c, _ in train} & {key(c) for c, _ in valid}
    assert all(type(c.left) is Product for c, _ in valid)


def test_labels_set_aside_do_not_reach_the_miners(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[LabeledCandidate] = []
    mine = module.mine_misclassified_pairs

    def spy(pairs: Any, **kwargs: Any) -> list[LabeledCandidate]:
        seen.extend(pairs)
        return mine(pairs, **kwargs)

    monkeypatch.setattr(module, "mine_misclassified_pairs", spy)
    _, valid = anymatch_pairs({"p": dataset(600, 1500)})
    assert len(seen) == 1890
    assert not {key(c) for c, _ in seen} & {key(c) for c, _ in valid}


def test_given_valid_pairs_are_used_and_nothing_is_set_aside() -> None:
    train, valid = anymatch_pairs(
        {"p": dataset(20, 40)}, valid={"p": dataset(3, 3, "v"), "q": dataset(2, 2, "w")}
    )
    assert len(record_pairs(train)) == 120
    assert [c.left.id for c, _ in valid][:1] == ["p:a0"]
    assert len(valid) == 10


def test_equal_ids_in_two_datasets_are_two_records() -> None:
    train, valid = anymatch_pairs({"p": dataset(20, 40), "q": dataset(20, 40, "other")})
    ids = {c.left.id for c, _ in [*train, *valid]}
    assert {i.split(":")[0] for i in ids} == {"p", "q"}


def test_the_dataset_name_and_not_the_class_decides_the_sample() -> None:
    records, labels = dataset(600, 1500)

    class Renamed(Product):
        pass

    renamed = [Renamed(**r.model_dump()) for r in records]

    def texts(name: str, some: list[Any]) -> list[tuple[str, str, bool]]:
        train, _ = anymatch_pairs({name: (some, labels)}, seed=1)
        return [(record_text(c.left), record_text(c.right), y) for c, y in train]

    assert texts("p", records) == texts("p", renamed)
    assert texts("p", records) != texts("other name", records)


def test_seed_changes_the_sample() -> None:
    data = {"p": dataset(600, 1500)}
    assert anymatch_pairs(data, seed=1) == anymatch_pairs(data, seed=1)
    assert anymatch_pairs(data, seed=1) != anymatch_pairs(data, seed=2)


def test_aligned_candidates_and_records_give_the_same_pairs() -> None:
    records, labels = dataset(20, 40)
    split = align_pairs([c for c, _ in pairs_from_labels(records, labels)], labels).train
    assert anymatch_pairs({"p": split}) == anymatch_pairs({"p": (records, labels)})


@pytest.mark.parametrize(
    ("matches", "others", "said"), [(9, 0, "only matches"), (0, 9, "only non-")]
)
def test_one_kind_of_label_is_an_error_with_the_dataset_name(
    matches: int, others: int, said: str
) -> None:
    with pytest.raises(ValueError, match=f"dataset 'customers': {said}"):
        anymatch_pairs({"p": dataset(20, 40), "customers": dataset(matches, others)})


def test_an_unknown_id_is_an_error_with_the_dataset_name() -> None:
    records, labels = dataset(5, 5)
    with pytest.raises(ValueError, match="dataset 'customers': .*'b9'"):
        anymatch_pairs({"customers": (records[:-1], labels)})


def test_nothing_to_set_aside_is_an_error_that_names_the_way_out() -> None:
    with pytest.raises(ValueError, match="early stopping.*valid="):
        anymatch_pairs({"p": dataset(1, 1)})


def test_a_dataset_with_one_match_is_fine_next_to_others() -> None:
    train, valid = anymatch_pairs({"p": dataset(20, 40), "q": dataset(1, 20)})
    assert sum(y for c, y in record_pairs(train) if c.left.id.startswith("q:")) == 2  # and its flip
    assert not any(y for c, y in valid if c.left.id.startswith("q:"))


def _shipped(folder: str) -> tuple[list[Any], list[Correction]]:
    """The original tables, shuffled, and the train labels of a dataset that ships with langres."""
    package = f"langres.data.datasets.{folder}"
    rows = [
        (side + r.pop("id"), r)
        for side, file in (("a", "tableA.csv"), ("b", "tableB.csv"))
        for r in _bu.read_csv_rows(package, file)
    ]
    fields: dict[str, Any] = {name: (str | None, None) for name in rows[0][1]}
    schema = create_model("Row", id=(str, ...), **fields)
    records = [schema(id=i, **r) for i, r in rows]
    random.Random(7).shuffle(records)
    labels = [
        Correction(
            left_id="a" + r["ltable_id"], right_id="b" + r["rtable_id"], label=r["label"] == "1"
        )
        for r in _bu.read_csv_rows(package, "train.csv")
    ]
    return records, labels


def test_same_texts_as_the_separate_research_implementation() -> None:
    """The hashes were made by the script that replicated the paper, not by this code.

    Matches are left out: which ones are hard depends on the version of scikit-learn.
    """
    sources = {"ABT": _shipped("abt_buy"), "AMGO": _shipped("amazon_google")}
    train, _ = anymatch_pairs(sources, valid={"any": dataset(2, 2)}, seed=1)

    def text_hash(pairs: list[LabeledCandidate]) -> str:
        rows = [[record_text(c.left), record_text(c.right), int(y)] for c, y in pairs]
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()

    records = [(c, y) for c, y in train if type(c.left).__name__ == "Row"]
    values = [(c, y) for c, y in train if type(c.left).__name__ != "Row"]
    assert (len(records), len(values)) == (4800, 2622)
    assert text_hash([(c, y) for c, y in records if not y]) == (
        "651663c561dec0fc6f768d8844c17c89630d18b86e8036e0a6bd02b76805e03a"
    )
    assert text_hash(values) == "19e5d4a9f1f3288aab9d71ecc45495f1dfd4d91e649bc73114bb02ffa63619c4"
