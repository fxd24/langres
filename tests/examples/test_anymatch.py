"""Tests for the parts of the AnyMatch reproduction that need no GPU and no download."""

from __future__ import annotations

import csv
from collections import Counter
from importlib import resources
from typing import Any

import pytest

from examples.research.anymatch.data import (
    Dataset,
    Pair,
    input_columns,
    load,
    match_prompts,
    to_candidates,
)
from examples.research.anymatch.prompt import render_pair, serialize_record
from examples.research.anymatch.recipe import VARIANTS, Variant, attribute_level, record_level

COLUMNS = ("title", "price")
SMALL = Variant(record_pairs=30, attribute_pairs=10)


def _labeled(n_matches: int, n_others: int) -> Any:
    """Matches with an odd number are easy (same title), those with an even one are hard."""
    pairs = []
    for i in range(n_matches + n_others):
        y = int(i < n_matches)
        right = f"item {i}" if y and i % 2 else f"thing {i + 500}"
        left_record = {"title": f"item {i}", "price": ""}
        pairs.append(Pair(str(i), left_record, {"title": right, "price": "1"}, y))
    return to_candidates(tuple(pairs), COLUMNS, "T")


def test_text_is_the_format_of_the_paper() -> None:
    left = serialize_record(["6PM In New York", "", None])
    assert left == "COL 6PM In New York , COL N/A , COL N/A"
    assert render_pair(left, serialize_record(["x"])) == (
        "Record A is <p>COL 6PM In New York , COL N/A , COL N/A </p>. "
        "Record B is <p>COL x </p>. "
        "Given the attributes of the two records, are they the same?"
    )


def test_record_level_takes_two_non_matches_per_match_and_flips() -> None:
    examples = record_level(_labeled(40, 100), COLUMNS, source="T", variant=SMALL, seed=1)
    assert Counter(e.label for e in examples) == {1: 20, 0: 40}
    assert Counter((e.left, e.right) for e in examples) == Counter(
        (e.right, e.left) for e in examples
    )


def test_mining_takes_fewer_easy_matches_than_a_random_choice() -> None:
    def easy(variant: Variant) -> int:
        chosen = record_level(_labeled(40, 100), COLUMNS, source="T", variant=variant, seed=1)
        return sum(e.label and "thing" not in e.left + e.right for e in chosen)

    assert easy(SMALL) < easy(Variant(mine=False, record_pairs=30))


def test_a_small_dataset_is_used_whole() -> None:
    examples = record_level(_labeled(5, 20), COLUMNS, source="T", variant=SMALL, seed=1)
    assert Counter(e.label for e in examples) == {1: 10, 0: 40}


def test_no_flip_keeps_each_pair_once() -> None:
    examples = record_level(
        _labeled(5, 20), COLUMNS, source="T", variant=VARIANTS["no_flip"], seed=1
    )
    assert len(examples) == 25


def test_attribute_level_is_balanced_capped_and_skips_missing_values() -> None:
    datasets = {"T": (_labeled(4, 20), COLUMNS)}
    examples = attribute_level(datasets, cap=100, seed=1)
    assert Counter(e.label for e in examples) == {1: 4, 0: 4}
    assert {e.level for e in examples} == {"attribute:title"}  # price is empty on the left
    assert len(attribute_level(datasets, cap=6, seed=1)) == 6


def test_attribute_level_groups_a_column_over_datasets() -> None:
    datasets = {"S": (_labeled(3, 9), COLUMNS), "T": (_labeled(4, 9), COLUMNS)}
    assert Counter(e.label for e in attribute_level(datasets, cap=100, seed=1)) == {1: 7, 0: 7}


def test_the_label_column_of_fodors_zagats_is_hidden() -> None:
    data = Dataset("FOZA", ("name", "class"), (), (), (), ())
    assert input_columns(data) == ("name",)
    assert input_columns(data, keep_label_columns=True) == ("name", "class")


@pytest.mark.parametrize(("key", "package"), [("ABT", "abt_buy"), ("AMGO", "amazon_google")])
def test_matchgpt_sample_equals_the_committed_one(key: str, package: str) -> None:
    folder = resources.files(f"langres.data.datasets.{package}")
    text = folder.joinpath("peeters_sampled_test.csv").read_text(encoding="utf-8")
    committed = [
        (f"{r['ltable_id']}-{r['rtable_id']}", int(r["label"]))
        for r in csv.DictReader(text.splitlines())
    ]
    # A single boolean, so that a failure does not print test pairs.
    same = [(p.pair_id, p.label) for p in load(key).paper_test] == committed
    assert same


def test_match_prompts_finds_the_pair_or_fails() -> None:
    def record(title: str) -> dict[str, str]:
        return {"brand": "", "title": title, "priceCurrency": "", "price": "5"}

    pairs = (Pair("1", record("a b"), record("c"), 1), Pair("2", record("a b"), record("d"), 0))
    assert match_prompts(["Q\nProduct 1: 'a b 5' Product 2: 'd 5'"], pairs) == (pairs[1],)
    with pytest.raises(ValueError, match="matches 0 pairs"):
        match_prompts(["Q\nProduct 1: 'a b 5' Product 2: 'e 5'"], pairs)
