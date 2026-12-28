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
from langres.core.matchers import sequence_classifier
from langres.core.matchers.sequence_classifier import record_text
from langres.core.resolver import Resolver
from langres.curation.harvest import Correction, align_pairs
from langres.data import _benchmark_utils as _bu
from langres.data.mining import pairs_from_labels
from langres.training.anymatch import AnyMatch, anymatch_pairs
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


# --- the method: fit(method=AnyMatch()) ------------------------------------------------------

COLOURS = "red blue green black white pink grey brown".split()


class Shoe(BaseModel):
    id: str
    colour: str | None = None
    price: float | None = None


def shoes() -> tuple[list[dict[str, Any]], list[Correction]]:
    """Forty pairs of raw records without a common record; every second pair is a match."""
    records: list[dict[str, Any]] = []
    labels = []
    for i in range(40):
        other = COLOURS[(i if i % 2 == 0 else i + 3) % 8]
        records.append({"id": f"a{i}", "colour": COLOURS[i % 8], "price": 5, "note": "secret"})
        records.append({"id": f"b{i}", "colour": other, "price": 5.0, "note": "secret"})
        labels.append(Correction(left_id=f"a{i}", right_id=f"b{i}", label=i % 2 == 0))
    return records, labels


@pytest.fixture
def cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sequence_classifier, "_device", lambda torch: "cpu")
    monkeypatch.setattr(sequence_classifier, "EPOCHS", 2)


def test_fit_trains_on_the_labels_and_the_pipeline_can_be_saved(
    tiny_gpt2: str, cpu: None, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No candidate search runs, and training and use read the same text."""
    records, labels = shoes()
    model = Resolver.from_schema(Shoe, threshold=0.5)
    trained: list[tuple[str, ...]] = []
    build = module.anymatch_pairs

    def spy(*args: Any, **kwargs: Any) -> Any:
        train, valid = build(*args, **kwargs)
        reader = sequence_classifier.SequenceClassifierMatcher[Any]()
        pairs = [c for c, _ in [*train, *valid] if type(c.left) is Shoe]
        trained.extend((c.left.id, c.right.id, reader.pair_text(c)) for c in pairs)
        return train, valid

    monkeypatch.setattr(module, "anymatch_pairs", spy)
    monkeypatch.setattr(model.blocker, "stream", lambda *_: pytest.fail("searched"))
    assert model.fit(records, pairs=labels, split=0.2, method=AnyMatch(base=tiny_gpt2)) is model
    monkeypatch.undo()
    monkeypatch.setattr(sequence_classifier, "_device", lambda torch: "cpu")

    report = model.fit_report_
    assert report is not None and report.trained and report.coverage is None
    assert (report.n_train, report.n_valid) == (32, 8)
    assert report.metrics is not None
    assert report.trainable is not None and "AnyMatch" in report.trainable

    used = {
        frozenset({c.left.id, c.right.id}): model.module.pair_text(c)  # type: ignore[attr-defined]
        for c in model.candidates(records)
    }
    same_order = [(a, b, text) for a, b, text in trained if a.startswith("data:a")]
    assert len(same_order) == 32
    for a, b, text in same_order:
        assert used[frozenset({a.removeprefix("data:"), b.removeprefix("data:")})] == text
    assert not any("secret" in text for *_, text in trained)

    model.save(tmp_path)
    loaded = Resolver.load(tmp_path)
    assert [j.score for j in loaded.predict(records)] == pytest.approx(
        [j.score for j in model.predict(records)], abs=1e-6
    )


def test_fit_matcher_learns_from_several_datasets(tiny_gpt2: str, cpu: None) -> None:
    records, labels = shoes()
    hats = [{"id": r["id"], "shade": r["colour"]} for r in records]
    matcher = AnyMatch(base=tiny_gpt2).fit_matcher(
        {"shoes": (records, labels), "hats": (hats, labels)}
    )
    pairs = Resolver.from_schema(Shoe, matcher=matcher, threshold=0.5)
    assert all(j.score is not None for j in pairs.predict(records[:4]))


def test_the_settings_reach_the_matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}

    def fit(self: Any, candidates: Any, labels: Any, **kwargs: Any) -> None:
        calls.update(kwargs, base=self.base, n=len(labels))

    monkeypatch.setattr(sequence_classifier.SequenceClassifierMatcher, "fit", fit)
    AnyMatch(base="b", tracker="trackio").fit_matcher(
        {"p": dataset(20, 40)}, valid={"p": dataset(3, 3, "v")}, seed=7
    )
    assert (calls["base"], calls["tracker"], calls["seed"]) == ("b", "trackio", 7)
    assert len(calls["valid"]) == 6
    assert AnyMatch().describe() == "AnyMatch: train openai-community/gpt2 on labelled pairs"
