"""A model that inferred its schema must treat every later call like the first one.

An inferred schema holds text only, so numbers, NaN and nested values need converting.
The first call always did that; these tests cover each way into the same model after it.
"""

import json
import math
import os
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from langres.architectures import FuzzyString
from langres.core.blockers.all_pairs import AllPairsBlocker
from langres.core.clusterer import Clusterer
from langres.core.comparators import StringComparator
from langres.core.inputs import normalize_records
from langres.core.matchers.weighted_average import WeightedAverageMatcher
from langres.core.op import ThresholdSelect
from langres.core.op_adapters import BlockerSource, ClustererStage, ComparatorScore, MatcherScore
from langres.core.resolver import ERModel
from langres.curation.assign_policy import AssignPolicy
from langres.curation.harvest import LabeledPair

#: Numbers, a missing value, NaN and a boolean. 1 and 2 are the same place.
RECORDS: list[dict[str, Any]] = [
    {"id": 1, "name": "Moon Cafe", "seats": 40, "lat": 47.37, "open": True, "note": None},
    {"id": 2, "name": "Moon Cafe", "seats": 40, "lat": 47.37, "open": True, "note": math.nan},
    {"id": 3, "name": "Sun Garage", "seats": 7, "lat": 12.5, "open": False, "note": math.nan},
    {"id": 4, "name": "River Bakery", "seats": 163, "lat": 88.1, "open": False, "note": "x"},
]
LABELS = [
    LabeledPair(left_id=left, right_id=right, score=None, label=label, source="correction")
    for left, right, label in (("1", "2", True), ("1", "3", False), ("3", "4", False))
]


def bound() -> FuzzyString:
    model = FuzzyString(threshold=0.8)
    model.dedupe(RECORDS)
    return model


def chain(schema: type[BaseModel]) -> ERModel:
    """The same pipeline as an explicit chain, which normalizes records elsewhere."""
    comparator: StringComparator[Any] = StringComparator.from_schema(schema)
    return ERModel.from_topology(
        ops=[
            BlockerSource(AllPairsBlocker(schema=schema)),
            ComparatorScore(comparator),
            MatcherScore(WeightedAverageMatcher(comparator.feature_specs), out_space="heuristic"),
            ThresholdSelect(0.8),
            ClustererStage(Clusterer(threshold=0.0)),
        ],
        replay_boundary=3,
    )


def inferred_chain() -> ERModel:
    return chain(normalize_records(RECORDS)[0])


@pytest.mark.parametrize("make", [bound, inferred_chain])
def test_every_way_into_a_bound_model_converts_values(make: Callable[[], ERModel]) -> None:
    model = make()
    first = FuzzyString(threshold=0.8)
    assert first.dedupe(RECORDS) == [{"1", "2"}]

    assert model.dedupe(RECORDS) == [{"1", "2"}]
    assert model.resolve(RECORDS) == [{"1", "2"}]
    assert model.compare(RECORDS[0], RECORDS[2]).score == pytest.approx(
        FuzzyString().compare(RECORDS[0], RECORDS[2]).score
    )
    executed = model.execute(RECORDS)
    assert executed.clusters == (frozenset({"1", "2"}),)
    store = {key: value.model_dump() for key, value in executed.pairs.store.items()}
    assert store["2"] == {
        "id": "2",
        "name": "Moon Cafe",
        "seats": "40",
        "lat": "47.37",
        "open": "True",
        "note": None,
    }


def test_predict_and_candidates_convert_values() -> None:
    model = bound()
    assert len(model.candidates(RECORDS)) == 6
    assert model.predict(RECORDS)[0].score == 1.0


@pytest.mark.parametrize("make", [bound, inferred_chain])
def test_fit_converts_values(make: Callable[[], ERModel]) -> None:
    model = make().fit(RECORDS, pairs=LABELS, derive_threshold=True)
    assert model.dedupe(RECORDS) == [{"1", "2"}]


def test_a_checkpoint_resumes_with_converted_values() -> None:
    names = {"cache_id": "c", "input_fingerprint": "f"}
    first = inferred_chain().execute(RECORDS, checkpoint_cache_id="c", input_fingerprint="f")
    assert first.checkpoint is not None
    resumed = inferred_chain().execute_from(first.checkpoint, **names)
    assert resumed.clusters == first.clusters


@pytest.mark.parametrize("policy", [None, AssignPolicy()])
def test_assign_converts_values(policy: AssignPolicy | None) -> None:
    clean = [{key: None if value != value else value for key, value in r.items()} for r in RECORDS]
    store = bound().build_anchor_store(clean, policy=policy)
    same = store.assign({**clean[0], "id": 9})
    assert (same.type, same.entity_id) == ("link", store.assignments["1"])
    assert store.assign({"id": 10, "name": "Zoo", "seats": 1, "lat": 0.5}).type == "new"


@pytest.mark.parametrize("make", [bound, inferred_chain])
def test_a_nested_value_raises_the_same_error_as_on_the_first_call(
    make: Callable[[], ERModel],
) -> None:
    records = [*RECORDS, {"id": 5, "name": ["Moon", "Cafe"]}]
    with pytest.raises(ValueError) as first:
        FuzzyString().dedupe(records)
    model = make()
    with pytest.raises(ValueError) as later:
        model.dedupe(records)
    assert str(later.value) == str(first.value)
    with pytest.raises(ValueError, match="nested list"):  # resolve skips the adapter
        model.resolve(records)


def test_fields_of_later_records_that_differ() -> None:
    """The first call fixes the fields: later ones are ignored, absent ones are missing."""
    model = bound()
    later = [{"id": i, "name": "Moon Cafe", "lat": 47.37, "colour": ["nested", i]} for i in (1, 2)]
    assert model.dedupe(later) == [{"1", "2"}]
    entity = model.execute(later).pairs.store["1"].model_dump()
    assert entity["lat"] == "47.37"
    assert entity["seats"] is None
    assert "colour" not in entity


def test_a_schema_from_the_caller_keeps_its_own_rules() -> None:
    class StrictShop(BaseModel):
        id: str
        name: str | None = None
        seats: str | None = None

    model = FuzzyString(schema=StrictShop)
    for call in (lambda: model.dedupe(RECORDS), lambda: model.resolve(RECORDS)):
        with pytest.raises(ValidationError, match="valid string"):
            call()
    _, normalized = normalize_records(RECORDS, StrictShop)
    assert normalized[0]["seats"] == 40


def test_text_records_give_the_same_results_on_every_call() -> None:
    rng = random.Random(0)
    for _ in range(30):
        records = [
            {
                "id": str(i),
                "name": rng.choice(["moon cafe", "moon café", "", "nan", "None", " 1 ", None]),
                "city": rng.choice(["Bern", "bern", None]),
            }
            for i in range(8)
        ]
        model = FuzzyString(threshold=0.8)
        first = model.dedupe(records)
        assert model.dedupe(records) == model.resolve(records) == first
        assert normalize_records(records, model.schema)[1] == normalize_records(records)[1]


# --- Save and load -----------------------------------------------------------------

LOAD = """
import json, sys
from langres.architectures import FuzzyString
path, first, records = sys.argv[1], sys.argv[2] == "first", json.loads(sys.argv[3])
if first:
    FuzzyString().dedupe(records)
model = FuzzyString.load(path)
print(json.dumps(sorted(sorted(c) for c in model.dedupe(records))))
"""


def test_after_save_and_load(tmp_path: Path) -> None:
    """A fresh process knows the schema only once it has inferred the same fields itself."""
    bound().save(tmp_path / "model")
    assert FuzzyString.load(tmp_path / "model").dedupe(RECORDS) == [{"1", "2"}]

    records = json.dumps([{**record, "note": None} for record in RECORDS])
    source = str(Path(__file__).parents[2] / "src")
    path = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))

    def load(order: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", LOAD, str(tmp_path / "model"), order, records],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHONPATH": path},
        )

    direct = load("direct")
    assert direct.returncode != 0
    assert "SchemaNotRegistered" in direct.stderr
    after_first = load("first")
    assert after_first.returncode == 0, after_first.stderr
    assert json.loads(after_first.stdout) == [["1", "2"]]
