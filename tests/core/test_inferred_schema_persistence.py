"""A model that inferred its schema must load in a process that never saw the records.

Inside one process the inferred class is still registered, so only real new processes can
show whether the saved folder is enough. Each test here therefore saves in one process and
loads in another.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from langres.architectures import FuzzyString
from langres.core.blockers import AllPairsBlocker
from langres.core.inputs import _infer_schema, _inferred_schema_name, normalize_records
from langres.core.models import CompanySchema
from langres.core.registry import SchemaNotRegistered
from langres.core.resolver import ERModel
from langres.resources import FakeEmbedder
from langres.resources.retrieve import Retrieve, _validate_retrieve

# 1 and 2 are the same place. Numbers, None and a boolean are turned into text.
RECORDS: list[dict[str, Any]] = [
    {"id": 1, "name": "Moon Cafe", "seats": 40, "lat": 47.37, "open": True, "note": None},
    {"id": 2, "name": "Moon Cafe", "seats": 40, "lat": 47.37, "open": True, "note": None},
    {"id": 3, "name": "Sun Garage", "seats": 7, "lat": 12.5, "open": False, "note": "x"},
]
#: The same records with the keys in another order, and one field missing.
REORDERED = [{key: record[key] for key in reversed(record) if key != "note"} for record in RECORDS]

# Both processes run this. MODELS builds one model for each place that saves a schema.
SHARED = """
import json, sys
from langres.architectures import FuzzyString
from langres.architectures.retrieval import Retrieve
from langres.core.blockers import AllPairsBlocker, CompositeBlocker, KeyBlocker
from langres.core.clusterer import Clusterer
from langres.core.comparators import StringComparator
from langres.core.inputs import normalize_records
from langres.core.matchers.weighted_average import WeightedAverageMatcher
from langres.core.op import ThresholdSelect
from langres.core.op_adapters import BlockerSource, ClustererStage, ComparatorScore, MatcherScore
from langres.core.registry import register
from langres.core.resolver import ERModel
from langres.curation.anchor_store import AnchorStore
from langres.resources import FakeEmbedder

@register("test_inferred_schema_embedder")
class SavedEmbedder(FakeEmbedder):
    type_name = "test_inferred_schema_embedder"
    config = {}
    @classmethod
    def from_config(cls, config):
        return cls()

def model_with(blocker, schema):
    comparator = StringComparator.from_schema(schema)
    return ERModel(
        blocker=blocker,
        comparator=comparator,
        matcher=WeightedAverageMatcher(comparator.feature_specs),
        clusterer=Clusterer(threshold=0.8),
    )

def vector(schema):
    from langres.core.blockers import VectorBlocker
    from langres.core.embeddings import FakeEmbedder as TextEmbedder
    from langres.core.indexes import FAISSIndex
    index = FAISSIndex(embedder=TextEmbedder(embedding_dim=8))
    return VectorBlocker(schema=schema, vector_index=index, text_field="name", k_neighbors=2)

def chain(schema):
    comparator = StringComparator.from_schema(schema)
    return ERModel.from_topology(ops=[
        BlockerSource(AllPairsBlocker(schema=schema)),
        ComparatorScore(comparator),
        MatcherScore(WeightedAverageMatcher(comparator.feature_specs), out_space="heuristic"),
        ThresholdSelect(0.8),
        ClustererStage(Clusterer(threshold=0.0)),
    ])

MODELS = {
    "all_pairs": lambda schema: FuzzyString(threshold=0.8),
    "key": lambda schema: model_with(KeyBlocker(schema=schema, key_field="name"), schema),
    "vector": lambda schema: model_with(vector(schema), schema),
    "composite": lambda schema: model_with(CompositeBlocker(
        [AllPairsBlocker(schema=schema), KeyBlocker(schema=schema, key_field="name")],
        op="union"), schema),
    "chain": chain,
    "retrieve": lambda schema: Retrieve(embedder=SavedEmbedder(), threshold=0.99),
}
path, kind, records = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
"""

SAVE = (
    SHARED
    + """
model = MODELS[kind](normalize_records(records)[0])
clusters = model.dedupe(records)
model.save(path)
print(json.dumps(sorted(sorted(c) for c in clusters)))
"""
)

LOAD = (
    SHARED
    + """
model = ERModel.load(path)
found = {
    "schema": model.schema.__name__ if model.schema else None,
    "dedupe": sorted(sorted(c) for c in model.dedupe(records)),
    "resolve": sorted(sorted(c) for c in model.resolve(records)),
    "compare": model.compare(records[0], records[1]).match,
}
if kind in ("all_pairs", "key", "vector"):
    found["predict"] = max(j.score for j in model.predict(records))
if kind in ("all_pairs", "key"):
    store = AnchorStore.build(model, records)
    found["assign"] = store.assign({**records[0], "id": 9}).type
model.save(path + "-again")
print(json.dumps(found))
"""
)

ASSIGN = (
    SHARED
    + """
print(json.dumps(AnchorStore.load(path).assign({**records[0], "id": 9}).type))
"""
)


def run(
    script: str, path: Path, kind: str, records: list[dict[str, Any]]
) -> subprocess.CompletedProcess[str]:
    source = str(Path(__file__).parents[2] / "src")
    python_path = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-c", script, str(path), kind, json.dumps(records)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": python_path},
    )


def output(done: subprocess.CompletedProcess[str]) -> Any:
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize("kind", ["all_pairs", "key", "vector", "composite", "chain", "retrieve"])
def test_a_new_process_loads_and_uses_the_model(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "model"
    assert output(run(SAVE, path, kind, RECORDS)) == [["1", "2"]]

    found = output(run(LOAD, path, kind, REORDERED))

    assert found["dedupe"] == found["resolve"] == [["1", "2"]]
    assert found["compare"] is True
    assert found.get("predict", 1.0) == pytest.approx(1.0)
    assert found.get("assign", "link") == "link"
    if kind != "composite":  # a composite blocker names no schema of its own
        assert found["schema"] == normalize_records(RECORDS)[0].__name__
    first, again = (
        json.loads((p / "resolver.json").read_text()) for p in (path, tmp_path / "model-again")
    )
    assert again == first


def test_a_new_process_loads_an_anchor_store(tmp_path: Path) -> None:
    model = FuzzyString(threshold=0.8)
    model.dedupe(RECORDS)
    model.build_anchor_store(RECORDS).save(tmp_path / "store")
    assert output(run(ASSIGN, tmp_path / "store", "all_pairs", RECORDS)) == "link"


HUB_LOAD = """
import json, sys
from langres.architectures import FuzzyString
model = FuzzyString.from_pretrained(sys.argv[1])
print(json.dumps(sorted(sorted(c) for c in model.dedupe(json.loads(sys.argv[3])))))
"""


def test_a_new_process_loads_a_pretrained_bundle(tmp_path: Path) -> None:
    """Column names like these are data, not prompts or credentials in the config."""
    records = [{**record, "prompt": "x", "api_key": "x"} for record in RECORDS]
    model = FuzzyString(threshold=0.8)
    model.dedupe(records)
    model.save_pretrained(tmp_path / "bundle")
    assert output(run(HUB_LOAD, tmp_path / "bundle", "", records)) == [["1", "2"]]


@pytest.mark.parametrize(
    "field",
    [
        "first name",
        "model_name",
        "copy",
        "schema",
        "json",
        "model_fields",
        "class",
        "a|b",
        "Ünï",
        "",
        "__base__",
        "_private",
        "model_config",
        "model_dump",
    ],
)
def test_odd_field_names_load_as_they_were_inferred(tmp_path: Path, field: str) -> None:
    """A name either fails when it is first inferred, or it also loads."""
    records = [{"id": "1", "name": "Moon", field: "x"}, {"id": "2", "name": "Moon", field: "x"}]
    saved = run(SAVE, tmp_path / "model", "all_pairs", records)
    if saved.returncode != 0:
        assert not (tmp_path / "model").exists()
        with pytest.raises(Exception):  # noqa: B017 - pydantic decides which error
            FuzzyString().dedupe(records)
        return
    assert output(run(LOAD, tmp_path / "model", "all_pairs", records))["dedupe"] == [["1", "2"]]


# --- What is written, and what is refused -------------------------------------------


def test_a_schema_from_the_caller_is_saved_as_before() -> None:
    assert AllPairsBlocker(schema=CompanySchema).config == {"schema_type_name": "CompanySchema"}
    config = Retrieve(FakeEmbedder(), schema=CompanySchema).config
    assert list(config) == ["schema_name", "k", "text_field", "source_field"]
    assert _validate_retrieve(config) == config


def test_a_class_built_on_an_inferred_schema_is_the_callers_own() -> None:
    class Shop(_infer_schema(frozenset({"name"}))):  # type: ignore[misc]
        """Rebuilding this from field names would lose what the caller added."""

    assert AllPairsBlocker(schema=Shop).config == {"schema_type_name": "Shop"}


def test_loading_reuses_the_class_of_this_process() -> None:
    schema = _infer_schema(frozenset({"name", "city"}))
    config = AllPairsBlocker(schema=schema).config
    assert config == {"schema_type_name": schema.__name__, "schema_fields": ["city", "name"]}
    assert AllPairsBlocker.from_config(config).schema is schema


@pytest.mark.parametrize(
    "fields",
    [["name", "city", "extra"], [], "name", {"name": 1}, [1], [["name"]]],
)
def test_field_names_that_do_not_match_the_saved_name_are_refused(fields: object) -> None:
    name = _inferred_schema_name(frozenset({"name", "city"}))
    with pytest.raises(ValueError, match=f"schema_fields.*{name}"):
        AllPairsBlocker.from_config({"schema_type_name": name, "schema_fields": fields})


def test_id_is_refused_as_a_saved_field() -> None:
    """Langres never saves it, and rebuilding with it would make the id optional."""
    name = _inferred_schema_name(frozenset({"id", "name"}))
    with pytest.raises(ValueError, match="schema_fields"):
        AllPairsBlocker.from_config({"schema_type_name": name, "schema_fields": ["id", "name"]})


def test_field_names_cannot_replace_a_schema_of_the_caller() -> None:
    config: dict[str, object] = {"schema_type_name": "CompanySchema", "schema_fields": ["name"]}
    with pytest.raises(ValueError, match="schema_fields"):
        AllPairsBlocker.from_config(config)


def test_two_field_sets_with_the_same_name_are_refused() -> None:
    AllPairsBlocker(schema=_infer_schema(frozenset({"left", "right"})))
    fields = ["left|right"]
    config: dict[str, object] = {
        "schema_type_name": _inferred_schema_name(frozenset(fields)),
        "schema_fields": fields,
    }
    with pytest.raises(ValueError, match="already registered to a different class"):
        AllPairsBlocker.from_config(config)


def test_a_model_saved_without_field_names_says_to_save_it_again(tmp_path: Path) -> None:
    """Older versions saved only the name, which a new process cannot turn into fields."""
    model = FuzzyString()
    model.dedupe(RECORDS)
    model.save(tmp_path / "model")
    file = tmp_path / "model" / "resolver.json"
    manifest = json.loads(file.read_text())
    del manifest["components"][0]["config"]["schema_fields"]
    file.write_text(json.dumps(manifest))
    assert ERModel.load(tmp_path / "model").dedupe(RECORDS)  # known in this process

    done = run(LOAD, tmp_path / "model", "all_pairs", RECORDS)
    assert "SchemaNotRegistered" in done.stderr
    assert "save it again" in done.stderr


def test_an_unknown_schema_of_the_caller_says_how_to_register_it() -> None:
    with pytest.raises(SchemaNotRegistered, match="import the module that defines it"):
        AllPairsBlocker.from_config({"schema_type_name": "NobodysSchema"})
