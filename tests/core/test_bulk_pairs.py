"""The bulk path of ``resolve``/``dedupe`` must be invisible except for its speed.

Two questions: does it give exactly what the ordinary path gives, and is it used only
where that is guaranteed? The second is answered by counting ``PairRow`` constructions
(one per pair that gets built), never by timing.
"""

import json
import math
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import BaseModel, create_model, field_validator

import langres.core.pairs as pairs_module
from langres.architectures import FuzzyString
from langres.core import _bulk_pairs
from langres.core.blockers import AllPairsBlocker
from langres.core.clusterer import Clusterer
from langres.core.clusterers import CorrelationClusterer
from langres.core.comparators import StringComparator
from langres.core.feature import FeatureSpec
from langres.core.matchers.weighted_average import WeightedAverageMatcher
from langres.core.op import ThresholdSelect
from langres.core.resolver import ERModel
from langres.core.spend import BudgetExceeded, UnknownSpendError


class Person(BaseModel):
    id: str
    name: str | None = None
    city: str | None = None


#: Ten people, 45 pairs; only 0 and 1 are alike.
PEOPLE = [
    {"id": str(i), "name": name, "city": city}
    for i, (name, city) in enumerate(
        [
            ("Alice Smith", "Bern"),
            ("Alice Smyth", "Bern"),
            ("Bob Jones", "Oslo"),
            ("Xu Qi", "Lima"),
            ("Pim Vvv", "Kyiv"),
            ("Greta Moor", "Turin"),
            ("Zed", "Quito"),
            ("Hank Will", "Fez"),
            ("Lulu Dunn", "Accra"),
            ("Otto Beck", "Pune"),
        ]
    )
]
ALL_PAIRS = 45


def make_model(
    schema: type[BaseModel] = Person,
    *,
    weights: dict[str, float] | None = None,
    algorithm: Any = "token_sort_ratio",
    clusterer: Clusterer | None = None,
    extra_features: list[FeatureSpec] | None = None,
    **slots: Any,
) -> ERModel:
    comparator: StringComparator[Any] = StringComparator.from_schema(
        schema, weights=weights, algorithm=algorithm, extra_features=extra_features
    )
    return ERModel(
        **{
            "blocker": AllPairsBlocker(schema=schema),
            "comparator": comparator,
            "matcher": WeightedAverageMatcher(comparator.feature_specs),
            "clusterer": clusterer or Clusterer(threshold=0.8),
            **slots,
        }
    )


@contextmanager
def ordinary_path() -> Iterator[None]:
    """Run with the bulk path switched off: the reference to compare against."""
    with patch("langres.core._model_run.bulk_source", return_value=None):
        yield


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Grows by one entry for each ``PairRow`` constructed."""
    calls: list[int] = []
    real = pairs_module.PairRow

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(pairs_module, "PairRow", counting)
    return calls


def outcome(run: Callable[[], Any]) -> tuple[Any, ...]:
    """What a caller can observe: clusters in order and metadata, or the error."""
    try:
        result = run()
    except Exception as exc:
        return (type(exc), str(exc))
    metadata = ("architecture", "backbone", "score_type", "threshold")
    return (list(result), *(getattr(result, name, None) for name in metadata))


# ---------------------------------------------------------------------------
# Same results
# ---------------------------------------------------------------------------

_WORDS = [
    "acme", "Acme", "corp", "müller", "MÜLLER", "straße", "東京", "tokyo", "O'Neil",
    "e\u0301", "é", "🙂", "a", " ", "\t", "12", "0", "nan", "--", "\ud800",
]  # fmt: skip


def _random_text(rng: random.Random) -> str | None:
    if rng.random() < 0.25:
        return rng.choice([None, ""])
    text = " ".join(rng.choice(_WORDS) for _ in range(rng.randint(1, 4)))
    if rng.random() < 0.3:
        cut = rng.randrange(len(text))
        text = text[:cut] + text[cut + 1 :]
    return text


def _add_position(rng: random.Random, record: dict[str, Any]) -> None:
    """Often identical or a few metres apart; sometimes a pole or the date line."""
    latitude, longitude = rng.choice(
        [(47.37, 8.54), (47.37, 8.54), (90.0, 12.0), (-90.0, -70.0), (0.0, 180.0), (0.0, -180.0)]
    )
    if rng.random() < 0.6:
        latitude = max(-90.0, min(90.0, latitude + rng.gauss(0, 0.001)))
        longitude = max(-180.0, min(180.0, longitude + rng.gauss(0, 0.001)))
    write = rng.choice([float, str, lambda value: f" {value} "])
    record["lat"] = rng.choice([None, "", math.nan]) if rng.random() < 0.15 else write(latitude)
    if rng.random() < 0.9:
        record["lon"] = write(longitude)


def _geo(**values: Any) -> FeatureSpec:
    return FeatureSpec(
        **{
            "name": "distance",
            "kind": "geo",
            "latitude_field": "lat",
            "longitude_field": "lon",
            **values,
        }
    )


def _random_case(seed: int) -> tuple[Callable[[float], ERModel], list[dict[str, Any]], Any]:
    rng = random.Random(seed)
    names = [f"f{i}" for i in range(rng.randint(1, 5))]
    records: list[dict[str, Any]] = [
        {"id": f"r{i}", **{name: _random_text(rng) for name in names}}
        for i in range(rng.randint(2, 14))
    ]
    for record in records:
        if rng.random() < 0.2:
            record.pop(rng.choice(names), None)
    weights = {name: rng.choice([0.0, 0.0, 1.0, 1 / 3, rng.random(), 1e-9]) for name in names}
    if rng.random() < 0.3:
        # A lone feature sitting exactly on the evidence floor of 0.5.
        weights = dict.fromkeys(names, 0.0) | dict.fromkeys(names[:2], 1.0)
    cluster_type = rng.choice([Clusterer, CorrelationClusterer])
    extra = []
    if seed % 2:
        scale = rng.choice([1e-320, 1e-9, 1.0, 50.0, 100.0, 1e5, 1e12])
        extra = [_geo(weight=rng.choice([0.0, 0.5, 1.0, 1e-9]), scale_metres=scale)]
        for record in records:
            _add_position(rng, record)

    if rng.random() < 0.3:
        used = {name for record in records for name in record}
        inferred_weights = {k: v for k, v in weights.items() if k in used}

        def inferred(threshold: float) -> ERModel:
            return FuzzyString(
                threshold=threshold,
                weights=inferred_weights,
                clusterer=cluster_type(),
                extra_features=extra,
            )

        return inferred, records, rng

    fields: dict[str, Any] = {"id": (str, ...), **{name: (str | None, None) for name in names}}
    if extra:
        fields |= {"lat": (Any, None), "lon": (Any, None)}
    schema = create_model(f"BulkCase{seed}", **fields)
    algorithm = rng.choice(["ratio", "token_sort_ratio", "token_set_ratio"])

    def declared(threshold: float) -> ERModel:
        return make_model(
            schema,
            weights=weights,
            algorithm=algorithm,
            clusterer=cluster_type(threshold=threshold),
            extra_features=extra,
        )

    return declared, records, rng


@pytest.mark.parametrize("seed", range(100))
def test_random_cases_match_the_ordinary_path(seed: int) -> None:
    build, records, rng = _random_case(seed)
    try:
        scores = sorted({j.score for j in _all_judgements(build(0.5), records)})
    except Exception as exc:  # only if no field survives: both paths must then agree
        scores = [0.5]
        assert not isinstance(exc, AssertionError)

    cuts = [0.0, 1.0, 0.5]
    for score in rng.sample(scores, min(4, len(scores))):
        cuts += [score, math.nextafter(score, 2), math.nextafter(score, -1)]
        cuts += [score + 1e-7, score - 1e-7, score + 2e-6]
    for cut in cuts:
        cut = min(1.0, max(0.0, cut))
        with ordinary_path():
            expected = outcome(lambda: build(cut).dedupe(records))
            expected_rows = outcome_rows(build(cut), records, cut)
        assert outcome(lambda: build(cut).dedupe(records)) == expected
        assert outcome_rows(build(cut), records, cut) == expected_rows


def _all_judgements(model: ERModel, records: list[dict[str, Any]]) -> list[Any]:
    return model.predict(model._prepare(records))


def outcome_rows(model: ERModel, records: list[dict[str, Any]], cut: float) -> Any:
    """Every row above the cut in full: score, vector, provenance and order."""
    try:
        pairs, score_type = model._pairs_to_cluster(model._prepare(records))
    except Exception as exc:
        return (type(exc), str(exc))
    rows = ThresholdSelect(cut).forward(pairs).rows
    return score_type, [row.model_dump() for row in rows]


def test_blocks_cover_every_pair_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_bulk_pairs, "_BLOCK_PAIRS", 50)
    records = [{"id": str(i), "name": f"n{i % 7}", "city": "x"} for i in range(70)]
    model = make_model(clusterer=Clusterer(threshold=0.0))
    pairs, _ = model._pairs_to_cluster(records)
    seen = [(int(row.left_id), int(row.right_id)) for row in pairs.rows]
    assert seen == [(i, j) for i in range(70) for j in range(i + 1, 70)]


def test_resolve_matches_dedupe_and_handles_zero_and_one_record(built: list[int]) -> None:
    model = make_model()
    assert model.resolve(PEOPLE) == [{"0", "1"}]
    assert len(built) == 1
    for records in ([], PEOPLE[:1]):
        assert model.resolve(records) == []
        assert outcome(lambda: model.dedupe(records)) == ([], "ERModel", None, "none", None)


def test_score_type_is_reported_when_no_pair_survives(built: list[int]) -> None:
    result = FuzzyString(threshold=1.0).dedupe(PEOPLE)
    assert (list(result), result.score_type) == ([], "heuristic")
    assert built == []


def test_comparator_and_matcher_may_disagree_on_features(built: list[int]) -> None:
    """Unknown to the matcher means weight 0; listed twice counts once."""
    comparator: StringComparator[Any] = StringComparator(
        [FeatureSpec(name="name"), FeatureSpec(name="name"), FeatureSpec(name="city")]
    )
    matcher = WeightedAverageMatcher([FeatureSpec(name="name", weight=2.0)])
    model = make_model(comparator=comparator, matcher=matcher)
    with ordinary_path():
        expected = outcome(lambda: model.dedupe(PEOPLE))
    built.clear()
    assert outcome(lambda: model.dedupe(PEOPLE)) == expected
    assert len(built) == 1


def test_spec_changes_after_construction_are_seen(built: list[int]) -> None:
    model = make_model()
    model.module.feature_specs[0].weight = 0.0  # type: ignore[attr-defined]
    model.clusterer.threshold = 1.0
    assert model.resolve(PEOPLE) == [{"0", "1"}]  # same city, and only city counts
    assert len(built) == 1


# ---------------------------------------------------------------------------
# Distance
# ---------------------------------------------------------------------------


class Place(BaseModel):
    id: str
    name: str | None = None
    lat: float | str | None = None
    lon: float | str | None = None


#: Ten places called the same, 1.1 km apart, except that 0 and 1 are 11 m apart.
PLACES = [
    {"id": str(i), "name": "Moon Cafe", "lat": 47.0001 if i == 1 else 47 + i / 100, "lon": 8.5}
    for i in range(10)
]


def test_the_bulk_path_is_taken_with_a_geo_feature(built: list[int]) -> None:
    model = make_model(Place, extra_features=[_geo()])
    assert model.resolve(PLACES) == [{"0", "1"}]
    assert len(built) == 1
    assert FuzzyString(threshold=0.8, extra_features=[_geo()]).dedupe(PLACES) == [{"0", "1"}]
    assert len(built) == 2


@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_a_bad_coordinate_raises_the_same_error_without_building_pairs(
    weight: float, built: list[int]
) -> None:
    """Two bad records: the one the ordinary path meets first must be named."""
    second = _geo(name="again", latitude_field="lon", longitude_field="lat")
    records = [dict(place) for place in PLACES]
    records[7]["lat"] = "north"
    records[4]["lon"] = 999
    model = make_model(Place, extra_features=[_geo(weight=weight), second])
    with ordinary_path():
        expected = outcome(lambda: model.resolve(records))
    assert expected[0] is ValueError
    assert "'lon' of record '4'" in expected[1]
    built.clear()
    assert outcome(lambda: model.resolve(records)) == expected
    assert built == []


def test_no_pair_means_no_coordinate_error(built: list[int]) -> None:
    model = make_model(Place, extra_features=[_geo()])
    assert model.resolve([]) == []
    assert model.resolve([{"id": "1", "lat": "north", "lon": 1}]) == []


def test_a_saved_model_keeps_its_geo_feature(tmp_path: Path, built: list[int]) -> None:
    spec = _geo(weight=2.0, scale_metres=250.0)
    model = FuzzyString(schema=Place, threshold=0.8, extra_features=[spec])
    assert model.extra_features == [spec]
    expected = outcome(lambda: model.dedupe(PLACES))
    model.save(tmp_path / "model")
    loaded = FuzzyString.load(tmp_path / "model")
    assert loaded.comparator is not None
    assert loaded.comparator.feature_specs == [FeatureSpec(name="name"), spec]
    built.clear()
    assert outcome(lambda: loaded.dedupe(PLACES)) == expected
    assert len(built) == 1


def test_a_text_only_model_is_saved_as_before(tmp_path: Path) -> None:
    make_model().save(tmp_path / "model")
    saved = json.loads((tmp_path / "model" / "resolver.json").read_text())
    text = [
        {"name": "name", "kind": "string", "weight": 1.0, "is_anchor": False},
        {"name": "city", "kind": "string", "weight": 1.0, "is_anchor": False},
    ]
    found = [
        component["config"]["feature_specs"]
        for component in _dicts(saved)
        if isinstance(component.get("config"), dict) and "feature_specs" in component["config"]
    ]
    assert found == [text, text]  # comparator and matcher


def _dicts(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from _dicts(item)


# ---------------------------------------------------------------------------
# Used where it should be
# ---------------------------------------------------------------------------


def test_the_bulk_path_is_taken(built: list[int]) -> None:
    assert list(FuzzyString(threshold=0.8).dedupe(PEOPLE)) == [{"0", "1"}]
    assert len(built) == 1

    built.clear()
    with ordinary_path():
        assert list(FuzzyString(threshold=0.8).dedupe(PEOPLE)) == [{"0", "1"}]
    assert len(built) == ALL_PAIRS


def test_predict_and_candidates_still_return_every_pair() -> None:
    model = make_model()
    assert len(model.predict(PEOPLE)) == ALL_PAIRS
    assert len(model.candidates(PEOPLE)) == ALL_PAIRS


# ---------------------------------------------------------------------------
# Not used anywhere else
# ---------------------------------------------------------------------------


class _Blocker(AllPairsBlocker[Any]):
    pass


class _Comparator(StringComparator[Any]):
    pass


class _Matcher(WeightedAverageMatcher[Any]):
    pass


class _Model(ERModel):
    def _scored_pairs(self, records: list[Any], *, log: Any = None) -> Any:
        return super()._scored_pairs(records, log=log)


def _specs(*weights: float) -> list[FeatureSpec]:
    return [
        FeatureSpec.model_construct(name=name, weight=weight)
        for name, weight in zip(("name", "city"), weights, strict=True)
    ]


def _patched(slot: str, method: str) -> ERModel:
    model = make_model()
    component = getattr(model, slot)
    setattr(component, method, getattr(component, method))
    return model


def _patched_model(step: str) -> ERModel:
    model = make_model()
    original = getattr(model, step)
    setattr(model, step, lambda *args, **kwargs: original(*args, **kwargs))
    return model


def _with_clusterer_threshold(threshold: Any) -> ERModel:
    model = make_model()
    model.clusterer.threshold = threshold
    return model


def _subclassed_model() -> ERModel:
    base = make_model()
    return _Model(
        blocker=base.blocker,
        comparator=base.comparator,
        matcher=base.module,
        clusterer=base.clusterer,
    )


class _Halve:
    """A stand-in calibrator."""

    method = "halve"

    def transform(self, scores: list[float]) -> list[float]:
        return [score / 2 for score in scores]


def _calibrated() -> ERModel:
    model = make_model()
    model.calibrator = _Halve()  # type: ignore[assignment]
    return model


_NOT_SHIPPED: dict[str, Callable[[], ERModel]] = {
    "blocker subclass": lambda: make_model(blocker=_Blocker(schema=Person)),
    "comparator subclass": lambda: make_model(comparator=_Comparator(_specs(1.0, 1.0))),
    "matcher subclass": lambda: make_model(matcher=_Matcher(_specs(1.0, 1.0))),
    "stream replaced": lambda: _patched("blocker", "stream"),
    "compare replaced": lambda: _patched("comparator", "compare"),
    "forward replaced": lambda: _patched("module", "forward"),
    "model subclass overrides a step": _subclassed_model,
    "model step replaced": lambda: _patched_model("_cluster"),
    "calibrator": _calibrated,
    "threshold above 1": lambda: _with_clusterer_threshold(1.5),
    "threshold below 0": lambda: _with_clusterer_threshold(-0.5),
    "threshold NaN": lambda: _with_clusterer_threshold(math.nan),
    "threshold missing": lambda: _with_clusterer_threshold(None),
    "infinite weight": lambda: make_model(matcher=WeightedAverageMatcher(_specs(math.inf, 1.0))),
    "negative weight": lambda: make_model(matcher=WeightedAverageMatcher(_specs(-1.0, 3.0))),
    "weight that could underflow": lambda: make_model(
        matcher=WeightedAverageMatcher(_specs(1e-300, 1.0))
    ),
}


@pytest.mark.parametrize("build", _NOT_SHIPPED.values(), ids=_NOT_SHIPPED.keys())
def test_anything_not_exactly_shipped_takes_the_ordinary_path(
    build: Callable[[], ERModel], built: list[int]
) -> None:
    actual = outcome(lambda: build().dedupe(PEOPLE))
    assert len(built) == ALL_PAIRS
    with ordinary_path():
        assert actual == outcome(lambda: build().dedupe(PEOPLE))


def test_an_unknown_algorithm_raises_as_before() -> None:
    model = make_model()
    model.comparator.algorithm = "nope"  # type: ignore[union-attr]
    with pytest.raises(KeyError, match="nope"):
        model.dedupe(PEOPLE)


def test_log_records_every_judgement(built: list[int], tmp_path: Path) -> None:
    path = tmp_path / "judgements.jsonl"
    make_model().dedupe(PEOPLE, log=path)
    assert len(built) == ALL_PAIRS
    assert len(path.read_text().splitlines()) == ALL_PAIRS


def test_an_explicit_chain_is_not_touched(built: list[int]) -> None:
    from langres.core.op_adapters import (
        BlockerSource,
        ClustererStage,
        ComparatorScore,
        MatcherScore,
    )

    base = make_model()
    assert base.comparator is not None
    model = ERModel.from_topology(
        ops=[
            BlockerSource(base.blocker),
            ComparatorScore(base.comparator),
            MatcherScore(base.module, out_space="heuristic"),
            ThresholdSelect(0.8),
            ClustererStage(Clusterer(threshold=0.0)),
        ]
    )
    assert model.resolve(PEOPLE) == [{"0", "1"}]
    assert len(built) == ALL_PAIRS


# ---------------------------------------------------------------------------
# Records the kernel cannot handle: every pair, one factory call per record
# ---------------------------------------------------------------------------


class Loose(BaseModel):
    id: Any = None
    name: Any = None
    city: Any = None


class ShortId(BaseModel):
    """Distinct records can end up with the same id."""

    id: str
    name: str | None = None
    city: str | None = None

    @field_validator("id")
    @classmethod
    def _first_character(cls, value: str) -> str:
        return value[0]


class _Text(str):
    pass


def _people_with(index: int, **changes: Any) -> list[dict[str, Any]]:
    return [{**person, **(changes if i == index else {})} for i, person in enumerate(PEOPLE)]


@pytest.mark.parametrize(
    ("factory", "records"),
    [
        pytest.param(lambda r: Loose(**r), _people_with(3, name=5), id="number"),
        pytest.param(lambda r: Loose(**r), _people_with(3, name=0), id="falsy number"),
        pytest.param(lambda r: Loose(**r), _people_with(3, name=math.nan), id="nan"),
        pytest.param(lambda r: Loose(**r), _people_with(3, name=["a", "b"]), id="list"),
        pytest.param(lambda r: Loose(**r), _people_with(3, name=_Text("a")), id="str subclass"),
        pytest.param(lambda r: Loose(**r), _people_with(3, id=7), id="id not a string"),
        pytest.param(lambda r: Loose(**r), _people_with(3, id="0"), id="duplicate id"),
        pytest.param(lambda r: ShortId(**r), _people_with(3, id="0x"), id="id made equal"),
        pytest.param(lambda r: dict(r), PEOPLE, id="dict"),
        pytest.param(lambda r: SimpleNamespace(**r), PEOPLE, id="not a model"),
    ],
)
def test_odd_records_behave_as_before(factory: Callable[[Any], Any], records: list[Any]) -> None:
    calls: list[Any] = []

    def counted(record: Any) -> Any:
        calls.append(record)
        return factory(record)

    model = make_model(blocker=AllPairsBlocker(schema_factory=counted))
    source = _bulk_pairs.bulk_source(
        model.blocker,
        model.comparator,
        model.module,
        threshold=0.8,
        monitor=model._spend_monitor,
    )
    assert source is not None
    assert source._columns([factory(record) for record in records]) is None

    actual = outcome(lambda: model.resolve(records))
    assert len(calls) == len(records)
    with ordinary_path():
        assert actual == outcome(lambda: model.resolve(records))


def test_the_factory_runs_once_per_record_in_order(built: list[int]) -> None:
    calls: list[str] = []

    def factory(record: dict[str, Any]) -> Person:
        calls.append(record["id"])
        return Person(**record)

    make_model(blocker=AllPairsBlocker(schema_factory=factory)).resolve(PEOPLE)
    assert calls == [person["id"] for person in PEOPLE]
    assert len(built) == 1


def test_duplicate_ids_raise_in_dedupe() -> None:
    with pytest.raises(ValueError, match="duplicate ids"):
        make_model().dedupe([*PEOPLE, PEOPLE[0]])


# ---------------------------------------------------------------------------
# Spend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threshold", [0.8, 1.0], ids=["a pair survives", "none survives"])
@pytest.mark.parametrize("error", [BudgetExceeded, UnknownSpendError])
def test_a_blocked_ledger_raises_before_comparing(
    error: type[Exception], threshold: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    def build() -> ERModel:
        model = make_model(clusterer=Clusterer(threshold=threshold))
        if error is BudgetExceeded:
            model._spend_monitor.add(100.0)
        else:
            model._spend_monitor.mark_unknown("a paid call had no price")
        return model

    with ordinary_path():
        expected = outcome(lambda: build().dedupe(PEOPLE))
    assert expected[0] is error

    monkeypatch.setattr(_bulk_pairs, "cdist", lambda *a, **k: pytest.fail("compared anyway"))
    assert outcome(lambda: build().dedupe(PEOPLE)) == expected


def test_a_bad_record_is_reported_before_a_blocked_ledger() -> None:
    model = make_model()
    model._spend_monitor.add(100.0)
    with pytest.raises(ValueError, match="valid string"):
        model.resolve(_people_with(3, name=["not", "text"]))
