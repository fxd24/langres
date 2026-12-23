"""Distance as a feature: the spec, the comparison and who may use it."""

import json
import math
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from langres.architectures import FuzzyString
from langres.core.comparators import StringComparator
from langres.core.feature import ComparisonLevel, FeatureSpec
from langres.core.geo import haversine_metres
from langres.core.matchers.weighted_average import WeightedAverageMatcher
from langres.core.method_registry import get_method
from langres.core.resolver import Resolver


class GeoPlace(BaseModel):
    id: str
    name: str | None = None
    lat: str | None = None
    lon: float | None = None


def geo(**values: Any) -> FeatureSpec:
    return FeatureSpec(
        **{
            "name": "distance",
            "kind": "geo",
            "latitude_field": "lat",
            "longitude_field": "lon",
            **values,
        }
    )


# --- The spec -----------------------------------------------------------------


def test_a_string_spec_serialises_exactly_as_before_geo_existed() -> None:
    spec = FeatureSpec(name="name", weight=0.6)
    old = '{"name":"name","kind":"string","weight":0.6,"is_anchor":false}'
    assert spec.model_dump_json() == old
    assert json.dumps(spec.model_dump(), separators=(",", ":")) == old
    assert FeatureSpec.model_validate_json(old) == spec


def test_a_geo_spec_round_trips() -> None:
    assert geo().scale_metres == 100.0
    spec = geo(weight=2.0, scale_metres=250.0)
    assert spec.model_dump() == {
        "name": "distance",
        "kind": "geo",
        "weight": 2.0,
        "is_anchor": False,
        "latitude_field": "lat",
        "longitude_field": "lon",
        "scale_metres": 250.0,
    }
    assert FeatureSpec.model_validate_json(spec.model_dump_json()) == spec


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"latitude_field": None}, "needs both"),
        ({"longitude_field": ""}, "needs both"),
        ({"longitude_field": "lat"}, "as both"),
        ({"scale_metres": 0}, "greater than 0"),
        ({"scale_metres": math.inf}, "finite"),
        ({"scale_metres": math.nan}, "finite|greater than 0"),
    ],
)
def test_invalid_geo_specs(values: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        geo(**values)


@pytest.mark.parametrize("field", ["latitude_field", "longitude_field", "scale_metres"])
def test_a_string_spec_rejects_geo_fields(field: str) -> None:
    with pytest.raises(ValidationError, match=f"{field}: only for kind='geo'"):
        FeatureSpec.model_validate({"name": "n", field: 5.0 if "scale" in field else "x"})


# --- The comparison -----------------------------------------------------------


def compare(left: Any, right: Any, **spec: Any) -> float | None:
    """The similarity of two (latitude, longitude) values, ``None`` if missing."""
    comparator: StringComparator[Any] = StringComparator([geo(**spec)])
    a, b = (
        SimpleNamespace(id=name, lat=lat, lon=lon)
        for name, (lat, lon) in (("a", left), ("b", right))
    )
    vector = comparator.compare(a, b)
    missing = vector.levels["distance"] is ComparisonLevel.MISSING
    assert missing == ("distance" not in vector.similarities)
    return vector.similarities.get("distance")


def test_similarity_falls_with_distance() -> None:
    metres = float(haversine_metres(47, 8, 47.001, 8))
    assert compare((47, 8), (47, 8)) == 1.0
    assert compare((47, 8), (47.001, 8)) == pytest.approx(math.exp(-metres / 100))
    assert compare((47, 8), (47.001, 8), scale_metres=metres) == pytest.approx(math.exp(-1))
    assert compare((0, 180), (0, -180)) == pytest.approx(1.0)
    assert compare((90, 5), (90, -120)) == pytest.approx(1.0)
    assert compare((47, 8), (-47, -172), scale_metres=1e-320) == 0.0


@pytest.mark.parametrize("value", [47, "47", " 47.0 ", Decimal("47"), "4.7e1"])
def test_numbers_and_numeric_text_are_read(value: Any) -> None:
    assert compare((value, 8), (47.0, "8")) == 1.0


@pytest.mark.parametrize("value", [None, "", "  ", math.nan, "nan"])
def test_missing_coordinates(value: Any) -> None:
    good = (47, 8)
    for bad in ((value, 8), (47, value)):
        assert compare(bad, good) is None
        assert compare(good, bad) is None


@pytest.mark.parametrize(
    "value", ["north", "47,3", math.inf, "-inf", 180.1, True, [1], 10**400], ids=repr
)
def test_invalid_coordinates_name_the_field_and_the_record(value: Any) -> None:
    with pytest.raises(ValueError, match="'lon' of record 'b' is .* -180 to 180"):
        compare((47, 8), (47, value))
    # Also when the pair would be missing anyway.
    with pytest.raises(ValueError, match="'lat' of record 'b' is .* -90 to 90"):
        compare((None, None), (value, None))


# --- from_schema --------------------------------------------------------------


def names(comparator: StringComparator[Any]) -> list[str]:
    return [spec.name for spec in comparator.feature_specs]


def test_coordinates_are_not_compared_as_text() -> None:
    assert names(StringComparator.from_schema(GeoPlace)) == ["name", "lat"]
    assert names(StringComparator.from_schema(GeoPlace, extra_features=[geo()])) == [
        "name",
        "distance",
    ]


def test_distance_alone_is_enough() -> None:
    comparator: StringComparator[Any] = StringComparator.from_schema(
        GeoPlace, exclude={"id", "name"}, extra_features=[geo()]
    )
    assert names(comparator) == ["distance"]


def test_an_extra_text_feature_is_allowed() -> None:
    extra = FeatureSpec(name="name", weight=3.0)
    comparator: StringComparator[Any] = StringComparator.from_schema(
        GeoPlace, exclude={"id", "name"}, extra_features=[extra]
    )
    assert comparator.feature_specs == [FeatureSpec(name="lat"), extra]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"extra_features": [geo(name="name")]}, "'name' has the same name"),
        ({"extra_features": [geo(), geo()]}, "'distance' has the same name"),
        ({"extra_features": [FeatureSpec(name="name")]}, "'name' has the same name"),
        ({"extra_features": [geo()], "weights": {"distance": 2.0}}, "set the weight on its"),
        ({"extra_features": [geo(latitude_field="latt")]}, "'latt', used by .* mean 'lat'"),
    ],
)
def test_from_schema_rejects(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StringComparator.from_schema(GeoPlace, **kwargs)
    with pytest.raises(ValueError, match=message):
        FuzzyString(schema=GeoPlace, **kwargs)


def test_a_direct_comparator_rejects_a_label_used_twice() -> None:
    with pytest.raises(ValueError, match="same name as another feature"):
        StringComparator([FeatureSpec(name="distance"), geo()])


# --- Who may use it -----------------------------------------------------------

RECORDS = [
    {"id": "1", "name": "Moon Cafe", "lat": "47.0", "lon": 8.0},
    {"id": "2", "name": "Moon Cafe", "lat": "47.0", "lon": 8.0},
    {"id": "3", "name": "Moon Cafe", "lat": "48.0", "lon": 8.0},
]


def test_resolver_from_schema_takes_extra_features() -> None:
    resolver = Resolver.from_schema(GeoPlace, extra_features=[geo()])
    assert resolver.resolve(RECORDS) == [{"1", "2"}]


def test_a_matcher_that_ignores_features_is_rejected() -> None:
    with pytest.raises(ValueError, match="no effect with matcher='prompt_llm'"):
        Resolver.from_schema(GeoPlace, extra_features=[geo()], matcher="prompt_llm", model="m")
    comparator: StringComparator[Any] = StringComparator.from_schema(GeoPlace)
    matcher = WeightedAverageMatcher[Any](comparator.feature_specs)
    assert Resolver.from_schema(GeoPlace, extra_features=[geo()], matcher=matcher).module is matcher


def test_rapidfuzz_rejects_distance_instead_of_comparing_the_label() -> None:
    comparator: StringComparator[Any] = StringComparator.from_schema(
        GeoPlace, extra_features=[geo()]
    )
    with pytest.raises(ValueError, match="cannot use the geo feature 'distance'"):
        get_method("rapidfuzz").build(GeoPlace, comparator=comparator)


def test_learned_matchers_use_distance() -> None:
    pytest.importorskip("sklearn")
    resolver = Resolver.from_schema(GeoPlace, extra_features=[geo()], matcher="random_forest")
    candidates = resolver.candidates(RECORDS)
    assert resolver.module._feature_vector(candidates[0]) == [1.0, 1.0]  # type: ignore[attr-defined]

    assert resolver.comparator is not None
    fellegi_sunter = get_method("fellegi_sunter").build(GeoPlace, comparator=resolver.comparator)
    fellegi_sunter.fit_unlabeled(iter(candidates))  # type: ignore[attr-defined]
    near, far, _ = [j.score for j in fellegi_sunter.forward(iter(candidates))]
    assert near is not None and far is not None and near > far
