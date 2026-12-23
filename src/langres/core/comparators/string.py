"""The concrete rapidfuzz-backed Comparator: :class:`StringComparator`.

Split out of ``langres/core/comparator.py`` in W1 so the ``Comparator``
**contract** and this **implementation** stop sharing a module. They are
different layers: the ABC is what a pipeline is written against, this is one
way to satisfy it. While they shared a file, every module that imported the
contract also imported rapidfuzz and the impl -- and the refactor's target
layout had to map the whole file to ``components``, which made the *contract*
sit above the components that depend on it. That single mis-layered module was
the only thing keeping ``components <-> core`` a two-way knot; see
``tests/test_import_tangle.py`` for the measurement.

Import it from the package that owns it, alongside its blocker/matcher peers::

    from langres.core.comparators import StringComparator
"""

import difflib
import logging
import math
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Literal, TypeVar, cast

from pydantic import BaseModel
from rapidfuzz import fuzz

from langres.core.comparator import Comparator, NoComparableFeatures
from langres.core.feature import ComparisonLevel, ComparisonVector, FeatureSpec
from langres.core.geo import point_distance_metres
from langres.core.registry import register

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

# Supported rapidfuzz algorithms (mirrors RapidfuzzMatcher.Algorithm).
Algorithm = Literal["ratio", "token_sort_ratio", "token_set_ratio"]

_FUZZ_FUNCS: dict[str, Callable[[str, str], float]] = {
    "ratio": fuzz.ratio,
    "token_sort_ratio": fuzz.token_sort_ratio,
    "token_set_ratio": fuzz.token_set_ratio,
}


@register("comparator")
class StringComparator(Comparator[SchemaT]):
    """Missing-aware Comparator for text (rapidfuzz) and distance (haversine).

    Compares two entities feature-by-feature into a
    :class:`~langres.core.feature.ComparisonVector`. For each declared
    :class:`FeatureSpec`, the value is read with ``getattr``; if either side is
    ``None`` or an empty string the feature is ``MISSING`` (dropped, never
    compared); otherwise it is ``PRESENT`` with a rapidfuzz similarity in
    ``[0, 1]``. ``MISMATCH`` is never emitted in M0.

    A ``kind="geo"`` feature reads two fields per side instead and is
    ``exp(-metres / scale_metres)``. It is ``MISSING`` if any of the four coordinates
    is; a coordinate that is not a valid number raises ``ValueError``.

    Construction validates feature names against ``schema.model_fields`` when a
    ``schema`` is supplied (or implicitly via :meth:`from_schema`).
    """

    # Registry key, mirrored as a class attribute so the Resolver's uniform
    # serialization helper can discover the type name from any slot component
    # (see :mod:`langres.core.resolver`).
    type_name: ClassVar[str] = "comparator"

    def __init__(
        self,
        feature_specs: list[FeatureSpec],
        algorithm: Algorithm = "token_sort_ratio",
        *,
        schema: type[BaseModel] | None = None,
    ) -> None:
        """Initialize a StringComparator.

        Args:
            feature_specs: The features to compare, in order.
            algorithm: rapidfuzz algorithm used for every feature.
            schema: Optional schema to validate ``feature_specs`` names against.
                When given, an unknown name raises ``ValueError`` with a
                ``difflib`` did-you-mean suggestion.

        Raises:
            NoComparableFeatures: If ``feature_specs`` is empty.
            ValueError: If a feature reads something that is not a field of
                ``schema``, or a geo feature shares its name with another feature.
        """
        if not feature_specs:
            raise NoComparableFeatures(
                "StringComparator requires at least one FeatureSpec; got none."
            )
        names = [spec.name for spec in feature_specs]
        for spec in feature_specs:
            if spec.kind == "geo" and names.count(spec.name) > 1:
                raise ValueError(
                    f"geo feature {spec.name!r} has the same name as another feature; "
                    "give it a label of its own."
                )
        if schema is not None:
            self._validate_against_schema(feature_specs, schema)
        self._feature_specs = feature_specs
        self.algorithm = algorithm

    @property
    def feature_specs(self) -> list[FeatureSpec]:
        """The declared features this comparator scores on (override of the ABC)."""
        return self._feature_specs

    @staticmethod
    def _validate_against_schema(feature_specs: list[FeatureSpec], schema: type[BaseModel]) -> None:
        valid = set(schema.model_fields)
        for spec in feature_specs:
            for field in _fields_read(spec):
                if field in valid:
                    continue
                suggestions = difflib.get_close_matches(field, sorted(valid), n=1)
                hint = f" — did you mean {suggestions[0]!r}?" if suggestions else ""
                subject = (
                    f"Feature {field!r}"
                    if spec.kind == "string"
                    else f"{field!r}, used by geo feature {spec.name!r},"
                )
                raise ValueError(
                    f"{subject} is not a field of {schema.__name__}{hint} "
                    f"Available fields: {', '.join(sorted(valid))}"
                )

    @classmethod
    def from_schema(
        cls,
        schema: type[BaseModel],
        *,
        exclude: set[str] | None = None,
        weights: dict[str, float] | None = None,
        algorithm: Algorithm = "token_sort_ratio",
        extra_features: Sequence[FeatureSpec] | None = None,
    ) -> "StringComparator[SchemaT]":
        """Auto-derive a :class:`StringComparator` from a Pydantic schema.

        One :class:`FeatureSpec` is created per ``str | None`` field, excluding
        ``id`` (and anything in ``exclude``). Non-string fields are skipped with
        a log note rather than silently ``str()``-coerced.

        Args:
            schema: The Pydantic entity schema to derive features from.
            exclude: Field names to skip. Defaults to ``{"id"}``.
            weights: Optional per-feature weight overrides. Fields absent here
                keep the default weight of ``1.0``.
            algorithm: rapidfuzz algorithm used for every text feature.
            extra_features: Features that cannot be derived from one text field, such
                as distance. They come after the derived ones and carry their own
                weight. A field that a geo feature reads is not compared as text too.

        Returns:
            A configured :class:`StringComparator`.

        Raises:
            NoComparableFeatures: If the schema yields zero usable string
                features after exclusion, and there are no ``extra_features``.
            ValueError: If an extra feature has the name of another feature or an
                entry in ``weights``, or reads a field the schema does not have.
        """
        exclude = {"id"} if exclude is None else exclude
        weights = weights or {}
        extra = list(extra_features or ())
        for spec in extra:
            if spec.name in weights:
                raise ValueError(
                    f"weights has an entry for the extra feature {spec.name!r}; "
                    "set the weight on its FeatureSpec instead."
                )
        coordinates = {
            field for spec in extra if spec.kind == "geo" for field in _fields_read(spec)
        }

        specs: list[FeatureSpec] = []
        for name, info in schema.model_fields.items():
            if name in exclude or name in coordinates:
                continue
            if not _is_string_field(info.annotation):
                logger.info(
                    "from_schema: skipping non-string field %r on %s "
                    "(only str | None fields are comparable in M0)",
                    name,
                    schema.__name__,
                )
                continue
            specs.append(FeatureSpec(name=name, weight=weights.get(name, 1.0)))

        taken = {spec.name for spec in specs}
        for spec in extra:
            if spec.name in taken:
                raise ValueError(
                    f"extra feature {spec.name!r} has the same name as another feature. "
                    "Rename it, or exclude the field of that name."
                )
            taken.add(spec.name)
            specs.append(spec)

        if not specs:
            raise NoComparableFeatures(
                f"Schema {schema.__name__} yields no comparable string features "
                f"(after excluding {sorted(exclude)})."
            )
        return cls(specs, algorithm=algorithm, schema=schema)

    def compare(self, left: SchemaT, right: SchemaT) -> ComparisonVector:
        """Compare two entities into a ComparisonVector (see class docstring)."""
        fuzz_func = _FUZZ_FUNCS[self.algorithm]
        levels: dict[str, ComparisonLevel] = {}
        similarities: dict[str, float] = {}

        for spec in self.feature_specs:
            if spec.kind == "geo":
                here, there = read_position(left, spec), read_position(right, spec)
                if here is None or there is None:
                    levels[spec.name] = ComparisonLevel.MISSING
                    continue
                levels[spec.name] = ComparisonLevel.PRESENT
                metres = point_distance_metres(*here, *there)
                similarities[spec.name] = math.exp(-metres / spec.scale_metres)
                continue
            left_val = getattr(left, spec.name, None)
            right_val = getattr(right, spec.name, None)
            if not left_val or not right_val:
                # None or empty string on either side -> MISSING (incl. both).
                levels[spec.name] = ComparisonLevel.MISSING
                continue
            levels[spec.name] = ComparisonLevel.PRESENT
            similarities[spec.name] = fuzz_func(left_val, right_val) / 100.0

        return ComparisonVector(levels=levels, similarities=similarities)

    @property
    def config(self) -> dict[str, object]:
        """Serializable construction config (feature_specs + algorithm)."""
        return {
            "feature_specs": [spec.model_dump() for spec in self.feature_specs],
            "algorithm": self.algorithm,
        }

    @classmethod
    def from_config(cls, config: dict[str, object]) -> "StringComparator[SchemaT]":
        """Reconstruct a StringComparator from its :attr:`config`."""
        specs = [
            FeatureSpec.model_validate(s) for s in cast("list[object]", config["feature_specs"])
        ]
        return cls(specs, algorithm=cast("Algorithm", config["algorithm"]))


def _fields_read(spec: FeatureSpec) -> tuple[str, ...]:
    """The entity fields a feature reads."""
    if spec.kind == "geo":
        return cast("tuple[str, str]", (spec.latitude_field, spec.longitude_field))
    return (spec.name,)


def read_position(entity: object, spec: FeatureSpec) -> tuple[float, float] | None:
    """The latitude and longitude a geo feature reads, or ``None`` if one is missing.

    Numbers and text holding a number are accepted, because an inferred schema turns
    every value into text. ``None``, blank text and NaN are missing.

    Raises:
        ValueError: If a value is not a number or outside the valid range. The message
            names the field and the record.
    """
    latitude_field, longitude_field = _fields_read(spec)
    latitude = _read_degrees(entity, latitude_field, 90)
    longitude = _read_degrees(entity, longitude_field, 180)
    return None if latitude is None or longitude is None else (latitude, longitude)


def _read_degrees(entity: object, field: str, limit: int) -> float | None:
    value: Any = getattr(entity, field, None)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        degrees = math.inf if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        degrees = math.inf
    if math.isnan(degrees):
        return None
    if abs(degrees) > limit:
        raise ValueError(
            f"{field!r} of record {getattr(entity, 'id', None)!r} is {value!r}, but must be "
            f"a number from -{limit} to {limit} (decimal degrees)."
        )
    return degrees


def _is_string_field(annotation: object) -> bool:
    """True if a Pydantic field annotation is ``str`` or ``str | None``."""
    if annotation is str:
        return True
    # str | None (and Optional[str]) -> Union with str + NoneType.
    args = getattr(annotation, "__args__", None)
    if args is not None:
        non_none = [a for a in args if a is not type(None)]
        return non_none == [str]
    return False
