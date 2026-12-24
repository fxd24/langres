"""Feature-comparison contracts for the M0 Resolver.

These are the frozen data contracts that sit between the Comparator (which
turns a pair of entities into a per-feature comparison) and the scorer Matcher
(which combines that comparison into a single match score).

Three pieces live here:

- :class:`ComparisonLevel` — the per-feature outcome of a comparison.
- :class:`FeatureSpec` — a serializable declaration of one comparable feature.
- :class:`ComparisonVector` — the per-pair comparison result the scorer consumes.

plus the :func:`combine_present` evidence-floor helper — the over-merge guard
that the Wave 2a scorer reuses to turn a ComparisonVector into a score.
"""

from enum import Enum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

# Minimum fraction of total weight that present features must cover for a pair
# to be eligible to score above zero (when there is only a single present
# feature). Two or more present features always satisfy the evidence floor.
_EVIDENCE_FLOOR_WEIGHT = 0.5
_EVIDENCE_FLOOR_MIN_PRESENT = 2

# FeatureSpec fields that only a "geo" feature has.
_GEO_FIELDS = ("latitude_field", "longitude_field", "scale_metres")


class ComparisonLevel(str, Enum):
    """Per-feature outcome of comparing two entities on one feature.

    Values:
        PRESENT: Both sides had a comparable value; a similarity was computed.
        MISSING: At least one side lacked a value (None/empty), so the feature
            was dropped and contributes no evidence.
        MISMATCH: **RESERVED for forward-compatibility.** Defined here so the
            enum is stable across versions, but **no M0 logic emits MISMATCH**.
            It is intended for a future "hard-negative" signal (e.g. conflicting
            anchor values). Do not branch on it in M0 code.
    """

    PRESENT = "PRESENT"
    MISSING = "MISSING"
    MISMATCH = "MISMATCH"


class FeatureSpec(BaseModel):
    """Serializable declaration of one comparable feature.

    Pure data (no callables) so a Resolver config can be persisted to JSON and
    reloaded in a fresh process. The Comparator (Wave 2a) reads a list of these
    to know which fields to compare and how to weight them.

    A distance feature reads two entity fields, so its name is only a label::

        FeatureSpec(name="distance", kind="geo", latitude_field="lat", longitude_field="lon")

    Attributes:
        name: Feature name. For ``"string"`` it is the entity field to compare; for
            ``"geo"`` it is a free label, unique among the features.
        kind: ``"string"`` compares one text field. ``"geo"`` compares positions:
            the similarity is ``exp(-metres / scale_metres)``.
        weight: Relative importance of this feature, ``>= 0``. Weights are
            renormalized over present features at scoring time.
        is_anchor: **DORMANT — reserved.** No M0 logic reads this. Intended for
            a future rule where a strong anchor mismatch can veto a match.
        latitude_field: ``"geo"`` only, required: the entity field with the latitude
            in decimal degrees.
        longitude_field: ``"geo"`` only, required: the same for the longitude.
        scale_metres: ``"geo"`` only: the distance at which the similarity has
            dropped to 0.37 (``1/e``). It is 0.61 at half and 0.14 at twice of it.
    """

    name: str
    kind: Literal["string", "geo"] = "string"
    weight: float = Field(default=1.0, ge=0.0)
    is_anchor: bool = False
    latitude_field: str | None = None
    longitude_field: str | None = None
    scale_metres: float = Field(default=100.0, gt=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _fields_match_kind(self) -> "FeatureSpec":
        if self.kind == "geo":
            if not self.latitude_field or not self.longitude_field:
                raise ValueError(
                    f"geo feature {self.name!r} needs both latitude_field and longitude_field"
                )
            if self.latitude_field == self.longitude_field:
                raise ValueError(
                    f"geo feature {self.name!r} uses {self.latitude_field!r} as both "
                    "latitude and longitude"
                )
        else:
            given = [name for name in _GEO_FIELDS if name in self.model_fields_set]
            if given:
                raise ValueError(
                    f"{', '.join(given)}: only for kind='geo', but feature {self.name!r} "
                    f"has kind={self.kind!r}"
                )
        return self

    @model_serializer(mode="wrap")
    def _omit_unused_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Leave the geo fields out of a string feature.

        Saved models are identified by a digest of this JSON, so a string feature must
        keep the exact form it had before other kinds existed.
        """
        data: dict[str, Any] = handler(self)
        if self.kind != "geo":
            for name in _GEO_FIELDS:
                data.pop(name, None)
        return data


class ComparisonVector(BaseModel):
    """Per-pair comparison result — the contract between Comparator and scorer.

    The Comparator emits one ComparisonVector per candidate pair. The scorer
    Matcher consumes it (via :func:`combine_present`) to produce a single score.
    It is fully serializable and observable so a pair's evidence can be logged
    and inspected.

    Attributes:
        levels: Per-feature :class:`ComparisonLevel`. Every declared feature
            appears here, so a reader can see which features were MISSING vs
            PRESENT for this pair.
        similarities: Raw similarity in ``[0, 1]`` for each PRESENT feature.
            Missing features are absent from this map (never stored as 0.0,
            which would be indistinguishable from a real zero similarity).
    """

    levels: dict[str, ComparisonLevel]
    similarities: dict[str, float]

    def present_features(self) -> set[str]:
        """Names of features that were PRESENT for this pair."""
        return {name for name, level in self.levels.items() if level == ComparisonLevel.PRESENT}


def combine_present(similarities: dict[str, float], weights: dict[str, float]) -> float:
    """Combine present-feature similarities into one score, with an evidence floor.

    :mod:`langres.core._bulk_pairs` repeats this calculation in numpy to skip hopeless
    pairs. Change both together.

    This is the over-merge guard. A pair built on too little evidence (a single
    low-weight feature) must not be allowed to score highly just because that
    one feature happened to match. The rule:

    1. **Drop missing features.** Only the features in ``similarities`` (the
       PRESENT ones) contribute. Anything else is ignored.
    2. **Renormalize weights over present features.** The combined score is the
       present-weighted average of the present similarities.
    3. **Apply the evidence floor.** A pair is eligible to score ``> 0`` only if
       it has **>= 2 present features** OR its **total present-weight >= 0.5**
       (measured against the full weight map). Otherwise the score is ``0.0``.
    4. **Never divide by zero.** All-missing (empty ``similarities``) and
       zero-present-weight both return ``0.0`` instead of raising.

    Args:
        similarities: Raw similarity in ``[0, 1]`` per PRESENT feature.
        weights: Declared weight per feature (the full map, including features
            that may be missing for this pair). Features present in
            ``similarities`` but absent here are treated as weight ``0.0``.

    Returns:
        The combined score in ``[0, 1]``, or ``0.0`` when the evidence floor is
        not met or there is no present evidence.
    """
    # (1) Drop missing: only present features (keys of `similarities`) count.
    if not similarities:
        # All-features-missing — never 0/0.
        return 0.0

    present_weights = {name: weights.get(name, 0.0) for name in similarities}
    total_present_weight = sum(present_weights.values())
    num_present = len(similarities)

    # (2) Evidence floor: a single low-weight present feature is not enough.
    meets_floor = (
        num_present >= _EVIDENCE_FLOOR_MIN_PRESENT or total_present_weight >= _EVIDENCE_FLOOR_WEIGHT
    )
    if not meets_floor:
        return 0.0

    # (3) Guard against zero present-weight (e.g. all present features weight 0).
    if total_present_weight <= 0.0:
        return 0.0

    # (4) Renormalize weights over present features and take the weighted average.
    score = sum(
        similarities[name] * (present_weights[name] / total_present_weight) for name in similarities
    )
    return score
