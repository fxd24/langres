"""Reproduce the online-linking results of *Growing Clusters Lower the Bar* at $0.

The $0 baselines below were fixed before any of them was run on this data:

* ``always-new``: every record starts a new entity.
* ``string``: ``StringComparator.from_schema`` with its defaults over the two parts the
  record format declares (name, location), scored by ``WeightedAverageMatcher``. A
  record joins the best-scoring entity at or above 0.7, ties to the earliest entity,
  otherwise it starts a new one. Every entity of the block is a candidate.
* It runs once per entity view and once per set of searchable records. ``anchor``
  compares with the first member, ``pairmax`` takes the best member, ``profile`` takes
  the best value per field over the members. With only founding records searchable, each
  entity has one record, so the three views are the same by construction.
* Development and held-out blocks come from ``langres.data.profile_accretion.block_split``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from langres.core.comparators import StringComparator
from langres.core.feature import ComparisonLevel, ComparisonVector
from langres.core.matchers.weighted_average import WeightedAverageMatcher

View = Literal["anchor", "pairmax", "profile"]
Searchable = Literal["founders", "all"]

BASELINE_THRESHOLD = 0.7


class SupplierText(BaseModel):
    """A ``NAME | LOCATION`` record split into its two declared parts."""

    model_config = ConfigDict(hide_input_in_errors=True)

    name: str = Field(repr=False)
    location: str = Field(repr=False)


COMPARATOR: StringComparator[SupplierText] = StringComparator.from_schema(SupplierText)
MATCHER: WeightedAverageMatcher[SupplierText] = WeightedAverageMatcher(COMPARATOR.feature_specs)


class AlwaysNew:
    """Every record starts a new entity."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, text: str) -> int:
        self.count += 1
        return self.count - 1


class StringLinker:
    """Link one block with the free string scorer, under the fixed rule above."""

    def __init__(self, view: View, searchable: Searchable) -> None:
        self.view = view
        self.searchable = searchable
        self.clusters: list[list[SupplierText]] = []

    def __call__(self, text: str) -> int:
        name, _, location = text.partition(" | ")
        record = SupplierText(name=name, location=location)
        scores = [self._score(members, record) for members in self.clusters]
        best = max(scores, default=0.0)
        if best >= BASELINE_THRESHOLD:
            chosen = scores.index(best)  # the earliest of equal scores
            if self.searchable == "all":
                self.clusters[chosen].append(record)
            return chosen
        self.clusters.append([record])
        return len(self.clusters) - 1

    def _score(self, members: list[SupplierText], record: SupplierText) -> float:
        if self.view == "anchor":
            return MATCHER.score(COMPARATOR.compare(members[0], record))
        vectors = [COMPARATOR.compare(member, record) for member in members]
        if self.view == "pairmax":
            return max(MATCHER.score(vector) for vector in vectors)
        best: dict[str, float] = {}
        for vector in vectors:
            for field, similarity in vector.similarities.items():
                best[field] = max(best.get(field, 0.0), similarity)
        levels = {
            spec.name: ComparisonLevel.PRESENT if spec.name in best else ComparisonLevel.MISSING
            for spec in COMPARATOR.feature_specs
        }
        return MATCHER.score(ComparisonVector(levels=levels, similarities=best))
