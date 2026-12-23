"""Skip the pairs that cannot reach the cut, before building any object for them.

``FuzzyString`` compares every pair. Its cost is not the string similarity but the
Pydantic objects built, copied and validated for each pair, and at a useful cutoff
almost all of those pairs are thrown away. :class:`BulkPairSource` computes the same
weighted average for all pairs with numpy and emits only the ones that may clear the
cut.

**It never decides.** numpy and Python's ``sum`` (which corrects rounding since 3.12)
can differ in the last digits, so pairs are kept from ``_MARGIN`` below the cut. The
ordinary comparator, matcher, spend cap and match cut then run on what is left, so the
scores and the decision are theirs.

It copies the arithmetic of three shipped classes, so :func:`bulk_source` returns
``None`` for anything else and the caller keeps the ordinary path.
"""

from collections.abc import Iterator
from itertools import combinations
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel
from rapidfuzz.process import cdist

from langres.core.blockers.all_pairs import AllPairsBlocker
from langres.core.comparators.string import _FUZZ_FUNCS, StringComparator, read_position
from langres.core.feature import _EVIDENCE_FLOOR_MIN_PRESENT, _EVIDENCE_FLOOR_WEIGHT
from langres.core.geo import haversine_metres
from langres.core.matchers.weighted_average import WeightedAverageMatcher, _normalized_weights
from langres.core.op import Records, Source
from langres.core.pairs import Pairs
from langres.core.spend import SpendMonitor

#: How far below the cut (and the evidence floor) a pair is still kept. Rounding
#: differences are around 1e-15, so this is far more than enough, and a pair kept
#: needlessly only costs time.
_MARGIN = 1e-6

#: Upper limit on the pairs held in memory at once.
_BLOCK_PAIRS = 1_000_000

#: Smaller weights could underflow in one of the two calculations and not the other.
_MIN_WEIGHT = 1e-100


def bulk_source(
    blocker: object,
    comparator: object,
    matcher: object,
    *,
    threshold: object,
    monitor: SpendMonitor,
) -> "BulkPairSource | None":
    """A :class:`BulkPairSource` for these components, or ``None`` if it does not apply.

    Args:
        blocker: Must be exactly an ``AllPairsBlocker``.
        comparator: Must be exactly a ``StringComparator``.
        matcher: Must be exactly a ``WeightedAverageMatcher``.
        threshold: The match cut; must be a number in ``[0, 1]``.
        monitor: The model's spend ledger, checked before anything is scored.
    """
    if not (
        _is_shipped(blocker, AllPairsBlocker)
        and _is_shipped(comparator, StringComparator)
        and _is_shipped(matcher, WeightedAverageMatcher)
    ):
        return None
    assert isinstance(blocker, AllPairsBlocker)
    assert isinstance(comparator, StringComparator)
    assert isinstance(matcher, WeightedAverageMatcher)

    # NaN fails this too.
    if not (isinstance(threshold, (int, float)) and 0.0 <= threshold <= 1.0):
        return None
    if comparator.algorithm not in _FUZZ_FUNCS:
        return None
    weights = _normalized_weights(matcher.feature_specs)
    if not all(weight == 0.0 or _MIN_WEIGHT <= weight <= 1.0 for weight in weights.values()):
        return None
    return BulkPairSource(blocker, comparator, weights, threshold=threshold, monitor=monitor)


def _is_shipped(component: object, cls: type) -> bool:
    """Whether ``component`` is exactly ``cls``, with no method replaced on the instance."""
    return type(component) is cls and not any(hasattr(cls, name) for name in vars(component))


class _Text(NamedTuple):
    """One text feature for all entities; ``""`` where it is missing."""

    present: NDArray[np.bool_]
    values: list[str]
    #: Any: cdist wants rapidfuzz's own scorer type, the table says plain callable.
    scorer: Any

    def similarity(self, start: int, stop: int) -> NDArray[np.float64]:
        """Similarity of entities ``start..stop`` to every entity after ``start``."""
        rows, others = self.values[start:stop], self.values[start + 1 :]
        return cdist(rows, others, scorer=self.scorer, dtype=np.float64) / 100.0


class _Position(NamedTuple):
    """One geo feature for all entities; 0, 0 where it is missing."""

    present: NDArray[np.bool_]
    latitude: NDArray[np.float64]
    longitude: NDArray[np.float64]
    scale_metres: float

    def similarity(self, start: int, stop: int) -> NDArray[np.float64]:
        """Similarity of entities ``start..stop`` to every entity after ``start``."""
        metres = haversine_metres(
            self.latitude[start:stop, None],
            self.longitude[start:stop, None],
            self.latitude[start + 1 :],
            self.longitude[start + 1 :],
        )
        with np.errstate(over="ignore"):  # a tiny scale gives exp(-inf), which is 0
            return np.asarray(np.exp(-metres / self.scale_metres))


class BulkPairSource(Source[Any]):
    """All pairs that may clear the cut, in the order ``AllPairsBlocker`` gives them.

    Build it with :func:`bulk_source`. Records it cannot handle exactly (see
    :meth:`_columns`) make it emit every pair, as the blocker would.
    """

    def __init__(
        self,
        blocker: AllPairsBlocker[Any],
        comparator: StringComparator[Any],
        weights: dict[str, float],
        *,
        threshold: float,
        monitor: SpendMonitor,
    ) -> None:
        self._blocker = blocker
        self._comparator = comparator
        self._specs = {spec.name: spec for spec in comparator.feature_specs}
        # A name listed twice is one feature to the comparator, and one it compares
        # but the matcher does not know has weight 0.
        self._weights = {name: weights.get(name, 0.0) for name in self._specs}
        self._cut = threshold - _MARGIN
        self._monitor = monitor

    def forward(self, records: Records) -> Pairs[Any]:
        """Turn ``records`` into entities once, and emit the pairs worth scoring."""
        entities = [self._blocker.schema_factory(record) for record in records]
        columns = self._columns(entities)
        indices: Iterator[tuple[int, int]]
        if columns is None:
            indices = combinations(range(len(entities)), 2)
        else:
            self._monitor.check()
            indices = self._preselect(columns, len(entities))
        return Pairs.from_candidates(list(self._blocker.pair_entities(entities, indices)))

    def _columns(self, entities: list[Any]) -> dict[str, _Text | _Position] | None:
        """Each feature's values for all entities, or ``None`` if unsupported.

        Repeated ids, ids or text values that are not strings, and entities that are not
        Pydantic models each have their own behaviour or error on the ordinary path.
        """
        if not all(isinstance(entity, BaseModel) for entity in entities):
            return None
        ids = [getattr(entity, "id", None) for entity in entities]
        if not all(type(entity_id) is str for entity_id in ids) or len(set(ids)) != len(ids):
            return None
        columns: dict[str, _Text | _Position] = {}
        scorer = _FUZZ_FUNCS[self._comparator.algorithm]
        for name, spec in self._specs.items():
            if spec.kind == "geo":
                try:
                    positions = [read_position(entity, spec) for entity in entities]
                except ValueError:
                    # The ordinary path compares the first entity to each other one
                    # before anything else, so this raises the error it would raise,
                    # without building all pairs first.
                    for other in entities[1:]:
                        self._comparator.compare(entities[0], other)
                    return None
                known = np.array([position is not None for position in positions], dtype=bool)
                degrees = np.array([p or (0.0, 0.0) for p in positions]).reshape(-1, 2)
                columns[name] = _Position(known, degrees[:, 0], degrees[:, 1], spec.scale_metres)
                continue
            values = [getattr(entity, name, None) for entity in entities]
            if not all(value is None or type(value) is str for value in values):
                return None
            present = np.array([bool(value) for value in values], dtype=bool)
            columns[name] = _Text(present, [value or "" for value in values], scorer)
        return columns

    def _preselect(
        self, columns: dict[str, _Text | _Position], count: int
    ) -> Iterator[tuple[int, int]]:
        """Yield positions ``(i, j)``, ``i < j``, whose score may reach the cut."""
        # A block is a band of rows against everything after its first row. Thin bands
        # waste little on the half of the matrix that is not needed.
        max_rows = max(1, count // 16)
        start = 0
        while start < count - 1:
            stop = start + max(1, min(max_rows, _BLOCK_PAIRS // (count - start)))
            shape = (min(stop, count) - start, count - start - 1)
            weighted = np.zeros(shape)
            total = np.zeros(shape)
            features = np.zeros(shape, dtype=np.int32)
            for name, weight in self._weights.items():
                column = columns[name]
                both = np.logical_and.outer(column.present[start:stop], column.present[start + 1 :])
                features += both
                if weight == 0.0:
                    continue
                weighted += column.similarity(start, stop) * both * weight
                total += both * weight
            # Mirrors langres.core.feature.combine_present.
            scored = (total > 0.0) & (
                (features >= _EVIDENCE_FLOOR_MIN_PRESENT)
                | (total >= _EVIDENCE_FLOOR_WEIGHT - _MARGIN)
            )
            score = np.divide(weighted, total, out=np.zeros(shape), where=scored)
            # Column c is entity start + 1 + c, so i < j is the upper triangle.
            rows, cols = np.nonzero(np.triu(score >= self._cut))
            yield from zip((rows + start).tolist(), (cols + start + 1).tolist(), strict=True)
            start = stop


__all__ = ["BulkPairSource", "bulk_source"]
