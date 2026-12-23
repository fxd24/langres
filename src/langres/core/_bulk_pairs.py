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
from typing import Any

import numpy as np
from pydantic import BaseModel
from rapidfuzz.process import cdist

from langres.core.blockers.all_pairs import AllPairsBlocker
from langres.core.comparators.string import _FUZZ_FUNCS, StringComparator
from langres.core.feature import _EVIDENCE_FLOOR_MIN_PRESENT, _EVIDENCE_FLOOR_WEIGHT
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
        # A name listed twice is one feature to the comparator, and one it compares
        # but the matcher does not know has weight 0.
        self._weights = {
            spec.name: weights.get(spec.name, 0.0) for spec in comparator.feature_specs
        }
        # Any: cdist wants rapidfuzz's own scorer type, the table says plain callable.
        self._scorer: Any = _FUZZ_FUNCS[comparator.algorithm]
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

    def _columns(self, entities: list[Any]) -> dict[str, list[str]] | None:
        """Each feature's text per entity (``""`` if missing), or ``None`` if unsupported.

        Repeated ids, ids or values that are not strings, and entities that are not
        Pydantic models each have their own behaviour or error on the ordinary path.
        """
        if not all(isinstance(entity, BaseModel) for entity in entities):
            return None
        ids = [getattr(entity, "id", None) for entity in entities]
        if not all(type(entity_id) is str for entity_id in ids) or len(set(ids)) != len(ids):
            return None
        columns: dict[str, list[str]] = {}
        for name in self._weights:
            values = [getattr(entity, name, None) for entity in entities]
            if not all(value is None or type(value) is str for value in values):
                return None
            columns[name] = [value or "" for value in values]
        return columns

    def _preselect(self, columns: dict[str, list[str]], count: int) -> Iterator[tuple[int, int]]:
        """Yield positions ``(i, j)``, ``i < j``, whose score may reach the cut."""
        present = {
            name: np.array([bool(value) for value in values], dtype=bool)
            for name, values in columns.items()
        }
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
                values, has_value = columns[name], present[name]
                both = np.logical_and.outer(has_value[start:stop], has_value[start + 1 :])
                features += both
                if weight == 0.0:
                    continue
                similarity = cdist(
                    values[start:stop],
                    values[start + 1 :],
                    scorer=self._scorer,
                    dtype=np.float64,
                )
                weighted += similarity * both * (weight / 100.0)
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
