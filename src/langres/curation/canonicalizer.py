"""Golden-record survivorship: merge an entity's records into one master record (M5 / W2.3).

Batch :meth:`Resolver.resolve` and incremental :meth:`Resolver.assign` answer
*which* records are the same entity. The **last mile** — Master Data Creation
(USE_CASES UC4) — is turning that group of records into a single **golden
record**: the field-by-field "which value wins" decision known as *survivorship*.

:class:`Canonicalizer` is that seam. Given a group of records (raw dicts, exactly
the shape ``resolve``/``assign``/``AnchorStore`` pass around), it produces one
golden dict of the same schema shape by resolving each field independently with a
named, reusable **survivorship strategy** (a sensible default, per-field
overridable):

    canon = Canonicalizer(field_strategies={"phone": "most_frequent"})
    golden = canon.canonicalize(entity_records)          # a whole cluster
    merged = canon.merge({"r1": r1, "r2": r2}, entity_id="e0")
    merged.provenance["phone"].record_id                 # which record it came from
    golden = canon.enrich(golden, new_mention, members=entity_records)

The **enrichment loop** (the flagship W2.2 → W2.3 flow): when a sparse new mention
links to an existing entity via ``resolver.assign()``, :meth:`Canonicalizer.enrich`
fills any field the golden record lacked. Give it the entity's source records as
``members``: a golden record has forgotten the values that lost, so merging into it
alone can pick a different winner than merging all the records together.
To keep the source records, and to undo a merge, use
:class:`~langres.curation.golden_records.GoldenRecords`.

The store round-trips through the config-registry artifact seam (no pickle):
:meth:`save` writes a small ``canonicalizer.json`` (version + config); :meth:`load`
rebuilds it from the strategy names in a fresh process.
"""

import json
import logging
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from langres.core.registry import register

logger = logging.getLogger(__name__)

#: Bump when the ``canonicalizer.json`` layout changes incompatibly.
CANONICALIZER_VERSION = "1"

_MANIFEST_FILENAME = "canonicalizer.json"


def _is_missing(value: Any) -> bool:
    """True iff ``value`` carries no information for survivorship.

    ``None`` and a whitespace-only string are "missing" (a present value always
    beats an absent one). ``0`` / ``False`` / ``0.0`` are **present** — they are
    real values, not gaps.
    """
    return value is None or (isinstance(value, str) and value.strip() == "")


@dataclass(frozen=True)
class FieldContext:
    """The input one survivorship strategy resolves: a field across a group.

    Attributes:
        field: The field name being resolved.
        records: The entity's member records, in stable (caller) order. A
            strategy reads sibling fields off these (e.g. ``most_recent`` reads
            ``timestamp_field``, ``most_complete`` counts each record's non-missing
            fields), so a strategy is a function of the whole group, not just the
            field's values.
        id_field: The identity field, excluded from record-completeness scoring.
        timestamp_field: The field holding a comparable recency key, or ``None``.
            Only ``most_recent`` consults it.
    """

    field: str
    records: list[dict[str, Any]]
    id_field: str
    timestamp_field: str | None

    def present(self) -> list[tuple[int, Any]]:
        """``(index, value)`` for records whose :attr:`field` is non-missing, in order."""
        return [
            (i, record[self.field])
            for i, record in enumerate(self.records)
            if self.field in record and not _is_missing(record[self.field])
        ]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Contribution(_Frozen):
    """One source record's non-missing value for a field."""

    record_id: str
    value: Any


class FieldProvenance(_Frozen):
    """Where one value of a merged record came from.

    Attributes:
        record_id: The source record that supplied the value; ``None`` if none did.
        rule: The survivorship strategy that chose it, or ``"only_record"`` if there was
            nothing to choose from because one record alone had content.
        candidates: Every non-missing value with its record. The value of an
            ``only_record`` is kept even if it is an empty text or list, which is not
            listed here.
    """

    record_id: str | None
    rule: str
    candidates: tuple[Contribution, ...]


class MergedRecord(_Frozen):
    """A golden record that says where each value came from.

    A view, computed from the source records: never store it as the only copy, and never
    merge it again as if it were a source record.

    Attributes:
        entity_id: The entity it describes.
        member_ids: Its source records, in the order that breaks ties. Includes records
            whose content is not available.
        record: The merged values, with ``entity_id`` in the id field.
        provenance: Per field of ``record``, except the id field, where it came from.
    """

    entity_id: str
    member_ids: tuple[str, ...]
    record: dict[str, Any]
    provenance: dict[str, FieldProvenance]


#: A survivorship strategy: the index of the record that wins one field of one group,
#: or ``None``. An index and not a value, so that the source is always known.
SurvivorshipStrategy = Callable[[FieldContext], int | None]


def _record_completeness(record: dict[str, Any], id_field: str) -> int:
    """Count a record's non-missing attribute fields (identity field excluded)."""
    return sum(1 for key, value in record.items() if key != id_field and not _is_missing(value))


def _first(ctx: FieldContext) -> int | None:
    """First non-missing value in group order (source-priority when pre-sorted)."""
    present = ctx.present()
    return present[0][0] if present else None


def _longest(ctx: FieldContext) -> int | None:
    """The non-missing value with the greatest string length; first-seen tiebreak."""
    present = ctx.present()
    if not present:
        return None
    # ``max`` keeps the first maximum on ties, and ``present`` is in group order,
    # so the tiebreak is deterministically first-seen.
    return max(present, key=lambda iv: len(str(iv[1])))[0]


def _mode_key(value: Any) -> str:
    """A stable, hashable grouping key for mode counting over JSON-ish values.

    The field value may be unhashable (a list/dict — multi-valued phones/emails
    are exactly what survivorship targets), so it cannot key a ``dict`` directly.
    Serialize it deterministically instead (order-insensitive for dicts); the
    original value is still what ends up in the golden record.
    """
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except TypeError:  # keys of different types have no order
        return repr(value)


def _most_frequent(ctx: FieldContext) -> int | None:
    """The most common non-missing value (mode); first-seen tiebreak.

    Counts by a serialized key (see :func:`_mode_key`) so list/dict-valued fields
    don't crash, while keeping the original value intact.
    """
    present = ctx.present()
    if not present:
        return None
    counts: dict[str, int] = {}
    first: dict[str, int] = {}
    for index, value in present:
        key = _mode_key(value)
        counts[key] = counts.get(key, 0) + 1
        first.setdefault(key, index)
    # Highest count wins; ties broken by earliest first appearance (stable).
    best_key = max(counts, key=lambda key: (counts[key], -first[key]))
    return first[best_key]


def _most_complete(ctx: FieldContext) -> int | None:
    """Value from the overall-most-complete record; first-seen tiebreak.

    Among records where this field is non-missing, prefer the one carrying the
    most non-missing fields overall (trust the richest source), breaking ties by
    group order. A present value always beats an absent one, so this fills gaps.
    """
    present = ctx.present()
    if not present:
        return None
    best = max(
        present,
        key=lambda iv: (_record_completeness(ctx.records[iv[0]], ctx.id_field), -iv[0]),
    )
    return best[0]


def _most_recent(ctx: FieldContext) -> int | None:
    """Value from the record with the greatest ``timestamp_field``; first-seen tiebreak.

    Considers only records whose timestamp *and* this field are non-missing. The
    timestamp is compared as-is (ISO-8601 strings sort chronologically; numeric
    epochs compare numerically), so keep one comparable type per column.
    """
    ts_field = ctx.timestamp_field
    if ts_field is None:  # pragma: no cover - guarded at construction time.
        raise ValueError("most_recent needs a timestamp_field")
    dated = [
        (index, value)
        for index, value in ctx.present()
        if not _is_missing(ctx.records[index].get(ts_field))
    ]
    if not dated:
        return None
    return max(dated, key=lambda iv: (ctx.records[iv[0]][ts_field], -iv[0]))[0]


#: The built-in survivorship strategies, by config name. ``source_priority`` is an
#: alias of ``first`` (the same "first non-missing wins" rule, named for the
#: source-ordered use). Add a strategy here to make it selectable by name in a
#: (serializable) Canonicalizer config.
_STRATEGIES: dict[str, SurvivorshipStrategy] = {
    "most_complete": _most_complete,
    "longest": _longest,
    "most_frequent": _most_frequent,
    "most_recent": _most_recent,
    "first": _first,
    "source_priority": _first,
}

#: Strategies that require a ``timestamp_field`` to be configured.
_TIMESTAMP_STRATEGIES = frozenset({"most_recent"})

#: Strategies for which a golden record remembers enough: merging a new record into it
#: gives what merging all the source records gives. The others also need the values that
#: lost (how often each occurred, how complete or recent its record was).
_FOLDABLE_STRATEGIES = frozenset({"first", "source_priority", "longest"})

#: The default when a field has no explicit override: non-missing wins, richest
#: source breaks ties — the safe "prefer complete data" rule for enrichment.
DEFAULT_STRATEGY = "most_complete"


class CanonicalizerManifest(BaseModel):
    """Typed shape of ``canonicalizer.json`` — the store's serialized config.

    Attributes:
        version: Layout version (see :data:`CANONICALIZER_VERSION`).
        type_name: The registry key, for a self-describing artifact.
        config: The :attr:`Canonicalizer.config` payload (strategies + fields).
    """

    version: str
    type_name: str
    config: dict[str, Any]


@register("canonicalizer")
class Canonicalizer:
    """Merge an entity's records into one golden record via survivorship rules.

    A thin, composable, config-serializable unit: it owns only the survivorship
    policy (a default strategy + per-field overrides) and applies it to a group
    of raw record dicts. It knows nothing about how the group was formed (a
    ``resolve`` cluster, an ``AnchorStore`` entity, a hand-picked list) — so it
    composes with any of them.

    Example:
        canon = Canonicalizer(field_strategies={"name": "longest"})
        golden = canon.canonicalize(entity_records)
        golden = canon.enrich(golden, new_mention, members=entity_records)
        merged = canon.merge({"r1": r1, "r2": r2}, entity_id="e0")  # with provenance
        canon.save("artifacts/canon"); Canonicalizer.load("artifacts/canon")
    """

    type_name: ClassVar[str] = "canonicalizer"

    def __init__(
        self,
        *,
        default_strategy: str = DEFAULT_STRATEGY,
        field_strategies: dict[str, str] | None = None,
        id_field: str = "id",
        timestamp_field: str | None = None,
    ) -> None:
        """Configure the survivorship policy.

        Args:
            default_strategy: Strategy name for any field without an override
                (default ``"most_complete"``).
            field_strategies: Per-field ``field -> strategy name`` overrides.
            id_field: The identity field. It is not survivorship'd (identity is
                not merged); the golden record's id is the entity/master id
                (see :meth:`canonicalize`).
            timestamp_field: The recency field ``most_recent`` reads. Required if
                any configured strategy is ``most_recent``.

        Raises:
            ValueError: If a strategy name is unknown, or ``most_recent`` is used
                without a ``timestamp_field``.
        """
        self.default_strategy = default_strategy
        self.field_strategies = dict(field_strategies or {})
        self.id_field = id_field
        self.timestamp_field = timestamp_field

        for name in [default_strategy, *self.field_strategies.values()]:
            if name not in _STRATEGIES:
                available = ", ".join(sorted(_STRATEGIES))
                raise ValueError(f"Unknown survivorship strategy {name!r}. Available: {available}")
            if name in _TIMESTAMP_STRATEGIES and timestamp_field is None:
                raise ValueError(
                    f"Strategy {name!r} needs a `timestamp_field`; none was configured."
                )

    # ------------------------------------------------------------------
    # Canonicalization
    # ------------------------------------------------------------------

    def canonicalize(
        self, records: list[dict[str, Any]], *, entity_id: str | None = None
    ) -> dict[str, Any]:
        """Merge ``records`` (one entity's members) into a single golden record.

        Each attribute field is resolved independently by its configured strategy
        over the whole group; a field only *some* records carry is included (the
        others count as missing for it), which is exactly what makes a sparse
        record enrich a fuller one. The golden record's :attr:`id_field` is the
        stable master id: ``entity_id`` when given, else the first record's id
        (deterministic in group order). A single-record group yields a *verbatim
        copy* of that record (only the id is restamped) — survivorship is not run,
        so a lone record's missing-looking value (an empty string, ``[]``) is
        preserved rather than coerced. This matters because ``AnchorStore`` mints a
        size-1 entity for every unique record.

        Args:
            records: The entity's member records (raw dicts), in stable order.
                Must be non-empty.
            entity_id: The stable master/entity id to stamp on the golden record.
                Defaults to the first record's id.

        Returns:
            One golden record dict: the id field plus every attribute field any
            input record carried, each resolved by survivorship (``None`` where no
            record had a value).

        Raises:
            ValueError: If ``records`` is empty.
        """
        if not records:
            raise ValueError("canonicalize requires at least one record.")

        # Single-record fast path: nothing to reconcile, so copy the record
        # verbatim (restamping only the id). Running survivorship would rewrite a
        # missing-looking value (e.g. "" -> None); a lone record must be preserved.
        if len(records) == 1:
            golden = dict(records[0])
            if entity_id is not None:
                golden[self.id_field] = entity_id
            return golden

        golden = {}
        if entity_id is not None:
            golden[self.id_field] = entity_id
        elif self.id_field in records[0]:
            golden[self.id_field] = records[0][self.id_field]
        for field in self._fields(records):
            winner = self._winner(field, records)
            golden[field] = None if winner is None else records[winner][field]
        return golden

    def merge(
        self, records: Mapping[str, dict[str, Any] | None], *, entity_id: str
    ) -> MergedRecord:
        """:meth:`canonicalize`, also saying which record and rule gave each value.

        Args:
            records: The entity's **source records** by record id, in stable order. Use
                ``None`` for one whose content is not available, for example because it
                was deleted: it stays a member and supplies nothing.
            entity_id: The entity id to stamp on the golden record.

        Returns:
            The golden record with its provenance. Its values are those of
            :meth:`canonicalize` over the records that have content.

        Raises:
            ValueError: If ``records`` is empty.
        """
        if not records:
            raise ValueError("merge requires at least one record.")
        ids = [record_id for record_id, content in records.items() if content is not None]
        rows = [content for content in records.values() if content is not None]
        provenance = {}
        for field in self._fields(rows):
            if len(rows) == 1:  # copied as it is, even an empty text
                winner = None if rows[0][field] is None else 0
            else:
                winner = self._winner(field, rows)
            provenance[field] = FieldProvenance(
                record_id=None if winner is None else ids[winner],
                rule="only_record" if len(rows) == 1 else self._strategy(field),
                candidates=tuple(
                    Contribution(record_id=ids[i], value=value)
                    for i, value in self._context(field, rows).present()
                ),
            )
        return MergedRecord(
            entity_id=entity_id,
            member_ids=tuple(records),
            record=self.canonicalize(rows, entity_id=entity_id)
            if rows
            else {self.id_field: entity_id},
            provenance=provenance,
        )

    def enrich(
        self,
        golden: dict[str, Any],
        mention: dict[str, Any],
        *,
        members: Sequence[dict[str, Any]] | None = None,
        entity_id: str | None = None,
    ) -> dict[str, Any]:
        """Add a newly-linked ``mention`` to an entity's golden record.

        This is the enrichment loop: a sparse new record that ``resolver.assign``
        linked to an entity fills any field the golden record lacked.

        **Pass** ``members`` **whenever you have them.** The result is then exactly
        :meth:`canonicalize` over all the source records. Without them, only ``golden``
        and ``mention`` are compared, and a golden record has forgotten the values that
        lost. If the two disagree on a field that uses ``most_complete`` (the default),
        ``most_frequent`` or ``most_recent``, the wrong one can win: after X, Y, Y, Y
        the most frequent value is Y, but adding them one at a time keeps X. A
        ``UserWarning`` names those fields. The result is right anyway if ``golden``
        came from a single record.

        Args:
            golden: The entity's current golden record.
            mention: The newly-linked record to add.
            members: The source records ``golden`` was made from, in the same order and
                without ``mention``. Only the id is then taken from ``golden``.
            entity_id: Master id to stamp; defaults to ``golden``'s current id.

        Returns:
            The updated golden record.

        Raises:
            ValueError: If ``members`` is given but empty.
        """
        if entity_id is None:
            entity_id = golden.get(self.id_field)
        if members is not None:
            if not members:
                raise ValueError("members must hold the source records of the golden record.")
            return self.canonicalize([*members, mention], entity_id=entity_id)
        unsure = [
            field
            for field in self._fields([golden, mention])
            if self._strategy(field) not in _FOLDABLE_STRATEGIES
            and len({_mode_key(v) for _, v in self._context(field, [golden, mention]).present()})
            > 1
        ]
        if unsure:
            warnings.warn(
                f"enrich() may pick the wrong value for {unsure}: the golden record and the new "
                "record disagree, and the values the golden record was made from are not known. "
                "Pass its source records as members=.",
                UserWarning,
                stacklevel=2,
            )
        return self.canonicalize([golden, mention], entity_id=entity_id)

    # -- internals ---------------------------------------------------------

    def _fields(self, records: Sequence[dict[str, Any]]) -> list[str]:
        """Every field any record carries, except the id: identity is not merged."""
        return [
            key
            for key in dict.fromkeys(k for record in records for k in record)
            if key != self.id_field
        ]

    def _strategy(self, field: str) -> str:
        return self.field_strategies.get(field, self.default_strategy)

    def _context(self, field: str, records: list[dict[str, Any]]) -> FieldContext:
        return FieldContext(
            field=field,
            records=records,
            id_field=self.id_field,
            timestamp_field=self.timestamp_field,
        )

    def _winner(self, field: str, records: list[dict[str, Any]]) -> int | None:
        """The index of the record whose value wins ``field``."""
        return _STRATEGIES[self._strategy(field)](self._context(field, records))

    # ------------------------------------------------------------------
    # Serialization (config-registry seam; no pickle)
    # ------------------------------------------------------------------

    @property
    def config(self) -> dict[str, Any]:
        """Serializable config: the strategy names and field bindings."""
        return {
            "default_strategy": self.default_strategy,
            "field_strategies": dict(self.field_strategies),
            "id_field": self.id_field,
            "timestamp_field": self.timestamp_field,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Canonicalizer":
        """Reconstruct a Canonicalizer from a :attr:`config` payload."""
        return cls(
            default_strategy=config.get("default_strategy", DEFAULT_STRATEGY),
            field_strategies=config.get("field_strategies"),
            id_field=config.get("id_field", "id"),
            timestamp_field=config.get("timestamp_field"),
        )

    def save(self, path: str | Path) -> None:
        """Persist the survivorship policy to ``path`` as a JSON artifact.

        Writes ``canonicalizer.json`` (version + type_name + config). No pickle,
        no code execution on load.

        Args:
            path: Directory to write the artifact into (created if absent).
        """
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = CanonicalizerManifest(
            version=CANONICALIZER_VERSION, type_name=self.type_name, config=self.config
        )
        (out_dir / _MANIFEST_FILENAME).write_text(manifest.model_dump_json(indent=2))
        logger.info("Saved Canonicalizer artifact to %s", out_dir)

    @classmethod
    def load(cls, path: str | Path) -> "Canonicalizer":
        """Reconstruct a Canonicalizer written by :meth:`save`.

        Args:
            path: Directory containing ``canonicalizer.json``.

        Returns:
            A Canonicalizer equivalent to the one that was saved.

        Raises:
            ValueError: If the artifact's ``version`` differs from the supported
                :data:`CANONICALIZER_VERSION` (an incompatible layout).
        """
        in_dir = Path(path)
        manifest = CanonicalizerManifest.model_validate_json(
            (in_dir / _MANIFEST_FILENAME).read_text()
        )
        if manifest.version != CANONICALIZER_VERSION:
            raise ValueError(
                f"Canonicalizer artifact version {manifest.version!r} differs from "
                f"supported {CANONICALIZER_VERSION!r}; cannot load."
            )
        return cls.from_config(manifest.config)
