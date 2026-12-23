"""Incremental single-record assignment against a persisted anchor set (M5 / W2.2).

A batch :meth:`Resolver.resolve` answers "given all these records at once, which
group together?" — but it returns only *id-sets*: positional, without stable
entity ids, and with **singletons dropped** (the Clusterer emits only connected
components with an edge; see ``clusterer.py`` / ``resolver.py``). That output
cannot answer the *incremental* question "here is one NEW record — which existing
entity does it belong to, or is it new?", because it retains no stable ids, no
records, and structurally cannot represent a record that matched nothing.

:class:`AnchorStore` fills that gap. It is built by a **dedicated pass** over a
prior batch (:meth:`AnchorStore.build`) that:

- runs the resolver once (which also builds any vector index in place), then
- enumerates **every** input record — including the ones the clusterer dropped
  as singletons — and mints each a **stable, monotonic entity id** from an
  append-only allocator. Minting walks the caller's input-list order (stable);
  what it deliberately avoids is keying ids off ``resolve()``'s set/graph output,
  whose iteration order is non-deterministic.

:meth:`AnchorStore.assign` then answers the incremental question for one new
record by reusing the resolver's *existing* seams — the vector index's
single-record kNN (or all-pairs when there is no index) for candidate anchors,
and the very same Comparator + Matcher judge the batch pipeline uses — and
returns a :class:`ClusterDelta` carrying a **stable** entity id: ``link`` to an
existing entity, or ``new`` with a freshly minted id.

The store round-trips through the same config-registry artifact seam as the
Resolver (no pickle): :meth:`save` delegates the pipeline to
:meth:`Resolver.save` (including a built FAISS index's sidecar state) and writes
a small ``anchor_store.json`` for the id bookkeeping; :meth:`load` reverses it in
a fresh process.
"""

import hashlib
import json
import logging
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import from_json, to_json, to_jsonable_python

from langres.core.models import ERCandidate, PairwiseJudgement, predicted_match
from langres.curation.assign_policy import AssignPolicy, decide
from langres.curation.entity_log import EntityEvent, EntityLog, Evidence, Move

if TYPE_CHECKING:
    from langres.core.resolver import Resolver

logger = logging.getLogger(__name__)

#: Bump when the ``anchor_store.json`` layout changes incompatibly.
ANCHOR_STORE_VERSION = "1"

#: The layout of a store with an ``AssignPolicy``, which keeps its data in an entity log.
LOGGED_STORE_VERSION: Literal["2"] = "2"
ENTITY_LOG_FILENAME: Literal["entities.jsonl"] = "entities.jsonl"


def _find_schema_factory(blocker: Any) -> Any | None:
    """Depth-first search for the first ``schema_factory`` reachable from ``blocker``.

    Returns the blocker's own ``schema_factory`` if it exposes one, else recurses
    into ``children`` at **arbitrary depth** (mirroring ``resolver._iter_vector_
    blockers``) so a ``CompositeBlocker`` wrapping another ``CompositeBlocker``
    still surfaces a nested child's factory. Returns ``None`` when nothing in the
    tree exposes one.
    """
    factory = getattr(blocker, "schema_factory", None)
    if factory is not None:
        return factory
    for child in getattr(blocker, "children", []):
        found = _find_schema_factory(child)
        if found is not None:
            return found
    return None


def _schema_factory(blocker: Any) -> Any:
    """Return a record->entity factory reachable from ``blocker``.

    ``AnchorStore`` normalizes raw records through the blocker's
    ``schema_factory``. ``AllPairsBlocker``/``VectorBlocker`` expose one directly.
    A ``CompositeBlocker`` (blocking-algebra union/intersection) owns no schema of
    its own but its children all share one — so recurse through ``children`` at
    any depth (composite-of-composites included, matching ``CompositeBlocker``'s
    own documented nesting) and use the first reachable factory (the recall-first
    ``KeyBlocker`` union ``VectorBlocker`` pattern therefore works). Only a blocker
    that neither exposes nor contains a ``schema_factory`` anywhere in its tree
    (e.g. a ``GLinkerAdapter``) raises an actionable error rather than a cryptic
    ``AttributeError`` in build/assign.
    """
    factory = _find_schema_factory(blocker)
    if factory is not None:
        return factory
    raise NotImplementedError(
        f"AnchorStore cannot normalize records via a {type(blocker).__name__}: "
        "no `schema_factory` on it or any nested child. Incremental assign needs "
        "a blocker (or composite of blockers) that reconstructs entities itself "
        "(AllPairsBlocker / VectorBlocker / a CompositeBlocker of them)."
    )


_MANIFEST_FILENAME = "anchor_store.json"
_RESOLVER_SUBDIR = "resolver"

#: The kinds of change an :meth:`AnchorStore.assign` can report. ``new`` and
#: ``link`` are the only two W2.2 produces (single-record assignment); the rest
#: are **reserved** so the wider entity-maintenance surface (W2.4 flywheel / M6)
#: can add them without reshaping this contract:
#: ``merge`` (fold two existing entities into one), ``split`` (break one entity
#: apart), ``reject`` (an assignment a reviewer overturned). ``review`` (a person has
#: to decide) is only produced by a store with an ``AssignPolicy``.
ClusterDeltaType = Literal["new", "link", "merge", "split", "reject", "review"]


class ClusterDelta(BaseModel):
    """The outcome of assigning one record against an :class:`AnchorStore`.

    Attributes:
        type: What happened — ``"new"`` (a fresh entity was minted) or
            ``"link"`` (the record attached to an existing entity). ``"merge"`` /
            ``"split"`` / ``"reject"`` are reserved (see :data:`ClusterDeltaType`).
        record_id: The assigned record's id (``entity.id`` after normalization).
        entity_id: The **stable** entity id the record now belongs to. For
            ``new`` this is freshly minted; for ``link`` it is the existing id.
            An assigned record's ``entity_id`` never changes on later assigns
            (the allocator is append-only), which is the guarantee incremental
            callers rely on. ``None`` only for ``review``, so only with an
            :class:`~langres.curation.assign_policy.AssignPolicy`; there a merge or
            split written to the log can also change it.
        matched_anchor_ids: Anchor record ids that cleared the match threshold —
            the evidence behind a ``link`` (empty for ``new``). More than one
            *distinct* entity among these is a merge signal; W2.2 links to the
            lowest-ordinal entity and leaves ``merge`` to a later milestone.
            **Also empty on the idempotent already-assigned-id ``link``** (that
            path returns the stored entity without re-judging, so it carries no
            fresh evidence and ``score`` is ``None``).
        score: The best matching score observed across the judged candidates
            (observability only); ``None`` when there were no candidates (or on
            the idempotent already-assigned-id path).
        reasoning: Optional human-readable note about the decision.
        evidence: With a policy, what the entity log stored about the decision,
            including the other candidate entities. Otherwise ``None``.
    """

    type: ClusterDeltaType
    record_id: str
    entity_id: str | None
    matched_anchor_ids: list[str] = Field(default_factory=list)
    score: float | None = None
    reasoning: str | None = None
    evidence: Evidence | None = None


class AnchorStoreManifest(BaseModel):
    """Typed shape of ``anchor_store.json`` — the store's id bookkeeping.

    The heavy pipeline (blocker/comparator/module/clusterer, plus a built vector
    index's sidecar state) is NOT stored here; it round-trips through the nested
    :meth:`Resolver.save` artifact under the ``resolver/`` subdirectory.

    Attributes:
        store_version: Layout version (see :data:`ANCHOR_STORE_VERSION`).
        entity_prefix: Prefix for minted entity ids (e.g. ``"e"`` -> ``"e0"``).
        next_ordinal: The next unused allocator ordinal (append-only cursor).
        anchor_ids: Anchor record ids in **corpus order** — index position ``i``
            in a vector index maps back to ``anchor_ids[i]``.
        records: ``record_id -> raw record dict`` for every anchor (needed to
            reconstruct anchor entities for the judge at assign time).
        assignments: ``record_id -> entity_id`` for every known record.
    """

    store_version: str
    entity_prefix: str
    next_ordinal: int
    anchor_ids: list[str]
    records: dict[str, dict[str, Any]]
    assignments: dict[str, str]


class LoggedStoreManifest(BaseModel):
    """Shape of ``anchor_store.json`` for a store with an ``AssignPolicy`` (version 2).

    Records and entities are not repeated here: the entity log is the only copy, so the
    two files cannot disagree.

    Attributes:
        store_version: :data:`LOGGED_STORE_VERSION`.
        entity_log: File name of the log, in the same folder.
        entity_prefix: Prefix for new entity ids.
        policy: The policy in force when the store was saved.
        event_count: How many events the log had when the store was saved.
        history_digest: :func:`history_digest` of those events. Later events and deleted
            content do not change it, so it stays valid until the next save.
        pipeline: Folder of the pipeline. Every save writes a new one and this name
            switches to it, so an interrupted save leaves the previous one in use.
        anchor_ids: Record ids by position in the saved vector index; empty without one.
        index_digest: :func:`index_digest` of that index; ``None`` without one.
    """

    model_config = ConfigDict(extra="forbid")

    store_version: Literal["2"] = LOGGED_STORE_VERSION
    entity_log: Literal["entities.jsonl"] = ENTITY_LOG_FILENAME
    entity_prefix: str
    policy: AssignPolicy
    event_count: int
    history_digest: str
    pipeline: str = Field(pattern=r"^resolver-[0-9a-f]{32}$")
    anchor_ids: list[str]
    index_digest: str | None


def history_digest(events: Sequence[EntityEvent]) -> str:
    """Identifies a history by who moved where, whatever fields events gain later."""
    digest = hashlib.sha256()
    for event in events:
        moves = [[move.record_id, move.before, move.after] for move in event.moves]
        digest.update(json.dumps([event.type, moves]).encode() + b"\n")
    return digest.hexdigest()


def index_digest(vectors: Any, texts: Sequence[str], record_ids: Sequence[str]) -> str:
    """Ties the rows of a vector index to their texts and records, in order."""
    digest = hashlib.sha256(json.dumps([vectors.shape, list(texts), list(record_ids)]).encode())
    if len(vectors):
        digest.update(vectors)
    return digest.hexdigest()


def read_manifest(path: Path) -> AnchorStoreManifest | LoggedStoreManifest:
    """Read an ``anchor_store.json`` of either version.

    Raises:
        ValueError: If the version is not supported.
    """
    data = json.loads(path.read_text())
    version = data.get("store_version") if isinstance(data, dict) else None
    if version == LOGGED_STORE_VERSION:
        return LoggedStoreManifest.model_validate(data)
    manifest = AnchorStoreManifest.model_validate(data)
    if version != ANCHOR_STORE_VERSION:
        raise ValueError(
            f"AnchorStore artifact version {version!r} differs from "
            f"supported {ANCHOR_STORE_VERSION!r} and {LOGGED_STORE_VERSION!r}; cannot load."
        )
    return manifest


class AnchorStore:
    """A persisted anchor set that answers incremental single-record assignment.

    Build one from a prior batch, then assign new records against it:

        resolver = Resolver.from_schema(CompanySchema, matcher="string")
        store = AnchorStore.build(resolver, records)   # dedicated pass
        delta = store.assign(new_record)               # -> ClusterDelta
        store.save("artifacts/anchors")
        reloaded = AnchorStore.load("artifacts/anchors")

    The store is a thin, composable unit *around* a Resolver — it owns only the
    id bookkeeping (records, ``record_id -> entity_id``, the monotonic allocator)
    and delegates all matching to the resolver's existing seams. It does not
    reach into the Resolver's internals beyond the public blocker/comparator/
    module/clusterer slots.

    **With a policy** the store also learns from the records it assigns::

        store = AnchorStore.build(resolver, records, policy=AssignPolicy(review_from=0.5))
        store.save("artifacts/anchors")      # from here on, every decision is on disk
        delta = store.assign(new_record)     # "link", "new" or "review"
        if delta.type == "review":
            store.place(delta.record_id, "e12")  # a person's answer; None = new entity

    Records and entities then live in :attr:`log`, an
    :class:`~langres.curation.entity_log.EntityLog`. Merges, splits and undo are events
    appended to that log, and the next ``assign`` follows them. Opt-in in this release,
    planned as the default in a later one.
    """

    def __init__(
        self,
        resolver: "Resolver",
        records: dict[str, dict[str, Any]],
        assignments: dict[str, str],
        anchor_ids: list[str],
        next_ordinal: int,
        entity_prefix: str = "e",
        *,
        policy: AssignPolicy | None = None,
        log: EntityLog | None = None,
    ) -> None:
        """Construct a store from already-computed bookkeeping.

        Prefer :meth:`build` (from a batch) or :meth:`load` (from disk); this
        constructor is the shared low-level entry both funnel through.

        Args:
            resolver: The built pipeline whose blocker/comparator/module/
                clusterer seams :meth:`assign` reuses.
            records: ``record_id -> raw record dict`` for every anchor.
            assignments: ``record_id -> entity_id`` for every known record.
            anchor_ids: Anchor record ids in corpus (index-position) order.
            next_ordinal: The next unused allocator ordinal.
            entity_prefix: Prefix for minted entity ids.
            policy: Switches on the behaviour described in :meth:`assign`.
            log: The history to continue, with a policy. Without one, a new history
                is started in memory from ``records`` and ``assignments``.

        Raises:
            ValueError: If ``policy.review_from`` is above the match threshold.
            NotImplementedError: If a policy is given but the resolver's vector index
                cannot take new records.
        """
        self._resolver = resolver
        self._records = records
        self._assignments = assignments
        self._anchor_ids = anchor_ids
        self._next_ordinal = next_ordinal
        self._entity_prefix = entity_prefix
        self._policy = policy
        self._log: EntityLog | None = None
        self._log_file: Path | None = None  # the file ``_log`` writes to, once saved
        self._upgrades: Path | None = None  # the version 1 folder this was loaded from
        self._indexed_texts: list[str] | None = None  # what ``_anchor_ids`` stand for
        if policy is not None:
            threshold = resolver.clusterer.threshold
            if policy.review_from is not None and policy.review_from > threshold:
                raise ValueError(
                    f"review_from={policy.review_from} is above the match threshold {threshold}"
                )
            self._check_index_can_grow()
            self._log = _start_log(records, assignments) if log is None else log

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        resolver: "Resolver",
        records: list[dict[str, Any]],
        *,
        entity_prefix: str = "e",
        policy: AssignPolicy | None = None,
    ) -> "AnchorStore":
        """Build an anchor store from a batch, minting a stable id for EVERY record.

        Runs ``resolver.resolve(records)`` once (which also builds any vector
        index in place, so :meth:`assign` can search it without re-embedding),
        then walks the records in input order minting entity ids: all members of
        one returned multi-record cluster share one freshly minted id, and every
        record the clusterer dropped as a singleton gets its **own** id. This
        singleton coverage is the correctness core — the most common incremental
        case is "matches nothing -> new", which requires the store to know about
        every prior record, including the ones ``resolve()`` never surfaces. The
        pass is clusterer-agnostic: it enumerates the record-id universe itself
        rather than trusting the clusterer to report singletons (no clusterer
        does).

        Args:
            resolver: A built, serializable Resolver (e.g. from
                ``Resolver.from_schema``). Records are fed as raw dicts, exactly
                as ``resolve()`` accepts them.
            records: The batch of raw record dicts to anchor on. Ids must be
                unique (the resolver's schema ``id`` field).
            entity_prefix: Prefix for minted entity ids (default ``"e"``).
            policy: Let later :meth:`assign` calls add to the searchable records,
                pick the best match and ask for review. The batch itself gets the same
                entity ids either way.

        Returns:
            An :class:`AnchorStore` with one stable entity id per input record.

        Raises:
            NotImplementedError: If the resolver's blocker exposes no
                ``schema_factory`` (e.g. a ``CompositeBlocker``).
            ValueError: If ``records`` contains duplicate ids, or, with a policy, a
                record whose content cannot be stored as JSON.
        """
        if policy is not None:  # before resolve(), which can cost money
            factory = _schema_factory(resolver.blocker)
            contents = [_content(factory, record, factory(record)) for record in records]
        clusters = resolver.resolve(records)

        # Re-normalize each record to read its stable id. This repeats the
        # normalization ``resolve()`` already did internally — a minor,
        # build-only duplicate cost (one pass, no network) accepted to keep the
        # id derivation self-contained rather than reaching into resolve()'s
        # internals; assign() does not pay it.
        factory = _schema_factory(resolver.blocker)
        anchor_ids: list[str] = [factory(record).id for record in records]
        if len(set(anchor_ids)) != len(anchor_ids):
            raise ValueError(
                "AnchorStore.build requires unique record ids; the input batch "
                "has duplicates (a repeated id would silently overwrite an "
                "assignment and burn an entity-id ordinal)."
            )
        records_by_id = dict(zip(anchor_ids, records if policy is None else contents))

        id_to_cluster: dict[str, frozenset[str]] = {}
        for raw_cluster in clusters:
            frozen = frozenset(raw_cluster)
            for record_id in raw_cluster:
                id_to_cluster[record_id] = frozen

        assignments: dict[str, str] = {}
        entity_of_cluster: dict[frozenset[str], str] = {}
        ordinal = 0

        for record_id in anchor_ids:
            cluster = id_to_cluster.get(record_id)
            if cluster is None:
                # A record no threshold-passing pair covered: its own singleton
                # entity (NOT dropped as the clusterer would).
                assignments[record_id] = f"{entity_prefix}{ordinal}"
                ordinal += 1
            else:
                if cluster not in entity_of_cluster:
                    entity_of_cluster[cluster] = f"{entity_prefix}{ordinal}"
                    ordinal += 1
                assignments[record_id] = entity_of_cluster[cluster]

        logger.info(
            "Built AnchorStore: %d records, %d entities (%d multi-record clusters)",
            len(anchor_ids),
            ordinal,
            len(entity_of_cluster),
        )
        return cls(
            resolver=resolver,
            records=records_by_id,
            assignments=assignments,
            anchor_ids=anchor_ids,
            next_ordinal=ordinal,
            entity_prefix=entity_prefix,
            policy=policy,
        )

    # ------------------------------------------------------------------
    # Incremental assignment
    # ------------------------------------------------------------------

    def assign(self, record: dict[str, Any]) -> ClusterDelta:
        """Assign one new record to an existing entity, or mint a new one.

        **With an** :class:`~langres.curation.assign_policy.AssignPolicy`:

        - Records assigned earlier are searched too, with their full content.
        - The best match wins, the oldest entity on a tie. Other possible entities are
          listed in ``evidence``; entities are never merged here.
        - The result is ``review`` (``entity_id`` is ``None``) if the best score is in
          the policy's review band, if nothing matched and the matcher abstained on a
          candidate, or if the possible matches include two entities that must be kept
          apart. The record is then not searched until :meth:`place` settles it.
        - One event per record is written to :attr:`log`. If scoring fails, nothing is
          written and the call can be repeated. That includes running out of budget, but
          the budget covers the life of the resolver, so repeat the call on a store with
          a fresh one: :meth:`save`, then :meth:`load`, which starts at the default.
        - Repeating a known id returns the decision that placed it, with the entity it
          is in today. Changed content under a known id is not stored.
        - Dates, decimals and similar values are stored as text. A record whose stored
          form the schema would read differently is refused before it is scored.

        The rest of this text describes the behaviour **without a policy**.

        Generates candidate anchors (the vector index's single-record kNN when
        the resolver blocks on a vector index, else all anchors), runs the
        resolver's own Comparator + Matcher judge on the ``(record, anchor)``
        pairs, and links the record to the matched entity — or mints a new one
        when nothing clears the clusterer threshold. The record's assignment is
        recorded (append-only), so assigning a record whose id is already known
        returns its existing entity id unchanged (idempotent, never renumbered).

        W2.2 boundary: assign matches against the anchor set fixed at
        :meth:`build` time. A newly-assigned record extends only the id map
        (``record_id -> entity_id``, so its own id is idempotent); its raw
        payload is **not** retained and it is **not** added to the searchable
        corpus/index — two distinct new ids that duplicate each other will each
        mint a ``new`` entity. This keeps the store's memory and persisted size
        bounded by the anchor set, not by the (unbounded) assign stream. Growing
        the searchable set across assigns (so later arrivals match earlier ones)
        is reserved for a later wave.

        Cost: with no vector index (e.g. an ``AllPairsBlocker`` pipeline) assign
        judges the record against **every** anchor — O(n) judge calls per record.
        With a *paid* judge (``matcher="zero_shot_llm"``/any paid ``Matcher``) that
        is O(n) paid calls per assign. They count against the resolver's
        cumulative ``budget_usd``, and going over it raises ``BudgetExceeded``;
        prefer a ``VectorBlocker`` (kNN candidates) or a cheap judge for
        incremental assignment at scale.

        This method mutates the store in place (it registers the record's
        assignment); a shared instance is not safe for concurrent ``assign``.

        Args:
            record: A raw record dict, same shape as :meth:`build` / ``resolve``.

        Returns:
            A :class:`ClusterDelta` with a stable ``entity_id`` and the delta
            ``type`` (``"link"`` or ``"new"``). On the idempotent
            already-assigned-id path the ``link`` carries empty
            ``matched_anchor_ids`` and ``score=None`` (no re-judging is done).
        """
        if self._policy is not None and self._log is not None:
            return self._assign_logged(record, self._policy, self._log)

        factory = _schema_factory(self._resolver.blocker)
        entity = factory(record)
        record_id: str = entity.id

        # Idempotent on record id: a record we have already assigned keeps its
        # entity id (append-only allocator never renumbers a prior assignment).
        # The record's CONTENT is not re-judged here — same id ⇒ same entity, by
        # contract; feed a genuinely-updated record under a fresh id to re-match.
        if record_id in self._assignments:
            return ClusterDelta(
                type="link",
                record_id=record_id,
                entity_id=self._assignments[record_id],
                reasoning="record id already assigned",
            )

        candidates = [
            self._candidate(factory, entity, anchor_id, similarity)
            for anchor_id, similarity in self._candidate_anchors(entity)
        ]
        judgements = self._judge(candidates)

        threshold = self._resolver.clusterer.threshold
        matched_anchor_ids: list[str] = []
        best_score: float | None = None
        for judgement in judgements:
            if judgement.score is not None:
                best_score = (
                    judgement.score if best_score is None else max(best_score, judgement.score)
                )
            if predicted_match(judgement, threshold) is True:
                anchor_id = (
                    judgement.right_id if judgement.left_id == record_id else judgement.left_id
                )
                matched_anchor_ids.append(anchor_id)

        # Distinct matched entities, in first-seen order. Every candidate anchor
        # is a known record, so its assignment always exists.
        matched_entity_ids: list[str] = []
        for anchor_id in matched_anchor_ids:
            entity_id = self._assignments[anchor_id]
            if entity_id not in matched_entity_ids:
                matched_entity_ids.append(entity_id)

        if matched_entity_ids:
            # >1 distinct entity is a merge signal; W2.2 links to the
            # lowest-ordinal (oldest) entity and reserves merge for later.
            resolved_entity_id = min(matched_entity_ids, key=self._ordinal_of)
            delta_type: ClusterDeltaType = "link"
            reasoning = f"linked to existing entity via {len(matched_anchor_ids)} matched anchor(s)"
        else:
            resolved_entity_id = self._mint()
            delta_type = "new"
            reasoning = "no anchor cleared the match threshold"

        # Register (append-only): makes assign idempotent on this record id. Only
        # the id->entity map grows; the raw record is deliberately NOT stored.
        # ``_records`` holds anchors only (the searchable/judgeable corpus fixed
        # at build time); a newly-assigned record is never an anchor (W2.2
        # boundary) and nothing reads its payload back, so persisting it would be
        # unbounded dead weight in memory and in anchor_store.json.
        self._assignments[record_id] = resolved_entity_id

        return ClusterDelta(
            type=delta_type,
            record_id=record_id,
            entity_id=resolved_entity_id,
            matched_anchor_ids=matched_anchor_ids,
            score=best_score,
            reasoning=reasoning,
        )

    def entity_id_of(self, record_id: str) -> str | None:
        """Return the stable entity id assigned to ``record_id``, or ``None``.

        ``None`` means unknown or, with a policy, waiting for review.
        """
        if self._log is not None:
            state = self._log.state
            return state.entity_of(record_id) if record_id in state else None
        return self._assignments.get(record_id)

    @property
    def assignments(self) -> dict[str, str]:
        """A copy of the full ``record_id -> entity_id`` map (read-only)."""
        if self._log is not None:
            state = self._log.state
            placed = ((r, state.entity_of(r)) for r in state.record_ids)
            return {r: entity_id for r, entity_id in placed if entity_id is not None}
        return dict(self._assignments)

    @property
    def entity_ids(self) -> set[str]:
        """The set of distinct entity ids currently known to the store."""
        return set(self.assignments.values())

    @property
    def policy(self) -> AssignPolicy | None:
        """The policy in force, or ``None`` for the behaviour without one."""
        return self._policy

    @property
    def log(self) -> EntityLog | None:
        """The history of this store; ``None`` without a policy.

        ``log.state.in_review`` lists the records waiting for :meth:`place`. Read this
        property again after the first :meth:`save`, which moves the history to a file.
        """
        return self._log

    # ------------------------------------------------------------------
    # With an AssignPolicy
    # ------------------------------------------------------------------

    def place(self, record_id: str, entity_id: str | None) -> ClusterDelta:
        """Settle a record in review: put it in ``entity_id``, or ``None`` for a new entity.

        Repeating the same answer changes nothing.

        Raises:
            RuntimeError: If the store has no policy.
            KeyError: If the record is unknown.
            ValueError: If the record is already in another entity, or the entity does
                not exist or must be kept apart from the record.
        """
        log = self._log
        if log is None:
            raise RuntimeError("place() needs a store with an AssignPolicy")
        current = log.state.entity_of(record_id)
        if current is not None:
            delta = self._known(log, record_id)
            if current == entity_id or (entity_id is None and delta.type == "new"):
                return delta
            raise ValueError(f"record {record_id!r} is already in {current!r}")
        target = log.next_entity_id(self._entity_prefix) if entity_id is None else entity_id
        log.append(
            "new" if entity_id is None else "link",
            [Move(record_id=record_id, before=None, after=target)],
        )
        return self._known(log, record_id, reasoning="placed after review")

    def _assign_logged(
        self, record: dict[str, Any], policy: AssignPolicy, log: EntityLog
    ) -> ClusterDelta:
        factory = _schema_factory(self._resolver.blocker)
        entity = factory(record)
        record_id: str = entity.id
        content = _content(factory, record, entity)
        state = log.state
        if record_id in state:
            if log.has_content(record_id) and log.content(record_id) != content:
                logger.warning(
                    "record %r is already stored with other content; the new content was "
                    "ignored. Use a new id for a changed record.",
                    record_id,
                )
            return self._known(log, record_id)

        found = self._searchable(factory, entity, log)
        candidates = [
            ERCandidate(
                left=entity,
                right=factory(log.content(other)),
                blocker_name="anchor_store",
                similarity_score=similarity,
            )
            for other, similarity in found
        ]
        judgements = {
            j.right_id if j.left_id == record_id else j.left_id: j
            for j in self._calibrated(self._judge(candidates))
        }

        def are_apart(entity_ids: Sequence[str]) -> bool:
            return state.are_apart(r for e in entity_ids for r in state.members(e))

        decision = decide(
            [(r, cast(str, state.entity_of(r)), judgements.get(r)) for r, _ in found],
            threshold=self._resolver.clusterer.threshold,
            review_from=policy.review_from,
            entities=state.entity_ids,
            are_apart=are_apart,
        )
        after = decision.entity_id
        if decision.type == "new":
            after = log.next_entity_id(self._entity_prefix)
        log.append(
            decision.type,
            [Move(record_id=record_id, before=None, after=after)],
            records={record_id: content},
            evidence=decision.evidence,
        )
        return self._known(log, record_id, reasoning=decision.reasoning)

    def _known(
        self, log: EntityLog, record_id: str, reasoning: str = "record id already assigned"
    ) -> ClusterDelta:
        """The decision that placed a stored record, with the entity it is in today."""
        entity_id = log.state.entity_of(record_id)
        placed_by: EntityEvent = next(
            event
            for event in reversed(log.events)
            if event.type in ("new", "link", "review")
            and any(move.record_id == record_id for move in event.moves)
        )
        evidence = placed_by.evidence
        return ClusterDelta(
            type="review" if entity_id is None else placed_by.type,
            record_id=record_id,
            entity_id=entity_id,
            matched_anchor_ids=[] if evidence is None else list(evidence.matched_record_ids),
            score=None if evidence is None else evidence.score,
            reasoning=reasoning,
            evidence=evidence,
        )

    def _searchable(
        self, factory: Any, entity: Any, log: EntityLog
    ) -> list[tuple[str, float | None]]:
        """Stored records to compare with: those in an entity whose content is known."""
        placed = self._placed(log)
        blocker = self._vector_blocker()
        if blocker is None:
            return [(record_id, None) for record_id in placed]
        self._sync_index(blocker, factory, log, placed)
        if not placed:
            return []
        # Records that went back to review stay in the index; look past them.
        hidden = len(self._anchor_ids) - len(placed)
        pairs = self._nearest(blocker, entity, blocker.k_neighbors + hidden)
        allowed = set(placed)
        return [pair for pair in pairs if pair[0] in allowed][: blocker.k_neighbors]

    @staticmethod
    def _placed(log: EntityLog) -> list[str]:
        state = log.state
        return [
            r for r in state.record_ids if state.entity_of(r) is not None and log.has_content(r)
        ]

    def _sync_index(self, blocker: Any, factory: Any, log: EntityLog, placed: list[str]) -> None:
        """Make the vector index cover ``placed``, embedding as little as possible.

        The log is the truth and the index only a cache of it. The index is rebuilt if
        it holds something else than expected (``resolve()`` on other records replaces
        it, a crash can interrupt a save) or a record whose content was deleted.
        """

        def text(record_id: str) -> str:
            result: str = blocker.text_field_extractor(factory(log.content(record_id)))
            return result

        index = blocker.vector_index
        if not placed:
            index.clear()
            self._anchor_ids, self._indexed_texts = [], []
            return
        intact = bool(self._anchor_ids) and all(log.has_content(r) for r in self._anchor_ids)
        if intact and self._indexed_texts is None:
            self._indexed_texts = [text(r) for r in self._anchor_ids]
        if not intact or getattr(index, "_corpus_texts", None) != self._indexed_texts:
            texts = [text(r) for r in placed]
            self._anchor_ids = []  # if embedding fails, the next call starts over
            index.create_index(texts)
            self._anchor_ids, self._indexed_texts = placed, texts
            return
        indexed = set(self._anchor_ids)
        if fresh := [r for r in placed if r not in indexed]:
            texts = [text(r) for r in fresh]
            index.add(texts)
            self._anchor_ids = [*self._anchor_ids, *fresh]
            self._indexed_texts = [*(self._indexed_texts or []), *texts]

    def _check_index_can_grow(self) -> None:
        blocker = self._vector_blocker()
        if blocker is None:
            return
        for method in ("add", "clear", "contents"):
            if not callable(getattr(blocker.vector_index, method, None)):
                raise NotImplementedError(
                    "an AssignPolicy needs a vector index that can take new records, such as "
                    f"FAISSIndex; {type(blocker.vector_index).__name__} has no {method}()"
                )

    def _calibrated(self, judgements: list[PairwiseJudgement]) -> list[PairwiseJudgement]:
        """Map scores as ``resolve`` does, so that they fit the clusterer's threshold."""
        calibrator = self._resolver.calibrator
        if calibrator is None:
            return judgements
        return [
            j
            if j.score is None
            else j.model_copy(update={"score": calibrator.transform([j.score])[0]})
            for j in judgements
        ]

    # ------------------------------------------------------------------
    # Candidates and scoring
    # ------------------------------------------------------------------

    def _vector_blocker(self) -> Any | None:
        """The first reachable vector blocker, or ``None``."""
        # Lazy import (module-load circular-import safety, like `load`); reusing
        # the canonical walk guarantees we search the index resolve() built.
        from langres.core._model_run import iter_vector_blockers

        return next(iter(iter_vector_blockers(self._resolver.blocker)), None)

    def _candidate_anchors(self, entity: Any) -> list[tuple[str, float | None]]:
        """``(anchor_id, similarity)`` pairs to judge ``entity`` against.

        Reuses the vector index's single-record ``search`` (the thin
        new-record-against-built-corpus path) when the resolver blocks on a
        vector index — attaching the same distance->similarity the batch path
        computes, so an ``EmbeddingScoreMatcher`` (which scores off
        ``similarity_score``) works incrementally. Falls back to every anchor
        (``similarity`` ``None``) when there is no index (e.g. an
        ``AllPairsBlocker``), the correct all-pairs behaviour for one new record.

        The vector source is found via the model's own
        :func:`~langres.core._model_run.iter_vector_blockers` — the *same* walk
        ``resolve()`` used to build the index — so a ``VectorBlocker`` nested
        (at any depth) inside a ``CompositeBlocker`` is searched against exactly
        the index that was built for it. The first reachable vector blocker
        supplies the kNN candidates; the judge still runs over all of them.
        """
        blocker = self._vector_blocker()
        if blocker is None or not self._anchor_ids:
            return [(anchor_id, None) for anchor_id in self._anchor_ids]
        return self._nearest(blocker, entity, blocker.k_neighbors)

    def _nearest(self, blocker: Any, entity: Any, k: int) -> list[tuple[str, float | None]]:
        """The ``k`` indexed records nearest to ``entity``, with their similarity."""
        text = blocker.text_field_extractor(entity)
        k = min(k, len(self._anchor_ids))
        # Pass the blocker's query_prompt so an asymmetric/instructional embedder
        # encodes the assign query exactly as the batch path does (vector.py).
        distances, indices = blocker.vector_index.search(
            text,
            k,
            query_prompt=blocker.query_prompt,
        )
        similarities = blocker.vector_index.to_similarities(distances)
        # Skip -1 padding: a fusion/hybrid index (e.g. QdrantHybridIndex) pads
        # short result sets with -1 even when k <= ntotal. Indexing a bare list
        # with -1 would silently wrap to the last anchor -> a phantom match.
        pairs: list[tuple[str, float | None]] = []
        for raw_index, similarity in zip(indices.tolist(), similarities.tolist()):
            index = int(raw_index)
            if index >= 0:
                pairs.append((self._anchor_ids[index], float(similarity)))
        return pairs

    def _candidate(
        self, factory: Any, entity: Any, anchor_id: str, similarity: float | None
    ) -> ERCandidate[Any]:
        """Build a ``(new_record, anchor)`` candidate pair for the judge."""
        anchor_entity = factory(self._records[anchor_id])
        return ERCandidate(
            left=entity,
            right=anchor_entity,
            blocker_name="anchor_store",
            similarity_score=similarity,
        )

    def _judge(self, candidates: list[ERCandidate[Any]]) -> list[PairwiseJudgement]:
        """Score candidates with the resolver's SAME comparator, cap and ledger.

        Scores through :meth:`~langres.core.resolver.Resolver._scorer`, NOT the
        raw ``resolver.module``: every ``assign`` bills against the same
        ``budget_usd`` ledger as the Resolver's own ``resolve``/``predict``, so
        one Resolver means one cumulative budget no matter which seam spends it.
        Reaching through the public ``.module`` attribute -- as this did -- ran a
        paid ``LLMMatcher`` with no budget guard at all, and an ``AnchorStore``
        is exactly the long-lived, many-``assign`` object that turns that into a
        real bill.
        """
        comparator = self._resolver.comparator
        if comparator is not None:
            candidates = [
                candidate.model_copy(
                    update={"comparison": comparator.compare(candidate.left, candidate.right)}
                )
                for candidate in candidates
            ]
        return list(self._resolver._scorer().forward(iter(candidates)))

    def _mint(self) -> str:
        """Mint the next stable entity id from the append-only allocator."""
        entity_id = f"{self._entity_prefix}{self._next_ordinal}"
        self._next_ordinal += 1
        return entity_id

    def _ordinal_of(self, entity_id: str) -> int:
        """Parse an entity id's ordinal for oldest-wins tie-breaking."""
        return int(entity_id[len(self._entity_prefix) :])

    # ------------------------------------------------------------------
    # Persistence (config-registry seam; no pickle)
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the store to ``path`` as a self-describing artifact.

        Delegates the pipeline to :meth:`Resolver.save` under a ``resolver/``
        subdirectory (which persists a built vector index's sidecar state), and
        writes ``anchor_store.json`` for the id bookkeeping. No pickle, no code
        execution on load.

        **With a policy**, records and entities go to ``entities.jsonl`` in the same
        folder instead. The first save moves the store to that file: from then on every
        decision is on disk when ``assign`` or ``place`` returns, and later saves to
        the same folder refresh the pipeline, its vector index and the policy. Saving
        to another folder writes a complete copy; the store keeps using the first.

        After deleting a record's content through :attr:`log`, save again: a saved
        vector index holds the text of its records. A save that is interrupted leaves
        the previous one in use.

        Args:
            path: Directory to write the artifact into (created if absent).

        Raises:
            FileExistsError: If the folder holds the history of another store or an
                unfinished save, or, with a policy, any store other than this one. A
                store with a policy replaces a store without one only in the folder it
                was loaded from.
        """
        out_dir = Path(path)
        log_file = (out_dir / ENTITY_LOG_FILENAME).resolve()
        if log_file.exists() and log_file != self._log_file:
            if _is_unfinished(out_dir):
                raise FileExistsError(
                    f"{out_dir} holds an unfinished save: no store uses its "
                    f"{ENTITY_LOG_FILENAME}. Delete that file, or choose another folder."
                )
            raise FileExistsError(f"{log_file} is the history of another store")
        if self._policy is not None and self._log is not None:
            self._save_logged(out_dir, log_file, self._policy, self._log)
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        self._resolver.save(out_dir / _RESOLVER_SUBDIR)
        manifest = AnchorStoreManifest(
            store_version=ANCHOR_STORE_VERSION,
            entity_prefix=self._entity_prefix,
            next_ordinal=self._next_ordinal,
            anchor_ids=self._anchor_ids,
            records=self._records,
            assignments=self._assignments,
        )
        (out_dir / _MANIFEST_FILENAME).write_text(manifest.model_dump_json(indent=2))
        logger.info("Saved AnchorStore artifact to %s", out_dir)

    def _save_logged(
        self, out_dir: Path, log_file: Path, policy: AssignPolicy, log: EntityLog
    ) -> None:
        ours = log_file == self._log_file
        upgrade = log_file.parent == self._upgrades
        manifest_file = out_dir / _MANIFEST_FILENAME
        if manifest_file.exists() and not ours and not upgrade:
            raise FileExistsError(f"{manifest_file} belongs to another store")

        blocker = self._vector_blocker()
        digest = None
        if blocker is not None:
            factory = _schema_factory(self._resolver.blocker)
            self._sync_index(blocker, factory, log, self._placed(log))
            if (contents := blocker.vector_index.contents()) is not None:
                vectors, texts = contents
                digest = index_digest(vectors, texts, self._anchor_ids)

        pipeline = out_dir / f"{_RESOLVER_SUBDIR}-{uuid.uuid4().hex}"
        temporary = out_dir / f"{_MANIFEST_FILENAME}.tmp"
        manifest = LoggedStoreManifest(
            entity_prefix=self._entity_prefix,
            policy=policy,
            event_count=len(log.events),
            history_digest=history_digest(log.events),
            pipeline=pipeline.name,
            anchor_ids=[] if blocker is None else self._anchor_ids,
            index_digest=digest,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        wrote_log = False
        try:
            self._resolver.save(pipeline)
            if not ours:
                log.save(log_file)
                wrote_log = True
            temporary.write_text(manifest.model_dump_json(indent=2))
            temporary.replace(manifest_file)  # from here on, the folder is this save
        except BaseException:
            shutil.rmtree(pipeline, ignore_errors=True)
            temporary.unlink(missing_ok=True)
            if wrote_log:
                log_file.unlink()
            raise
        if self._log_file is None:
            self._log, self._log_file = EntityLog(log_file), log_file

        # Only names this method made; something like "resolver-20261223" is not ours.
        made_here = re.compile(rf"{_RESOLVER_SUBDIR}-[0-9a-f]{{32}}")
        stale = [p for p in out_dir.iterdir() if made_here.fullmatch(p.name) and p != pipeline]
        if upgrade and not ours:
            stale.append(out_dir / _RESOLVER_SUBDIR)
            self._upgrades = None
        for folder in stale:
            shutil.rmtree(folder)
        logger.info("Saved AnchorStore artifact to %s", out_dir)

    @classmethod
    def load(cls, path: str | Path, *, policy: AssignPolicy | None = None) -> "AnchorStore":
        """Reconstruct a store written by :meth:`save`, pipeline and all.

        Rebuilds the Resolver from its artifact (restoring a built vector
        index's state, so :meth:`assign` can search it) and rehydrates the id
        bookkeeping from ``anchor_store.json``.

        A store saved with a policy keeps it. A store saved without one behaves as
        before, unless ``policy`` switches it on: entity ids stay, but records that were
        assigned without their content cannot be searched. A warning says how many.
        Loading never changes the folder; :meth:`save` makes the switch permanent, and
        langres versions without policies can then no longer read it.

        Args:
            path: Directory containing ``anchor_store.json`` and ``resolver/``.
            policy: Replaces the saved policy, or switches it on.

        Returns:
            An :class:`AnchorStore` equivalent to the one that was saved.

        Raises:
            ValueError: If the artifact's ``store_version`` is not supported (an
                incompatible layout), mirroring ``Resolver.load``'s own version
                guard, or if its entity log is damaged or belongs to another store.
            FileNotFoundError: If the entity log of the store is missing.
        """
        from langres.core.resolver import Resolver

        in_dir = Path(path)
        if _is_unfinished(in_dir) and not (in_dir / _MANIFEST_FILENAME).exists():
            raise FileNotFoundError(f"{in_dir} holds an unfinished save, not a store")
        manifest = read_manifest(in_dir / _MANIFEST_FILENAME)
        if isinstance(manifest, LoggedStoreManifest):
            log_file = (in_dir / manifest.entity_log).resolve()
            if not log_file.exists():
                raise FileNotFoundError(f"{log_file} is missing; it holds the store's records")
            log = EntityLog(log_file)
            if len(log.events) < manifest.event_count:
                raise ValueError(
                    f"{log_file} is missing events: it has {len(log.events)}, but had "
                    f"{manifest.event_count} when the store was saved"
                )
            if history_digest(log.events[: manifest.event_count]) != manifest.history_digest:
                raise ValueError(f"{log_file} does not belong to this store")
            store = cls(
                resolver=Resolver.load(in_dir / manifest.pipeline),
                records={},
                assignments={},
                anchor_ids=manifest.anchor_ids,
                next_ordinal=0,
                entity_prefix=manifest.entity_prefix,
                policy=policy or manifest.policy,
                log=log,
            )
            store._log_file = log_file
            if (blocker := store._vector_blocker()) is not None:
                digest = None
                if (contents := blocker.vector_index.contents()) is not None:
                    vectors, texts = contents
                    digest = index_digest(vectors, texts, manifest.anchor_ids)
                if digest is None or digest != manifest.index_digest:
                    logger.warning("the vector index in %s does not fit; rebuilding it", in_dir)
                    store._anchor_ids = []
            return store
        if policy is not None and (lost := len(manifest.assignments) - len(manifest.records)):
            logger.warning(
                "%d of %d records were assigned without a policy, so their content was not "
                "kept. They stay in their entities but new records cannot match them.",
                lost,
                len(manifest.assignments),
            )
        resolver = Resolver.load(in_dir / _RESOLVER_SUBDIR)
        store = cls(
            resolver=resolver,
            records=manifest.records,
            assignments=manifest.assignments,
            anchor_ids=manifest.anchor_ids,
            next_ordinal=manifest.next_ordinal,
            entity_prefix=manifest.entity_prefix,
            policy=policy,
        )
        if policy is not None:
            store._upgrades = in_dir.resolve()
        return store


def _is_unfinished(folder: Path) -> bool:
    """Whether ``folder`` has an entity log that no manifest refers to.

    The manifest is written last and a store only starts to use the log after that, so
    such a log is a copy that nobody has written to.
    """
    if not (folder / ENTITY_LOG_FILENAME).exists():
        return False
    manifest = folder / _MANIFEST_FILENAME
    return not manifest.exists() or isinstance(read_manifest(manifest), AnchorStoreManifest)


def _start_log(records: Mapping[str, dict[str, Any]], assignments: Mapping[str, str]) -> EntityLog:
    """A history in memory that leads to ``assignments``, one event per record."""
    log = EntityLog()
    started: set[str] = set()
    for record_id, entity_id in assignments.items():
        log.append(
            "link" if entity_id in started else "new",
            [Move(record_id=record_id, before=None, after=entity_id)],
            records={record_id: records.get(record_id)},
        )
        started.add(entity_id)
    return log


def _content(factory: Any, record: Any, entity: Any) -> dict[str, Any]:
    """The record as the log will store it: dates, decimals and the like become text.

    Raises:
        ValueError: If JSON cannot hold it, or if the schema reads the stored form as
            something else, because later records would be compared with that.
    """
    try:
        content: dict[str, Any] = to_jsonable_python(dict(record))
        if from_json(to_json(content)) == content and factory(content) == entity:
            return content
    except (TypeError, ValueError):
        pass  # reported below, without the content
    raise ValueError(
        f"record {entity.id!r} cannot be stored: its content must survive JSON and give the "
        "same values again. Convert NaN to None, and dates in untyped fields to text."
    )
