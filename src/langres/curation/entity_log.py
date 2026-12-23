"""One append-only history of which record belongs to which entity, and why.

Linking a new record, merging two entities, splitting one and undoing either are all
the same kind of fact: some records changed entity. :class:`EntityLog` stores those
facts as :class:`EntityEvent` lines, together with the full content of each record.
Who belongs to what *now* is never stored; :func:`replay` computes it from the events,
so it cannot disagree with the history.

.. code-block:: python

    log = EntityLog("entities.jsonl")
    log.append("new", [Move(record_id="r1", before=None, after="e0")], records={"r1": r1})
    log.append("new", [Move(record_id="r2", before=None, after="e1")], records={"r2": r2})
    merged = log.append("merge", [Move(record_id="r2", before="e1", after="e0")])
    log.append(
        "split",
        [Move(record_id="r2", before="e0", after="e1")],
        keep_apart=[["r1"], ["r2"]],  # leave out to allow the same merge again
        undoes=merged.seq,
    )
    log.state.members("e0")  # ["r1"]

The log checks and stores decisions; it does not make them. Which entity a record is
linked to, and where later arrivals go when a merge is undone, is up to the caller.

**The file** is JSON Lines: a header, then one line per event. The content of a record
is on the line of the event that introduced it, so one write holds both or neither.
"""

import copy
import json
import logging
import os
import shutil
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-Unix platforms only
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_FORMAT = "langres-entity-log"

#: Bump whenever an older langres could not read a new file, or would misread it. That
#: includes accepting an event that :class:`EntityState` refuses today.
ENTITY_LOG_VERSION = 1

EntityEventType = Literal["new", "link", "merge", "split", "reject", "review"]

#: The events that place a record which is in no entity yet.
_PLACING = ("new", "link", "review")


class _Frozen(BaseModel):
    # Unknown fields are refused: dropping one would lose it for good when a delete
    # rewrites the file. Inputs stay out of error messages because they can be personal.
    model_config = ConfigDict(
        frozen=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


class Move(_Frozen):
    """One record changing entity.

    Attributes:
        record_id: The source record.
        before: Its entity until now; ``None`` if it was unknown or in review.
        after: Its entity from now on; ``None`` puts it in review, in no entity.
    """

    record_id: str
    before: str | None
    after: str | None


class Evidence(_Frozen):
    """Why an event happened.

    Attributes:
        matched_record_ids: The **source records** that matched. Undoing a merge uses
            them to decide which side a later arrival belongs to.
        candidate_entity_ids: Every entity that was considered. Required when a record
            goes to review, because the reviewer has to see them all.
        score: Score of the best candidate.
        threshold: The threshold in force.
        runner_up_entity_id: The second-best entity.
        runner_up_score: Its score.
    """

    matched_record_ids: tuple[str, ...] = ()
    candidate_entity_ids: tuple[str, ...] = ()
    score: float | None = None
    threshold: float | None = None
    runner_up_entity_id: str | None = None
    runner_up_score: float | None = None


class EntityEvent(_Frozen):
    """One entry of the history.

    There is no "undo" type: undoing a merge is a ``split``, and undoing a split is a
    ``merge``, with ``undoes`` naming the event it reverses.

    Attributes:
        seq: Position in the log, from 0.
        type: ``new`` (records start an entity), ``link`` (records join one),
            ``review`` (a record is known but in no entity until a person places it),
            ``merge``, ``split``, or ``reject`` (a proposed match was ruled out:
            nothing moves, ``keep_apart`` says what was ruled out).
        moves: Every record that changed entity.
        evidence: Why, if known.
        keep_apart: Two or more groups of record ids that must not share an entity from
            now on. Stored as groups, not pairs, so its size is that of the groups.
        undoes: ``seq`` of the merge or split this event reverses. The block that event
            set through ``keep_apart`` is lifted.
    """

    seq: int
    type: EntityEventType
    moves: tuple[Move, ...] = ()
    evidence: Evidence | None = None
    keep_apart: tuple[tuple[str, ...], ...] = ()
    undoes: int | None = None

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if self.type == "reject":
            if self.moves or not self.keep_apart:
                raise ValueError("a reject moves nothing and needs keep_apart")
        elif not self.moves:
            raise ValueError(f"a {self.type} must move at least one record")
        if len({m.record_id for m in self.moves}) != len(self.moves):
            raise ValueError("a record is moved more than once")
        if self.keep_apart:
            if self.type not in ("split", "reject"):
                raise ValueError("only a split or a reject can set keep_apart")
            if len(self.keep_apart) < 2 or not all(self.keep_apart):
                raise ValueError("keep_apart needs two or more sides, none of them empty")
            if len(set().union(*self.keep_apart)) != sum(len(set(s)) for s in self.keep_apart):
                raise ValueError("a record is on both sides of keep_apart")
        if self.undoes is not None and self.type not in ("merge", "split"):
            raise ValueError("only a merge or a split can undo an event")
        to_review = any(m.after is None for m in self.moves)
        if to_review and (self.type == "review" or self.undoes is not None):
            if self.evidence is None or not self.evidence.candidate_entity_ids:
                raise ValueError("a record sent to review needs evidence.candidate_entity_ids")
        return self


class EntityState:
    """Who belongs to which entity after a number of events. Read-only.

    Get one from :attr:`EntityLog.state` (kept up to date) or :func:`replay`.
    """

    def __init__(self) -> None:
        self._events: list[EntityEvent] = []
        self._entity_of: dict[str, str | None] = {}  # None = in review
        self._arrival: dict[str, int] = {}
        self._joined: dict[str, int] = {}  # record -> the event that last moved it
        self._members: dict[str, set[str]] = {}  # every id ever used, in creation order
        self._absorbed_by: dict[str, str] = {}  # only for entities without members
        self._undone: set[int] = set()
        self._sides: dict[str, dict[int, int]] = {}  # record -> {event: side of keep_apart}

    # -- reading -----------------------------------------------------------

    @property
    def record_ids(self) -> list[str]:
        """Every known record, in arrival order."""
        return list(self._entity_of)

    @property
    def entity_ids(self) -> list[str]:
        """Every entity that has members, oldest first."""
        return [e for e, members in self._members.items() if members]

    @property
    def in_review(self) -> list[str]:
        """The records waiting for a person to place them, in arrival order."""
        return [r for r, entity_id in self._entity_of.items() if entity_id is None]

    def __contains__(self, record_id: object) -> bool:
        """Whether the record is known, in an entity or in review."""
        return record_id in self._entity_of

    def entity_of(self, record_id: str) -> str | None:
        """The record's entity, or ``None`` while it is in review.

        Raises:
            KeyError: If the record is unknown.
        """
        if record_id not in self._entity_of:
            raise KeyError(f"unknown record {record_id!r}")
        return self._entity_of[record_id]

    def members(self, entity_id: str) -> list[str]:
        """The entity's records in arrival order; empty if it was merged away.

        Raises:
            KeyError: If the id was never used.
        """
        if entity_id not in self._members:
            raise KeyError(f"unknown entity {entity_id!r}")
        return sorted(self._members[entity_id], key=self._arrival.__getitem__)

    def resolve(self, entity_id: str) -> str | None:
        """The entity an id stands for today: itself, or the one it was merged into.

        ``None`` if it has no members left without having been merged.

        Raises:
            KeyError: If the id was never used.
        """
        if entity_id not in self._members:
            raise KeyError(f"unknown entity {entity_id!r}")
        current: str | None = entity_id
        while current is not None and not self._members[current]:
            current = self._absorbed_by.get(current)
        return current

    def next_entity_id(self, prefix: str = "e") -> str:
        """An id that was never used. It is taken once an event uses it."""
        ordinal = len(self._members)
        while f"{prefix}{ordinal}" in self._members:
            ordinal += 1
        return f"{prefix}{ordinal}"

    def are_apart(self, record_ids: Iterable[str]) -> bool:
        """Whether these records include two that must not share an entity."""
        return self._separated_by(set(record_ids)) is not None

    # -- changing (EntityLog and replay only) ------------------------------

    def _check(self, event: EntityEvent) -> None:
        """Raise ``ValueError`` if ``event`` cannot come next."""
        if event.seq != len(self._events):
            raise ValueError(f"expected event {len(self._events)}, got {event.seq}")
        self._check_ids(event)
        if event.undoes is not None:
            self._check_undo(event, event.undoes)
        for move in event.moves:
            known = move.record_id in self._entity_of
            current = self._entity_of.get(move.record_id)
            if not known and (event.type not in _PLACING or move.before is not None):
                raise ValueError(f"unknown record {move.record_id!r}")
            if move.before != current:
                raise ValueError(
                    f"record {move.record_id!r} is in {current!r}, not {move.before!r}"
                )
        if event.undoes is None:
            self._check_moves(event)
        self._check_apart(event)

    def _check_ids(self, event: EntityEvent) -> None:
        evidence = event.evidence or Evidence()
        for record_id in (*evidence.matched_record_ids, *(r for s in event.keep_apart for r in s)):
            if record_id not in self._entity_of:
                raise ValueError(f"unknown record {record_id!r}")
        for entity_id in (*evidence.candidate_entity_ids, evidence.runner_up_entity_id):
            if entity_id is not None and entity_id not in self._members:
                raise ValueError(f"unknown entity {entity_id!r}")

    def _check_undo(self, event: EntityEvent, seq: int) -> None:
        opposite = "merge" if event.type == "split" else "split"
        if not 0 <= seq < len(self._events) or self._events[seq].type != opposite:
            raise ValueError(f"event {seq} is not an earlier {opposite}")
        if seq in self._undone:
            raise ValueError(f"event {seq} is already undone")
        target = self._events[seq].moves
        inverse = {Move(record_id=m.record_id, before=m.after, after=m.before) for m in target}
        if missing := inverse - set(event.moves):
            names = sorted(m.record_id for m in missing)
            raise ValueError(f"undoing event {seq} must put back {names}")
        sources = {m.after for m in target} - {None}
        homes = {m.before for m in target} | {None}
        for move in set(event.moves) - inverse:
            if move.before not in sources or move.after not in homes:
                raise ValueError(
                    f"undoing event {seq} cannot move {move.record_id!r} between entities "
                    "that event did not touch"
                )
            if self._joined[move.record_id] < seq:
                raise ValueError(
                    f"undoing event {seq} cannot move {move.record_id!r}, which was in "
                    f"{move.before!r} before that event"
                )

    def _check_moves(self, event: EntityEvent) -> None:
        """The rules of each type, for an event that is not an undo."""
        befores = {m.before for m in event.moves}
        afters = {m.after for m in event.moves}
        sources = {e for e in befores if e is not None}
        targets = {e for e in afters if e is not None}
        if event.type in _PLACING and befores != {None}:
            raise ValueError(f"a {event.type} can only place records that are in no entity")
        if event.type in ("merge", "split") and None in befores:
            raise ValueError(f"a record in review cannot be part of a {event.type}")
        if event.type == "review":
            if afters != {None}:
                raise ValueError("a record in review is in no entity")
            if known := [m.record_id for m in event.moves if m.record_id in self._entity_of]:
                raise ValueError(f"already in review: {known}")
            return
        if None in afters:
            raise ValueError(f"a {event.type} needs an entity for every record")
        if event.type != "split" and len(afters) > 1:
            raise ValueError(f"a {event.type} must end in one entity")
        for entity_id in targets:
            if event.type in ("new", "split"):
                if entity_id in self._members:
                    raise ValueError(
                        f"entity id {entity_id!r} was used before; ids are never reused"
                    )
            elif not self._members.get(entity_id):
                survivor = self.resolve(entity_id) if entity_id in self._members else None
                raise ValueError(
                    f"entity {entity_id!r} does not exist"
                    if survivor is None
                    else f"entity {entity_id!r} was merged into {survivor!r}"
                )
        moved = {m.record_id for m in event.moves}
        if event.type == "merge":
            if befores & afters:
                raise ValueError("an entity cannot be merged into itself")
            for entity_id in sources:
                if not self._members[entity_id] <= moved:
                    raise ValueError(f"a merge must move every member of {entity_id!r}")
        elif event.type == "split":
            if len(befores) > 1:
                raise ValueError("a split must start from one entity")
            if all(self._members[e] <= moved for e in sources):
                raise ValueError("at least one member must stay in the entity being split")

    def _check_apart(self, event: EntityEvent) -> None:
        after = {m.record_id: m.after for m in event.moves}
        if self._sides:
            for entity_id in {e for e in after.values() if e is not None}:
                group = {r for r in self._members.get(entity_id, ()) if r not in after}
                group |= {r for r, e in after.items() if e == entity_id}
                if (seq := self._separated_by(group, lifted=event.undoes)) is not None:
                    raise ValueError(f"{entity_id!r} would hold records kept apart by event {seq}")
        side_of: dict[str, int] = {}
        for side, record_ids in enumerate(event.keep_apart):
            for record_id in record_ids:
                entity = after.get(record_id, self._entity_of[record_id])
                if entity is not None and side_of.setdefault(entity, side) != side:
                    raise ValueError(f"records in {entity!r} cannot be kept apart: they share it")

    def _separated_by(self, record_ids: set[str], lifted: int | None = None) -> int | None:
        """The event whose ``keep_apart`` has ``record_ids`` on two sides, if any."""
        seen: dict[int, int] = {}
        for record_id in self._sides.keys() & record_ids:
            for seq, side in self._sides[record_id].items():
                if seq != lifted and seen.setdefault(seq, side) != side:
                    return seq
        return None

    def _apply(self, event: EntityEvent) -> None:
        """Take over an event that passed :meth:`_check`."""
        for move in event.moves:
            self._arrival.setdefault(move.record_id, len(self._arrival))
            self._entity_of[move.record_id] = move.after
            self._joined[move.record_id] = event.seq
            if move.before is not None:
                self._members[move.before].discard(move.record_id)
            if move.after is not None:
                self._members.setdefault(move.after, set()).add(move.record_id)
                self._absorbed_by.pop(move.after, None)
        if event.type == "merge":
            # Undoing a split included, a merge ends in exactly one entity.
            survivor = next(m.after for m in event.moves if m.after is not None)
            for move in event.moves:
                if move.before is not None and not self._members[move.before]:
                    self._absorbed_by[move.before] = survivor
        if event.undoes is not None:
            self._undone.add(event.undoes)
            for record_id in {r for s in self._events[event.undoes].keep_apart for r in s}:
                del self._sides[record_id][event.undoes]
                if not self._sides[record_id]:
                    del self._sides[record_id]
        for side, record_ids in enumerate(event.keep_apart):
            for record_id in record_ids:
                self._sides.setdefault(record_id, {})[event.seq] = side
        self._events.append(event)


def replay(events: Iterable[EntityEvent]) -> EntityState:
    """The state after ``events``, which must start at 0. Pass a prefix to look back.

    Raises:
        ValueError: If an event contradicts the ones before it.
    """
    state = EntityState()
    for event in events:
        state._check(event)
        state._apply(event)
    return state


class _Line(_Frozen):
    event: EntityEvent
    records: dict[str, dict[str, Any] | None]


class EntityLog:
    """The history and the content of every record, in memory or in a file.

    With a path, opening replays the file and each :meth:`append` is on disk when it
    returns. Without one, everything stays in memory until :meth:`save`; that is also
    the fast way to load many records, because a file is synced on every append.

    Several processes can read the file. If another one has written since this log was
    opened, writing raises instead of deciding on old state. That check is only safe
    against writes at the same moment on Unix: Windows has no file lock here, so let one
    process write at a time. One instance is not safe to share between threads.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        """Open the log at ``path``. Nothing is written before the first append.

        Raises:
            ValueError: If the file is not an entity log, has another version, or holds
                a damaged or contradictory line.
        """
        self.state = EntityState()
        self._contents: dict[str, dict[str, Any] | None] = {}
        self._last_event: dict[str, int] = {}  # record -> last event that names it
        # Resolved, so that a delete replaces the file itself and not a link to it.
        self._path = None if path is None else Path(path).resolve()
        self._header = b""  # the first line as it is on disk
        self._rewrites = 0
        self._end = 0  # where the next event goes
        self._separator = b""  # a newline, if the last event lacks one
        self._torn = b""  # an incomplete last line, dropped by the next append
        if self._path is not None and self._path.exists():
            self._read(self._path)

    @property
    def events(self) -> tuple[EntityEvent, ...]:
        """The whole history, oldest first."""
        return tuple(self.state._events)

    def next_entity_id(self, prefix: str = "e") -> str:
        """See :meth:`EntityState.next_entity_id`."""
        return self.state.next_entity_id(prefix)

    def content(self, record_id: str) -> dict[str, Any] | None:
        """A copy of the record as it arrived; ``None`` if deleted or never available.

        Raises:
            KeyError: If the record is unknown.
        """
        if record_id not in self._contents:
            raise KeyError(f"unknown record {record_id!r}")
        return copy.deepcopy(self._contents[record_id])

    def has_content(self, record_id: str) -> bool:
        """Whether :meth:`content` would return something, without copying it."""
        return self._contents.get(record_id) is not None

    def append(
        self,
        type: EntityEventType,
        moves: Sequence[Move] = (),
        *,
        records: Mapping[str, Mapping[str, Any] | None] | None = None,
        evidence: Evidence | None = None,
        keep_apart: Sequence[Sequence[str]] = (),
        undoes: int | None = None,
    ) -> EntityEvent:
        """Check an event against the current state, store it and return it.

        Repeating a call whose event is already stored, as a retry does, returns the
        stored event and writes nothing. This holds until a later event names one of its
        records; after that the repeat contradicts the state and raises.

        Args:
            type: What happened; see :class:`EntityEvent`.
            moves: Every record that changes entity.
            records: The content of each record seen for the first time, by id. Use
                ``None`` as the content if it is not available. It must survive JSON
                unchanged, so convert dates and ``NaN`` first.
            evidence: Why it happened.
            keep_apart: Groups of record ids that must not share an entity.
            undoes: The merge or split this event reverses.

        Raises:
            ValueError: If the event is malformed or contradicts the state, or if the
                file changed since it was opened. Nothing is stored.
            OSError: If the file could not be written. The event may or may not be in
                it: open the log again and repeat the call.
        """
        event = EntityEvent(
            seq=len(self.state._events),
            type=type,
            moves=tuple(moves),
            evidence=evidence,
            keep_apart=tuple(tuple(side) for side in keep_apart),
            undoes=undoes,
        )
        contents = {r: _json_copy(r, c) for r, c in (records or {}).items()}
        if (stored := self._stored_before(event, contents)) is not None:
            return stored
        self.state._check(event)
        if contents.keys() != {m.record_id for m in event.moves if m.record_id not in self.state}:
            raise ValueError("records must hold the content of exactly the records that are new")
        line = _encode(event, contents)
        try:
            _Line.model_validate_json(line)
        except ValueError:
            # Python writes some JSON the reader refuses (half a surrogate pair, very
            # deep nesting). Storing it would make the whole log impossible to open.
            raise ValueError(
                f"the content of records {sorted(contents)} could not be read back"
            ) from None
        if self._path is not None:
            self._write(self._path, line)
        self._take(event, contents)
        return event

    def delete_content(self, record_id: str) -> bool:
        """Erase what a record said, keeping its id and its place in the history.

        Replay, merge, split and undo work as before, because they use ids only. The
        file is rewritten without the content; copies and backups are not touched, and
        a record id that is itself personal data stays. A crash during the rewrite can
        leave a ``.tmp`` file with content next to the log; remove it by hand.

        Returns:
            ``False`` if there was no content to delete.

        Raises:
            KeyError: If the record is unknown.
            ValueError: If the file changed since it was opened.
        """
        if self.content(record_id) is None:
            return False
        contents = {**self._contents, record_id: None}
        if self._path is not None:
            with self._locked(self._path):
                self._rewrite(self._path, contents)
        self._contents = contents
        return True

    def save(self, path: str | Path) -> None:
        """Write a complete copy to a new file, which :class:`EntityLog` can open.

        This log does not switch to that file.

        Raises:
            FileExistsError: If ``path`` exists; a history is never replaced.
            OSError: If the file could not be written, or the file system has no hard
                links, which make sure of that.
        """
        target = Path(path).resolve()
        if target.exists():
            raise FileExistsError(f"{target} already exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_file(target, self._lines(_header(0), self._contents), replace=False)

    # -- internals ---------------------------------------------------------

    def _take(self, event: EntityEvent, contents: Mapping[str, dict[str, Any] | None]) -> None:
        self.state._apply(event)
        self._contents.update(contents)
        for record_id in _named(event):
            self._last_event[record_id] = event.seq

    def _stored_before(
        self, event: EntityEvent, contents: Mapping[str, dict[str, Any] | None]
    ) -> EntityEvent | None:
        """The stored event that ``event`` repeats. A repeat can never be a new fact:
        its moves are already done."""
        last = {self._last_event.get(r) for r in _named(event)}
        seq = last.pop()
        if seq is None or last:
            return None
        stored = self.state._events[seq]
        same = stored == event.model_copy(update={"seq": seq}) and all(
            r in self._contents and self._contents[r] == c for r, c in contents.items()
        )
        return stored if same else None

    def _read(self, path: Path) -> None:
        data = path.read_bytes()
        *lines, last = data.split(b"\n")
        self._end = len(data)
        if last:
            try:
                json.loads(last)
            except ValueError:
                if not lines and not _header(0).startswith(last):
                    raise ValueError(f"{path} is not an entity log") from None
                # The write was cut off, so its append never returned: not a fact.
                logger.warning("ignoring an incomplete last line in %s", path)
                self._torn = last
                self._end -= len(last)
            else:
                lines.append(last)
                self._separator = b"\n"
        if not lines:
            return
        self._header = lines[0]
        self._rewrites = _read_header(path, lines[0])
        for number, raw in enumerate(lines[1:], start=2):
            try:
                line = _Line.model_validate_json(raw)
                self.state._check(line.event)
                new = {m.record_id for m in line.event.moves if m.record_id not in self.state}
                if line.records.keys() != new:
                    raise ValueError("records do not match the records that are new")
            except ValueError as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
            self._take(line.event, line.records)

    @contextmanager
    def _locked(self, path: Path) -> Iterator[BinaryIO]:
        """The file, locked against other writers and still as this log knows it."""
        if self._end and not path.exists():
            raise FileNotFoundError(f"{path} is gone; not starting a new history in its place")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as file:
            if fcntl is not None:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX)  # released when the file closes
            status = os.fstat(file.fileno())
            file.seek(0)
            header = file.read(len(self._header))
            file.seek(self._end)
            if (
                not os.path.samestat(status, path.stat())
                or status.st_size != self._end + len(self._torn)
                or header != self._header
                or file.read() != self._torn
            ):
                raise ValueError(f"{path} changed since it was opened; open the log again")
            yield file

    def _write(self, path: Path, line: bytes) -> None:
        with self._locked(path) as file:
            header = self._header or _header(self._rewrites)
            data = self._separator + line if self._header else header + b"\n" + line
            if self._torn:
                file.truncate(self._end)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            if not self._header:
                _sync_directory(path.parent)
        self._header, self._separator, self._torn = header, b"", b""
        self._end += len(data)

    def _rewrite(self, path: Path, contents: Mapping[str, dict[str, Any] | None]) -> None:
        header = _header(self._rewrites + 1)  # tells other open logs that theirs is old
        self._end = _write_file(path, self._lines(header, contents))
        self._header, self._separator, self._torn = header, b"", b""
        self._rewrites += 1

    def _lines(
        self, header: bytes, contents: Mapping[str, dict[str, Any] | None]
    ) -> Iterator[bytes]:
        yield header + b"\n"
        seen: set[str] = set()
        for event in self.state._events:
            new = [m.record_id for m in event.moves if m.record_id not in seen]
            seen.update(new)
            yield _encode(event, {r: contents[r] for r in new})


def _named(event: EntityEvent) -> list[str]:
    """Every record the event moves or keeps apart; never empty."""
    return [m.record_id for m in event.moves] + [r for side in event.keep_apart for r in side]


def _json_copy(record_id: str, content: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """An independent copy, refused if the file would give back something else."""
    if content is None:
        return None
    try:
        result: dict[str, Any] = json.loads(json.dumps(dict(content), allow_nan=False))
        if result == content:
            return result
    except (TypeError, ValueError):
        pass  # reported below, without the content
    raise ValueError(f"the content of record {record_id!r} would not survive JSON unchanged")


def _encode(event: EntityEvent, contents: Mapping[str, dict[str, Any] | None]) -> bytes:
    line = {"event": event.model_dump(mode="json"), "records": contents}
    return json.dumps(line, separators=(",", ":")).encode() + b"\n"


def _header(rewrites: int) -> bytes:
    header = {"format": _FORMAT, "version": ENTITY_LOG_VERSION, "rewrites": rewrites}
    return json.dumps(header).encode()


def _read_header(path: Path, raw: bytes) -> int:
    """Check format and version; return how often the file was rewritten."""
    try:
        header = json.loads(raw)
    except ValueError:
        header = None
    if not isinstance(header, dict) or header.get("format") != _FORMAT:
        raise ValueError(f"{path} is not an entity log")
    if header.get("version") != ENTITY_LOG_VERSION:
        raise ValueError(
            f"{path} is an entity log of version {header.get('version')!r}; this langres "
            f"supports {ENTITY_LOG_VERSION}. The file was not changed."
        )
    return int(header["rewrites"])


def _write_file(path: Path, lines: Iterable[bytes], *, replace: bool = True) -> int:
    """Write a whole file so that a crash leaves the old one or the new one."""
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as file:
            if path.exists():
                shutil.copymode(path, temporary)
            file.writelines(lines)
            size = file.tell()
            file.flush()
            os.fsync(file.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)  # unlike a rename, fails if path exists by now
    finally:
        temporary.unlink(missing_ok=True)
    _sync_directory(path.parent)
    return size


def _sync_directory(directory: Path) -> None:
    """Make a created or replaced file name survive a power cut (Unix only)."""
    if fcntl is None:
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
