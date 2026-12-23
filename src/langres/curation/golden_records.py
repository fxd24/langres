"""One merged ("golden") record per entity, and merges that can be undone.

An :class:`~langres.curation.entity_log.EntityLog` holds the source records and the
history of who belongs to which entity. :class:`GoldenRecords` reads it to compute each
entity's merged record, and writes merges, splits and undos to it.

.. code-block:: python

    golden = GoldenRecords.from_clusters(records, model.dedupe(records))
    golden.get("e0").record                             # the merged values
    golden.get("e0").provenance["phone"].record_id      # where one came from

    merged = golden.merge("e0", "e3")
    golden.undo(merged.seq)     # both entities back; the same merge is now refused
    golden.split(["r42"])       # take one wrong record out

    golden.log.save("entities.jsonl")
    golden = GoldenRecords(EntityLog("entities.jsonl"))

A merged record is never stored. It is computed from the source records each time, so it
follows every merge, undo and deleted content, and is never merged itself.

Everything else is done on :attr:`GoldenRecords.log`: adding a record, placing one that
is in review (append a ``link``), deleting content.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Self

from langres.curation.canonicalizer import Canonicalizer, MergedRecord
from langres.curation.entity_log import EntityEvent, EntityLog, Evidence, Move


class GoldenRecords:
    """The merged records of an entity log, with merge, split and undo."""

    def __init__(self, log: EntityLog, canonicalizer: Canonicalizer | None = None) -> None:
        """Work on ``log``.

        Args:
            log: The history to read and to write to.
            canonicalizer: The rules that pick each value; the default rules if ``None``.
                They are not part of the log: save them with ``Canonicalizer.save``.
        """
        self.log = log
        self.canonicalizer = canonicalizer or Canonicalizer()

    @classmethod
    def from_clusters(
        cls,
        records: Sequence[Mapping[str, Any]],
        clusters: Iterable[Iterable[str]],
        canonicalizer: Canonicalizer | None = None,
    ) -> Self:
        """Start a history in memory from the output of ``dedupe`` or ``resolve``.

        Write it to a file with ``golden.log.save(path)``.

        Args:
            records: Every source record. Their ids are read from the canonicalizer's
                ``id_field``.
            clusters: Groups of record ids. A record in none gets its own entity.
            canonicalizer: The rules that pick each value.

        Raises:
            ValueError: If an id is missing or repeated, or a cluster holds an unknown
                record or one that is already in another cluster.
        """
        golden = cls(EntityLog(), canonicalizer)
        id_field = golden.canonicalizer.id_field
        contents: dict[str, Mapping[str, Any]] = {}
        for record in records:
            if record.get(id_field) is None:
                raise ValueError(f"a record has no {id_field!r}")
            record_id = str(record[id_field])
            if record_id in contents:
                raise ValueError(f"record {record_id!r} is given more than once")
            contents[record_id] = record
        group_of: dict[str, int] = {}
        for number, cluster in enumerate(clusters):
            for record_id in cluster:
                if record_id not in contents:
                    raise ValueError(f"a cluster holds the unknown record {record_id!r}")
                if group_of.setdefault(record_id, number) != number:
                    raise ValueError(f"record {record_id!r} is in two clusters")
        groups: dict[int | str, list[str]] = {}
        for record_id in contents:
            groups.setdefault(group_of.get(record_id, record_id), []).append(record_id)
        for group in groups.values():
            entity_id = golden.log.next_entity_id()
            golden.log.append(
                "new",
                [Move(record_id=r, before=None, after=entity_id) for r in group],
                records={r: contents[r] for r in group},
            )
        return golden

    def get(self, entity_id: str) -> MergedRecord:
        """The entity's merged record, computed now.

        An id that was merged away gives the entity it was merged into. A record whose
        content was deleted is still listed as a member and supplies no value.

        Raises:
            KeyError: If the id was never used, or the entity has no members left.
        """
        current = self.log.state.resolve(entity_id)
        if current is None:
            raise KeyError(f"entity {entity_id!r} has no members")
        members = self.log.state.members(current)
        return self.canonicalizer.merge(
            {r: self.log.content(r) for r in members}, entity_id=current
        )

    def merge(self, into: str, *others: str, evidence: Evidence | None = None) -> EntityEvent:
        """Move every record of ``others`` to the entity ``into``.

        Returns:
            The event; its ``seq`` is what :meth:`undo` takes.

        Raises:
            KeyError: If an entity id is unknown.
            ValueError: If an entity was merged away, or if an undo, split or reject
                keeps some of these records apart.
        """
        state = self.log.state
        sources = dict.fromkeys(others)
        for entity_id in (into, *sources):
            if (survivor := state.resolve(entity_id)) != entity_id:
                raise ValueError(
                    f"entity {entity_id!r} has no members"
                    if survivor is None
                    else f"entity {entity_id!r} was merged into {survivor!r}"
                )
        moves = [Move(record_id=r, before=e, after=into) for e in sources for r in state.members(e)]
        return self.log.append("merge", moves, evidence=evidence)

    def split(self, record_ids: Iterable[str], *, keep_apart: bool = True) -> EntityEvent:
        """Take records out of their entity, together, into a new one.

        Args:
            record_ids: Records of one entity. At least one other member must stay.
            keep_apart: Refuse any later merge or link that would reunite the two sides.

        Raises:
            KeyError: If a record is unknown.
            ValueError: If the records cannot be split off.
        """
        state = self.log.state
        leaving = dict.fromkeys(record_ids)
        after = self.log.next_entity_id()
        moves = [Move(record_id=r, before=state.entity_of(r), after=after) for r in leaving]
        staying = [
            r
            for e in dict.fromkeys(m.before for m in moves if m.before is not None)
            for r in state.members(e)
            if r not in leaving
        ]
        sides = [staying, list(leaving)] if keep_apart and staying else []
        return self.log.append("split", moves, keep_apart=sides)

    def undo(self, seq: int, *, keep_apart: bool = True) -> EntityEvent:
        """Reverse the merge or split ``seq``: every record it moved goes back.

        Records that joined after a merge follow the source records they were matched
        to, or if the link names none, those that were in the entity then. If these are
        on both sides, the record goes to review: it is in no entity until a ``link`` on
        the log places it. When a split is undone, its two sides are one entity again
        and later arrivals come along.

        The history is not shortened: an undo is a new event, and can itself be undone.

        Args:
            seq: The event to undo.
            keep_apart: After undoing a merge, refuse any later merge or link that would
                reunite its sides. Undoing a split never blocks anything.

        Raises:
            ValueError: If the event is not a merge or split or is already undone, or if
                a later event has to be undone first; the message names it.
        """
        plan = _Undo(self.log.events, seq)
        if plan.blocker is not None:
            first = plan.blocker
            while (later := _Undo(self.log.events, first).blocker) is not None:
                first = later
            raise ValueError(
                f"event {seq} cannot be undone yet, because later merges or splits changed the "
                f"same entities. Undo event {first} first."
            )
        state = self.log.state
        target = plan.event
        if placed := [m.record_id for m in target.moves if state.entity_of(m.record_id) != m.after]:
            raise ValueError(
                f"event {seq} cannot be undone: records {placed} were in review and have been "
                "placed since"
            )
        moves = [Move(record_id=m.record_id, before=m.after, after=m.before) for m in target.moves]
        moved = {m.record_id for m in moves}
        joined = plan.joined
        for entity_id in joined:
            for record_id in state.members(entity_id):
                if record_id not in moved:
                    home = plan.home.get(record_id)
                    if home != entity_id:
                        moves.append(Move(record_id=record_id, before=entity_id, after=home))
        if target.type == "split":
            return self.log.append("merge", moves, undoes=seq)
        homes = [*joined, *dict.fromkeys(m.before for m in target.moves if m.before is not None)]
        to_review = any(m.after is None for m in moves)
        # Only what this undo separates: a record that has left by now was judged on its own.
        here = [r for entity_id in joined for r in state.members(entity_id) if r in plan.sides]
        sides = [s for home in homes if (s := [r for r in here if plan.sides[r] == home])]
        return self.log.append(
            "split",
            moves,
            evidence=Evidence(candidate_entity_ids=tuple(homes)) if to_review else None,
            keep_apart=sides if keep_apart and len(sides) > 1 else (),
            undoes=seq,
        )


class _Undo:
    """What the history says about undoing one event.

    Attributes:
        event: The merge or split to undo.
        joined: The entities it moved records to.
        sides: Where each record in ``joined`` right after the event belongs without it.
        home: The same for every record there now; ``None`` means unclear.
        blocker: The last later event that has to be undone first.
    """

    def __init__(self, events: Sequence[EntityEvent], seq: int) -> None:
        if not 0 <= seq < len(events):
            raise ValueError(f"there is no event {seq}")
        self._events = events
        self._undone_by = {e.undoes: e.seq for e in events if e.undoes is not None}
        self.event = events[seq]
        if self.event.type not in ("merge", "split"):
            raise ValueError(
                f"event {seq} is a {self.event.type}; only a merge or a split can be undone. "
                "To take a record out of its entity, use split()."
            )
        if seq in self._undone_by:
            raise ValueError(self._already_undone(seq))
        self.joined = list(dict.fromkeys(m.after for m in self.event.moves if m.after is not None))
        self.sides: dict[str, str | None] = {}
        self.home: dict[str, str | None] = {}
        self.blocker: int | None = None
        # The entity an undone split gives its records back to.
        back_to = self.event.moves[0].before if self.event.type == "split" else None

        members: defaultdict[str | None, set[str]] = defaultdict(set)
        for event in events:
            if event.seq > seq and event.type == "link":
                self._follow_matches(event, members)
            for move in event.moves:
                members[move.before].discard(move.record_id)
                members[move.after].add(move.record_id)
            if event.seq == seq:
                self.sides = {r: entity_id for entity_id in self.joined for r in members[entity_id]}
                self.sides |= {m.record_id: m.before for m in event.moves}
                self.home = dict(self.sides)
            elif event.seq > seq and event.type in ("merge", "split") and self._in_effect(event):
                self._look_for_conflict(event, back_to)
        if back_to is not None:
            self.home = {r: back_to for entity_id in self.joined for r in members[entity_id]}

    def _follow_matches(self, event: EntityEvent, members: Mapping[str | None, set[str]]) -> None:
        matched = set(event.evidence.matched_record_ids if event.evidence else ())
        for move in event.moves:
            # Only matches inside the entity it joined say why it joined that one. If none
            # is named, it can have been any record that was in there.
            here = members[move.after]
            named = matched & here if matched else here
            # Without a home, a record was only here through a merge undone since. That
            # is a third place, unlike a home of None: in review it says nothing.
            homes = {(r in self.home, self.home.get(r)) for r in named} - {(True, None)}
            known, home = homes.pop() if len(homes) == 1 else (True, None)
            if known:
                self.home[move.record_id] = home
            else:
                self.home.pop(move.record_id, None)

    def _look_for_conflict(self, event: EntityEvent, back_to: str | None) -> None:
        older = self._origin(event)[0] < self.event.seq
        moved = {m.record_id for m in self.event.moves}
        for move in event.moves:
            joins, leaves = move.after in self.joined, move.before in self.joined
            if move.record_id in moved:
                self.blocker = event.seq
            elif older and joins and self.event.type == "merge":
                # An older change of this entity came back: it belongs on this side.
                self.home[move.record_id] = move.after
            elif move.record_id not in self.sides and (joins or leaves):
                # Leaving counts too: others may have been linked on this record's word.
                self.blocker = event.seq
        if back_to in {m.before for m in event.moves}:
            # The entity to return to is gone, or a record that comes back out of review
            # may have been matched to one that has left it.
            if event.type == "merge" or any(m.after is None for m in self.event.moves):
                self.blocker = event.seq

    def _origin(self, event: EntityEvent) -> tuple[int, int]:
        """The merge or split behind a chain of undos, and the length of the chain."""
        length = 0
        while event.undoes is not None:
            event, length = self._events[event.undoes], length + 1
        return event.seq, length

    def _in_effect(self, event: EntityEvent) -> bool:
        """Whether the event still changes anything compared to right after ours."""
        origin, length = self._origin(event)
        cancels_a_later_one = origin > self.event.seq and length % 2 == 1
        return event.seq not in self._undone_by and not cancels_a_later_one

    def _already_undone(self, seq: int) -> str:
        chain = [seq]
        while chain[-1] in self._undone_by:
            chain.append(self._undone_by[chain[-1]])
        if len(chain) % 2 == 0:
            return f"event {seq} is already undone by event {chain[-1]}"
        return f"event {seq} is in effect again as event {chain[-1]}; undo that one instead"
