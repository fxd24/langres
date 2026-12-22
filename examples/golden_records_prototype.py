"""PROTOTYPE: merge matched records, show where each value came from, undo a merge.

Proves the data shape in ``docs/plans/20261222_golden_records_plan.md``. It is
**not** a public API: nothing here is exported from ``langres``.

The idea is three rules:

1. Source records are never changed or dropped. A golden record is always
   *computed* from them, so it can always be computed again.
2. What is stored is membership (``record_id -> entity_id``) plus an append-only
   log of events. Each event holds the before and after entity of every record
   it moved, so undo is a lookup, not a guess.
3. Undo appends a new event. History is never deleted and entity ids are never
   reused.

Run it ($0, offline, public FEBRL3 data already in the repo)::

    uv run python examples/golden_records_prototype.py
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import product
from typing import Any, Literal

from pydantic import BaseModel, Field

from langres.architectures import FuzzyString
from langres.curation.canonicalizer import Canonicalizer, FieldContext
from langres.data.febrl_dedup import load_febrl_dedup
from langres.data.febrl_person import load_febrl_person

# ----------------------------------------------------------------------------
# The data shape
# ----------------------------------------------------------------------------


class Contribution(BaseModel):
    """One member record's non-missing value for a field."""

    record_id: str
    value: Any


class FieldProvenance(BaseModel):
    """Where one golden value came from, and what it beat."""

    record_id: str | None  # the record the value was taken from; None = nobody had one
    rule: str
    candidates: list[Contribution]  # every non-missing value, the winner included


class MergedRecord(BaseModel):
    """A golden record with its members and per-field provenance."""

    entity_id: str
    member_ids: list[str]
    record: dict[str, Any]
    provenance: dict[str, FieldProvenance]


class Move(BaseModel):
    """One record changing entity."""

    record_id: str
    before: str | None  # None when the record first arrives, or leaves review
    after: str | None  # None puts the record in review: known, but in no entity


class Evidence(BaseModel):
    """Why a record was linked or sent to review. Ids are source record ids."""

    matched_record_ids: list[str] = Field(default_factory=list)
    candidate_entity_ids: list[str] = Field(default_factory=list)
    score: float | None = None
    threshold: float | None = None


class EntityEvent(BaseModel):
    """One entry in the append-only log shared by assign, merge and undo.

    Undo has no type of its own: undoing a merge is a ``split`` and undoing a split is
    a ``merge``, with ``undoes`` naming the event it reverses.
    """

    seq: int
    type: Literal["new", "link", "merge", "split", "reject", "review"]
    moves: list[Move]
    evidence: Evidence | None = None
    keep_apart: list[tuple[str, str]] = Field(default_factory=list)  # record-id pairs
    undoes: int | None = None


class LedgerFile(BaseModel):
    """What is saved. Golden records are absent on purpose: they are recomputed."""

    version: str = "0-prototype"
    records: dict[str, dict[str, Any]]
    events: list[EntityEvent]
    policy: dict[str, Any]


# ----------------------------------------------------------------------------
# Provenance: the existing rules, returning WHICH record won, not only the value
# ----------------------------------------------------------------------------

#: A custom rule gets the same FieldContext as today and returns the winning record's
#: index, or None. Returning an index is what makes provenance free.
Rule = Callable[[FieldContext], int | None]


def _pick(ctx: FieldContext, strategy: str) -> int | None:
    """The winning record index for a built-in strategy (first-seen breaks ties)."""
    present = ctx.present()
    if strategy == "most_recent":
        ts = ctx.timestamp_field or ""
        present = [(i, v) for i, v in present if ctx.records[i].get(ts) not in (None, "")]
        return max(present, key=lambda p: (ctx.records[p[0]][ts], -p[0]))[0] if present else None
    if not present:
        return None
    if strategy == "longest":
        return max(present, key=lambda p: len(str(p[1])))[0]
    if strategy == "most_frequent":
        values = [v for _, v in present]
        return max(present, key=lambda p: values.count(p[1]))[0]
    if strategy == "most_complete":

        def filled(i: int) -> int:
            record = ctx.records[i]
            return sum(
                bool(FieldContext(key, [record], ctx.id_field, None).present())
                for key in record
                if key != ctx.id_field
            )

        return max(present, key=lambda p: (filled(p[0]), -p[0]))[0]
    return present[0][0]  # first / source_priority


def merge(
    canon: Canonicalizer,
    records: list[dict[str, Any]],
    entity_id: str,
    custom: dict[str, Rule] | None = None,
) -> MergedRecord:
    """Merge ``records`` and say where every value came from."""
    ids = [str(r[canon.id_field]) for r in records]
    golden: dict[str, Any] = {canon.id_field: entity_id}
    provenance: dict[str, FieldProvenance] = {}
    for field in dict.fromkeys(k for r in records for k in r if k != canon.id_field):
        ctx = FieldContext(field, records, canon.id_field, canon.timestamp_field)
        rule = canon.field_strategies.get(field, canon.default_strategy)
        if custom and field in custom:
            rule, winner = f"custom:{custom[field].__name__}", custom[field](ctx)
        else:
            winner = _pick(ctx, rule)
        if len(records) == 1:  # same as Canonicalizer: a lone record is copied verbatim
            golden[field] = records[0][field]
        else:
            golden[field] = None if winner is None else records[winner][field]
        provenance[field] = FieldProvenance(
            record_id=None if winner is None else ids[winner],
            rule=rule,
            candidates=[Contribution(record_id=ids[i], value=v) for i, v in ctx.present()],
        )
    return MergedRecord(entity_id=entity_id, member_ids=ids, record=golden, provenance=provenance)


# ----------------------------------------------------------------------------
# Membership + history
# ----------------------------------------------------------------------------


class EntityLedger:
    """Records, who belongs to which entity, and how that came to be."""

    def __init__(self, canon: Canonicalizer | None = None) -> None:
        self.canon = canon or Canonicalizer()
        self.records: dict[str, dict[str, Any]] = {}  # insertion order = member order
        self.entity_of: dict[str, str | None] = {}  # None = in review
        self.events: list[EntityEvent] = []
        self.apart: set[frozenset[str]] = set()
        self._next = 0

    @classmethod
    def from_clusters(
        cls,
        records: list[dict[str, Any]],
        clusters: Iterable[set[str]],
        canon: Canonicalizer | None = None,
    ) -> EntityLedger:
        """Start from ``.dedupe()`` output. Every record, matched or not, gets an entity."""
        ledger = cls(canon)
        for record in records:
            ledger.add(record)
        for cluster in clusters:
            entities = {e for r in cluster if (e := ledger.entity_of[r]) is not None}
            if len(entities) > 1:
                ledger.merge(*entities)
        return ledger

    # -- reading -----------------------------------------------------------

    def entity_ids(self) -> list[str]:
        return sorted(
            {e for e in self.entity_of.values() if e is not None}, key=lambda e: int(e[1:])
        )

    def members(self, entity_id: str) -> list[str]:
        return [r for r in self.records if self.entity_of[r] == entity_id]

    def golden(self, entity_id: str) -> MergedRecord:
        rows = [self.records[r] for r in self.members(entity_id)]
        return merge(self.canon, rows, entity_id)

    def state(self) -> str:
        """Everything a reader can see, as one comparable string."""
        entities = self.entity_ids()
        goldens = "\n".join(self.golden(e).model_dump_json() for e in entities)
        return f"{sorted(self.entity_of.items())}\n{goldens}"

    # -- changing ----------------------------------------------------------

    def add(
        self, record: dict[str, Any], *, link_to: str | None = None, matched: Iterable[str] = ()
    ) -> EntityEvent:
        """A record arrives: a new entity, or a link to ``link_to``."""
        rid = str(record[self.canon.id_field])
        if rid in self.records:
            raise ValueError(f"record {rid!r} is already known")
        if link_to is not None:
            self._check_apart([rid], self.members(link_to))
        self.records[rid] = dict(record)
        move = Move(record_id=rid, before=None, after=link_to or self._mint())
        return self._apply(
            "link" if link_to else "new",
            [move],
            evidence=Evidence(matched_record_ids=list(matched)),
        )

    def resolve(self, record_id: str, entity_id: str) -> EntityEvent:
        """A person places a record that was in review."""
        if self.entity_of[record_id] is not None:
            raise ValueError(f"{record_id!r} is not in review")
        self._check_apart([record_id], self.members(entity_id))
        return self._apply("link", [Move(record_id=record_id, before=None, after=entity_id)])

    def merge(self, *entity_ids: str) -> EntityEvent:
        """Fold entities into the oldest one."""
        survivor, *rest = sorted(set(entity_ids), key=lambda e: int(e[1:]))
        groups = [self.members(e) for e in (survivor, *rest)]
        for i, group in enumerate(groups):
            for other in groups[i + 1 :]:
                self._check_apart(group, other)
        moves = [Move(record_id=r, before=e, after=survivor) for e in rest for r in self.members(e)]
        return self._apply("merge", moves)

    def split(self, record_id: str) -> EntityEvent:
        """Take one wrong member out, into its own new entity, and keep it out."""
        before = self.entity_of[record_id]
        if before is None:
            raise ValueError(f"{record_id!r} is in review, not in an entity")
        stay = [r for r in self.members(before) if r != record_id]
        if not stay:
            raise ValueError(f"{record_id!r} is the only member of {before!r}")
        move = Move(record_id=record_id, before=before, after=self._mint())
        return self._apply("split", [move], keep_apart=[(record_id, r) for r in stay])

    def undo(self, seq: int, *, keep_apart: bool = True) -> EntityEvent:
        """Put every record a merge or split moved back where it was.

        Records that joined afterwards follow the records they were matched to. If
        that evidence is missing or points to both sides, they go to review.
        """
        target = self.events[seq]
        if target.type not in ("merge", "split") or target.undoes is not None:
            raise ValueError(f"event {seq} is not an original merge or split")
        if any(c.undoes == seq for c in self.events):
            raise ValueError(f"event {seq} is already undone")
        # Only the current holder of each moved record may be put back; anything else
        # means a later change moved it, and that one has to be undone first.
        moved_later = [m.record_id for m in target.moves if self.entity_of[m.record_id] != m.after]
        if moved_later:
            raise ValueError(f"{moved_later} moved again after event {seq}; undo that first")

        home = {m.record_id: m.before for m in target.moves if m.before is not None}
        moves = [Move(record_id=r, before=self.entity_of[r], after=b) for r, b in home.items()]
        review: set[str] = set()
        joined = target.moves[0].after
        assert joined is not None  # a merge or split always has a destination
        for change in self.events[seq + 1 :]:
            if change.type != "link" or self.entity_of[change.moves[0].record_id] != joined:
                continue
            rid = change.moves[0].record_id
            matched = change.evidence.matched_record_ids if change.evidence else []
            # Matches in entities this undo does not touch say nothing about the side.
            here = [m for m in matched if m not in review and self.entity_of[m] == joined]
            sides = {home.get(m, joined) for m in here}
            if len(sides) != 1:
                review.add(rid)
                moves.append(Move(record_id=rid, before=joined, after=None))
            elif (side := sides.pop()) != joined:
                home[rid] = side
                moves.append(Move(record_id=rid, before=joined, after=side))

        apart: list[tuple[str, str]] = []
        if target.type == "merge" and keep_apart:
            sides_now: dict[str, list[str]] = {}
            for rid in [*(m.record_id for m in target.moves), *self._stayed(seq)]:
                sides_now.setdefault(home.get(rid, joined), []).append(rid)
            groups = list(sides_now.values())
            for i, group in enumerate(groups):
                for other in groups[i + 1 :]:
                    apart.extend(product(group, other))
        evidence = None
        if review:
            evidence = Evidence(candidate_entity_ids=sorted({joined, *home.values()}))
        inverse = "split" if target.type == "merge" else "merge"
        return self._apply(inverse, moves, evidence=evidence, keep_apart=apart, undoes=seq)

    # -- saving ------------------------------------------------------------

    def dumps(self) -> str:
        return LedgerFile(
            records=self.records, events=self.events, policy=self.canon.config
        ).model_dump_json()

    @classmethod
    def loads(cls, text: str) -> EntityLedger:
        """Rebuild by replaying history. Membership is not stored a second time."""
        saved = LedgerFile.model_validate_json(text)
        ledger = cls(Canonicalizer.from_config(saved.policy))
        ledger.records = saved.records
        for change in saved.events:
            ledger._record(change)
        ids = {m.after for c in saved.events for m in c.moves if m.after is not None}
        ledger._next = max((int(e[1:]) for e in ids), default=-1) + 1
        return ledger

    # -- internals ---------------------------------------------------------

    def _stayed(self, seq: int) -> list[str]:
        """Members of the surviving entity that were there before ``seq``."""
        survivor = self.events[seq].moves[0].after
        assert survivor is not None
        moved = {m.record_id for m in self.events[seq].moves}
        arrived_later = {m.record_id for c in self.events[seq + 1 :] for m in c.moves}
        return [r for r in self.members(survivor) if r not in moved | arrived_later]

    def _check_apart(self, left: list[str], right: list[str]) -> None:
        for a, b in product(left, right):
            if frozenset((a, b)) in self.apart:
                raise ValueError(f"{a!r} and {b!r} were separated by an earlier undo or split")

    def _mint(self) -> str:
        entity_id = f"e{self._next}"
        self._next += 1
        return entity_id

    def _apply(self, type_: Any, moves: list[Move], **extra: Any) -> EntityEvent:
        change = EntityEvent(seq=len(self.events), type=type_, moves=moves, **extra)
        self._record(change)
        return change

    def _record(self, change: EntityEvent) -> None:
        if change.undoes is not None:
            undone = self.events[change.undoes]
            if undone.type == "split":  # putting the member back lifts the split's block
                self.apart -= {frozenset(p) for p in undone.keep_apart}
        for move in change.moves:
            self.entity_of[move.record_id] = move.after
        self.apart |= {frozenset(p) for p in change.keep_apart}
        self.events.append(change)


# ----------------------------------------------------------------------------
# Measuring quality without gold merged records
# ----------------------------------------------------------------------------


def rule_recovers_original(rule: str) -> tuple[int, int]:
    """On FEBRL4 pairs, how often ``rule`` picks the uncorrupted value.

    ``person_a`` is the original and ``person_b`` its corrupted copy, so the true
    merged record is known. Only fields where the two differ count. Both record
    orders are scored, so a rule cannot win by always taking the first record.
    """
    corpus, _, pairs = load_febrl_person()
    by_id = {r.id: r.model_dump(exclude={"embed_text", "source"}) for r in corpus}
    canon = Canonicalizer(default_strategy=rule)
    right = total = 0
    for pair in pairs:
        a, b = (by_id[i] for i in sorted(pair))  # "a.." sorts before "b.."
        for order in ([a, b], [b, a]):
            golden = canon.canonicalize(order)
            for field in a:
                if field != "id" and a[field] != b[field]:
                    total += 1
                    right += golden[field] == a[field]
    return right, total


def leave_one_out_change(groups: list[list[dict[str, Any]]], rule: str) -> tuple[int, int]:
    """How often a golden value changes when one member is removed. Needs no gold."""
    canon = Canonicalizer(default_strategy=rule)
    changed = total = 0
    for rows in groups:
        full = canon.canonicalize(rows)
        for i in range(len(rows)):
            less = canon.canonicalize(rows[:i] + rows[i + 1 :])
            for field in full:
                if field != "id":
                    total += 1
                    changed += full[field] != less.get(field)
    return changed, total


# ----------------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------------


def load_people(n: int | None = None) -> list[dict[str, Any]]:
    corpus, _, _ = load_febrl_dedup()
    return [r.model_dump(exclude={"embed_text"}) for r in corpus[:n]]


def main() -> None:
    people = load_people(400)
    clusters = FuzzyString(threshold=0.7).dedupe(people)
    ledger = EntityLedger.from_clusters(people, clusters)
    print(f"{len(people)} records, {len(clusters)} groups from FuzzyString(threshold=0.7)")

    big = max(ledger.entity_ids(), key=lambda e: len(ledger.members(e)))
    golden = ledger.golden(big)
    print(f"\nGolden record {big} from {golden.member_ids}")
    for field, prov in golden.provenance.items():
        lost = [c.value for c in prov.candidates if c.value != golden.record[field]]
        print(f"  {field:14} {golden.record[field]!s:22} from {prov.record_id}  beat {lost}")

    other = next(e for e in ledger.entity_ids() if e != big)
    before = ledger.state()
    wrong = ledger.merge(big, other)
    print(f"\nWrong merge of {big} and {other}: state changed = {ledger.state() != before}")
    ledger.undo(wrong.seq)
    print(f"Undo: state identical to before = {ledger.state() == before}")
    try:
        ledger.merge(big, other)
    except ValueError as error:
        print(f"Merging them again is refused: {error}")
    reloaded = EntityLedger.loads(ledger.dumps())
    print(f"Save and reload: identical = {reloaded.state() == ledger.state()}")

    corpus = {r["id"]: r for r in load_people()}
    _, gold, _ = load_febrl_dedup()
    groups = [[corpus[i] for i in sorted(c)] for c in gold if len(c) >= 3]
    print("\nrule            picks the original value   value changes if one member is removed")
    for rule in ("most_complete", "most_frequent", "longest", "first"):
        right, total = rule_recovers_original(rule)
        moved, cells = leave_one_out_change(groups, rule)
        print(f"{rule:15} {right}/{total} = {right / total:.3f}         {moved / cells:.3f}")


if __name__ == "__main__":
    main()
