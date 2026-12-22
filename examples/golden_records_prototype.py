"""PROTOTYPE: merge matched records, show where each value came from, undo a merge.

Proves the data shape in ``docs/plans/20261222_golden_records_plan.md``. It is
**not** a public API: nothing here is exported from ``langres``.

The idea is three rules:

1. Source records are never changed or dropped. A golden record is always
   *computed* from them, so it can always be computed again.
2. What is stored is membership (``record_id -> entity_id``) plus an append-only
   list of changes. Each change holds the before and after entity of every record
   it moved, so undo is a lookup, not a guess.
3. Undo appends a new change. History is never deleted and entity ids are never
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
    """One record changing entity. ``before`` is None when the record first arrives."""

    record_id: str
    before: str | None
    after: str


class EntityChange(BaseModel):
    """One entry in the append-only history."""

    change_id: int
    type: Literal["new", "link", "merge", "split", "undo"]
    moves: list[Move]
    matched_record_ids: list[str] = Field(default_factory=list)  # evidence for a link
    keep_apart: list[tuple[str, str]] = Field(default_factory=list)  # record-id pairs
    undoes: int | None = None
    needs_review: list[str] = Field(default_factory=list)


class LedgerFile(BaseModel):
    """What is saved. Golden records are absent on purpose: they are recomputed."""

    version: str = "0-prototype"
    records: dict[str, dict[str, Any]]
    changes: list[EntityChange]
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
        self.entity_of: dict[str, str] = {}
        self.changes: list[EntityChange] = []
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
            entities = {ledger.entity_of[r] for r in cluster}
            if len(entities) > 1:
                ledger.merge(*entities)
        return ledger

    # -- reading -----------------------------------------------------------

    def members(self, entity_id: str) -> list[str]:
        return [r for r in self.records if self.entity_of[r] == entity_id]

    def golden(self, entity_id: str) -> MergedRecord:
        rows = [self.records[r] for r in self.members(entity_id)]
        return merge(self.canon, rows, entity_id)

    def state(self) -> str:
        """Everything a reader can see, as one comparable string."""
        entities = sorted(set(self.entity_of.values()))
        goldens = "\n".join(self.golden(e).model_dump_json() for e in entities)
        return f"{sorted(self.entity_of.items())}\n{goldens}"

    # -- changing ----------------------------------------------------------

    def add(
        self, record: dict[str, Any], *, link_to: str | None = None, matched: Iterable[str] = ()
    ) -> EntityChange:
        """A record arrives: a new entity, or a link to ``link_to``."""
        rid = str(record[self.canon.id_field])
        if rid in self.records:
            raise ValueError(f"record {rid!r} is already known")
        if link_to is not None:
            self._check_apart([rid], self.members(link_to))
        self.records[rid] = dict(record)
        move = Move(record_id=rid, before=None, after=link_to or self._mint())
        return self._apply("link" if link_to else "new", [move], matched_record_ids=list(matched))

    def merge(self, *entity_ids: str) -> EntityChange:
        """Fold entities into the oldest one."""
        survivor, *rest = sorted(set(entity_ids), key=lambda e: int(e[1:]))
        groups = [self.members(e) for e in (survivor, *rest)]
        for i, group in enumerate(groups):
            for other in groups[i + 1 :]:
                self._check_apart(group, other)
        moves = [Move(record_id=r, before=e, after=survivor) for e in rest for r in self.members(e)]
        return self._apply("merge", moves)

    def split(self, record_id: str) -> EntityChange:
        """Take one wrong member out, into its own new entity, and keep it out."""
        before = self.entity_of[record_id]
        stay = [r for r in self.members(before) if r != record_id]
        if not stay:
            raise ValueError(f"{record_id!r} is the only member of {before!r}")
        move = Move(record_id=record_id, before=before, after=self._mint())
        return self._apply("split", [move], keep_apart=[(record_id, r) for r in stay])

    def undo(self, change_id: int, *, keep_apart: bool = True) -> EntityChange:
        """Put every record a merge or split moved back where it was.

        Records that joined afterwards follow the records they were matched to. If
        that evidence is missing or points to both sides, they stay where they are
        and are listed in ``needs_review``.
        """
        target = self.changes[change_id]
        if target.type not in ("merge", "split"):
            raise ValueError(f"only a merge or split can be undone, not {target.type!r}")
        if any(c.undoes == change_id for c in self.changes):
            raise ValueError(f"change {change_id} is already undone")
        # Only the current holder of each moved record may be put back; anything else
        # means a later change moved it, and that one has to be undone first.
        moved_later = [m.record_id for m in target.moves if self.entity_of[m.record_id] != m.after]
        if moved_later:
            raise ValueError(f"{moved_later} moved again after change {change_id}; undo that first")

        home = {m.record_id: m.before for m in target.moves if m.before is not None}
        moves = [Move(record_id=r, before=self.entity_of[r], after=b) for r, b in home.items()]
        review: list[str] = []
        joined = target.moves[0].after
        for change in self.changes[change_id + 1 :]:
            if change.type != "link" or self.entity_of[change.moves[0].record_id] != joined:
                continue
            rid = change.moves[0].record_id
            sides = {home.get(m, joined) for m in change.matched_record_ids}
            if len(sides) != 1:
                review.append(rid)
            elif (side := sides.pop()) != joined:
                home[rid] = side
                moves.append(Move(record_id=rid, before=joined, after=side))

        apart: list[tuple[str, str]] = []
        if target.type == "merge" and keep_apart:
            sides_now: dict[str, list[str]] = {}
            for rid in [*(m.record_id for m in target.moves), *self._stayed(change_id)]:
                sides_now.setdefault(home.get(rid, joined), []).append(rid)
            groups = list(sides_now.values())
            for i, group in enumerate(groups):
                for other in groups[i + 1 :]:
                    apart.extend(product(group, other))
        return self._apply("undo", moves, keep_apart=apart, undoes=change_id, needs_review=review)

    # -- saving ------------------------------------------------------------

    def dumps(self) -> str:
        return LedgerFile(
            records=self.records, changes=self.changes, policy=self.canon.config
        ).model_dump_json()

    @classmethod
    def loads(cls, text: str) -> EntityLedger:
        """Rebuild by replaying history. Membership is not stored a second time."""
        saved = LedgerFile.model_validate_json(text)
        ledger = cls(Canonicalizer.from_config(saved.policy))
        ledger.records = saved.records
        for change in saved.changes:
            ledger._record(change)
        ids = {m.after for c in saved.changes for m in c.moves}
        ledger._next = max((int(e[1:]) for e in ids), default=-1) + 1
        return ledger

    # -- internals ---------------------------------------------------------

    def _stayed(self, change_id: int) -> list[str]:
        """Members of the surviving entity that were there before ``change_id``."""
        survivor = self.changes[change_id].moves[0].after
        moved = {m.record_id for m in self.changes[change_id].moves}
        arrived_later = {m.record_id for c in self.changes[change_id + 1 :] for m in c.moves}
        return [r for r in self.members(survivor) if r not in moved | arrived_later]

    def _check_apart(self, left: list[str], right: list[str]) -> None:
        for a, b in product(left, right):
            if frozenset((a, b)) in self.apart:
                raise ValueError(f"{a!r} and {b!r} were separated by an earlier undo or split")

    def _mint(self) -> str:
        entity_id = f"e{self._next}"
        self._next += 1
        return entity_id

    def _apply(self, type_: Any, moves: list[Move], **extra: Any) -> EntityChange:
        change = EntityChange(change_id=len(self.changes), type=type_, moves=moves, **extra)
        self._record(change)
        return change

    def _record(self, change: EntityChange) -> None:
        if change.undoes is not None:
            undone = self.changes[change.undoes]
            if undone.type == "split":  # putting the member back lifts the split's block
                self.apart -= {frozenset(p) for p in undone.keep_apart}
        for move in change.moves:
            self.entity_of[move.record_id] = move.after
        self.apart |= {frozenset(p) for p in change.keep_apart}
        self.changes.append(change)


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

    big = max(sorted(set(ledger.entity_of.values())), key=lambda e: len(ledger.members(e)))
    golden = ledger.golden(big)
    print(f"\nGolden record {big} from {golden.member_ids}")
    for field, prov in golden.provenance.items():
        lost = [c.value for c in prov.candidates if c.value != golden.record[field]]
        print(f"  {field:14} {golden.record[field]!s:22} from {prov.record_id}  beat {lost}")

    other = next(e for e in ledger.entity_of.values() if e != big)
    before = ledger.state()
    wrong = ledger.merge(big, other)
    print(f"\nWrong merge of {big} and {other}: state changed = {ledger.state() != before}")
    ledger.undo(wrong.change_id)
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
