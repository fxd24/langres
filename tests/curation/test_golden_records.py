"""Merged records over the entity log: provenance, merge, split and undo."""

import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from langres.curation.canonicalizer import Canonicalizer
from langres.curation.entity_log import EntityEvent, EntityLog, Evidence, Move
from langres.curation.golden_records import GoldenRecords


def new(golden: GoldenRecords, *record_ids: str) -> str:
    """Records arrive and start one entity together."""
    entity_id = golden.log.next_entity_id()
    golden.log.append(
        "new",
        [Move(record_id=r, before=None, after=entity_id) for r in record_ids],
        records={r: {"id": r, "name": f"name {r}"} for r in record_ids},
    )
    return entity_id


def link(
    golden: GoldenRecords, record_id: str, entity_id: str, matched: tuple[str, ...] = ()
) -> EntityEvent:
    """A record arrives, or is placed by a person after a review."""
    known = record_id in golden.log.state
    return golden.log.append(
        "link",
        [Move(record_id=record_id, before=None, after=entity_id)],
        records=None if known else {record_id: {"id": record_id, "name": f"name {record_id}"}},
        evidence=Evidence(matched_record_ids=matched) if matched else None,
    )


def entities(golden: GoldenRecords) -> dict[str, str | None]:
    state = golden.log.state
    return {r: state.entity_of(r) for r in state.record_ids}


def views(golden: GoldenRecords) -> dict[str, Any]:
    return {e: golden.get(e) for e in golden.log.state.entity_ids}


@pytest.fixture
def golden() -> GoldenRecords:
    """a is e0, b is e1, c is e2, d is e3."""
    golden = GoldenRecords(EntityLog())
    for record_id in "abcd":
        new(golden, record_id)
    return golden


# ---------------------------------------------------------------------------
# Starting from clusters
# ---------------------------------------------------------------------------


def test_from_clusters_gives_every_record_an_entity() -> None:
    records = [{"id": i, "name": n} for i, n in [(1, "Ann"), (2, "Bob"), (3, "Ann Lee")]]
    golden = GoldenRecords.from_clusters(records, [{"3", "1"}], Canonicalizer())
    assert entities(golden) == {"1": "e0", "3": "e0", "2": "e1"}
    assert golden.get("e0").member_ids == ("1", "3")  # input order, not set order
    assert golden.get("e1").record == {"id": "e1", "name": "Bob"}
    assert golden.log.content("1") == {"id": 1, "name": "Ann"}
    assert [e.type for e in golden.log.events] == ["new", "new"]


@pytest.mark.parametrize(
    ("ids", "clusters", "message"),
    [
        (["a", "a"], [], "more than once"),
        (["a", "b"], [{"a", "zz"}], "zz"),
        (["a", "b", "c"], [{"a", "b"}, {"b", "c"}], "two clusters"),
        ([None], [], "no 'id'"),
    ],
)
def test_from_clusters_refuses_input_that_does_not_fit(
    ids: list[str | None], clusters: list[set[str]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        GoldenRecords.from_clusters([{"id": i} for i in ids], clusters)


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def test_get_uses_log_ids_and_the_configured_rules() -> None:
    log = EntityLog()
    log.append(
        "new",
        [Move(record_id=r, before=None, after="e0") for r in ("crm/1", "web/1")],
        records={"crm/1": {"id": "1", "tel": "1"}, "web/1": {"id": "1", "tel": "0041 1"}},
    )
    merged = GoldenRecords(log, Canonicalizer(default_strategy="longest")).get("e0")
    assert merged.record == {"id": "e0", "tel": "0041 1"}
    assert merged.provenance["tel"].record_id == "web/1"
    assert merged.provenance["tel"].rule == "longest"


def test_get_follows_a_merged_away_id(golden: GoldenRecords) -> None:
    golden.merge("e0", "e1")
    assert golden.get("e1") == golden.get("e0")
    assert golden.get("e1").entity_id == "e0"


def test_get_refuses_unknown_and_empty_entities(golden: GoldenRecords) -> None:
    with pytest.raises(KeyError, match="unknown entity"):
        golden.get("nope")
    merged = golden.merge("e0", "e1")
    golden.split(["a"])
    golden.undo(merged.seq)  # b goes home, a stays split off: nothing is left in e0
    with pytest.raises(KeyError, match="no members"):
        golden.get("e0")


def test_deleted_content_is_gone_from_the_merged_record(tmp_path: Path) -> None:
    path = tmp_path / "log.jsonl"
    golden = GoldenRecords(EntityLog(path), Canonicalizer(default_strategy="longest"))
    for record_id, name in [("a", "Ann"), ("b", "Annabelle Secretname")]:
        golden.log.append(
            "new",
            [Move(record_id=record_id, before=None, after=golden.log.next_entity_id())],
            records={record_id: {"id": record_id, "name": name}},
        )
    merged = golden.merge("e0", "e1")
    assert "Secretname" in golden.get("e0").model_dump_json()
    golden.log.delete_content("b")
    for current in (golden, GoldenRecords(EntityLog(path))):
        view = current.get("e0")
        assert "Secretname" not in view.model_dump_json()
        assert (view.record["name"], view.member_ids) == ("Ann", ("a", "b"))
    golden.undo(merged.seq)
    assert golden.get("e1").record == {"id": "e1"}


# ---------------------------------------------------------------------------
# Merge and split
# ---------------------------------------------------------------------------


def test_merge_keeps_the_first_entity(golden: GoldenRecords) -> None:
    evidence = Evidence(score=0.9)
    event = golden.merge("e2", "e0", "e3", "e0", evidence=evidence)
    assert golden.log.state.members("e2") == ["a", "c", "d"]
    assert (event.type, event.evidence) == ("merge", evidence)


def test_merge_explains_what_is_wrong(golden: GoldenRecords) -> None:
    with pytest.raises(ValueError, match="itself"):
        golden.merge("e0", "e0")
    with pytest.raises(KeyError, match="unknown entity"):
        golden.merge("e0", "nope")
    golden.merge("e0", "e1")
    with pytest.raises(ValueError, match="'e1' was merged into 'e0'"):
        golden.merge("e2", "e1")
    with pytest.raises(ValueError, match="'e1' was merged into 'e0'"):
        golden.merge("e1", "e2")


def test_split_takes_a_wrong_record_out_without_trace(golden: GoldenRecords) -> None:
    before = golden.get("e0")
    golden.merge("e0", "e1")
    event = golden.split(["b"])
    assert entities(golden)["b"] == event.moves[0].after == "e4"
    assert golden.get("e0") == before
    with pytest.raises(ValueError, match=f"kept apart by event {event.seq}"):
        golden.merge("e0", "e4")


def test_split_can_allow_the_same_match_again(golden: GoldenRecords) -> None:
    golden.merge("e0", "e1")
    event = golden.split(["b"], keep_apart=False)
    assert event.keep_apart == ()
    golden.merge("e0", "e4")


def test_split_explains_what_is_wrong(golden: GoldenRecords) -> None:
    golden.merge("e0", "e1")
    for record_ids, error, message in [
        (["zz"], KeyError, "unknown record"),
        (["a", "b"], ValueError, "at least one member must stay"),
        (["a", "c"], ValueError, "one entity"),
        ([], ValueError, "at least one record"),
    ]:
        with pytest.raises(error, match=message):
            golden.split(record_ids)


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------


def test_undo_restores_ids_members_and_golden_records(golden: GoldenRecords) -> None:
    before = views(golden)
    merged = golden.merge("e0", "e1", "e2")
    undone = golden.undo(merged.seq)
    assert views(golden) == before
    assert (undone.type, undone.undoes) == ("split", merged.seq)


def test_undone_merge_is_blocked_unless_allowed(golden: GoldenRecords) -> None:
    undone = golden.undo(golden.merge("e0", "e1", "e2").seq)
    assert {frozenset(side) for side in undone.keep_apart} == {
        frozenset("a"),
        frozenset("b"),
        frozenset("c"),
    }
    for pair in [("e0", "e1"), ("e2", "e1"), ("e0", "e2")]:
        with pytest.raises(ValueError, match=f"kept apart by event {undone.seq}"):
            golden.merge(*pair)
    golden.merge("e0", "e3")  # others are free


def test_undo_can_allow_the_same_merge_again(golden: GoldenRecords) -> None:
    undone = golden.undo(golden.merge("e0", "e1").seq, keep_apart=False)
    assert undone.keep_apart == ()
    golden.merge("e0", "e1")


def test_later_arrivals_follow_the_records_they_matched(golden: GoldenRecords) -> None:
    merged = golden.merge("e0", "e1")
    link(golden, "x", "e0", ("b",))
    link(golden, "x2", "e0", ("x",))  # through another arrival
    link(golden, "y", "e0", ("a",))
    link(golden, "q", "e0", ("b", "c"))  # c is elsewhere: says nothing about the side
    link(golden, "both", "e0", ("a", "b"))
    link(golden, "none", "e0")
    link(golden, "z", "e0", ("both", "a"))  # both goes to review and cannot vouch
    undone = golden.undo(merged.seq)
    assert entities(golden) == {
        **{"a": "e0", "b": "e1", "c": "e2", "d": "e3"},
        **{"x": "e1", "x2": "e1", "y": "e0", "q": "e1", "z": "e0"},
        **{"both": None, "none": None},
    }
    assert undone.evidence is not None
    assert undone.evidence.candidate_entity_ids == ("e0", "e1")
    link(golden, "both", "e1")  # a person places it
    assert golden.get("e1").member_ids == ("b", "x", "x2", "q", "both")


def test_a_match_counts_for_the_entity_it_was_in_at_the_time(golden: GoldenRecords) -> None:
    link(golden, "a2", "e0", ("a",))
    merged = golden.merge("e0", "e1")
    link(golden, "x", "e0", ("a2", "b"))
    golden.split(["a2"])
    golden.undo(merged.seq)
    assert entities(golden)["x"] is None


def test_an_unexplained_link_is_clear_if_only_one_side_was_there(golden: GoldenRecords) -> None:
    merged = golden.merge("e0", "e1")
    golden.split(["a"])
    link(golden, "x", "e0")  # only b is there
    golden.undo(merged.seq)
    assert entities(golden)["x"] == "e1"


def test_undo_names_the_event_to_undo_first(golden: GoldenRecords) -> None:
    first = golden.merge("e0", "e1")
    second = golden.merge("e2", "e0")
    third = golden.merge("e3", "e2")
    with pytest.raises(ValueError, match=f"Undo event {third.seq} first"):
        golden.undo(first.seq)  # the one that can be undone now, not the next in line
    for event in (third, second, first):
        golden.undo(event.seq)
    assert entities(golden) == {"a": "e0", "b": "e1", "c": "e2", "d": "e3"}


def test_undo_needs_later_merges_into_the_same_entity_undone(golden: GoldenRecords) -> None:
    first = golden.merge("e0", "e1")
    second = golden.merge("e0", "e2")  # nothing says whether c belongs with a or with b
    with pytest.raises(ValueError, match=f"Undo event {second.seq} first"):
        golden.undo(first.seq)


def test_unrelated_later_changes_do_not_stop_an_undo(golden: GoldenRecords) -> None:
    link(golden, "a2", "e0", ("a",))
    first = golden.merge("e0", "e1")
    golden.merge("e2", "e3")
    golden.split(["a2"])  # was in e0 before the merge
    golden.undo(first.seq)
    assert entities(golden) == {"a": "e0", "b": "e1", "c": "e2", "d": "e2", "a2": "e4"}


def test_a_later_arrival_that_was_split_off_has_to_come_back_first(golden: GoldenRecords) -> None:
    merged = golden.merge("e0", "e1")
    link(golden, "x", "e0", matched=("b",))
    out = golden.split(["x"], keep_apart=False)
    with pytest.raises(ValueError, match=f"Undo event {out.seq} first"):
        golden.undo(merged.seq)
    golden.undo(out.seq)
    golden.undo(merged.seq)
    assert entities(golden) == {"a": "e0", "b": "e1", "c": "e2", "d": "e3", "x": "e1"}


def test_an_undo_keeps_apart_only_what_it_separates(golden: GoldenRecords) -> None:
    link(golden, "a2", "e0", ("a",))
    merged = golden.merge("e0", "e1")
    golden.split(["a2"], keep_apart=False)
    undone = golden.undo(merged.seq)
    assert undone.keep_apart == (("a",), ("b",))
    golden.merge("e1", "e4")  # nobody ruled out that a2 and b belong together


def test_undoing_a_split_brings_later_arrivals_along(golden: GoldenRecords) -> None:
    golden.merge("e0", "e1")
    split = golden.split(["b"])
    link(golden, "x", "e4", ("b",))
    link(golden, "y", "e4")
    undone = golden.undo(split.seq)
    assert (undone.type, undone.keep_apart) == ("merge", ())
    assert golden.log.state.members("e0") == ["a", "b", "x", "y"]
    assert golden.log.state.are_apart(["a", "b"]) is False


def test_undoing_a_split_needs_its_entity_back_first(golden: GoldenRecords) -> None:
    golden.merge("e0", "e1")
    split = golden.split(["b"])
    away = golden.merge("e2", "e0")  # b would return to an entity that no longer exists
    with pytest.raises(ValueError, match=f"Undo event {away.seq} first"):
        golden.undo(split.seq)


def test_an_undo_can_be_undone(golden: GoldenRecords) -> None:
    merged = golden.merge("e0", "e1")
    link(golden, "both", "e0", ("a", "b"))
    after_merge = entities(golden)
    undone = golden.undo(merged.seq)
    apart = entities(golden)
    with pytest.raises(ValueError, match=f"already undone by event {undone.seq}"):
        golden.undo(merged.seq)
    again = golden.undo(undone.seq)  # lifts the block, too
    assert entities(golden) == after_merge
    with pytest.raises(ValueError, match=f"in effect again as event {again.seq}"):
        golden.undo(merged.seq)
    golden.undo(again.seq)
    assert entities(golden) == apart
    assert golden.log.state.are_apart(["a", "b"])


def test_an_undo_cannot_be_undone_once_a_matched_record_has_left(golden: GoldenRecords) -> None:
    older = golden.merge("e0", "e1")
    merged = golden.merge("e0", "e2")
    link(golden, "x", "e0", ("b", "c"))
    undone = golden.undo(merged.seq)  # x goes to review
    left = golden.undo(older.seq)  # b leaves, so x would again match two entities
    with pytest.raises(ValueError, match=f"Undo event {left.seq} first"):
        golden.undo(undone.seq)


def test_undoing_an_undo_with_nobody_left_on_the_other_side(golden: GoldenRecords) -> None:
    merged = golden.merge("e0", "e1")
    split = golden.split(["a"])
    golden.undo(merged.seq)  # e0 is empty now
    back = golden.undo(split.seq)
    again = golden.undo(back.seq)
    assert again.keep_apart == ()
    assert entities(golden)["a"] == "e4"


def test_undo_refuses_what_it_cannot_undo(golden: GoldenRecords) -> None:
    linked = link(golden, "x", "e0", ("a",))
    with pytest.raises(ValueError, match=r"is a link.*split\(\)"):
        golden.undo(linked.seq)
    for seq in (-1, 99):
        with pytest.raises(ValueError, match=f"no event {seq}"):
            golden.undo(seq)


def test_an_undo_cannot_be_undone_once_a_person_placed_the_record(golden: GoldenRecords) -> None:
    merged = golden.merge("e0", "e1")
    link(golden, "both", "e0", ("a", "b"))
    undone = golden.undo(merged.seq)
    link(golden, "both", "e1")
    with pytest.raises(ValueError, match=r"\['both'\] .*placed"):
        golden.undo(undone.seq)


def test_a_history_continues_after_reopening_the_file(tmp_path: Path) -> None:
    records = [{"id": r, "name": r * 2} for r in "abc"]
    made = GoldenRecords.from_clusters(records, [{"a", "b"}])
    made.log.save(tmp_path / "log.jsonl")
    first = GoldenRecords(EntityLog(tmp_path / "log.jsonl"))
    before = views(first)
    merged = first.merge("e0", "e1")
    second = GoldenRecords(EntityLog(tmp_path / "log.jsonl"))
    second.undo(merged.seq)
    assert views(second) == views(GoldenRecords(EntityLog(tmp_path / "log.jsonl"))) == before


# ---------------------------------------------------------------------------
# Random histories against an independent model
# ---------------------------------------------------------------------------


@dataclass
class Op:
    """One change as the model sees it. ``toggles`` are the times it was undone/redone."""

    kind: str  # link | merge | split
    at: int
    records: tuple[str, ...]
    source: str = ""
    target: str = ""
    matched: tuple[str, ...] = ()
    toggles: list[int] = field(default_factory=list)
    blocks: bool = False  # only for a split, and for a merge while it is undone
    sides: list[set[str]] = field(default_factory=list)

    def in_effect(self, now: int) -> bool:
        return self.at < now and sum(t < now for t in self.toggles) % 2 == 0


class Model:
    """Knows nothing of moves: an undone change is one that never happened.

    It redoes the whole history without the undone changes. A record linked on the word
    of others goes where those are by then, or to review if they are not together. If
    nobody is named, it is linked on the word of the whole entity at that moment. Once
    in review it waits there for a person, or for that very undo to be undone.
    """

    def __init__(self) -> None:
        self.ops: list[Op] = []
        self.now = 0
        self.waiting: set[str] = set()

    def rebuild(self) -> dict[str, str | None]:
        where: dict[str, str | None] = {}
        for op in self.ops:
            if op.kind == "link":
                sides = {where[m] for m in op.matched} - {None}
                alone = sides.pop() if len(sides) == 1 else None
                where[op.records[0]] = alone if op.matched else op.target
                if op.records[0] in self.waiting:
                    where[op.records[0]] = None
            elif not op.in_effect(self.now + 1):
                continue
            elif op.kind == "merge":
                where.update({r: op.target for r, e in where.items() if e == op.source})
            else:
                where.update(dict.fromkeys(op.records, op.target))
        return where

    def blocked(self, left: set[str], right: set[str]) -> bool:
        for op in self.ops:
            if op.blocks and op.in_effect(self.now + 1) == (op.kind == "split"):
                touched = [bool(side & (left | right)) for side in op.sides]
                if sum(touched) > 1:
                    return True
        return False


def check(golden: GoldenRecords, model: Model) -> None:
    expected_entities = model.rebuild()
    assert entities(golden) == expected_entities
    model.waiting = {r for r, e in expected_entities.items() if e is None}
    for entity_id in golden.log.state.entity_ids:
        view = golden.get(entity_id)
        contents = {r: golden.log.content(r) for r in view.member_ids}
        rows = [c for c in contents.values() if c is not None]
        expected = (
            golden.canonicalizer.canonicalize(rows, entity_id=entity_id)
            if rows
            else {"id": entity_id}
        )
        assert view.record == expected
        for name, source in view.provenance.items():
            if source.record_id is not None:
                content = contents[source.record_id]
                assert content is not None
                assert content[name] == view.record[name]


@pytest.mark.parametrize("seed", range(150))
def test_random_histories_match_the_model(seed: int, tmp_path: Path) -> None:
    rng = random.Random(seed)
    golden = GoldenRecords(EntityLog(), Canonicalizer(field_strategies={"n": "most_frequent"}))
    model, state = Model(), golden.log.state
    by_seq: dict[int, Op] = {}
    seen: Counter[str] = Counter()

    def content(record_id: str) -> dict[str, Any]:
        return {"id": record_id, "n": rng.choice([None, "x", "y"]), "m": rng.randint(0, 3)}

    for step in range(45):
        model.now = len(golden.log.events)
        action = rng.choice(["new", "link", "link", "merge", "merge", "split", "undo", "undo"])
        ids = state.entity_ids
        if action == "new" or len(ids) < 3:
            rid, target = f"r{step}", golden.log.next_entity_id()
            move = Move(record_id=rid, before=None, after=target)
            golden.log.append("new", [move], records={rid: content(rid)})
            model.ops.append(Op("link", model.now, (rid,), target=target))
        elif action == "link":
            target = rng.choice(ids)
            waiting = state.in_review
            rid = rng.choice(waiting) if waiting and rng.random() < 0.5 else f"r{step}"
            members = state.members(target)
            matched = tuple(rng.sample(members, rng.randint(0, min(2, len(members)))))
            others = tuple(r for r in state.record_ids if r not in members and r != rid)
            noise = (rng.choice(others),) if matched and others and rng.random() < 0.3 else ()
            if state.are_apart([rid, *members]) if rid in state else False:
                continue
            golden.log.append(
                "link",
                [Move(record_id=rid, before=None, after=target)],
                records=None if rid in state else {rid: content(rid)},
                evidence=Evidence(matched_record_ids=(*matched, *noise)) if matched else None,
            )
            model.waiting.discard(rid)
            model.ops.append(Op("link", model.now, (rid,), matched=matched or tuple(members)))
        elif action == "merge":
            into, other = rng.sample(ids, 2)
            left, right = set(state.members(into)), set(state.members(other))
            try:
                event = golden.merge(into, other)
            except ValueError as error:
                assert "kept apart" in str(error)
                assert model.blocked(left, right)
                seen["blocked"] += 1
                continue
            assert not model.blocked(left, right)
            op = Op("merge", event.seq, (), source=other, target=into, sides=[left, right])
            model.ops.append(op)
            by_seq[event.seq] = op
        elif action == "split":
            source = rng.choice(ids)
            members = state.members(source)
            if len(members) < 2:
                continue
            out = rng.sample(members, rng.randint(1, len(members) - 1))
            event = golden.split(out, keep_apart=(blocks := rng.random() < 0.5))
            sides = [set(out), set(members) - set(out)]
            target = str(event.moves[0].after)
            op = Op("split", event.seq, tuple(out), source, target, blocks=blocks, sides=sides)
            model.ops.append(op)
            by_seq[event.seq] = op
        elif by_seq:
            seq = rng.choice(list(by_seq))
            before = {r: state.entity_of(r) for r in state.record_ids}
            keep = rng.random() < 0.5
            try:
                event = golden.undo(seq, keep_apart=keep)
            except ValueError as error:
                assert {r: state.entity_of(r) for r in state.record_ids} == before
                if first := re.search(r"Undo event (\d+) first", str(error)):
                    # The advice must work, or hit something only a person can settle.
                    seen["named"] += 1
                    assert int(first[1]) > seq
                    seq = int(first[1])
                    try:
                        event = golden.undo(seq, keep_apart=keep)
                    except ValueError as second:
                        assert re.search("placed|kept apart", str(second))
                        continue
                else:
                    assert re.search("already undone|in effect again|placed|kept apart", str(error))
                    continue
            op = by_seq[event.seq] = by_seq[seq]
            op.toggles.append(event.seq)
            # Taking a record back out of review drops where it was placed in between.
            returned = {m.record_id for m in event.moves if m.before is None}
            model.waiting -= returned
            model.ops = [
                o
                for o in model.ops
                if not (o.kind == "link" and o.records[0] in returned and o.at > seq)
            ]
            model.now = event.seq
            if event.type == "merge":
                op.sides = [{r for r in before if before[r] == e} for e in (op.source, op.target)]
            else:
                op.blocks = keep
                op.sides = [{r for r in s if before[r] == event.moves[0].before} for s in op.sides]
            seen["undone"] += 1
        model.now = len(golden.log.events) - 1
        if rng.random() < 0.1:
            golden.log.delete_content(rng.choice(state.record_ids))
        check(golden, model)

    golden.log.save(tmp_path / "log.jsonl")
    reopened = GoldenRecords(EntityLog(tmp_path / "log.jsonl"), golden.canonicalizer)
    assert views(reopened) == views(golden)
    assert seen["undone"] > 0
